"""The dictation state machine: chord -> capture -> format -> insert.

Hotkey callbacks arrive on the low-level keyboard hook thread, so they only
drop a command on a queue. One thread opens and closes the microphone; a
second transcribes, formats and inserts, so a press is never kept waiting by
the dictation before it. That second thread is a queue, so text is inserted
in the order it was spoken. It inserts nothing while a later chord is held.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

from .. import inject
from ..config import Config
from ..hotkeys import Chord, HotkeyListener
from ..log import error_kind
from ..settings import REPLAY_KEY
from ..transcriber import Transcriber
from .format import TEXT_MODE, apply_rules, format_dictation, vocabulary_hotwords
from .phases import (
    CANCELLED,
    ERROR,
    FORMATTING,
    IDLE,
    INSERTED,
    LATCHED,
    LISTENING,
    LOADING,
    TRANSCRIBING,
    DictationPhase,
)
from .recorder import Utterance, UtteranceRecorder

log = logging.getLogger(__name__)

_ARM: Final = "arm"
_CANCEL: Final = "cancel"
_ESCAPE: Final = "escape"
_RELEASE: Final = "release"
_REPLAY: Final = "replay"
_RESCAN: Final = "rescan"
_SHUTDOWN: Final = "shutdown"
_CommandKind = Literal[
    "arm", "cancel", "escape", "release", "replay", "rescan", "shutdown"
]

_RESCAN_WAIT_SECONDS = 1.0
_SHUTDOWN_WAIT_SECONDS = 3.0
_RECORDER_CLOSE_SECONDS = 0.5

_PROBLEMS = {
    "stuck": ("MIC STUCK", "the microphone did not close; check the end of the text"),
    "timeout": ("TIMED OUT", "transcription timed out; some words are missing"),
    "transcription": ("PARTIAL TEXT", "part of that was not transcribed"),
    "dropped": ("AUDIO LOST", "the computer fell behind and lost some audio"),
}

_LATCH_SPEECH_CEILING = 0.35
HISTORY_LIMIT = 20


@dataclass(frozen=True)
class DictationOptions:
    enabled: bool = True
    modifiers: tuple[str, ...] = ("ctrl", "win")
    email_modifiers: tuple[str, ...] = ("ctrl", "shift", "win")
    replay_modifiers: tuple[str, ...] = ("ctrl", "alt")
    tap_seconds: float = 0.4
    restore_clipboard: bool = True
    device_index: int | None = None
    email_detection: bool = True
    spoken_punctuation: bool = False
    vocabulary: tuple[tuple[str, str], ...] = ()


@dataclass
class _Command:
    kind: _CommandKind
    hwnd: int = 0
    held_seconds: float = 0.0
    force_email: bool = False
    done: threading.Event | None = None
    rescanned: bool = False


@dataclass(eq=False)
class _Job:
    """A released utterance waiting to be inserted, or a replay."""

    utterance: Utterance | None
    hwnd: int
    force_email: bool = False
    cancelled: bool = False
    inserting: bool = False
    replay_text: str | None = None


def _about_an_earlier_dictation(details: dict) -> dict:
    """Shown after a later recording, which did not fail."""
    return {
        **details,
        "error": f"an earlier dictation: {details.get('error')}",
        "reason": "EARLIER ERROR",
    }


class DictationController:
    """Owns the recorder and the chord bindings. ``format_text`` maps the raw
    transcript to the text to insert plus a mode label."""

    def __init__(
        self,
        config: Config,
        options: DictationOptions | None = None,
        on_phase: Callable[[DictationPhase, dict], None] | None = None,
        level_sink: Callable[[float], None] | None = None,
        format_text: Callable[[str, bool], tuple[str, str]] | None = None,
    ) -> None:
        self._config = config
        self.options = options or DictationOptions()
        self._on_phase = on_phase
        self._level_sink = level_sink
        self._format_text = format_text or self._default_format
        self._engine = None

        self._transcriber: Transcriber | None = None
        self._recorder: UtteranceRecorder | None = None
        self._commands: queue.Queue[_Command] = queue.Queue(maxsize=32)
        self._worker: threading.Thread | None = None
        self._job_queue: queue.Queue[_Job | None] = queue.Queue()
        self._jobs: list[_Job] = []
        self._processor: threading.Thread | None = None
        self._state_lock = threading.RLock()
        self._keys_free = threading.Condition(self._state_lock)
        self._deferred_error: dict | None = None
        self._stop_press = False
        self._listener: HotkeyListener | None = None

        self._recording = False
        self._latched = False
        self._force_email = False
        self._target_hwnd = 0
        self.last_text: str | None = None
        # Deliberately memory-only: this is a verbatim record of everything
        # dictated, and the application never writes captured text to disk.
        self._history: deque[dict] = deque(maxlen=HISTORY_LIMIT)
        self._history_lock = threading.Lock()
        self._next_entry_id = 1

        self.phase = IDLE
        self.last_error: str | None = None

    def _default_format(self, raw: str, force_email: bool) -> tuple[str, str]:
        """Rules always; the LLM only for email, and only once it has loaded,
        so dictation stays usable while the language model is warming up."""
        return format_dictation(
            raw,
            engine=self._engine,
            force_email=force_email,
            vocabulary=self.options.vocabulary,
            spoken_punctuation=self.options.spoken_punctuation,
            detect=self.options.email_detection,
        )

    def set_engine(self, engine) -> None:
        self._engine = engine

    def set_transcriber(self, transcriber: Transcriber) -> None:
        """Called from the model loader. Building the recorder here opens
        PyAudio and the Silero session on that background thread rather than
        on the first hotkey press."""
        self._transcriber = transcriber
        if self._recorder is not None:
            self._recorder.transcriber = transcriber
        else:
            recorder = UtteranceRecorder(
                self._config,
                transcriber,
                device_index=self.options.device_index,
                level_sink=self._level_sink,
                hotwords=vocabulary_hotwords(self.options.vocabulary),
            )
            try:
                recorder.prepare()
            except Exception as error:
                log.error("dictation audio unavailable: %s: %s", error_kind(error), error)
                self._publish(ERROR, error=str(error), reason="MIC ERROR")
                return
            self._recorder = recorder
        with self._state_lock:
            if not self._recording and not self._jobs:
                self._publish(IDLE)

    def start(self) -> None:
        if self._worker is not None:
            return
        self._processor = threading.Thread(
            target=self._process_jobs, name="dictation-insert", daemon=True
        )
        self._processor.start()
        self._worker = threading.Thread(
            target=self._run, name="dictation-controller", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        """Every wait shares one deadline, so that quitting still has time to
        restore the clipboard and unhook before the exit backstop."""
        deadline = time.monotonic() + _SHUTDOWN_WAIT_SECONDS

        def left() -> float:
            return max(0.0, deadline - time.monotonic())

        if self._worker is not None:
            self._commands.put(_Command(_SHUTDOWN))
            self._worker.join(timeout=left())
            self._worker = None
        if self._processor is not None:
            self._job_queue.put(None)
            self._processor.join(timeout=left())
            self._processor = None
            self._cancel_jobs()
        if self._recorder is not None:
            closer = threading.Thread(
                target=self._recorder.close, name="dictation-close", daemon=True
            )
            closer.start()
            closer.join(max(left(), _RECORDER_CLOSE_SECONDS))
            self._recorder = None

    def bind(self, listener: HotkeyListener) -> None:
        self._listener = listener
        if not self.options.enabled:
            return
        listener.bind(
            "dictation",
            Chord.of(self.options.modifiers),
            on_press=lambda: self._post(_ARM, hwnd=self._capture_target()),
            on_release=lambda held: self._post(_RELEASE, held_seconds=held),
            on_cancel=lambda: self._post(_CANCEL),
        )
        if self.options.email_modifiers:
            listener.bind(
                "dictation-email",
                Chord.of(self.options.email_modifiers),
                on_press=lambda: self._post(
                    _ARM, hwnd=self._capture_target(), force_email=True
                ),
                on_release=lambda held: self._post(_RELEASE, held_seconds=held),
                on_cancel=lambda: self._post(_CANCEL),
            )
        if self.options.replay_modifiers:
            listener.bind(
                "dictation-replay",
                Chord.of(self.options.replay_modifiers, REPLAY_KEY),
                on_press=lambda: self._post(_REPLAY, hwnd=self._capture_target()),
                swallow=self._can_replay,
            )
        listener.bind(
            "dictation-cancel",
            Chord.of((), "esc"),
            self._cancel_if_active,
            swallow=self._can_cancel,
        )

    def unbind(self, listener: HotkeyListener) -> None:
        for name in (
            "dictation", "dictation-email", "dictation-replay", "dictation-cancel"
        ):
            listener.unbind(name)

    def rebind(self, options: DictationOptions) -> None:
        """Only a change of chords interrupts a recording: its release might
        never arrive. Saving any other setting leaves the dictation alone."""
        chords_changed = self._chords(options) != self._chords(self.options)
        if chords_changed:
            self._post(_CANCEL)
        self.options = options
        if self._recorder is not None:
            self._recorder.hotwords = vocabulary_hotwords(options.vocabulary)
        if chords_changed and self._listener is not None:
            self.unbind(self._listener)
            self.bind(self._listener)

    @staticmethod
    def _chords(options: DictationOptions) -> tuple:
        return (
            options.enabled,
            options.modifiers,
            options.email_modifiers,
            options.replay_modifiers,
        )

    def rescan_audio_devices(self) -> bool:
        """Reopen dictation's audio handle so the next one opened anywhere in
        the process sees devices connected since launch. False when that
        could not happen: dictation was recording, or the worker was busy."""
        command = _Command(_RESCAN, done=threading.Event())
        if self._worker is None:
            self._dispatch(command)
            return command.rescanned
        try:
            self._commands.put_nowait(command)
        except queue.Full:
            log.warning("audio device rescan dropped: worker queue is full")
            return False
        return command.done.wait(_RESCAN_WAIT_SECONDS) and command.rescanned

    def _can_replay(self) -> bool:
        return self.last_text is not None and not self._recording

    def _can_cancel(self) -> bool:
        """Read on the hook thread, so it takes no lock. Text already being
        pasted can no longer be stopped, and Esc is the application's."""
        return (
            self._recording
            or not self._commands.empty()
            or any(not job.cancelled and not job.inserting for job in list(self._jobs))
        )

    def _cancel_if_active(self) -> None:
        if self._recording or self._jobs or not self._commands.empty():
            self._post(_ESCAPE)

    @staticmethod
    def _capture_target() -> int:
        try:
            return inject.foreground_window()
        except Exception as error:
            log.warning("could not read the foreground window: %s", error_kind(error))
            return 0

    def _post(self, kind: _CommandKind, **fields) -> bool:
        try:
            self._commands.put_nowait(_Command(kind, **fields))
        except queue.Full:
            log.warning("dictation command %s dropped: worker queue is full", kind)
            return False
        return True

    def _run(self) -> None:
        while True:
            command = self._commands.get()
            if command.kind == _SHUTDOWN:
                if self._recording:
                    self._abandon()
                return
            self._dispatch(command)

    def _dispatch(self, command: _Command) -> None:
        """Keeps the worker alive and the mic released when anything
        downstream throws."""
        try:
            self._handle(command)
        except Exception as error:
            log.error("dictation failed: %s", error_kind(error))
            self._abandon()
            reason = "MIC ERROR" if command.kind == _ARM else ""
            self._publish(ERROR, error=str(error), reason=reason)

    def _handle(self, command: _Command) -> None:
        if command.kind == _ARM:
            self._on_arm(command)
        elif command.kind == _CANCEL:
            self._on_cancel()
        elif command.kind == _ESCAPE:
            self._on_escape()
        elif command.kind == _RELEASE:
            self._on_release(command)
        elif command.kind == _REPLAY:
            self._on_replay(command)
        elif command.kind == _RESCAN:
            self._on_rescan(command)

    def _on_rescan(self, command: _Command) -> None:
        try:
            if self._recorder is None:
                command.rescanned = True
            elif not self._recording:
                self._recorder.reopen_audio_host()
                command.rescanned = True
        finally:
            if command.done is not None:
                command.done.set()

    def _on_replay(self, command: _Command) -> None:
        """Re-insert the last dictation wherever the cursor is now, which is
        the point: the usual reason to replay is that it landed in the wrong
        window the first time."""
        if self._recording:
            return
        self._submit(_Job(None, command.hwnd, replay_text=self.last_text))

    def _on_arm(self, command: _Command) -> None:
        """A press while latched ends that recording. The email chord pressed
        as Ctrl, Win, Shift arrives as a plain arm and then an email one, so
        the second must upgrade a recording or be part of the stopping press."""
        if self._recording:
            if self._latched:
                self._stop_press = True
                self._commit()
            elif (
                self._is_wider_chord(command)
                and command.force_email != self._force_email
            ):
                self._force_email = command.force_email
                self._publish(LISTENING, email=self._force_email)
            return
        if self._stop_press and self._is_wider_chord(command):
            return
        self._stop_press = False
        if self._recorder is None:
            self._publish(LOADING)
            return
        with self._state_lock:
            self._recording = True
            self._latched = False
        self._target_hwnd = command.hwnd
        self._force_email = command.force_email
        self._recorder.start()
        self._publish(LISTENING, email=self._force_email)

    def _is_wider_chord(self, command: _Command) -> bool:
        """Whether this arm is the chord with more keys, which arrives after
        the other one when both are pressed on the way to it."""
        email = set(self.options.email_modifiers)
        plain_is_wider = bool(email) and email < set(self.options.modifiers)
        return command.force_email != plain_is_wider

    def _on_cancel(self) -> None:
        self._stop_press = False
        if not self._recording:
            return
        self._abandon()
        self._publish_cancelled()

    def _on_escape(self) -> None:
        """Ends the recording in progress, or failing that stops the text
        still being processed from being inserted."""
        if self._recording:
            self._on_cancel()
        elif self._cancel_jobs():
            self._publish_cancelled()

    def _publish_cancelled(self) -> None:
        with self._state_lock:
            self._publish(CANCELLED)
            if self._deferred_error is not None:
                self._publish(ERROR, **self._deferred_error)
                self._deferred_error = None

    def _cancel_jobs(self) -> bool:
        with self._state_lock:
            waiting = [job for job in self._jobs if not job.inserting]
            for job in waiting:
                job.cancelled = True
            self._keys_free.notify_all()
            return bool(waiting)

    def _claim_insert(self, job: _Job) -> bool:
        """Waits while a later recording's chord is held: pasting then would
        lift those keys and could pull focus to the earlier window. After
        this, Esc can no longer stop the job."""
        with self._state_lock:
            self._keys_free.wait_for(
                lambda: job.cancelled or not self._recording or self._latched
            )
            job.inserting = not job.cancelled
            return job.inserting

    def _on_release(self, command: _Command) -> None:
        self._stop_press = False
        if not self._recording or self._latched:
            return
        if self._should_latch(command.held_seconds):
            with self._state_lock:
                self._latched = True
                self._keys_free.notify_all()
                self._publish(LATCHED, email=self._force_email)
            return
        self._commit()

    def _should_latch(self, held_seconds: float) -> bool:
        """A quick tap that caught no real speech means hands-free, not a
        half-second dictation."""
        if held_seconds >= self.options.tap_seconds:
            return False
        recorder = self._recorder
        return recorder is None or recorder.speech_seconds <= _LATCH_SPEECH_CEILING

    def _commit(self) -> None:
        utterance = self._recorder.release()
        job = _Job(utterance, self._target_hwnd, self._force_email)
        with self._state_lock:
            self._jobs.append(job)
            self._recording = False
            self._latched = False
            self._keys_free.notify_all()
            self._publish(TRANSCRIBING)
        self._hand_over(job)

    def _submit(self, job: _Job) -> None:
        with self._state_lock:
            self._jobs.append(job)
        self._hand_over(job)

    def _hand_over(self, job: _Job) -> None:
        """Without a running processor the job is done here and now."""
        if self._processor is None:
            self._run_job(job)
        else:
            self._job_queue.put(job)

    def _process_jobs(self) -> None:
        while True:
            job = self._job_queue.get()
            if job is None:
                return
            self._run_job(job)

    def _run_job(self, job: _Job) -> None:
        try:
            if job.utterance is None:
                self._replay(job)
            else:
                self._deliver(job)
        except Exception as error:
            log.error("dictation failed: %s", error_kind(error))
            reason = "NOT PASTED" if isinstance(error, inject.InjectionError) else ""
            self._report(job, ERROR, error=str(error), reason=reason)
        finally:
            with self._state_lock:
                self._jobs.remove(job)

    def _report(self, job: _Job, phase: DictationPhase, **details) -> None:
        """A recording in progress owns the HUD, so an earlier dictation's
        progress stays quiet and its failure waits until this one is done."""
        with self._state_lock:
            if job.cancelled:
                return
            if self._recording:
                if phase == ERROR:
                    self._deferred_error = _about_an_earlier_dictation(details)
                return
            if phase in (IDLE, INSERTED) and self._deferred_error is not None:
                phase, details = ERROR, self._deferred_error
            if phase in (IDLE, INSERTED, ERROR):
                self._deferred_error = None
            self._publish(phase, **details)

    def _replay(self, job: _Job) -> None:
        text = job.replay_text
        if not text:
            return
        inject.wait_for_paste_target()
        if not self._claim_insert(job):
            return
        inject.inject(
            text,
            hwnd=job.hwnd,
            restore_clipboard=self.options.restore_clipboard,
        )
        self._report(job, INSERTED, mode="replay", characters=len(text))

    def _deliver(self, job: _Job) -> None:
        if self.phase != TRANSCRIBING:
            self._report(job, TRANSCRIBING)
        utterance = job.utterance
        assert utterance is not None
        raw = utterance.finish()
        problem = utterance.problem
        failure = {}
        if problem is not None:
            reason, message = _PROBLEMS[problem]
            failure = {"error": message, "reason": reason}
        text, mode = "", TEXT_MODE
        if raw and not job.cancelled:
            self._report(job, FORMATTING, email=job.force_email)
            text, mode = self._format_text(raw, job.force_email)
        elif raw:
            text = apply_rules(
                raw, self.options.vocabulary, self.options.spoken_punctuation
            )
        if not text:
            self._report(job, ERROR if failure else IDLE, **failure)
            return
        # Recorded before the insert, not after: if the target window is gone
        # the insert raises, and the transcript has to survive that or the
        # dictation is lost for good. The same goes for one cancelled by Esc.
        self.last_text = text
        self._remember(text, mode)
        inject.wait_for_paste_target()
        if not self._claim_insert(job):
            return
        inject.inject(
            text,
            hwnd=job.hwnd,
            restore_clipboard=self.options.restore_clipboard,
        )
        if failure:
            self._report(job, ERROR, **failure)
        else:
            self._report(job, INSERTED, mode=mode, characters=len(text))

    def _remember(self, text: str, mode: str) -> None:
        with self._history_lock:
            self._history.appendleft(
                {
                    "id": self._next_entry_id,
                    "text": text,
                    "mode": mode,
                    "at": time.time(),
                }
            )
            self._next_entry_id += 1

    def history(self) -> list[dict]:
        """Newest first. Callers get copies so they cannot mutate the deque."""
        with self._history_lock:
            return [dict(entry) for entry in self._history]

    def clear_history(self) -> None:
        with self._history_lock:
            self._history.clear()
            self.last_text = None

    def _abandon(self) -> None:
        if self._recorder is not None:
            self._recorder.cancel()
        with self._state_lock:
            self._recording = False
            self._latched = False
            self._keys_free.notify_all()

    def _publish(self, phase: DictationPhase, **details) -> None:
        self.phase = phase
        self.last_error = details.get("error")
        if self._on_phase is None:
            return
        try:
            self._on_phase(phase, details)
        except Exception as error:
            log.error("dictation phase listener failed: %s", error_kind(error))
