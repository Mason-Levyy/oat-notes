"""Threads and queues: frame blocks → per-channel VAD chunkers → one
transcription worker → sink. Channels never mix; ``None`` is the
end-of-stream sentinel on every queue."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import numpy as np

from .attribution import Attributor
from .chunker import GAP_SECONDS, Vad, VadChunker
from .clock import SessionClock
from .config import Config
from .log import error_kind
from .speaker_id import (
    RollingSpeakerBuffer,
    SampleRejection,
    SpeakerChangeGate,
    SpeakerResolver,
)
from .transcriber import NO_HINTS, Transcriber, TranscriptionHints
from .types import AttributionSource, AudioChunk, Channel, ProfileState, TranscriptSegment
from .vad import SileroVad

log = logging.getLogger(__name__)

Sink = Callable[[TranscriptSegment, float, "np.ndarray | None"], None]
TrackingSink = Callable[[int, Channel, AttributionSource, float | None], None]

LearningPhase = Literal["collecting", "saved", "skipped"]
SkipReason = Literal[
    "busy",
    "cancelled",
    "timeout",
    "ambiguous_source",
    "meeting_ended",
    "embedding_error",
    SampleRejection,
]


@dataclass(frozen=True)
class ProfileLearningUpdate:
    phase: LearningPhase
    speaker_index: int
    source: Channel | None
    speech_seconds: float
    target_seconds: float
    reason: SkipReason | None = None
    profile_state: ProfileState | None = None
    enrollment_seconds: float | None = None

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "speaker_index": self.speaker_index,
            "source": self.source.value if self.source is not None else None,
            "speech_seconds": round(self.speech_seconds, 2),
            "target_seconds": self.target_seconds,
            "reason": self.reason,
            "profile_state": self.profile_state,
            "enrollment_seconds": (
                round(self.enrollment_seconds, 2)
                if self.enrollment_seconds is not None
                else None
            ),
        }


ProfileLearningSink = Callable[[ProfileLearningUpdate], None]
PROGRESS_STEP_SECONDS = 0.25
HAND_OVER_POLL_SECONDS = 0.1
STALL_LIMIT_SECONDS = 120.0
MANUAL_PRESS_SECONDS = 8.0


@dataclass(frozen=True)
class _Split:
    channel: Channel
    speaker_index: int | None = None
    pressed_at: float = 0.0


@dataclass(frozen=True)
class _Press:
    speaker_index: int
    pressed_at: float
    mid_turn: bool
    turn: int | None


@dataclass(frozen=True)
class _Forget:
    speaker_index: int


@dataclass(frozen=True)
class _BeginProfileLearning:
    speaker_index: int
    selected_at: float


@dataclass(frozen=True)
class _CancelProfileLearning:
    pass


@dataclass
class _ProfileCandidate:
    generation: int
    speaker_index: int
    started_at: float
    source: Channel | None = None
    samples: list[np.ndarray] = field(default_factory=list)
    speech_seconds: float = 0.0
    last_reported_step: int = -1


@dataclass(frozen=True)
class _ProfileJob:
    generation: int
    speaker_index: int
    chunk: AudioChunk


class Pipeline:
    def __init__(
        self,
        config: Config,
        clock: SessionClock,
        transcriber: Transcriber,
        sink: Sink,
        channels: tuple[Channel, ...] = (Channel.MIC,),
        vad_factory: Callable[[], Vad] = SileroVad,
        attributor: Attributor | None = None,
        speaker_resolver: SpeakerResolver | None = None,
        speaker_tracking_sink: TrackingSink | None = None,
        profile_learning_sink: ProfileLearningSink | None = None,
        hints: Callable[[], TranscriptionHints] | None = None,
        manual_release_sink: Callable[[Channel], None] | None = None,
    ) -> None:
        self._hints = hints
        self._config = config
        self._clock = clock
        self._transcriber = transcriber
        self._sink = sink
        self._attributor = attributor
        self._speaker_resolver = speaker_resolver
        self._speaker_tracking_sink = speaker_tracking_sink
        self._profile_learning_sink = profile_learning_sink
        self._manual_release_sink = manual_release_sink
        self._channels = channels
        self.frame_queue: queue.Queue = queue.Queue(maxsize=512)
        self._chunk_queue: queue.Queue = queue.Queue()
        self._transcribing_since: float | None = None
        self._tracking_lock = threading.Lock()
        self._blocks_chunked = 0
        self._chunks_done = 0
        self._seconds_queued = 0.0
        self._seconds_done = 0.0
        self._abandoned = threading.Event()
        self._drained = threading.Event()
        tracking_enabled = bool(
            speaker_resolver is not None
            and speaker_resolver.enabled
            and speaker_tracking_sink is not None
        )
        learning_enabled = bool(
            speaker_resolver is not None
            and speaker_resolver.enabled
            and profile_learning_sink is not None
        )
        self._tracking_enabled = tracking_enabled
        self._learning_enabled = learning_enabled
        self._tracking_queue: queue.Queue | None = (
            queue.Queue(maxsize=2 * len(channels)) if tracking_enabled else None
        )
        self._tracking_buffers = (
            {
                channel: RollingSpeakerBuffer(
                    channel,
                    config.sample_rate,
                    config.speaker_window_seconds,
                    config.speaker_hop_seconds,
                    config.speaker_min_speech_seconds,
                )
                for channel in channels
            }
            if tracking_enabled
            else {}
        )
        self._tracking_gates = (
            {
                channel: SpeakerChangeGate(config.speaker_confirmations)
                for channel in channels
            }
            if tracking_enabled
            else {}
        )
        self._tracking_generations = dict.fromkeys(channels, 0)
        self._chunkers = {
            channel: VadChunker(
                vad_factory(),
                config,
                channel,
                window_sink=(
                    lambda timestamp, samples, is_speech, channel=channel:
                    self._handle_vad_window(channel, timestamp, samples, is_speech)
                )
                if tracking_enabled or learning_enabled
                else None,
            )
            for channel in channels
        }
        self._pending_manual: dict[Channel, _Press | None] = dict.fromkeys(channels)
        self._spent_press: float | None = None
        self._retargeted: dict[int, int] = {}
        self._latest_press: dict[Channel, float | None] = dict.fromkeys(channels)
        self._manual_turns: dict[tuple[Channel, int], _Press] = {}
        self._learning_lock = threading.Lock()
        self._learning_generation = 0
        self._profile_candidate: _ProfileCandidate | None = None
        self._learning_blocked_channels: set[Channel] = set()
        self._recent_speech: dict[Channel, float | None] = dict.fromkeys(channels)
        self._profile_queue: queue.Queue | None = (
            queue.Queue(maxsize=4) if learning_enabled else None
        )
        self._chunker_thread = threading.Thread(
            target=self._run_chunker, name="chunker", daemon=True
        )
        self._worker_thread = threading.Thread(
            target=self._run_worker, name="transcriber", daemon=True
        )
        self._tracking_thread = (
            threading.Thread(
                target=self._run_speaker_tracker,
                name="speaker-tracker",
                daemon=True,
            )
            if tracking_enabled
            else None
        )
        self._profile_thread = (
            threading.Thread(
                target=self._run_profile_worker,
                name="speaker-profile-learner",
                daemon=True,
            )
            if learning_enabled
            else None
        )

    def start(self) -> None:
        self._chunker_thread.start()
        self._worker_thread.start()
        if self._tracking_thread is not None:
            self._tracking_thread.start()
        if self._profile_thread is not None:
            self._profile_thread.start()

    @property
    def seconds_behind(self) -> float:
        """Age of the oldest audio still waiting to become text."""
        since = self._transcribing_since
        return 0.0 if since is None else max(0.0, self._clock.now() - since)

    @property
    def seconds_left(self) -> float:
        """Audio cut into chunks and not yet turned into text."""
        return max(0.0, self._seconds_queued - self._seconds_done)

    def finish(self) -> bool:
        """Signal end of input and wait for as long as queued audio is still
        being worked through, however slowly. True means transcription
        stalled or died, so the last of the audio has no lines."""
        seen, last = self._progress(), time.monotonic()
        idle = 0.0

        def stalled() -> bool:
            nonlocal seen, last, idle
            now = time.monotonic()
            idle += min(now - last, 1.0)
            last = now
            progress = self._progress()
            if progress != seen:
                seen, idle = progress, 0.0
            if idle < STALL_LIMIT_SECONDS:
                return False
            self._abandoned.set()
            log.error("a pipeline thread stopped making progress; giving up on it")
            return True

        self._hand_over(self.frame_queue, None, self._chunker_thread, stalled)
        for thread in (
            self._chunker_thread,
            self._worker_thread,
            self._tracking_thread,
            self._profile_thread,
        ):
            if thread is None or thread.ident is None:
                continue
            while thread.is_alive() and not self._abandoned.is_set() and not stalled():
                thread.join(HAND_OVER_POLL_SECONDS)
        return self._worker_thread.ident is not None and not self._drained.is_set()

    def _progress(self) -> tuple[int, int]:
        return self._blocks_chunked, self._chunks_done

    def _hand_over(
        self,
        target: queue.Queue,
        item: object,
        consumer: threading.Thread | None,
        give_up: Callable[[], bool] = lambda: False,
    ) -> None:
        """Wait for room only while somebody is left to make it."""
        while True:
            try:
                target.put(item, timeout=HAND_OVER_POLL_SECONDS)
                return
            except queue.Full:
                if consumer is None or not consumer.is_alive():
                    log.error("a pipeline thread has died; its input is dropped")
                    return
                if self._abandoned.is_set() or give_up():
                    return

    def _next(self, source: queue.Queue):
        """The next item, or None once the meeting has been given up on."""
        while not self._abandoned.is_set():
            try:
                return source.get(timeout=HAND_OVER_POLL_SECONDS)
            except queue.Empty:
                pass
        return None

    def split_channel(self, channel: Channel) -> bool:
        """Cut the in-flight chunk on ``channel`` right now (hotkey press).

        Called from the hotkey listener thread; must never block it.
        """
        return self._post(_Split(channel), "split")

    def manual_override(
        self, channel: Channel, speaker_index: int, pressed_at: float | None = None
    ) -> bool:
        """Cut now and force only the next/current VAD turn to one speaker.
        Calls sharing ``pressed_at`` are one press, and one source takes it:
        one talking at the press (the far side if both were), else the first
        to speak."""
        self._reset_tracking(channel, speaker_index)
        if pressed_at is None:
            pressed_at = self._clock.now()
        self._latest_press[channel] = pressed_at
        return self._post(_Split(channel, speaker_index, pressed_at), "manual override")

    def forget_speaker(self, speaker_index: int) -> None:
        """Drop any press still waiting to name this person."""
        self._post(_Forget(speaker_index), "forget speaker")

    def retarget_speaker(self, old_index: int, new_index: int) -> None:
        """Audio already claimed for, or waiting to name, ``old_index`` belongs
        to ``new_index``. Indices are never reused, so this holds for good."""
        self._retargeted[old_index] = new_index

    def _release_manual(self, channel: Channel, pressed_at: float) -> None:
        """Give up on a press. The source is only handed back to live
        tracking if no newer press is on its way to it."""
        waiting = self._pending_manual[channel]
        if waiting is not None and waiting.pressed_at <= pressed_at:
            self._pending_manual[channel] = None
        if pressed_at == self._latest_press[channel]:
            self._reset_tracking(channel, None)
            self._hand_back(channel)

    def _hand_back(self, channel: Channel) -> None:
        if self._manual_release_sink is not None:
            self._manual_release_sink(channel)

    def _claim_manual(self, chunk: AudioChunk) -> _Press | None:
        channel = chunk.channel
        press = self._pending_manual.get(channel)
        if press is None:
            return None
        if chunk.start - press.pressed_at > MANUAL_PRESS_SECONDS:
            self._release_manual(channel, press.pressed_at)
            return None
        if (chunk.speech_seconds or 0.0) < self._config.min_speech_seconds:
            return None
        if self._outranked(press, chunk):
            return None
        self._pending_manual[channel] = None
        self._spent_press = press.pressed_at
        for other, waiting in list(self._pending_manual.items()):
            if waiting is not None and waiting.pressed_at == press.pressed_at:
                self._release_manual(other, press.pressed_at)
        return press

    def _outranked(self, press: _Press, chunk: AudioChunk) -> bool:
        """Whether another source still talking has a better claim on this
        press: it was talking at the press and this one was not, or both were
        and it is the far side, or neither was and it spoke sooner."""
        spoke = chunk.start if chunk.speech_start is None else chunk.speech_start
        for channel, waiting in self._pending_manual.items():
            if (
                channel == chunk.channel
                or waiting is None
                or waiting.pressed_at != press.pressed_at
            ):
                continue
            heard = self._chunkers[channel].voiced_since
            if heard is None or heard - press.pressed_at > MANUAL_PRESS_SECONDS:
                continue
            if waiting.mid_turn != press.mid_turn:
                if waiting.mid_turn:
                    return True
            elif channel is Channel.LOOPBACK if press.mid_turn else heard < spoke:
                return True
        return False

    def _expire_manual(self, now: float) -> None:
        for channel, press in list(self._pending_manual.items()):
            if press is None or now - press.pressed_at <= MANUAL_PRESS_SECONDS:
                continue
            began = self._chunkers[channel].speech_start
            if began is None or began - press.pressed_at > MANUAL_PRESS_SECONDS:
                self._release_manual(channel, press.pressed_at)

    def _end_head_starts(self) -> None:
        """A source was mid-turn at a press only until that turn is over."""
        for channel, press in self._pending_manual.items():
            if (
                press is not None
                and press.mid_turn
                and self._chunkers[channel].turn != press.turn
            ):
                self._pending_manual[channel] = replace(press, mid_turn=False)

    def _post(self, command: object, what: str) -> bool:
        try:
            self.frame_queue.put_nowait(command)
        except queue.Full:
            log.warning("%s dropped: the audio frame queue is full", what)
            return False
        return True

    def begin_profile_learning(self, speaker_index: int, selected_at: float) -> None:
        """Start one non-blocking, stability-gated manual enrollment attempt."""
        if not self._learning_enabled:
            return
        try:
            self.frame_queue.put_nowait(
                _BeginProfileLearning(speaker_index, selected_at)
            )
        except queue.Full:
            self._emit_profile_learning(self._skipped(speaker_index, "busy"))

    def cancel_profile_learning(self) -> bool:
        """Cancel the in-flight manual sample capture, if any, right now.

        Routed through ``frame_queue`` — like ``begin_profile_learning`` and
        ``manual_override`` — so it's ordered relative to any audio already
        queued instead of racing the chunker thread from the caller's own
        thread.
        """
        return self._post(_CancelProfileLearning(), "cancel profile learning")

    def _cancel_profile_learning(self) -> None:
        with self._learning_lock:
            candidate = self._profile_candidate
            if candidate is None:
                return
            update, resume = self._drop_candidate(candidate, "cancelled")
        self._emit_profile_learning(update)
        if resume is not None:
            self._reset_tracking(*resume)

    def _skipped(
        self,
        speaker_index: int,
        reason: SkipReason,
        source: Channel | None = None,
        speech_seconds: float = 0.0,
    ) -> ProfileLearningUpdate:
        return ProfileLearningUpdate(
            "skipped",
            speaker_index,
            source,
            speech_seconds,
            self._config.manual_enrollment_seconds,
            reason=reason,
        )

    def _collecting(
        self, speaker_index: int, source: Channel | None, speech_seconds: float = 0.0
    ) -> ProfileLearningUpdate:
        return ProfileLearningUpdate(
            "collecting",
            speaker_index,
            source,
            speech_seconds,
            self._config.manual_enrollment_seconds,
        )

    def _drop_candidate(
        self, candidate: _ProfileCandidate, reason: SkipReason
    ) -> tuple[ProfileLearningUpdate, tuple[Channel, int] | None]:
        """Caller holds ``_learning_lock``. Returns the update to emit and
        the (channel, speaker) whose live tracking should resume."""
        self._profile_candidate = None
        resume = None
        if candidate.source is not None:
            self._learning_blocked_channels.discard(candidate.source)
            resume = (candidate.source, candidate.speaker_index)
        update = self._skipped(
            candidate.speaker_index, reason, candidate.source, candidate.speech_seconds
        )
        return update, resume

    def _abandon_job(self, job: _ProfileJob, reason: SkipReason) -> None:
        with self._learning_lock:
            if job.generation != self._learning_generation:
                return
            self._learning_blocked_channels.discard(job.chunk.channel)
        self._reset_tracking(job.chunk.channel, job.speaker_index)
        self._emit_profile_learning(
            self._skipped(
                job.speaker_index, reason, job.chunk.channel, job.chunk.speech_seconds or 0.0
            )
        )

    def reset_speaker_tracking(self, speaker_index: int | None = None) -> None:
        """Drop live tracking state on every channel.

        Called when a voice profile is wiped mid-meeting: the rolling buffers
        and the change gate still hold matches made against a centroid that no
        longer exists. ``None`` genuinely clears the current speaker rather
        than pinning a stale one.
        """
        for channel in self._channels:
            self._reset_tracking(channel, speaker_index)

    def _reset_tracking(self, channel: Channel, speaker_index: int | None) -> None:
        if self._tracking_queue is None:
            return
        with self._tracking_lock:
            self._tracking_generations[channel] += 1
            self._tracking_buffers[channel].reset()
            self._tracking_gates[channel].force(speaker_index)

    def _emit_profile_learning(self, update: ProfileLearningUpdate) -> None:
        if self._profile_learning_sink is not None and not self._abandoned.is_set():
            self._profile_learning_sink(update)

    def _recent_active_channels(self, timestamp: float) -> list[Channel]:
        tolerance = self._config.silence_split_seconds + self._config.window_seconds
        return [
            channel
            for channel, last_speech in self._recent_speech.items()
            if last_speech is not None
            and 0.0 <= timestamp - last_speech <= tolerance
        ]

    def _begin_profile_learning(self, command: _BeginProfileLearning) -> None:
        update = None
        with self._learning_lock:
            self._learning_generation += 1
            generation = self._learning_generation
            self._learning_blocked_channels.clear()
            candidate = _ProfileCandidate(
                generation, command.speaker_index, command.selected_at
            )
            active = self._recent_active_channels(command.selected_at)
            if len(active) > 1:
                self._profile_candidate = None
                update = self._skipped(command.speaker_index, "ambiguous_source")
            else:
                if active:
                    candidate.source = active[0]
                    self._learning_blocked_channels.add(active[0])
                self._profile_candidate = candidate
                update = self._collecting(command.speaker_index, candidate.source)
        self._emit_profile_learning(update)

    def _handle_vad_window(
        self,
        channel: Channel,
        timestamp: float,
        samples: np.ndarray,
        is_speech: bool,
    ) -> None:
        if self._learning_enabled:
            self._observe_profile_window(channel, timestamp, samples, is_speech)
        if self._tracking_enabled:
            self._track_window(channel, timestamp, samples, is_speech)

    def _observe_profile_window(
        self,
        channel: Channel,
        timestamp: float,
        samples: np.ndarray,
        is_speech: bool,
    ) -> None:
        update = None
        job = None
        resume = None
        with self._learning_lock:
            if is_speech:
                self._recent_speech[channel] = timestamp
            candidate = self._profile_candidate
            if candidate is None:
                return
            timed_out = (
                timestamp - candidate.started_at
                >= self._config.manual_enrollment_timeout_seconds
            )
            if timed_out:
                update, resume = self._drop_candidate(candidate, "timeout")
            elif not is_speech:
                return
            else:
                update = self._pin_source(candidate, channel, timestamp)
                if self._profile_candidate is candidate and candidate.source == channel:
                    progress, job = self._collect_window(candidate, channel, samples)
                    update = progress or update
        if update is not None:
            self._emit_profile_learning(update)
        if resume is not None:
            self._reset_tracking(*resume)
        if job is not None and self._profile_queue is not None:
            try:
                self._profile_queue.put_nowait(job)
            except queue.Full:
                self._abandon_job(job, "busy")

    def _pin_source(
        self, candidate: _ProfileCandidate, channel: Channel, timestamp: float
    ) -> ProfileLearningUpdate | None:
        """The first speech decides which channel the sample comes from;
        two channels talking at once means nobody can be enrolled."""
        if candidate.source is not None:
            return None
        if len(self._recent_active_channels(timestamp)) > 1:
            self._profile_candidate = None
            return self._skipped(candidate.speaker_index, "ambiguous_source")
        candidate.source = channel
        self._learning_blocked_channels.add(channel)
        return self._collecting(candidate.speaker_index, channel)

    def _collect_window(
        self, candidate: _ProfileCandidate, channel: Channel, samples: np.ndarray
    ) -> tuple[ProfileLearningUpdate | None, _ProfileJob | None]:
        """Accumulate one speech window; hand back a progress update every
        quarter second and the finished job once the target is reached."""
        target = self._config.manual_enrollment_seconds
        window = np.array(samples, dtype=np.float32, copy=True)
        candidate.samples.append(window)
        candidate.speech_seconds += window.size / self._config.sample_rate
        update = None
        step = int(candidate.speech_seconds / PROGRESS_STEP_SECONDS)
        if step > candidate.last_reported_step:
            candidate.last_reported_step = step
            update = self._collecting(
                candidate.speaker_index, channel, min(candidate.speech_seconds, target)
            )
        if candidate.speech_seconds < target:
            return update, None
        waveform = np.concatenate(candidate.samples)[: int(target * self._config.sample_rate)]
        actual_seconds = waveform.size / self._config.sample_rate
        chunk = AudioChunk(
            waveform,
            channel,
            candidate.started_at,
            candidate.started_at + actual_seconds,
            manual_speaker_index=candidate.speaker_index,
            speech_seconds=actual_seconds,
        )
        self._profile_candidate = None
        return update, _ProfileJob(candidate.generation, candidate.speaker_index, chunk)

    def _tracking_paused(self, channel: Channel) -> bool:
        with self._learning_lock:
            candidate = self._profile_candidate
            if candidate is not None and (
                candidate.source is None or candidate.source == channel
            ):
                return True
            return channel in self._learning_blocked_channels

    def _track_window(
        self,
        channel: Channel,
        timestamp: float,
        samples,
        is_speech: bool,
    ) -> None:
        tracking_queue = self._tracking_queue
        if tracking_queue is None:
            return
        with self._tracking_lock:
            chunk = self._tracking_buffers[channel].push(
                timestamp, samples, is_speech
            )
            generation = self._tracking_generations[channel]
        if chunk is None:
            return
        item = (generation, self._chunkers[channel].turn, chunk)
        try:
            tracking_queue.put_nowait(item)
        except queue.Full:
            try:
                tracking_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                tracking_queue.put_nowait(item)
            except queue.Full:
                pass

    def _queue_chunk(self, chunk: AudioChunk) -> None:
        key = (chunk.channel, chunk.turn_id)
        if key not in self._manual_turns:
            claimed = self._claim_manual(chunk)
            if claimed is not None:
                self._manual_turns[key] = claimed
        press = self._manual_turns.get(key)
        if press is not None:
            chunk = replace(
                chunk,
                manual_speaker_index=press.speaker_index,
                manual_pressed_at=press.pressed_at,
            )
        self._seconds_queued += chunk.duration
        self._hand_over(self._chunk_queue, chunk, self._worker_thread)
        if chunk.turn_end:
            self._manual_turns.pop(key, None)

    def _flush_quiet_channels(self, now: float) -> None:
        for chunker in self._chunkers.values():
            chunk = chunker.flush_if_quiet(now)
            if chunk is not None:
                self._queue_chunk(chunk)

    def _run_chunker(self) -> None:
        try:
            while not self._abandoned.is_set():
                try:
                    try:
                        block = self.frame_queue.get(timeout=GAP_SECONDS)
                    except queue.Empty:
                        self._flush_quiet_channels(self._clock.now())
                        continue
                    if block is None:
                        break
                    self._chunk_block(block)
                except Exception as error:
                    log.error("audio chunking failed: %s", error_kind(error))
                self._blocks_chunked += 1
            self._flush_input()
        finally:
            self._hand_over(self._chunk_queue, None, self._worker_thread)
            if self._tracking_queue is not None:
                self._hand_over(self._tracking_queue, None, self._tracking_thread)
            if self._profile_queue is not None:
                self._hand_over(self._profile_queue, None, self._profile_thread)

    def _flush_input(self) -> None:
        with self._learning_lock:
            candidate = self._profile_candidate
            self._profile_candidate = None
            self._learning_blocked_channels.clear()
        if candidate is not None:
            try:
                self._emit_profile_learning(
                    self._skipped(
                        candidate.speaker_index,
                        "meeting_ended",
                        candidate.source,
                        candidate.speech_seconds,
                    )
                )
            except Exception as error:
                log.error("speaker profile learning failed: %s", error_kind(error))
        for chunker in self._chunkers.values():
            try:
                final_chunk = chunker.flush()
                if final_chunk is not None:
                    self._queue_chunk(final_chunk)
            except Exception as error:
                log.error("audio chunking failed: %s", error_kind(error))

    def _chunk_block(self, block: object) -> None:
        if isinstance(block, _BeginProfileLearning):
            self._begin_profile_learning(block)
        elif isinstance(block, _CancelProfileLearning):
            self._cancel_profile_learning()
        elif isinstance(block, _Forget):
            self._forget_presses(block.speaker_index)
        elif isinstance(block, _Split):
            mid_turn = self._chunkers[block.channel].speaking
            forced = self._chunkers[block.channel].split()
            if forced is not None:
                self._queue_chunk(forced)
            if block.speaker_index is None:
                return
            if block.pressed_at == self._spent_press:
                self._release_manual(block.channel, block.pressed_at)
            else:
                self._pending_manual[block.channel] = _Press(
                    block.speaker_index,
                    block.pressed_at,
                    mid_turn,
                    self._chunkers[block.channel].turn,
                )
        else:
            channel, timestamp, samples = cast("tuple[Channel, float, np.ndarray]", block)
            self._flush_quiet_channels(timestamp)
            for chunk in self._chunkers[channel].push(timestamp, samples):
                self._queue_chunk(chunk)
            self._end_head_starts()
            self._expire_manual(timestamp)

    def _forget_presses(self, speaker_index: int) -> None:
        for channel, press in list(self._pending_manual.items()):
            if press is not None and press.speaker_index == speaker_index:
                self._release_manual(channel, press.pressed_at)
        for key, press in list(self._manual_turns.items()):
            if press.speaker_index == speaker_index:
                del self._manual_turns[key]
                self._release_manual(key[0], press.pressed_at)

    def _run_speaker_tracker(self) -> None:
        tracking_queue = self._tracking_queue
        resolver = self._speaker_resolver
        sink = self._speaker_tracking_sink
        if tracking_queue is None or resolver is None or sink is None:
            return
        while (item := self._next(tracking_queue)) is not None:
            try:
                generation, turn, chunk = item
                self._track_chunk(generation, turn, chunk, resolver, sink)
            except Exception as error:
                log.error("speaker tracking failed: %s", error_kind(error))

    def _track_chunk(
        self,
        generation: int,
        turn: int | None,
        chunk: AudioChunk,
        resolver: SpeakerResolver,
        sink: TrackingSink,
    ) -> None:
        if self._tracking_paused(chunk.channel):
            return
        with self._tracking_lock:
            if generation != self._tracking_generations[chunk.channel]:
                return
        if not resolver.wants_tracking(chunk):
            return
        embedding = resolver.embed_for_tracking(chunk)
        decision = resolver.resolve(chunk, embedding)
        if self._tracking_paused(chunk.channel):
            return
        with self._tracking_lock:
            if generation != self._tracking_generations[chunk.channel]:
                return
            gate = self._tracking_gates[chunk.channel]
            confirmed = gate.observe(decision, turn)
            changed_voice = gate.changed_voice
        if self._abandoned.is_set():
            return
        if confirmed is not None and confirmed.speaker_index is not None:
            if changed_voice:
                self.split_channel(chunk.channel)
            sink(
                confirmed.speaker_index,
                chunk.channel,
                confirmed.source,
                confirmed.confidence,
            )

    def _run_profile_worker(self) -> None:
        profile_queue = self._profile_queue
        resolver = self._speaker_resolver
        if profile_queue is None or resolver is None:
            return
        while (job := self._next(profile_queue)) is not None:
            try:
                self._learn_profile(job, resolver)
            except Exception as error:
                log.error("speaker profile learning failed: %s", error_kind(error))
                try:
                    self._abandon_job(job, "embedding_error")
                except Exception as abandon_error:
                    log.error(
                        "speaker profile learning failed: %s", error_kind(abandon_error)
                    )

    def _learn_profile(self, job: _ProfileJob, resolver: SpeakerResolver) -> None:
        with self._learning_lock:
            if job.generation != self._learning_generation:
                return
        embedding = resolver.embed_for_tracking(job.chunk)
        with self._learning_lock:
            if job.generation != self._learning_generation or self._abandoned.is_set():
                return
            result = resolver.add_manual_sample(job.speaker_index, job.chunk, embedding)
            self._learning_blocked_channels.discard(job.chunk.channel)
        state, total_seconds = resolver.profile_status(job.speaker_index)
        self._reset_tracking(job.chunk.channel, job.speaker_index)
        self._emit_profile_learning(
            ProfileLearningUpdate(
                "saved" if result.accepted else "skipped",
                job.speaker_index,
                job.chunk.channel,
                job.chunk.speech_seconds or 0.0,
                self._config.manual_enrollment_seconds,
                reason=result.reason,
                profile_state=state,
                enrollment_seconds=total_seconds,
            )
        )

    def _transcribe(self, chunk: AudioChunk) -> TranscriptSegment:
        hints = self._hints() if self._hints is not None else NO_HINTS
        if hints == NO_HINTS:
            return self._transcriber.transcribe(chunk)
        return self._transcriber.transcribe(chunk, hints)

    def _run_worker(self) -> None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker-id") as pool:
            while (chunk := self._next(self._chunk_queue)) is not None:
                if self._abandoned.is_set():
                    break
                self._transcribing_since = chunk.end
                try:
                    self._transcribe_chunk(chunk, pool)
                except Exception as error:
                    log.error("delivering a transcript line failed: %s", error_kind(error))
                finally:
                    self._transcribing_since = None
                    self._seconds_done += chunk.duration
                    if (
                        chunk.manual_pressed_at is not None
                        and chunk.manual_pressed_at == self._latest_press[chunk.channel]
                    ):
                        self._hand_back(chunk.channel)
                self._chunks_done += 1
            else:
                if not self._abandoned.is_set():
                    self._drained.set()

    def _transcribe_chunk(self, chunk: AudioChunk, pool: ThreadPoolExecutor) -> None:
        future = None
        try:
            if (
                self._speaker_resolver is not None
                and self._speaker_resolver.wants_embedding(chunk)
            ):
                future = pool.submit(self._speaker_resolver.embed, chunk)
        except Exception as error:
            log.error("speaker recognition failed: %s", error_kind(error))
        try:
            segment = self._transcribe(chunk)
        except Exception as error:
            log.error("transcription failed: %s", error_kind(error))
            return
        segment = replace(segment, turn_end=chunk.turn_end)

        embedding = None
        try:
            segment, embedding = self._attribute(segment, chunk, future)
        except Exception as error:
            log.error("speaker attribution failed: %s", error_kind(error))
            if self._speaker_resolver is not None:
                segment = replace(segment, speaker="Unknown", attribution="unknown")
        if self._abandoned.is_set():
            return
        if segment.text or (self._speaker_resolver is not None and segment.turn_end):
            latency = self._clock.now() - chunk.end
            self._sink(segment, latency, embedding)

    def _attribute(
        self, segment: TranscriptSegment, chunk: AudioChunk, future: Future | None
    ) -> tuple[TranscriptSegment, np.ndarray | None]:
        embedding = None
        if self._speaker_resolver is not None:
            if future is not None:
                try:
                    embedding = future.result()
                except Exception as error:
                    log.error("speaker recognition failed: %s", error_kind(error))
            manual = chunk.manual_speaker_index
            if manual in self._retargeted:
                chunk = replace(chunk, manual_speaker_index=self._retargeted[manual])
            decision = self._speaker_resolver.resolve(chunk, embedding)
            segment = replace(
                segment,
                speaker=decision.name,
                speaker_id=decision.speaker_id,
                speaker_index=decision.speaker_index,
                attribution=decision.source,
                confidence=decision.confidence,
            )
        elif self._attributor is not None:
            segment = replace(segment, speaker=self._attributor.for_chunk(chunk))
        return segment, embedding
