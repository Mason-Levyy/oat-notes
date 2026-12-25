"""One dictation utterance: mic -> VAD chunks -> transcriber.

Chunks are transcribed while the user is still talking, so releasing the
hotkey leaves only the tail chunk outstanding. Each utterance owns its queue,
chunker, VAD state and text, so the next one can start recording while the
previous one is still being transcribed.

This deliberately does not reuse ``Pipeline``: dual-channel routing, speaker
identification, attribution and profile learning are all dead weight for a
single-speaker utterance. Everything underneath is shared unchanged.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np

from ..capture import AudioCapture, FrameBlock
from ..chunker import VadChunker
from ..clock import SessionClock
from ..config import Config
from ..log import error_kind
from ..transcriber import NO_HINTS, Transcriber, TranscriptionHints
from ..types import AudioChunk, Channel
from .stitch import Piece, stitch_pieces

log = logging.getLogger(__name__)

_JOIN_TIMEOUT_SECONDS = 30.0
_POST_ROLL_SECONDS = 0.2
_FRAME_QUEUE_BLOCKS = 4096
_IDLE_POLL_SECONDS = 0.02
_CLOSE_TIMEOUT_SECONDS = 1.0

Problem = Literal["stuck", "timeout", "transcription", "dropped"]


class MicrophoneStuck(RuntimeError):
    def __init__(self) -> None:
        super().__init__("the microphone is not responding; restart Oat Notes")


class Utterance:
    """One press's audio and text, from the open microphone to the string."""

    def __init__(
        self, recorder: UtteranceRecorder, vad, transcriber: Transcriber
    ) -> None:
        self._recorder = recorder
        self._config = recorder.config
        self._transcriber = transcriber
        self._hotwords = recorder.hotwords
        self._vad = vad
        self.frame_queue: queue.Queue[FrameBlock | None] = queue.Queue(
            maxsize=_FRAME_QUEUE_BLOCKS
        )
        self._chunker = VadChunker(
            vad, self._config, Channel.MIC, window_sink=self._note_window
        )
        self._capture: AudioCapture | None = None
        self._capture_lock = threading.Lock()
        self._closer: threading.Thread | None = None
        self._stuck = False
        self._pieces: list[Piece] = []
        self._speech_resumes_at: float | None = None
        self.speech_seconds = 0.0
        self._failed_chunks = 0
        self._dropped_blocks = 0
        self._timed_out = False
        self._cancelled = False
        self._closed = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="dictation-transcribe", daemon=True
        )
        self._thread.start()

    @property
    def problem(self) -> Problem | None:
        """Why the text may be missing words, once ``finish`` has returned."""
        if self._stuck:
            return "stuck"
        if self._timed_out:
            return "timeout"
        if self._failed_chunks:
            return "transcription"
        if self._dropped_blocks:
            return "dropped"
        return None

    def open_microphone(self, pa, device_index: int | None) -> None:
        capture = AudioCapture(
            pa,
            device_index,
            Channel.MIC,
            SessionClock(),
            self._config,
            self.frame_queue,
        )
        try:
            capture.start()
        except Exception:
            _stop_quietly(capture)
            raise
        self._capture = capture

    def close_microphone(self) -> None:
        """Returns within a bounded time even if the driver never lets go of
        the stream, which a device pulled out mid-recording can cause."""
        with self._capture_lock:
            capture, self._capture = self._capture, None
            if capture is not None:
                self._closer = threading.Thread(
                    target=self._stop_capture,
                    args=(capture,),
                    name="dictation-close-microphone",
                    daemon=True,
                )
                self._closer.start()
            elif self._closer is None:
                self._closed.set()
            closer = self._closer
        if closer is not None:
            closer.join(_CLOSE_TIMEOUT_SECONDS)

    def _stop_capture(self, capture: AudioCapture) -> None:
        with self._recorder.host_lock:
            _stop_quietly(capture)
            self._dropped_blocks = capture.dropped_blocks
        self._closed.set()

    def close_microphone_after(self, seconds: float) -> None:
        """Keeps listening past the key release, where the last word often is."""
        if self._capture is None or seconds <= 0:
            self.close_microphone()
            return
        timer = threading.Timer(seconds, self.close_microphone)
        timer.name = "dictation-post-roll"
        timer.daemon = True
        timer.start()

    def finish(self) -> str:
        """Wait for the tail chunk and return the utterance."""
        if not self._closed.wait(_POST_ROLL_SECONDS + _CLOSE_TIMEOUT_SECONDS):
            self.close_microphone()
        if not self._closed.is_set():
            log.warning("the microphone did not close in time")
            self._stuck = True
            self._closed.set()
        self._thread.join(timeout=_JOIN_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            log.warning("dictation worker did not finish in time")
            self._timed_out = True
        pieces = list(self._pieces)
        if self._timed_out:
            self._cancelled = True
        return stitch_pieces(
            pieces,
            self._config.dictation_clause_gap_seconds,
            self._config.dictation_sentence_gap_seconds,
            self._hotwords or "",
        )

    def cancel(self) -> None:
        """Discard everything without waiting for a transcription in flight."""
        self._cancelled = True
        self.close_microphone()
        self._pieces.clear()

    def _run(self) -> None:
        try:
            self._consume()
        except Exception as error:
            log.error("dictation worker failed: %s", error_kind(error))
            self._failed_chunks += 1
        finally:
            self._recorder.return_vad(self._vad)

    def _consume(self) -> None:
        while not self._cancelled:
            closed = self._closed.is_set()
            try:
                item = self.frame_queue.get(timeout=_IDLE_POLL_SECONDS)
            except queue.Empty:
                if closed:
                    break
                continue
            if item is None:
                continue
            _, timestamp, samples = item
            self._recorder.report_level(self, samples)
            for chunk in self._chunker.push(timestamp, samples):
                self._transcribe(chunk)
        if self._cancelled:
            return
        tail = self._chunker.flush()
        if tail is not None:
            self._transcribe(tail)

    def _transcribe(self, chunk: AudioChunk) -> None:
        if self._cancelled:
            return
        try:
            segment = self._transcriber.transcribe(chunk, self._hints())
        except Exception as error:
            log.warning("dictation transcription retrying: %s", error_kind(error))
            try:
                segment = self._transcriber.transcribe(chunk, NO_HINTS)
            except Exception as retry_error:
                log.error("dictation transcription failed: %s", error_kind(retry_error))
                self._failed_chunks += 1
                return
        text = segment.text.strip()
        if text and not self._cancelled:
            self._pieces.append(Piece(text, self._pause_before(chunk)))
        self._speech_resumes_at = chunk.speech_end if chunk.turn_end else None

    def _pause_before(self, chunk: AudioChunk) -> float:
        """Silence between the last speech and this chunk's first speech; zero
        for the first chunk and after a forced split."""
        if self._speech_resumes_at is None or chunk.speech_start is None:
            return 0.0
        return max(0.0, chunk.speech_start - self._speech_resumes_at)

    def _hints(self) -> TranscriptionHints:
        """What was just said, so Whisper continues the sentence rather than
        opening a new one, plus the vocabulary spellings for every chunk."""
        spoken = " ".join(piece.text for piece in self._pieces)
        prompt = spoken[-self._config.dictation_prompt_chars :] or None
        return TranscriptionHints(prompt=prompt, hotwords=self._hotwords)

    def _note_window(self, window_time: float, window, is_speech: bool) -> None:
        if is_speech:
            self.speech_seconds += self._config.window_seconds


def _stop_quietly(capture: AudioCapture) -> None:
    try:
        capture.stop()
    except Exception as error:
        log.warning("could not close the microphone: %s", error_kind(error))


class UtteranceRecorder:
    """Starts utterances. PyAudio and the Silero ONNX sessions are opened once
    and kept, since re-creating them would add tens of milliseconds to every
    hotkey press. Only the stream is per-utterance, and only one is ever open."""

    def __init__(
        self,
        config: Config,
        transcriber: Transcriber,
        device_index: int | None = None,
        level_sink: Callable[[float], None] | None = None,
        vad=None,
        hotwords: str | None = None,
    ) -> None:
        self.config = replace(
            config,
            max_chunk_seconds=config.dictation_max_chunk_seconds,
            silence_split_seconds=config.dictation_silence_split_seconds,
        )
        self.transcriber = transcriber
        self.hotwords = hotwords or None
        self.host_lock = threading.Lock()
        self._device_index = device_index
        self._level_sink = level_sink

        self._pa = None
        self._vad = vad
        self._spare_vads: list = []
        self._current: Utterance | None = None
        self._latest: Utterance | None = None

    def prepare(self) -> None:
        """Open the handles that survive between utterances."""
        if self._pa is None:
            import pyaudiowpatch as pyaudio

            self._pa = pyaudio.PyAudio()
        if self._vad is None and not self._spare_vads:
            from ..vad import SileroVad

            self._spare_vads = [SileroVad(), SileroVad()]

    def reopen_audio_host(self) -> None:
        """PortAudio enumerates devices only when its first handle opens, so a
        handle held since launch pins every later one to the launch-time
        device list. Closing and reopening it while idle rescans."""
        if self._latest is not None:
            self._latest.close_microphone()
        self._terminate_host()
        self.prepare()

    def close(self) -> None:
        self.cancel()
        if self._latest is not None:
            self._latest.close_microphone()
        try:
            self._terminate_host()
        except MicrophoneStuck as error:
            log.warning("audio host left open: %s", error_kind(error))
        self._spare_vads = []

    def _terminate_host(self) -> None:
        if not self.host_lock.acquire(timeout=_CLOSE_TIMEOUT_SECONDS):
            raise MicrophoneStuck
        try:
            if self._pa is not None:
                self._pa.terminate()
                self._pa = None
        finally:
            self.host_lock.release()

    @property
    def speech_seconds(self) -> float:
        """Voiced audio seen so far, used to tell a deliberate quick tap from
        a hold that captured actual speech."""
        return 0.0 if self._latest is None else self._latest.speech_seconds

    @property
    def frame_queue(self) -> queue.Queue[FrameBlock | None]:
        assert self._latest is not None
        return self._latest.frame_queue

    def start(self) -> None:
        """Open the microphone and start transcribing."""
        self.prepare()
        if self._latest is not None:
            self._latest.close_microphone()
        utterance = self.start_worker()
        try:
            try:
                self._open(utterance)
            except MicrophoneStuck:
                raise
            except Exception as error:
                log.warning("rescanning audio devices: %s", error_kind(error))
                self._terminate_host()
                self.prepare()
                self._open(utterance)
        except Exception:
            self.cancel()
            raise

    def _open(self, utterance: Utterance) -> None:
        if not self.host_lock.acquire(timeout=_CLOSE_TIMEOUT_SECONDS):
            raise MicrophoneStuck
        try:
            utterance.open_microphone(self._pa, self._device_index)
        finally:
            self.host_lock.release()

    def start_worker(self) -> Utterance:
        """Begin an utterance without opening a stream. ``start`` builds on
        this; tests push synthetic audio through it directly."""
        utterance = Utterance(self, self._take_vad(), self.transcriber)
        self._current = self._latest = utterance
        return utterance

    def release(self, post_roll: float = _POST_ROLL_SECONDS) -> Utterance | None:
        """Hand the utterance over to be finished, freeing the recorder."""
        utterance, self._current = self._current, None
        if utterance is not None:
            utterance.close_microphone_after(post_roll)
        return utterance

    def stop(self) -> str:
        """Release and finish in one step."""
        utterance = self.release(post_roll=0.0)
        return "" if utterance is None else utterance.finish()

    def cancel(self) -> None:
        utterance, self._current = self._current, None
        if utterance is not None:
            utterance.cancel()

    def return_vad(self, vad) -> None:
        if vad is not self._vad:
            self._spare_vads.append(vad)

    def _take_vad(self):
        """The VAD carries state between windows, so utterances that overlap
        cannot share one."""
        vad = self._vad
        if vad is None:
            if self._spare_vads:
                vad = self._spare_vads.pop()
            else:
                from ..vad import SileroVad

                vad = SileroVad()
        vad.reset()
        return vad

    def report_level(self, utterance: Utterance, samples: np.ndarray) -> None:
        if self._level_sink is None or utterance is not self._latest or not samples.size:
            return
        level = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        try:
            self._level_sink(level)
        except Exception as error:
            log.warning("level meter disabled: %s", error_kind(error))
            self._level_sink = None
