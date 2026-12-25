"""VAD-driven chunking state machine, pure logic with an injected VAD.

A chunk opens on speech (prepended with pre-roll so word onsets aren't
clipped), closes after ``silence_split_seconds`` of quiet or, at
``max_chunk_seconds``, splits at its quietest recent point and carries the
remainder forward; sub-``min_speech_seconds`` blips are dropped, but any
speech continuing a split utterance is kept. Window
times re-anchor to each block's capture-time stamp, so they follow the
session clock rather than sample counts. A hole in the stream ends the turn,
since WASAPI loopback delivers nothing while nothing is playing.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from itertools import pairwise
from typing import Protocol

import numpy as np

from .config import Config
from .types import AudioChunk, Channel

GAP_SECONDS = 0.5
MAX_DIP_WINDOWS = 3
SPEAKING_PAUSE_SECONDS = 0.1


class Vad(Protocol):
    window_samples: int

    def speech_probability(self, window: np.ndarray) -> float: ...


class VadChunker:
    def __init__(
        self,
        vad: Vad,
        config: Config,
        channel: Channel,
        window_sink: Callable[[float, np.ndarray, bool], None] | None = None,
    ) -> None:
        self._vad = vad
        self._config = config
        self._channel = channel
        self._window_sink = window_sink
        self._window_seconds = vad.window_samples / config.sample_rate
        self._buffer = np.empty(0, dtype=np.float32)
        self._next_sample_time = 0.0
        self._stream_end: float | None = None
        self._pre_roll: deque[tuple[float, np.ndarray]] = deque(
            maxlen=config.pre_roll_windows
        )
        self._in_speech = False
        self._chunk_windows: list[np.ndarray] = []
        self._voiced: list[bool] = []
        self._chunk_start = 0.0
        self._silence_run = 0.0
        self._continuation = False
        self._next_turn_id = 1
        self._turn_id: int | None = None

    def push(self, timestamp: float, samples: np.ndarray) -> list[AudioChunk]:
        emitted: list[AudioChunk] = []
        ended = self.flush_if_quiet(timestamp)
        if ended is not None:
            emitted.append(ended)
        self._stream_end = timestamp + samples.size / self._config.sample_rate
        self._next_sample_time = timestamp - self._buffer.size / self._config.sample_rate
        self._buffer = np.concatenate(
            [self._buffer, samples.astype(np.float32, copy=False)]
        )

        window_size = self._vad.window_samples
        while self._buffer.size >= window_size:
            window = self._buffer[:window_size]
            self._buffer = self._buffer[window_size:]
            window_time = self._next_sample_time
            self._next_sample_time += self._window_seconds
            chunk = self._process_window(window_time, window)
            if chunk is not None:
                emitted.append(chunk)
        return emitted

    def flush_if_quiet(self, now: float) -> AudioChunk | None:
        """End the open turn and forget what was buffered once ``now`` is more
        than ``GAP_SECONDS`` past the last sample received."""
        if self._stream_end is None or now - self._stream_end <= GAP_SECONDS:
            return None
        chunk = None
        if self._in_speech:
            self._chunk_windows.append(self._buffer)
            self._voiced.append(False)
            chunk = self._finalize()
        self._buffer = np.empty(0, dtype=np.float32)
        self._pre_roll.clear()
        self._stream_end = None
        return chunk

    @property
    def speech_start(self) -> float | None:
        """When the in-flight chunk began, or None during silence."""
        return self._chunk_start if self._in_speech else None

    @property
    def speaking(self) -> bool:
        """Whether voice was heard just now, not merely a turn still open."""
        return self._in_speech and self._silence_run < SPEAKING_PAUSE_SECONDS

    @property
    def turn(self) -> int | None:
        """The id of the turn being spoken, or None during silence."""
        return self._turn_id if self._in_speech else None

    @property
    def voiced_since(self) -> float | None:
        """When speech was first heard in the in-flight chunk, or None."""
        span = self._voiced_span(self._voiced) if self._in_speech else None
        return None if span is None else span[0]

    def flush(self) -> AudioChunk | None:
        """Finalize any in-progress chunk at end of session."""
        if not self._in_speech or not self._chunk_windows:
            return None
        return self._finalize()

    def split(self) -> AudioChunk | None:
        """Force a boundary now (speaker switch): emit the in-flight chunk
        and continue a fresh one from the same instant."""
        if not self._in_speech or not self._chunk_windows:
            return None
        if not any(self._voiced):
            self._start_next_turn()
            return None
        if not self._continuation and not self._enough_speech(self._voiced):
            return None
        return self._finalize(continue_speech=True)

    def _start_next_turn(self) -> None:
        self._turn_id = self._next_turn_id
        self._next_turn_id += 1

    def _process_window(
        self, window_time: float, window: np.ndarray
    ) -> AudioChunk | None:
        is_speech = self._vad.speech_probability(window) >= self._config.vad_threshold
        if self._window_sink is not None:
            self._window_sink(window_time, window, is_speech)

        if not self._in_speech:
            if not is_speech:
                self._pre_roll.append((window_time, window))
                return None
            self._in_speech = True
            if self._turn_id is None:
                self._turn_id = self._next_turn_id
                self._next_turn_id += 1
            self._chunk_windows = [w for _, w in self._pre_roll]
            self._voiced = [False] * len(self._chunk_windows)
            self._chunk_start = (
                self._pre_roll[0][0] if self._pre_roll else window_time
            )
            self._pre_roll.clear()
            self._silence_run = 0.0
            self._chunk_windows.append(window)
            self._voiced.append(True)
            return None

        if not self._chunk_windows:
            self._chunk_start = max(self._chunk_start, window_time)
        self._chunk_windows.append(window)
        self._voiced.append(is_speech)
        if is_speech:
            self._silence_run = 0.0
        else:
            self._silence_run += self._window_seconds

        chunk_duration = len(self._chunk_windows) * self._window_seconds
        if self._silence_run >= self._config.silence_split_seconds:
            return self._finalize(end_turn=True)
        if chunk_duration >= self._config.max_chunk_seconds:
            chunk = self._finalize(
                continue_speech=True, end_turn=False, keep=self._windows_after_quietest()
            )
            carried = len(self._chunk_windows) * self._window_seconds
            self._chunk_start = max(
                self._chunk_start, window_time + self._window_seconds - carried
            )
            return chunk
        return None

    def _windows_after_quietest(self) -> int:
        """How many trailing windows to carry forward so the cut lands in the
        quietest recent neighbourhood; the latest such point wins a tie."""
        search_seconds = min(
            self._config.cut_search_seconds, self._config.max_chunk_seconds / 4
        )
        count = len(self._chunk_windows)
        first = max(1, count - max(1, int(search_seconds / self._window_seconds)))
        energies = {
            index: float(np.mean(np.square(self._chunk_windows[index])))
            for index in range(first - 1, count)
        }
        loudness = {
            index: max(energies.get(near, 0.0) for near in (index - 1, index, index + 1))
            for index in range(first, count)
        }
        quietest = min(reversed(loudness), key=loudness.__getitem__)
        return count - 1 - quietest

    def _enough_speech(self, voiced: list[bool]) -> bool:
        """Counts the windows heard as speech plus dips of up to
        ``MAX_DIP_WINDOWS`` between them, so a short word survives a flicker
        while blips do not add up through longer quiet."""
        heard = [index for index, is_speech in enumerate(voiced) if is_speech]
        dips = sum(
            after - before - 1
            for before, after in pairwise(heard)
            if after - before - 1 <= MAX_DIP_WINDOWS
        )
        windows = len(heard) + dips
        return windows * self._window_seconds >= self._config.min_speech_seconds

    def _voiced_span(self, voiced: list[bool]) -> tuple[float, float] | None:
        """Start and end of the speech in the chunk that begins at
        ``_chunk_start``."""
        if not any(voiced):
            return None
        first = voiced.index(True)
        last = len(voiced) - 1 - voiced[::-1].index(True)
        return (
            self._chunk_start + first * self._window_seconds,
            self._chunk_start + (last + 1) * self._window_seconds,
        )

    def _finalize(
        self, continue_speech: bool = False, end_turn: bool = True, keep: int = 0
    ) -> AudioChunk | None:
        cut = len(self._chunk_windows) - keep
        samples = np.concatenate(self._chunk_windows[:cut])
        start = self._chunk_start
        end = start + samples.size / self._config.sample_rate
        turn_id = self._turn_id or 0

        speech = self._voiced_span(self._voiced[:cut])
        speech_start, speech_end = speech or (None, None)
        speech_span = speech[1] - speech[0] if speech else 0.0
        wanted = self._enough_speech(self._voiced[:cut]) or (
            self._continuation and speech is not None
        )

        self._chunk_windows = self._chunk_windows[cut:]
        self._voiced = self._voiced[cut:]
        self._continuation = continue_speech
        if continue_speech:
            self._chunk_start = end
            if end_turn:
                self._silence_run = 0.0
                self._start_next_turn()
        else:
            self._in_speech = False
            self._silence_run = 0.0
            self._turn_id = None

        if not wanted:
            return None
        return AudioChunk(
            samples=samples,
            channel=self._channel,
            start=start,
            end=end,
            turn_id=turn_id,
            turn_end=end_turn,
            speech_seconds=speech_span,
            speech_start=speech_start,
            speech_end=speech_end,
        )
