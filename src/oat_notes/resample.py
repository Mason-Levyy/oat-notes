"""Stateful low-pass resampling for a stream that arrives in small blocks."""

from __future__ import annotations

import math

import numpy as np

_HALF_WIDTH_OUTPUT_SAMPLES = 32
_CUTOFF_OF_OUTPUT_RATE = 0.46
_KAISER_BETA = 8.0


class StreamResampler:
    """A polyphase windowed-sinc filter that carries its input history between
    calls, so the output does not depend on how the stream was cut up. Output
    trails the input by half the filter, so block sizes vary."""

    def __init__(self, from_rate: int, to_rate: int) -> None:
        divisor = math.gcd(from_rate, to_rate)
        self._from_rate = from_rate
        self._up = to_rate // divisor
        self._down = from_rate // divisor
        self._half = math.ceil(_HALF_WIDTH_OUTPUT_SAMPLES * max(1.0, from_rate / to_rate))
        cutoff = _CUTOFF_OF_OUTPUT_RATE * min(from_rate, to_rate) / from_rate
        taps = np.arange(1 - self._half, self._half + 1)
        distance = taps[None, :] - np.arange(self._up)[:, None] / self._up
        window = np.i0(
            _KAISER_BETA * np.sqrt(np.clip(1.0 - (distance / self._half) ** 2, 0.0, 1.0))
        )
        filters = np.sinc(2.0 * cutoff * distance) * window
        self._filters = (filters / filters.sum(axis=1, keepdims=True)).astype(np.float32)
        self._history = np.zeros(self._half - 1, dtype=np.float32)
        self._history_start = 1 - self._half
        self._received = 0
        self._emitted = 0

    def process(self, samples: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the output now computable and the time of its first sample
        in seconds relative to the start of ``samples`` (zero or earlier)."""
        first = self._emitted
        lead = (first * self._down / self._up - self._received) / self._from_rate
        buffered = np.concatenate([self._history, samples.astype(np.float32, copy=False)])
        self._received += samples.size
        last_centre = self._received - 1 - self._half
        end = first
        if last_centre >= 0:
            end = max(first, ((last_centre + 1) * self._up - 1) // self._down + 1)

        if end == first:
            self._history = buffered
            return lead, np.empty(0, dtype=np.float32)

        positions = np.arange(first, end, dtype=np.int64) * self._down
        starts = positions // self._up + 1 - self._half - self._history_start
        windows = np.lib.stride_tricks.sliding_window_view(buffered, 2 * self._half)
        output = np.einsum(
            "ij,ij->i", windows[starts], self._filters[positions % self._up]
        )
        self._emitted = end
        keep_from = end * self._down // self._up + 1 - self._half
        self._history = buffered[keep_from - self._history_start :].copy()
        self._history_start = keep_from
        return lead, output.astype(np.float32, copy=False)
