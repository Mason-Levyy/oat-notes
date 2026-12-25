"""VadChunker state-machine tests, driven by a scripted fake VAD."""

import math
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from oat_notes.chunker import VadChunker
from oat_notes.config import Config
from oat_notes.types import Channel
from oat_notes.vad import SileroVad

CONFIG = Config()
WINDOW = CONFIG.vad_window_samples
WINDOW_SECONDS = WINDOW / CONFIG.sample_rate
SILENCE_WINDOWS = math.ceil(CONFIG.silence_split_seconds / WINDOW_SECONDS)


class FakeVad:
    window_samples = WINDOW

    def __init__(self, probabilities):
        self._probabilities = list(probabilities)
        self._position = 0

    def speech_probability(self, window):
        probability = self._probabilities[self._position]
        self._position += 1
        return probability


def make_chunker(probabilities):
    return VadChunker(FakeVad(probabilities), CONFIG, Channel.MIC)


def windows(count):
    return np.zeros(count * WINDOW, dtype=np.float32)


def test_silence_split_emits_chunk():
    idle, speech = CONFIG.pre_roll_windows + 3, 31
    chunker = make_chunker([0.0] * idle + [1.0] * speech + [0.0] * SILENCE_WINDOWS)
    chunks = chunker.push(0.0, windows(idle + speech + SILENCE_WINDOWS))

    assert len(chunks) == 1
    chunk = chunks[0]
    pre_roll_start = idle - CONFIG.pre_roll_windows
    total_windows = CONFIG.pre_roll_windows + speech + SILENCE_WINDOWS
    assert chunk.start == pytest.approx(pre_roll_start * WINDOW_SECONDS)
    assert chunk.end == pytest.approx(chunk.start + total_windows * WINDOW_SECONDS)
    assert chunk.samples.size == total_windows * WINDOW
    assert chunk.channel is Channel.MIC


def test_blip_dropped_but_real_speech_kept():
    blip, speech = 3, 31
    chunker = make_chunker(
        [1.0] * blip
        + [0.0] * SILENCE_WINDOWS
        + [1.0] * speech
        + [0.0] * SILENCE_WINDOWS
    )
    chunks = chunker.push(0.0, windows(blip + speech + 2 * SILENCE_WINDOWS))

    assert len(chunks) == 1
    assert chunks[0].samples.size >= speech * WINDOW


def test_force_split_at_max_chunk_length():
    total = 600
    chunker = make_chunker([1.0] * total)
    chunks = chunker.push(0.0, windows(total))
    final = chunker.flush()

    assert len(chunks) == 1
    assert final is not None
    first, second = chunks[0], final
    assert first.duration >= CONFIG.max_chunk_seconds
    assert first.duration == pytest.approx(469 * WINDOW_SECONDS)
    assert second.start == pytest.approx(first.end)
    assert first.samples.size + second.samples.size == total * WINDOW
    assert first.turn_end is False
    assert second.turn_end is True
    assert first.turn_id == second.turn_id


def test_timestamps_reanchor_on_block_stamp():
    quiet = CONFIG.pre_roll_windows
    chunker = make_chunker(
        [0.0] * 4 + [0.0] * quiet + [1.0] * 10 + [0.0] * SILENCE_WINDOWS
    )
    assert chunker.push(0.0, windows(4)) == []

    block_start = 10.0
    chunks = chunker.push(block_start, windows(quiet + 10 + SILENCE_WINDOWS))
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.start == pytest.approx(block_start)
    total_windows = CONFIG.pre_roll_windows + 10 + SILENCE_WINDOWS
    assert chunk.end == pytest.approx(block_start + total_windows * WINDOW_SECONDS)


def test_flush_returns_in_progress_chunk():
    chunker = make_chunker([1.0] * 20)
    assert chunker.push(0.0, windows(20)) == []

    chunk = chunker.flush()
    assert chunk is not None
    assert chunk.start == pytest.approx(0.0)
    assert chunk.samples.size == 20 * WINDOW
    assert chunker.flush() is None


def test_split_mid_speech_emits_and_continues():
    chunker = make_chunker([1.0] * 62 + [0.0] * SILENCE_WINDOWS)
    assert chunker.push(0.0, windows(31)) == []

    forced = chunker.split()
    assert forced is not None
    assert forced.samples.size == 31 * WINDOW

    rest = chunker.push(31 * WINDOW_SECONDS, windows(31 + SILENCE_WINDOWS))
    assert len(rest) == 1
    assert rest[0].start == pytest.approx(forced.end)
    assert forced.turn_end is True
    assert rest[0].turn_id != forced.turn_id


def test_split_when_idle_returns_none():
    chunker = make_chunker([0.0] * 5)
    chunker.push(0.0, windows(5))
    assert chunker.split() is None


def test_split_twice_returns_none_second_time():
    chunker = make_chunker([1.0] * 31)
    chunker.push(0.0, windows(31))
    assert chunker.split() is not None
    assert chunker.split() is None


def test_flush_when_idle_returns_none():
    chunker = make_chunker([0.0] * 10)
    chunker.push(0.0, windows(10))
    assert chunker.flush() is None


def test_partial_windows_buffer_across_pushes():
    speech = [1.0] * 31 + [0.0] * SILENCE_WINDOWS
    chunker = make_chunker(speech)
    half = WINDOW // 2
    emitted = []
    total_samples = (31 + SILENCE_WINDOWS) * WINDOW
    for offset in range(0, total_samples, half):
        emitted += chunker.push(
            offset / CONFIG.sample_rate, np.zeros(half, dtype=np.float32)
        )
    assert len(emitted) == 1


def test_timestamps_follow_the_block_stamp_when_the_buffer_never_drains():
    chunker = make_chunker([0.0] * 40 + [1.0] * 10 + [0.0] * 30)
    block = np.zeros(WINDOW + 7, dtype=np.float32)
    chunks = []
    for index in range(70):
        drift = index * 0.001
        chunks += chunker.push(index * block.size / CONFIG.sample_rate + drift, block)

    assert len(chunks) == 1
    speech_at = 40 * WINDOW_SECONDS
    assert chunks[0].start > speech_at - CONFIG.pre_roll_windows * WINDOW_SECONDS + 0.03


def test_a_quiet_onset_the_vad_misses_is_kept():
    onset, speech = 6, 20
    chunker = make_chunker([0.0] * (20 + onset) + [1.0] * speech + [0.0] * SILENCE_WINDOWS)
    chunk = chunker.push(0.0, windows(20 + onset + speech + SILENCE_WINDOWS))[0]

    assert chunk.start <= 20 * WINDOW_SECONDS
    assert chunk.speech_start == pytest.approx((20 + onset) * WINDOW_SECONDS)
    assert chunk.speech_end == pytest.approx((20 + onset + speech) * WINDOW_SECONDS)


def test_a_gap_ends_the_open_turn_and_restarts_the_clock():
    chunker = make_chunker([1.0] * 20 + [1.0] * 20 + [0.0] * SILENCE_WINDOWS)
    assert chunker.push(0.0, windows(20)) == []

    before = chunker.push(16.0, windows(20))
    assert len(before) == 1
    assert before[0].start == pytest.approx(0.0)
    assert before[0].samples.size == 20 * WINDOW
    assert before[0].turn_end is True

    after = chunker.push(16.0 + 20 * WINDOW_SECONDS, windows(SILENCE_WINDOWS))
    assert len(after) == 1
    assert after[0].start == pytest.approx(16.0)
    assert after[0].turn_id != before[0].turn_id


def test_pre_roll_never_spans_a_gap():
    chunker = make_chunker([0.0] * 20 + [1.0] * 10 + [0.0] * SILENCE_WINDOWS)
    chunker.push(0.0, windows(20))
    chunk = chunker.push(5.0, windows(10 + SILENCE_WINDOWS))[0]
    assert chunk.start == pytest.approx(5.0)


def test_a_late_callback_does_not_split_speech():
    chunker = make_chunker([1.0] * 40)
    assert chunker.push(0.0, windows(20)) == []
    assert chunker.push(20 * WINDOW_SECONDS + 0.3, windows(20)) == []


def test_an_open_chunk_is_flushed_only_once_the_channel_stays_quiet():
    chunker = make_chunker([1.0] * 20)
    chunker.push(2.0, windows(20))
    ended = 2.0 + 20 * WINDOW_SECONDS

    assert chunker.flush_if_quiet(ended + 0.2) is None
    chunk = chunker.flush_if_quiet(ended + 1.0)
    assert chunk is not None and chunk.turn_end
    assert chunker.flush_if_quiet(ended + 2.0) is None


def test_a_short_tail_after_the_length_cap_is_kept():
    cap = 469
    chunker = make_chunker([1.0] * (cap + 6) + [0.0] * SILENCE_WINDOWS)
    chunks = chunker.push(0.0, windows(cap + 6 + SILENCE_WINDOWS))

    assert [chunk.turn_end for chunk in chunks] == [False, True]
    assert sum(chunk.samples.size for chunk in chunks) == (cap + 6 + SILENCE_WINDOWS) * WINDOW


def test_a_short_tail_after_a_manual_split_is_kept():
    chunker = make_chunker([1.0] * 34 + [0.0] * SILENCE_WINDOWS)
    chunker.push(0.0, windows(31))
    assert chunker.split() is not None

    rest = chunker.push(31 * WINDOW_SECONDS, windows(3 + SILENCE_WINDOWS))
    assert len(rest) == 1
    assert rest[0].speech_seconds == pytest.approx(3 * WINDOW_SECONDS)


def test_a_silent_remainder_after_a_split_is_still_dropped():
    chunker = make_chunker([1.0] * 31 + [0.0] * SILENCE_WINDOWS)
    chunker.push(0.0, windows(31))
    chunker.split()
    assert chunker.push(31 * WINDOW_SECONDS, windows(SILENCE_WINDOWS)) == []


def test_splitting_just_after_an_onset_keeps_the_onset():
    chunker = make_chunker([1.0] * 20 + [0.0] * SILENCE_WINDOWS)
    chunker.push(0.0, windows(5))
    assert chunker.split() is None

    chunk = chunker.push(5 * WINDOW_SECONDS, windows(15 + SILENCE_WINDOWS))[0]
    assert chunk.samples.size == (20 + SILENCE_WINDOWS) * WINDOW


def speech_with_a_dip(total, dip_at):
    samples = np.full(total * WINDOW, 0.5, dtype=np.float32)
    samples[dip_at * WINDOW : (dip_at + 3) * WINDOW] = 0.01
    samples += np.arange(samples.size, dtype=np.float32) * 1e-9
    return samples


def test_the_length_cap_cuts_at_the_quietest_recent_window():
    total, dip = 520, 430
    samples = speech_with_a_dip(total, dip)
    chunker = make_chunker([1.0] * total)
    chunks = [*chunker.push(0.0, samples), chunker.flush()]

    assert len(chunks) == 2
    first, rest = chunks
    assert dip * WINDOW < first.samples.size <= (dip + 3) * WINDOW
    assert rest.start == pytest.approx(first.end)
    assert np.array_equal(np.concatenate([first.samples, rest.samples]), samples)
    assert (first.turn_end, rest.turn_end) == (False, True)


def test_a_quiet_window_long_before_the_cap_is_not_chosen():
    total = 520
    chunker = make_chunker([1.0] * total)
    first = chunker.push(0.0, speech_with_a_dip(total, 100))[0]
    assert first.duration > CONFIG.max_chunk_seconds - 3.1


def test_two_blips_do_not_add_up_to_speech_through_the_quiet_between_them():
    quiet = SILENCE_WINDOWS - 1
    scripted = [1.0] + [0.0] * quiet + [1.0] + [0.0] * SILENCE_WINDOWS
    chunker = make_chunker(scripted)

    assert chunker.push(0.0, windows(len(scripted))) == []


def test_a_split_does_not_emit_two_blips_as_an_utterance():
    scripted = [1.0] + [0.0] * (SILENCE_WINDOWS - 1) + [1.0]
    chunker = make_chunker(scripted)
    chunker.push(0.0, windows(len(scripted)))

    assert chunker.split() is None


def test_the_vad_reads_a_probability_that_keeps_its_batch_dimension():
    vad = object.__new__(SileroVad)
    vad.reset()
    vad._session = SimpleNamespace(
        run=lambda _names, feed: (np.array([[0.75]], np.float32), feed["h"], feed["c"])
    )

    assert vad.speech_probability(windows(1)) == 0.75


@pytest.mark.parametrize(
    "word",
    [
        [1.0] * 4 + [0.0] + [1.0] * 3,
        [1.0] * 3 + [0.0] * 2 + [1.0] * 2 + [0.0] * 2 + [1.0] * 2,
        [1.0] * 4 + [0.0] * 3 + [1.0],
    ],
)
def test_a_short_reply_with_brief_dips_inside_it_is_kept(word):
    scripted = word + [0.0] * SILENCE_WINDOWS
    chunker = make_chunker(scripted)

    assert len(chunker.push(0.0, windows(len(scripted)))) == 1


@pytest.mark.parametrize(
    "scripted",
    [
        [1.0] * 3 + [0.0] * 4 + [1.0] * 3,
        [1.0] * 7 + [0.0] * 3,
    ],
)
def test_longer_quiet_and_trailing_quiet_do_not_count_as_speech(scripted):
    scripted = scripted + [0.0] * SILENCE_WINDOWS
    chunker = make_chunker(scripted)

    assert chunker.push(0.0, windows(len(scripted))) == []


def test_many_small_drops_in_continuous_speech_do_not_shrink_the_chunks():
    config = Config()
    chunker = VadChunker(FakeVad([1.0] * 20000), config, Channel.MIC)
    block = windows(2)
    seconds = block.size / config.sample_rate
    chunks, now = [], 0.0
    for _ in range(6000):
        chunks += chunker.push(now, block)
        now += seconds + 0.02

    assert min(chunk.samples.size for chunk in chunks) / config.sample_rate > 10
    assert all(a.end <= b.start + 1e-6 for a, b in pairwise(chunks))
    assert now - chunks[-1].end < 2 * config.max_chunk_seconds
