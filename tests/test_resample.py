"""The capture resampler, driven block by block as PortAudio delivers it."""

import numpy as np
import pytest

from oat_notes.resample import StreamResampler

TARGET = 16_000


def run(rate, signal, block):
    resampler = StreamResampler(rate, TARGET)
    pieces, stamps = [], []
    for offset in range(0, signal.size, block):
        lead, out = resampler.process(signal[offset : offset + block])
        stamps.append(offset / rate + lead)
        pieces.append(out)
    return np.concatenate(pieces), stamps, pieces


def tone(rate, frequency, seconds=1.0):
    time = np.arange(int(rate * seconds)) / rate
    return np.sin(2 * np.pi * frequency * time).astype(np.float32)


@pytest.mark.parametrize("rate", [48_000, 44_100, 96_000, 32_000])
@pytest.mark.parametrize("frequency", [300, 1_000, 3_000, 6_000])
def test_speech_band_tones_survive_block_boundaries(rate, frequency):
    out, _, _ = run(rate, tone(rate, frequency), int(rate * 0.032))
    expected = tone(TARGET, frequency)[: out.size]
    assert out.dtype == np.float32
    assert np.abs(out[200:] - expected[200:]).max() < 0.003


@pytest.mark.parametrize("rate", [48_000, 44_100])
@pytest.mark.parametrize("frequency", [9_000, 10_000, 12_000, 15_000])
def test_tones_above_the_new_nyquist_do_not_fold_into_speech(rate, frequency):
    out, _, _ = run(rate, tone(rate, frequency), int(rate * 0.032))
    assert np.abs(out[200:]).max() < 0.005


def test_block_size_does_not_change_the_output():
    signal = tone(44_100, 1_234)
    whole, _, _ = run(44_100, signal, signal.size)
    for block in (1, 7, 480, 1411):
        pieces, _, _ = run(44_100, signal[:4000], block)
        assert np.allclose(pieces, whole[: pieces.size], atol=1e-6)


def test_each_block_is_stamped_with_the_time_of_its_first_sample():
    _, stamps, pieces = run(44_100, tone(44_100, 440), 1411)
    emitted = 0
    for stamp, piece in zip(stamps, pieces, strict=True):
        assert stamp == pytest.approx(emitted / TARGET, abs=1e-9)
        emitted += piece.size
    assert TARGET - emitted < 40
