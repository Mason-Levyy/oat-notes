"""The ``--wav`` path end to end: decoded audio in, a transcript file out."""

import argparse
import functools
import math

import numpy as np

from oat_notes import cli, pipeline, session, settings
from oat_notes.config import Config
from oat_notes.settings import AppSettings, SettingsStore
from oat_notes.transcriber import NO_HINTS, Transcriber
from oat_notes.types import TranscriptSegment

CONFIG = Config()
WINDOW = CONFIG.vad_window_samples
SILENCE_WINDOWS = math.ceil(CONFIG.silence_split_seconds * CONFIG.sample_rate / WINDOW)


class EnergyFakeVad:
    window_samples = WINDOW

    def speech_probability(self, window):
        return 1.0 if float(np.abs(window).max()) > 0.5 else 0.0


class FakeTranscriber(Transcriber):
    def transcribe(self, chunk, hints=NO_HINTS):
        return TranscriptSegment(
            text="hello from the file",
            channel=chunk.channel,
            start=chunk.start,
            end=chunk.end,
        )


def test_wav_transcription_writes_a_transcript(tmp_path, monkeypatch, capsys):
    speech = np.ones(WINDOW * 40, dtype=np.float32)
    silence = np.zeros(WINDOW * (SILENCE_WINDOWS + 4), dtype=np.float32)
    monkeypatch.setattr(
        "faster_whisper.audio.decode_audio",
        lambda path, sampling_rate: np.concatenate([speech, silence]),
    )
    monkeypatch.setattr(
        pipeline, "Pipeline", functools.partial(pipeline.Pipeline, vad_factory=EnergyFakeVad)
    )
    args = argparse.Namespace(wav="meeting.wav", out_dir=tmp_path, no_file=False, name="meeting")

    cli._run_file(args, CONFIG, FakeTranscriber())

    transcript = next(tmp_path.glob("*.txt")).read_text(encoding="utf-8")
    assert "hello from the file" in transcript
    assert "hello from the file" in capsys.readouterr().out


def test_a_stalled_file_transcription_says_the_end_is_missing(tmp_path, monkeypatch):
    class Stalls(pipeline.Pipeline):
        def finish(self):
            super().finish()
            return True

    monkeypatch.setattr(
        "faster_whisper.audio.decode_audio",
        lambda path, sampling_rate: np.zeros(WINDOW * 4, dtype=np.float32),
    )
    monkeypatch.setattr(
        pipeline, "Pipeline", functools.partial(Stalls, vad_factory=EnergyFakeVad)
    )
    args = argparse.Namespace(wav="meeting.wav", out_dir=tmp_path, no_file=False, name="meeting")

    cli._run_file(args, CONFIG, FakeTranscriber())

    transcript = next(tmp_path.glob("*.txt")).read_text(encoding="utf-8")
    assert session.STALLED_NOTE in transcript


def test_a_live_meeting_from_the_command_line_uses_the_saved_vocabulary(tmp_path, monkeypatch):
    started = []

    class Recorded:
        captures, roster, dropped_blocks = (), [], 0

        def __init__(self, config, options, transcriber, events):
            started.append(options)

        def start(self):
            pass

        def stop(self):
            pass

        def save(self):
            return None

    monkeypatch.setattr(session, "Session", Recorded)
    monkeypatch.setattr(cli, "warm_up", lambda *_: None)
    path = tmp_path / "settings.json"
    SettingsStore(path).save(AppSettings(dictation_vocabulary=(("pree ya", "Priya"),)))
    monkeypatch.setattr(settings, "SettingsStore", functools.partial(SettingsStore, path))
    args = argparse.Namespace(
        speakers=None, name="meeting", no_loopback=True, device_index=None,
        loopback_index=None, out_dir=tmp_path, no_file=True, seconds=0.001,
    )

    cli._run_live(args, CONFIG, FakeTranscriber())

    assert started[0].vocabulary == (("pree ya", "Priya"),)
