import threading

import pytest

from oat_notes.clock import SessionClock
from oat_notes.config import Config
from oat_notes.pipeline import Pipeline
from oat_notes.types import Channel
from test_pipeline import EnergyFakeVad, FakeTranscriber, silence, speech


class BrokenResolver:
    enabled = True

    def wants_embedding(self, chunk):
        return False

    def resolve(self, chunk, embedding):
        raise OSError("database is locked")


def feed(pipeline, sentences):
    timestamp = 0.0
    for _ in range(sentences):
        for block in (speech(40), silence(40)):
            pipeline.frame_queue.put((Channel.MIC, timestamp, block))
            timestamp += block.size / 16000


def make(sink, transcriber=None, resolver=None):
    pipeline = Pipeline(
        Config(),
        SessionClock(),
        transcriber or FakeTranscriber(),
        sink,
        vad_factory=EnergyFakeVad,
        speaker_resolver=resolver,
    )
    pipeline.start()
    return pipeline


def finish(pipeline):
    thread = threading.Thread(target=pipeline.finish, daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive(), "finish() hung"


def test_a_sink_that_raises_once_does_not_end_transcription(caplog):
    heard = []

    def sink(segment, latency, embedding):
        heard.append(segment)
        if len(heard) == 1:
            raise RuntimeError("spoken words")

    pipeline = make(sink)
    feed(pipeline, 3)
    finish(pipeline)
    assert len(heard) == 3
    assert "spoken words" not in caplog.text


def test_failed_attribution_still_delivers_the_text():
    heard = []
    pipeline = make(lambda segment, *_: heard.append(segment), resolver=BrokenResolver())
    feed(pipeline, 2)
    finish(pipeline)
    assert [(s.speaker, s.attribution) for s in heard] == [("Unknown", "unknown")] * 2
    assert all(s.text for s in heard)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_stop_returns_when_the_transcriber_thread_is_dead():
    class Dies(FakeTranscriber):
        def transcribe(self, chunk):
            raise SystemExit

    pipeline = make(lambda *_: None, transcriber=Dies())
    feed(pipeline, 80)
    finish(pipeline)


def test_a_pipeline_that_never_started_can_be_finished():
    pipeline = Pipeline(
        Config(), SessionClock(), FakeTranscriber(), lambda *_: None, vad_factory=EnergyFakeVad
    )
    finish(pipeline)
