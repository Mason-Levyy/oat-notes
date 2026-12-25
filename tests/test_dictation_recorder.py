import threading
import types
from typing import ClassVar

import numpy as np
import pytest

from oat_notes.config import Config
from oat_notes.dictation import recorder as recording
from oat_notes.dictation.recorder import UtteranceRecorder
from oat_notes.transcriber import NO_HINTS, OpenVinoTranscriber, Transcriber
from oat_notes.types import Channel, TranscriptSegment

WINDOW = 512
CONFIG = Config(
    vad_window_samples=WINDOW,
    dictation_silence_split_seconds=0.05,
    dictation_clause_gap_seconds=0.25,
    dictation_sentence_gap_seconds=0.3,
    min_speech_seconds=0.02,
    pre_roll_windows=1,
    dictation_max_chunk_seconds=0.5,
)


class EnergyFakeVad:
    """Speech wherever the samples are loud — lets tests shape audio directly."""

    window_samples = WINDOW

    def __init__(self):
        self.resets = 0

    def speech_probability(self, window):
        return 1.0 if float(np.abs(window).max()) > 0.5 else 0.0

    def reset(self):
        self.resets += 1


class CountingTranscriber(Transcriber):
    def __init__(self, texts=None):
        self.calls = 0
        self.hints = []
        self._texts = list(texts) if texts else None

    def transcribe(self, chunk, hints=NO_HINTS):
        self.hints.append(hints)
        texts = self._texts or [f"chunk{self.calls}"]
        text = texts[self.calls % len(texts)]
        self.calls += 1
        return TranscriptSegment(
            text=text, channel=chunk.channel, start=chunk.start, end=chunk.end
        )


class ExplodingTranscriber(Transcriber):
    def transcribe(self, chunk, hints=NO_HINTS):
        raise RuntimeError("model fell over")


def speech(windows, amplitude=0.75):
    return np.full(windows * WINDOW, amplitude, dtype=np.float32)


def silence(windows):
    return np.zeros(windows * WINDOW, dtype=np.float32)


def make_recorder(transcriber=None, level_sink=None, hotwords=None):
    return UtteranceRecorder(
        CONFIG,
        transcriber or CountingTranscriber(),
        level_sink=level_sink,
        vad=EnergyFakeVad(),
        hotwords=hotwords,
    )


def feed(recorder, blocks):
    timestamp = 0.0
    for block in blocks:
        recorder.frame_queue.put((Channel.MIC, timestamp, block))
        timestamp += block.size / CONFIG.sample_rate


def test_utterance_joins_chunks_in_order():
    recorder = make_recorder(CountingTranscriber(["hello there", "second part"]))
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6), speech(6), silence(6)])
    assert recorder.stop() == "hello there second part"


@pytest.mark.parametrize("split_on_silence", [False, True])
@pytest.mark.parametrize("hotwords", [None, "Oat Notes"])
def test_npu_dictation_keeps_every_chunk_and_tail(split_on_silence, hotwords):
    class NpuPipeline:
        def __init__(self):
            self.calls = 0

        def generate(self, samples, **options):
            if "initial_prompt" in options or "hotwords" in options:
                raise RuntimeError("transcription hints are not supported on NPU device")
            texts = [
                "First sentence has the background.",
                "Second sentence adds the request.",
                "Final sentence gives the deadline.",
            ]
            text = texts[self.calls]
            self.calls += 1
            return types.SimpleNamespace(texts=[text])

    transcriber = OpenVinoTranscriber.__new__(OpenVinoTranscriber)
    transcriber._lock = threading.Lock()
    transcriber.device = "NPU"
    transcriber._pipeline = NpuPipeline()
    recorder = make_recorder(transcriber, hotwords=hotwords)
    recorder.start_worker()
    if split_on_silence:
        blocks = [speech(6), silence(45), speech(6), silence(45), speech(6)]
        expected = (
            "First sentence has the background. Second sentence adds the request. "
            "Final sentence gives the deadline."
        )
    else:
        blocks = [speech(40)]
        expected = (
            "First sentence has the background second sentence adds the request "
            "final sentence gives the deadline."
        )
    feed(recorder, blocks)
    assert recorder.stop() == expected
    assert transcriber._pipeline.calls == 3


def test_a_breath_between_chunks_does_not_end_the_sentence():
    recorder = make_recorder(CountingTranscriber(["So I think.", "We should ship."]))
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6), speech(6), silence(6)])
    assert recorder.stop() == "So I think we should ship."


def test_a_long_silence_between_chunks_ends_the_sentence():
    recorder = make_recorder(CountingTranscriber(["Let us ship it", "QA is done."]))
    recorder.start_worker()
    quiet = int(CONFIG.dictation_sentence_gap_seconds / CONFIG.window_seconds) + 2
    feed(recorder, [speech(6), silence(quiet), speech(6), silence(quiet)])
    assert recorder.stop() == "Let us ship it. QA is done."


def test_each_chunk_hears_what_came_before_it_and_the_vocabulary():
    transcriber = CountingTranscriber(["hello there", "second part"])
    recorder = make_recorder(transcriber, hotwords="Mason, Oat Notes")
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6), speech(6), silence(6)])
    recorder.stop()
    first, second = transcriber.hints
    assert (first.prompt, first.hotwords) == (None, "Mason, Oat Notes")
    assert (second.prompt, second.hotwords) == ("hello there", "Mason, Oat Notes")


def test_the_prompt_is_only_the_tail_of_a_long_utterance():
    transcriber = CountingTranscriber(["x" * 300, "tail"])
    recorder = make_recorder(transcriber)
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6), speech(6), silence(6)])
    recorder.stop()
    assert len(transcriber.hints[1].prompt) == CONFIG.dictation_prompt_chars


def test_the_prompt_resets_between_utterances():
    transcriber = CountingTranscriber(["first", "second"])
    recorder = make_recorder(transcriber)
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6)])
    recorder.stop()
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6)])
    recorder.stop()
    assert [hints.prompt for hints in transcriber.hints] == [None, None]


def test_tail_chunk_is_flushed_on_stop():
    transcriber = CountingTranscriber()
    recorder = make_recorder(transcriber)
    recorder.start_worker()
    feed(recorder, [speech(6)])
    assert recorder.stop() == "chunk0"
    assert transcriber.calls == 1


def test_silence_only_produces_no_text():
    recorder = make_recorder()
    recorder.start_worker()
    feed(recorder, [silence(20)])
    assert recorder.stop() == ""


def test_cancel_discards_text_and_skips_the_tail():
    transcriber = CountingTranscriber()
    recorder = make_recorder(transcriber)
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6), speech(6)])
    recorder.cancel()
    assert recorder.stop() == ""
    assert transcriber.calls <= 1


def test_transcription_error_does_not_lose_the_rest():
    recorder = make_recorder(ExplodingTranscriber())
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6)])
    assert recorder.stop() == ""


def test_speech_seconds_tracks_voiced_audio():
    recorder = make_recorder()
    recorder.start_worker()
    feed(recorder, [speech(10), silence(4)])
    recorder.stop()
    assert recorder.speech_seconds == pytest.approx(10 * CONFIG.window_seconds)


def test_quiet_tap_reports_no_speech():
    recorder = make_recorder()
    recorder.start_worker()
    feed(recorder, [silence(8)])
    recorder.stop()
    assert recorder.speech_seconds == 0.0


def test_level_sink_receives_rms_per_block():
    levels = []
    recorder = make_recorder(level_sink=levels.append)
    recorder.start_worker()
    feed(recorder, [speech(2, amplitude=0.5), silence(2)])
    recorder.stop()
    assert levels == [0.5, 0.0]


def test_broken_level_sink_does_not_stall_capture():
    def explode(_level):
        raise RuntimeError("meter broke")

    recorder = make_recorder(level_sink=explode)
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6)])
    assert recorder.stop() == "chunk0"


def test_restart_resets_state_between_utterances():
    recorder = make_recorder(CountingTranscriber(["first", "second"]))
    recorder.start_worker()
    feed(recorder, [speech(6), silence(6)])
    assert recorder.stop() == "first"

    recorder.start_worker()
    feed(recorder, [speech(6), silence(6)])
    assert recorder.stop() == "second"
    assert recorder.speech_seconds == pytest.approx(6 * CONFIG.window_seconds)


def test_restart_resets_the_vad_session():
    recorder = make_recorder()
    recorder.start_worker()
    recorder.stop()
    recorder.start_worker()
    recorder.stop()
    assert recorder._vad.resets == 2


def test_long_speech_force_splits_so_work_starts_early():
    transcriber = CountingTranscriber()
    recorder = make_recorder(transcriber)
    recorder.start_worker()
    windows_per_chunk = int(CONFIG.dictation_max_chunk_seconds / CONFIG.window_seconds)
    feed(recorder, [speech(windows_per_chunk * 3)])
    recorder.stop()
    assert transcriber.calls >= 3


def test_reopening_the_audio_host_terminates_then_opens_a_fresh_one(monkeypatch):
    import pyaudiowpatch

    events = []

    class FakeHost:
        def __init__(self):
            self.number = len(events)
            events.append(f"open {self.number}")

        def terminate(self):
            events.append(f"terminate {self.number}")

    monkeypatch.setattr(pyaudiowpatch, "PyAudio", FakeHost)
    recorder = make_recorder()
    recorder.prepare()
    recorder.reopen_audio_host()
    assert events == ["open 0", "terminate 0", "open 2"]


def test_a_breath_is_still_a_breath_with_the_shipped_settings():
    config = Config()
    recorder = UtteranceRecorder(
        config,
        CountingTranscriber(["So I think.", "We should ship."]),
        vad=EnergyFakeVad(),
    )
    split = int(config.dictation_silence_split_seconds / config.window_seconds) + 1
    recorder.start_worker()
    feed(recorder, [speech(20), silence(split), speech(20), silence(split)])
    assert recorder.stop() == "So I think we should ship."


class FlakyTranscriber(CountingTranscriber):
    """Fails the second chunk a set number of times."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures
        self.attempts = []

    def transcribe(self, chunk, hints=NO_HINTS):
        self.attempts.append(hints)
        if self.calls == 1 and self.failures:
            self.failures -= 1
            raise RuntimeError("model fell over")
        return super().transcribe(chunk, hints)


def run_three_chunks(recorder):
    utterance = recorder.start_worker()
    feed(recorder, [speech(6), silence(6)] * 3)
    return recorder.stop(), utterance.problem


def test_a_failed_chunk_is_retried_once_without_hints():
    transcriber = FlakyTranscriber(failures=1)
    text, problem = run_three_chunks(make_recorder(transcriber, hotwords="Oat"))
    assert (text, problem) == ("chunk0 chunk1 chunk2", None)
    assert transcriber.attempts[2] == NO_HINTS


def test_a_chunk_that_fails_twice_is_reported():
    text, problem = run_three_chunks(make_recorder(FlakyTranscriber(failures=2)))
    assert (text, problem) == ("chunk0 Chunk1", "transcription")


def test_a_transcription_that_times_out_is_reported(monkeypatch):
    stuck = threading.Event()

    class StuckTranscriber(CountingTranscriber):
        def transcribe(self, chunk, hints=NO_HINTS):
            if self.calls:
                stuck.wait(5.0)
            return super().transcribe(chunk, hints)

    monkeypatch.setattr(recording, "_JOIN_TIMEOUT_SECONDS", 0.2)
    text, problem = run_three_chunks(make_recorder(StuckTranscriber()))
    stuck.set()
    assert (text, problem) == ("chunk0", "timeout")


class FakeCapture:
    """Delivers one more block of speech just before the stream closes."""

    opened: ClassVar[list] = []
    dropped = 0

    def __init__(self, pa, device_index, channel, clock, config, frame_queue):
        self.frame_queue = frame_queue
        self.open = False
        self.dropped_blocks = self.dropped
        FakeCapture.opened.append(self)

    def start(self):
        self.open = True

    def stop(self):
        self.frame_queue.put((Channel.MIC, 0.0, speech(6)))
        self.open = False


@pytest.fixture
def capture(monkeypatch):
    FakeCapture.opened = []
    FakeCapture.dropped = 0
    monkeypatch.setattr(recording, "AudioCapture", FakeCapture)
    return FakeCapture


def test_capture_runs_on_briefly_after_release(capture):
    recorder = make_recorder()
    recorder._pa = object()
    recorder.start()
    utterance = recorder.release()
    assert capture.opened[0].open
    assert utterance.finish() == "chunk0"
    assert not capture.opened[0].open


def test_dropped_audio_is_reported(capture):
    capture.dropped = 3
    recorder = make_recorder()
    recorder._pa = object()
    recorder.start()
    utterance = recorder.release(post_roll=0.0)
    utterance.finish()
    assert utterance.problem == "dropped"


def test_the_next_press_records_while_the_last_is_still_transcribing(capture):
    release_model = threading.Event()

    class BlockedTranscriber(CountingTranscriber):
        def transcribe(self, chunk, hints=NO_HINTS):
            release_model.wait(5.0)
            return super().transcribe(chunk, hints)

    recorder = make_recorder(BlockedTranscriber(["first", "second"]))
    recorder._pa = object()
    recorder.start()
    first = recorder.release()
    recorder.start()
    old, new = capture.opened
    assert new.open and not old.open
    second = recorder.release(post_roll=0.0)
    release_model.set()
    assert sorted([first.finish(), second.finish()]) == ["first", "second"]


def test_a_model_swap_leaves_the_utterance_in_flight_on_its_own_model():
    recorder = make_recorder(CountingTranscriber(["old model"]))
    recorder.start_worker()
    feed(recorder, [speech(6)])
    recorder.transcriber = CountingTranscriber(["new model"])
    assert recorder.stop() == "old model"
    recorder.start_worker()
    feed(recorder, [speech(6)])
    assert recorder.stop() == "new model"


class HungCapture(FakeCapture):
    """A device pulled out: ``stop`` does not come back until ``unplug``."""

    unplug: ClassVar[threading.Event]

    def start(self):
        super().start()
        self.frame_queue.put((Channel.MIC, 0.0, speech(6)))

    def stop(self):
        HungCapture.unplug.wait(30.0)


@pytest.fixture
def hung(capture, monkeypatch):
    HungCapture.unplug = threading.Event()
    monkeypatch.setattr(recording, "AudioCapture", HungCapture)
    monkeypatch.setattr(recording, "_CLOSE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(recording, "_POST_ROLL_SECONDS", 0.05)
    yield
    HungCapture.unplug.set()


@pytest.mark.parametrize("post_roll", [0.0, 0.01])
def test_a_stream_that_will_not_close_does_not_block_finish(hung, post_roll):
    recorder = make_recorder()
    recorder._pa = object()
    recorder.start()
    utterance = recorder.release(post_roll=post_roll)
    assert utterance.finish() == "chunk0"
    assert utterance.problem == "stuck"


def test_a_press_after_a_stuck_stream_fails_quickly(hung):
    recorder = make_recorder()
    recorder._pa = object()
    recorder.start()
    recorder.release(post_roll=0.0).finish()
    for _ in range(2):
        with pytest.raises(recording.MicrophoneStuck):
            recorder.start()
    recorder.close()


def test_a_device_that_went_away_is_rescanned_on_the_next_press(capture, monkeypatch):
    import pyaudiowpatch

    class FakeHost:
        opened = 0

        def __init__(self):
            FakeHost.opened += 1
            self.number = FakeHost.opened

        def terminate(self):
            pass

    class StaleCapture(FakeCapture):
        def __init__(self, pa, *args):
            super().__init__(pa, *args)
            self.stale = pa.number == 1

        def start(self):
            if self.stale:
                raise OSError("invalid device")
            super().start()

    monkeypatch.setattr(pyaudiowpatch, "PyAudio", FakeHost)
    monkeypatch.setattr(recording, "AudioCapture", StaleCapture)
    recorder = make_recorder()
    recorder.start()
    assert FakeHost.opened == 2
    assert recorder.stop() == "chunk0"
