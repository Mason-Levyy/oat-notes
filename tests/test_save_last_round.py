import queue
import threading
from types import SimpleNamespace

import pytest

from oat_notes import pipeline as pipeline_module
from oat_notes.capture import AudioCapture
from oat_notes.clock import SessionClock
from oat_notes.config import Config
from oat_notes.output import MeetingLog
from oat_notes.pipeline import Pipeline
from oat_notes.session import NO_SYSTEM_AUDIO, Session, SessionOptions
from oat_notes.speaker_id import AttributionDecision
from oat_notes.types import Channel, TranscriptSegment
from oat_notes.webapp import meeting, settings_api
from oat_notes.webapp.requests import ApiError
from oat_notes.webapp.state import AppState
from test_meeting_lifecycle import SlowStop, stopping
from test_pipeline import EnergyFakeVad, FakeTranscriber
from test_pipeline_survival import feed, finish, make
from test_save_way_out import unsaveable
from test_session import bare_session
from test_web_script import function_source, node, run_node


class BlockedTranscriber(FakeTranscriber):
    def __init__(self):
        super().__init__()
        self.release = threading.Event()

    def transcribe(self, chunk):
        self.release.wait(20)
        return super().transcribe(chunk)


def pipeline_threads(pipeline):
    threads = (
        pipeline._chunker_thread,
        pipeline._worker_thread,
        pipeline._tracking_thread,
        pipeline._profile_thread,
    )
    return [thread for thread in threads if thread is not None]


def test_every_thread_of_an_abandoned_meeting_ends(monkeypatch):
    monkeypatch.setattr(pipeline_module, "STALL_LIMIT_SECONDS", 0.5)
    transcriber = BlockedTranscriber()
    pipeline = Pipeline(
        Config(), SessionClock(), transcriber, lambda *_: None, vad_factory=EnergyFakeVad
    )
    pipeline.frame_queue = queue.Queue(maxsize=4)
    pipeline._chunk_queue = queue.Queue(maxsize=1)
    pipeline.start()
    feeder = threading.Thread(target=feed, args=(pipeline, 8), daemon=True)
    feeder.start()
    feeder.join(0.3)

    finish(pipeline)
    transcriber.release.set()

    for thread in pipeline_threads(pipeline):
        thread.join(5)
        assert not thread.is_alive(), thread.name


class SlowTracker:
    enabled = True

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def wants_embedding(self, chunk):
        return threading.current_thread().name == "speaker-tracker"

    def embed_for_tracking(self, chunk):
        return None

    def resolve(self, chunk, embedding):
        if threading.current_thread().name == "speaker-tracker":
            self.entered.set()
            self.release.wait(20)
        return AttributionDecision("Sam", 0, None, "auto", 0.9)


def test_an_abandoned_tracker_cannot_change_the_speaker(monkeypatch):
    monkeypatch.setattr(pipeline_module, "STALL_LIMIT_SECONDS", 0.5)
    resolver = SlowTracker()
    heard = []
    pipeline = Pipeline(
        Config(speaker_confirmations=1),
        SessionClock(),
        FakeTranscriber(),
        lambda *_: None,
        vad_factory=EnergyFakeVad,
        speaker_resolver=resolver,
        speaker_tracking_sink=lambda *args: heard.append(args),
    )
    pipeline.start()
    feed(pipeline, 3)
    assert resolver.entered.wait(5)

    finish(pipeline)
    resolver.release.set()

    for thread in pipeline_threads(pipeline):
        thread.join(5)
        assert not thread.is_alive(), thread.name
    assert heard == []


def test_an_abandoned_meeting_reports_no_more_voice_learning():
    heard = []
    pipeline = Pipeline(
        Config(),
        SessionClock(),
        FakeTranscriber(),
        lambda *_: None,
        vad_factory=EnergyFakeVad,
        profile_learning_sink=heard.append,
    )
    pipeline._abandoned.set()
    pipeline._emit_profile_learning(pipeline._skipped(0, "busy"))
    assert heard == []


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_transcriber_that_died_reports_the_missing_audio():
    class Dies(FakeTranscriber):
        def transcribe(self, chunk):
            raise SystemExit

    pipeline = make(lambda *_: None, transcriber=Dies())
    feed(pipeline, 3)
    assert pipeline.finish() is True


def test_a_meeting_that_drained_reports_nothing_missing():
    pipeline = make(lambda *_: None)
    feed(pipeline, 2)
    assert pipeline.finish() is False


@pytest.mark.parametrize(
    "change", [{"whisper_model": "medium.en"}, {"hotkey_modifiers": ["ctrl", "shift"]}]
)
def test_settings_that_need_the_meeting_over_wait_for_the_save(change):
    state = AppState(Config(), transcriber=object())
    session = SlowStop()
    thread = stopping(state, session)
    try:
        with pytest.raises(ApiError, match="still saving"):
            settings_api.update_settings(state, change)
        assert state.transcriber is not None
    finally:
        session.release.set()
        thread.join(5)


@node
def test_settings_controls_are_off_while_saving():
    source = """
const state = { saving: true, settings: { whisper_models: [{ name: "base", label: "x" }] } };
const editingShortcut = null;
const escapeHtml = (text) => String(text);
const nodes = {};
const element = () => ({ appendChild(child) { this.child = child; }, querySelector: () => ({}) });
const $ = (id) => nodes[id] || (nodes[id] = element());
const document = { createElement: element };
""" + function_source("shortcutHtml") + function_source("renderModelSettings") + """
renderModelSettings();
const results = [
  shortcutHtml({ id: "a", lockedWhileRecording: true }).includes(" disabled>EDIT"),
  $("whisper-model-grid").child.innerHTML.includes(" disabled>"),
];
console.log(results.every(Boolean) ? "ok" : "fail " + results.join(","));
"""
    assert run_node(source).strip() == "ok"


@node
def test_the_library_is_off_while_saving():
    body = function_source("renderLibrarySettings")
    line = next(line for line in body.splitlines() if "const disabled =" in line)
    source = f"""
const state = {{ saving: true }};
const enrollmentBusy = () => false;
{line}
console.log(disabled);
"""
    assert run_node(source).strip() == "true"


class UnplayableStream:
    def __init__(self):
        self.closed = False

    def stop_stream(self):
        raise OSError("device removed")

    def close(self):
        self.closed = True


def test_a_stream_that_will_not_stop_is_still_closed():
    capture = AudioCapture.__new__(AudioCapture)
    stream = capture._stream = UnplayableStream()
    with pytest.raises(OSError):
        capture.stop()
    assert stream.closed
    assert capture._stream is None


def segment(**kwargs):
    return TranscriptSegment("hello", Channel.MIC, 0.0, 1.0, **kwargs)


@pytest.mark.parametrize(
    "attribution, index, turn_end",
    [("manual", 0, False), ("unknown", None, True), ("auto", 0, True)],
)
def test_a_speaker_display_error_loses_neither_the_line_nor_the_override(
    attribution, index, turn_end
):
    def broken(*args):
        raise RuntimeError("ui")

    shown = []
    session = bare_session()
    session.log = MeetingLog(False)
    session.active = {Channel.MIC: None}
    session.current_speaker = session._current_speaker_channel = None
    session._label_channels = False
    session._manual_override_pending = {Channel.MIC: attribution == "manual"}
    session._events = SimpleNamespace(
        on_attribution=broken, on_segment=lambda *args: shown.append(args)
    )

    session._handle_segment(
        segment(attribution=attribution, speaker_index=index, turn_end=turn_end), 0.0
    )

    assert len(shown) == 1
    assert not session.log.is_empty
    assert session._manual_override_pending[Channel.MIC] is False


class FakeHost:
    def get_default_input_device_info(self):
        return {"index": 0, "name": "mic", "maxInputChannels": 1, "defaultSampleRate": 16000}

    def get_device_info_by_index(self, index):
        if index == 0:
            return self.get_default_input_device_info()
        if index == 1:
            return {"index": 1, "name": "out", "maxInputChannels": 2, "defaultSampleRate": 48000}
        raise OSError(-9996, "Invalid device index")

    def open(self, **kwargs):
        if kwargs["input_device_index"] == 1:
            raise OSError("cannot open")
        return SimpleNamespace(start_stream=lambda: None)

    def terminate(self):
        pass


def opened_session(monkeypatch, loopback_index):
    monkeypatch.setattr("pyaudiowpatch.PyAudio", FakeHost, raising=False)
    options = SessionOptions(loopback_index=loopback_index, save_file=False, hotkeys=False)
    return Session(Config(), options, FakeTranscriber())


def test_a_bad_loopback_index_records_the_microphone_only(monkeypatch):
    session = opened_session(monkeypatch, 99)
    assert session.channels == (Channel.MIC,)
    assert session.warning == NO_SYSTEM_AUDIO


def test_lines_are_not_prefixed_once_system_audio_is_lost(monkeypatch):
    session = opened_session(monkeypatch, 1)
    session.start()
    shown = []
    session._events = SimpleNamespace(on_segment=lambda _, label, *args: shown.append(label))
    try:
        session._handle_segment(segment(), 0.0)
        line = session.log._segments[0]
        assert shown == [""]
        assert session.log._label_channels is False
        assert line.text == "hello"
    finally:
        session._pipeline.finish()


def test_the_reason_a_save_failed_stays_in_the_status():
    state = AppState(Config(), transcriber=object())
    state.session = unsaveable()
    state.session.keep_journal = lambda: None
    with pytest.raises(ApiError):
        meeting.stop_session(state, {})
    assert "Permission denied" in state.status()["save_error"]
    assert meeting.give_up_save(state, {})["save_error"] is None


@node
def test_a_status_refresh_does_not_overwrite_why_the_save_failed():
    stubs = """
const nodes = {};
const element = () => ({ style: {}, querySelectorAll: () => [], scrollTop: 0, scrollHeight: 0 });
const $ = (id) => nodes[id] || (nodes[id] = element());
let state = {}, sessionEpoch = null;
const noop = () => {};
const showSaving = noop, renderRecovery = noop, showSaveFailure = noop, setRecording = noop,
  closeLinePicker = noop, renderBackfill = noop, renderSettings = noop, renderInfo = noop,
  renderNotes = noop, renderHealth = noop, escapeHtml = (text) => text;
"""
    source = stubs + function_source("applyState") + """
applyState({ pending_backfill: [], save_failed: true, save_error: "transcript not saved: full" });
const node = $("statusline");
console.log(node.textContent || node.innerHTML);
"""
    assert run_node(source).strip() == "TRANSCRIPT NOT SAVED: FULL"
