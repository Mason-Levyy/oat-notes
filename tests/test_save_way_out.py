import sys
import threading
from types import SimpleNamespace

import pytest

from oat_notes import pipeline as pipeline_module
from oat_notes import session as session_module
from oat_notes.config import Config
from oat_notes.output import MeetingLog, TranscriptJournal, recover_journals
from oat_notes.speaker_store import SpeakerStore
from oat_notes.types import Channel, TranscriptSegment
from oat_notes.webapp import bootstrap, meeting
from oat_notes.webapp.requests import ApiError
from oat_notes.webapp.state import AppState
from test_pipeline import FakeTranscriber
from test_pipeline_survival import feed, finish, make
from test_server import FakeSession


def unsaveable(journal=None):
    session = FakeSession(guest_has_spoken=False)

    def fail(renames=None):
        raise PermissionError(13, "Permission denied")

    session.save = fail
    if journal is not None:
        session.keep_journal = journal.close_journal
    return session


def test_giving_up_on_a_failing_save_frees_the_app_and_keeps_the_journal(tmp_path):
    log = MeetingLog(False, TranscriptJournal(tmp_path / "standup.partial.txt"))
    log.add(TranscriptSegment("hello", Channel.MIC, 0.0, 1.0))
    state = AppState(Config(), transcriber=object())
    state.session = unsaveable(log)
    with pytest.raises(ApiError, match="not saved"):
        meeting.stop_session(state, {})
    assert state.status()["save_failed"] is True

    status = meeting.give_up_save(state, {})

    assert status["pending_backfill"] is None
    assert status["save_failed"] is False
    assert state.meeting_unfinished() is False
    (recovered,) = recover_journals(tmp_path)
    assert "hello" in recovered.read_text(encoding="utf-8")


def test_a_meeting_waiting_for_names_cannot_be_given_up_on():
    state = AppState(Config(), transcriber=object())
    waiting = FakeSession()
    state.session = waiting
    meeting.stop_session(state, {})
    with pytest.raises(ApiError, match="no failed save"):
        meeting.give_up_save(state, {})
    assert state.awaiting_backfill is waiting


@pytest.mark.parametrize("unfinished", ["session", "awaiting_backfill", "saving", None])
def test_overlay_quit_shows_the_page_while_a_meeting_is_unfinished(unfinished):
    state = AppState(Config(), transcriber=object())
    if unfinished == "saving":
        state.save_done.clear()
    elif unfinished:
        setattr(state, unfinished, FakeSession())
    opened = []
    bootstrap.quit_from_overlay(state, lambda: opened.append(True))
    assert state.shutdown.is_set() is (unfinished is None)
    assert bool(opened) is (unfinished is not None)


@pytest.mark.parametrize("sentences", [2, 80])
def test_finish_gives_up_on_a_stuck_transcriber(monkeypatch, sentences):
    monkeypatch.setattr(pipeline_module, "STALL_LIMIT_SECONDS", 0.3)
    stuck, release = threading.Event(), threading.Event()
    heard = []

    class Stuck(FakeTranscriber):
        def transcribe(self, chunk):
            stuck.set()
            release.wait(30)
            return super().transcribe(chunk)

    pipeline = make(lambda *a: heard.append(a), transcriber=Stuck())
    feed(pipeline, sentences)
    assert stuck.wait(5)
    result = []
    thread = threading.Thread(target=lambda: result.append(pipeline.finish()), daemon=True)
    thread.start()
    thread.join(10)
    assert result == [True]

    release.set()
    pipeline._worker_thread.join(5)
    assert heard == []


def test_a_slow_transcriber_that_keeps_moving_is_waited_for(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(pipeline_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    go = threading.Event()
    heard = []

    class Slow(FakeTranscriber):
        def transcribe(self, chunk):
            go.wait(5)
            now[0] += 100.0
            return super().transcribe(chunk)

    pipeline = make(lambda segment, *_: heard.append(segment), transcriber=Slow())
    feed(pipeline, 6)
    threading.Timer(0.05, go.set).start()
    finish(pipeline)
    assert len(heard) == 6
    assert now[0] > pipeline_module.STALL_LIMIT_SECONDS


def test_time_asleep_is_not_counted_as_a_stall(monkeypatch):
    polls = [0]
    woke = threading.Event()
    heard = []

    def monotonic():
        polls[0] += 1
        if polls[0] > 3:
            woke.set()
        return polls[0] * 3600.0

    monkeypatch.setattr(pipeline_module, "time", SimpleNamespace(monotonic=monotonic))

    class Resumed(FakeTranscriber):
        def transcribe(self, chunk):
            woke.wait(5)
            return super().transcribe(chunk)

    pipeline = make(lambda segment, *_: heard.append(segment), transcriber=Resumed())
    feed(pipeline, 6)
    assert pipeline.finish() is False
    pipeline._worker_thread.join(5)
    assert len(heard) == 6


def test_quit_outlasts_a_stuck_transcriber_and_still_saves(monkeypatch):
    scale = 0.01
    monkeypatch.setattr(
        pipeline_module, "STALL_LIMIT_SECONDS", pipeline_module.STALL_LIMIT_SECONDS * scale
    )
    release = threading.Event()

    class Stuck(FakeTranscriber):
        def transcribe(self, chunk):
            release.wait(30)
            return super().transcribe(chunk)

    pipeline = make(lambda *a: None, transcriber=Stuck())
    feed(pipeline, 2)
    session = FakeSession(guest_has_spoken=False)
    session.stop = pipeline.finish
    state = AppState(Config(), transcriber=object())
    state.session = session
    try:
        limit = meeting.QUIT_SAVE_LIMIT_SECONDS * scale
        assert meeting.save_before_quit(state, limit=limit) is True
    finally:
        release.set()
    assert session.saved_calls == [None]


def test_a_stalled_meeting_says_its_end_is_missing():
    from test_session_failures import session_with

    session = session_with()
    session._pipeline = SimpleNamespace(finish=lambda: True)
    notes = []
    session.add_note = notes.append
    session.stop()
    assert notes == [session_module.STALLED_NOTE]


class Host:
    terminated = 0

    def terminate(self):
        Host.terminated += 1


def test_any_failure_while_opening_releases_the_audio_host(monkeypatch, tmp_path):
    Host.terminated = 0
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=Host))

    def broken(*args, **kwargs):
        raise RuntimeError("vad did not load")

    monkeypatch.setattr(session_module, "Pipeline", broken)
    options = session_module.SessionOptions(use_loopback=False, out_dir=tmp_path, hotkeys=False)
    with pytest.raises(RuntimeError):
        session_module.Session(Config(), options, FakeTranscriber())
    assert Host.terminated == 1


@pytest.mark.parametrize(
    "error, expected",
    [
        (session_module.MicrophoneError("x"), "microphone is plugged in"),
        (PermissionError(13, "Permission denied"), "Permission denied"),
        (RuntimeError("secret words"), "RuntimeError"),
    ],
)
def test_a_start_failure_names_its_cause(monkeypatch, error, expected):
    class Broken(FakeSession):
        def __init__(self, *args):
            raise error

    monkeypatch.setattr(meeting, "Session", Broken)
    state = AppState(Config(), transcriber=object())
    with pytest.raises(ApiError) as raised:
        meeting.start_session(state, {})
    message = raised.value.message
    assert expected in message
    assert ("microphone" in message) is isinstance(error, session_module.MicrophoneError)
    assert "secret words" not in message


def test_saving_again_reuses_the_person_the_failed_attempt_created(tmp_path):
    store = SpeakerStore(tmp_path / "speakers.db")
    state = AppState(Config(), transcriber=object(), speaker_store=store)
    session = FakeSession()
    session.persist_guest = lambda name, speaker_id: None
    state.session = session
    meeting.stop_session(state, {})
    body = {"renames": {}, "guest_profiles": {"Guest 1": {"name": "Jordan"}}}
    working = session.save
    session.save = unsaveable().save
    with pytest.raises(ApiError, match="not saved"):
        meeting.finalize(state, body)

    session.save = working
    meeting.finalize(state, body)

    assert state.awaiting_backfill is None
    assert session.saved_calls == [{"Guest 1": "Jordan"}]
    assert [profile.name for profile in store.list_speakers()] == ["Jordan"]
