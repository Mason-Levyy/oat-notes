import threading
from pathlib import Path

import pytest

from oat_notes.config import Config
from oat_notes.types import Channel, TranscriptSegment
from oat_notes.webapp import bootstrap, library, meeting
from oat_notes.webapp.bridge import SessionBridge
from oat_notes.webapp.requests import ApiError
from oat_notes.webapp.state import AppState
from test_server import FakeSession, fake_store


class SlowStop(FakeSession):
    """A meeting whose drain lasts until the test lets it finish."""

    def __init__(self, guest_has_spoken=False):
        super().__init__(guest_has_spoken=guest_has_spoken)
        self.draining = threading.Event()
        self.release = threading.Event()

    def stop(self):
        self.draining.set()
        assert self.release.wait(5)
        super().stop()


def stopping(state, session):
    state.session = session
    thread = threading.Thread(target=meeting.stop_session, args=(state, {}), daemon=True)
    thread.start()
    assert session.draining.wait(5)
    return thread


def ready_state(**kwargs):
    return AppState(Config(), transcriber=object(), **kwargs)


def test_status_reports_saving_and_everything_else_waits_for_it():
    state = ready_state(speaker_store=fake_store())
    session = SlowStop()
    thread = stopping(state, session)

    assert state.status()["saving"] is True
    for refused in (
        lambda: meeting.start_session(state, {}),
        lambda: meeting.stop_session(state, {}),
        lambda: library.create_speaker(state, {"name": "Sam"}),
    ):
        with pytest.raises(ApiError, match="still saving") as raised:
            refused()
        assert raised.value.status == 409

    session.release.set()
    thread.join(5)
    assert state.status()["saving"] is False
    assert state.last_saved == "fake.txt"


def test_a_late_event_cannot_touch_a_newer_meeting(monkeypatch):
    bridges = []

    class StartingSession(FakeSession):
        def __init__(self, config, options, transcriber, events):
            super().__init__(guest_has_spoken=False)
            bridges.append(events)

        def start(self):
            pass

    monkeypatch.setattr(meeting, "Session", StartingSession)
    state = ready_state()
    segment = TranscriptSegment("hello", Channel.MIC, 0.0, 1.0)
    meeting.start_session(state, {})
    meeting.stop_session(state, {})
    meeting.start_session(state, {})
    bridges[1].on_segment(segment, "", 0.0, 0)
    subscriber = state.hub.subscribe()

    bridges[0].on_segment(segment, "", 0.0, 1)
    bridges[0].on_line_cleaned(0, None)
    bridges[0].on_note({"time": "00:00:01", "text": "old"})

    assert [line["id"] for line in state.status()["lines"]] == [0]
    assert state.status()["notes"] == []
    assert subscriber.empty()


def test_a_stopping_meeting_still_gets_its_own_drained_lines():
    state = ready_state()
    bridge = SessionBridge(state)
    session = SlowStop()
    thread = stopping(state, session)
    bridge.on_segment(TranscriptSegment("tail", Channel.MIC, 0.0, 1.0), "", 0.0, 0)
    session.release.set()
    thread.join(5)
    assert [line["text"] for line in state.status()["lines"]] == ["tail"]


def test_an_unsaved_meeting_is_not_thrown_away_by_a_new_start():
    state = ready_state()
    waiting = FakeSession()
    state.awaiting_backfill = waiting
    with pytest.raises(ApiError, match="save the last meeting"):
        meeting.start_session(state, {})
    assert state.awaiting_backfill is waiting


def test_a_failed_start_leaves_nothing_recording(monkeypatch):
    torn_down = []

    class Unplugged(FakeSession):
        def __init__(self, config, options, transcriber, events):
            super().__init__()
            torn_down.append(self)

        def start(self):
            raise OSError("device unavailable")

    monkeypatch.setattr(meeting, "Session", Unplugged)
    state = ready_state()
    state.last_saved = "before.txt"
    for _ in range(2):
        with pytest.raises(ApiError, match="could not start the meeting"):
            meeting.start_session(state, {})
    assert state.session is None
    assert state.status()["recording"] is False
    assert state.last_saved == "before.txt"
    assert torn_down[0].stopped and torn_down[0].discarded


def test_a_stop_that_raises_still_saves():
    state = ready_state()
    session = FakeSession(guest_has_spoken=False)

    def fail():
        raise OSError("stream gone")

    session.stop = fail
    state.session = session
    assert meeting.stop_session(state, {})["last_saved"] == "fake.txt"


def test_quit_waits_for_a_stop_in_progress_and_saves_guests():
    state = ready_state()
    session = SlowStop(guest_has_spoken=True)
    thread = stopping(state, session)
    threading.Timer(0.1, session.release.set).start()

    assert meeting.save_before_quit(state, limit=5) is True
    thread.join(5)
    assert session.saved_calls == [None]
    assert state.awaiting_backfill is None


def test_quit_does_not_wait_forever():
    state = ready_state()
    session = SlowStop()
    state.session = session
    assert meeting.save_before_quit(state, limit=0.1) is False
    session.release.set()


def test_the_exit_backstop_is_armed_only_after_the_meeting_is_saved(monkeypatch):
    order = []
    state = ready_state()
    session = FakeSession(guest_has_spoken=False)
    session.save = lambda renames=None: order.append("saved") or Path("fake.txt")
    state.session = session
    monkeypatch.setattr(bootstrap, "exit_backstop", lambda: order.append("backstop"))

    class Quiet:
        def release(self):
            pass

        stop = shutdown = server_close = release

    bootstrap.shut_down(state, Quiet(), Quiet(), Quiet(), Quiet())
    assert order == ["saved", "backstop"]


def test_a_second_rewrite_still_shows_what_was_heard():
    state = ready_state()
    bridge = SessionBridge(state)
    subscriber = state.hub.subscribe()
    heard = "Um, we, you know, ship Friday."
    bridge.on_segment(TranscriptSegment(heard, Channel.MIC, 0.0, 1.0), "", 0.0, 0)
    subscriber.get_nowait()

    bridge.on_line_cleaned(0, "We, you know, ship Friday.")
    bridge.on_line_cleaned(0, "We ship Friday.")

    updates = [subscriber.get_nowait(), subscriber.get_nowait()]
    assert [update["original"] for update in updates] == [heard, heard]
    assert updates[1]["text"] == "We ship Friday."
