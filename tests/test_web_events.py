"""The event stream over a real loopback socket."""

import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from oat_notes.attribution import Speaker
from oat_notes.config import Config
from oat_notes.types import Channel
from oat_notes.webapp import handler, meeting
from oat_notes.webapp.bridge import SessionBridge
from oat_notes.webapp.handler import Handler
from oat_notes.webapp.hub import EventHub
from oat_notes.webapp.state import AppState


@contextmanager
def served(state):
    bound = type("BoundHandler", (Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), bound)
    server.daemon_threads = True
    bound.port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{bound.port}"
    finally:
        state.shutdown.set()
        state.hub.publish({"type": "bye"})
        server.shutdown()
        server.server_close()


def first_event(stream):
    while True:
        line = stream.readline().decode()
        if line.startswith("data: "):
            return json.loads(line[len("data: "):])


class OverflowedHub(EventHub):
    def subscribe(self):
        subscriber = super().subscribe()
        for number in range(600):
            self.publish({"type": "line", "id": number})
        return subscriber


def test_an_overflowed_subscriber_is_told_to_resync_instead_of_losing_events_silently():
    state = AppState(Config(), transcriber=None, hub=OverflowedHub())
    with served(state) as base, urllib.request.urlopen(f"{base}/api/events", timeout=5) as stream:
        assert first_event(stream) == {"type": "resync"}
        state.hub.publish({"type": "line", "id": 600})
        assert first_event(stream) == {"type": "line", "id": 600}


def test_a_subscriber_that_kept_up_is_not_resynced():
    hub = EventHub()
    subscriber = hub.subscribe()
    hub.publish({"type": "line"})
    assert hub.resync_if_missed(subscriber) is False
    assert subscriber.qsize() == 1


def test_events_published_as_soon_as_the_stream_opens_arrive():
    state = AppState(Config(), transcriber=None)
    with served(state) as base, urllib.request.urlopen(f"{base}/api/events", timeout=5) as stream:
        state.hub.publish({"type": "status"})
        assert first_event(stream) == {"type": "status"}


def test_a_speaker_turn_sends_the_changed_row_without_asking_tabs_to_refetch():
    state = AppState(Config(), transcriber=None)
    state.roster = (Speaker("Alex"),)
    state.session = SimpleNamespace(
        current_speaker=0,
        profile_status=lambda index: ("learning", 2.0),
        log=SimpleNamespace(speakers_with_lines=lambda: {"Alex"}),
    )
    subscriber = state.hub.subscribe()

    SessionBridge(state).on_attribution(0, Channel.MIC, "auto", 0.9)

    event = subscriber.get_nowait()
    assert event["type"] == "speaker"
    assert event["speaker"]["profile_state"] == "learning"
    assert event["speaker"]["spoken"] is True
    assert subscriber.empty()


@pytest.mark.parametrize("path", ["/", "/api/state", "/api/events", "/missing"])
def test_no_response_can_be_framed_or_sniffed(path):
    state = AppState(Config(), transcriber=None)
    with served(state) as base:
        try:
            response = urllib.request.urlopen(base + path, timeout=5)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            headers = response.headers
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Content-Security-Policy"] == "frame-ancestors 'none'"
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_an_idle_stream_sends_keepalives_the_page_can_read(monkeypatch):
    monkeypatch.setattr(handler, "EVENT_KEEPALIVE_SECONDS", 0.01)
    state = AppState(Config(), transcriber=None)
    with served(state) as base, urllib.request.urlopen(f"{base}/api/events", timeout=5) as stream:
        assert first_event(stream) == {"type": "ping"}


def test_a_line_relabelled_by_voice_tells_tabs_to_refetch_the_roster():
    state = AppState(Config(), transcriber=None)
    state.lines.append({"id": 0, "label": "Unknown", "text": "hi"})
    subscriber = state.hub.subscribe()

    SessionBridge(state).on_line_relabelled(0, "Alex", 0, 0.9)

    assert [subscriber.get_nowait()["type"] for _ in range(2)] == ["line_update", "status"]


def test_a_line_assigned_by_index_tells_tabs_to_refetch_the_roster():
    state = AppState(Config(), transcriber=None)
    state.roster = (Speaker("Alex"),)
    state.lines.append({"id": 0, "label": "Unknown", "text": "hi"})
    state.session = SimpleNamespace(
        roster=[Speaker("Alex")],
        assign_line=lambda line_id, index: None,
        log=SimpleNamespace(speakers_with_lines=lambda: {"Alex"}),
        profile_status=lambda index: ("untrained", 0.0),
        active={Channel.MIC: None, Channel.LOOPBACK: None},
        current_speaker=None,
        profile_learning=None,
        elapsed=lambda: 0.0,
        channels=(),
        warning=None,
        hotkey_bank=0,
    )
    subscriber = state.hub.subscribe()

    meeting.assign_line(state, {"id": 0, "index": 0})

    assert [subscriber.get_nowait()["type"] for _ in range(2)] == ["line_update", "status"]


def test_notes_carry_an_id_so_a_replayed_one_is_not_shown_twice():
    state = AppState(Config(), transcriber=None)
    subscriber = state.hub.subscribe()
    bridge = SessionBridge(state)

    bridge.on_note({"time": "00:00:01", "text": "same"})
    bridge.on_note({"time": "00:00:01", "text": "same"})

    assert [subscriber.get_nowait()["id"] for _ in range(2)] == [0, 1]
    assert [note["id"] for note in state.lines.snapshot()[1]] == [0, 1]


def test_the_list_of_lagging_tabs_only_changes_under_the_hub_lock():
    hub = EventHub()
    held = []

    class Watched(set):
        def add(self, item):
            held.append(hub._lock.locked())
            super().add(item)

    hub._lagging = Watched()
    hub.subscribe()
    for number in range(600):
        hub.publish({"type": "line", "id": number})
    assert held and all(held)
