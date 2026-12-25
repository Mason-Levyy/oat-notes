import argparse
import errno
import logging
import socket
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from oat_notes import cli
from oat_notes.config import Config
from oat_notes.settings import SettingsStore
from oat_notes.webapp import bootstrap
from oat_notes.webapp.bootstrap import _bind_port, reuse_address_allowed
from oat_notes.webapp.state import AppState


def test_windows_never_shares_a_listening_port():
    assert reuse_address_allowed("nt") is False


def test_posix_keeps_address_reuse_for_quick_restarts():
    assert reuse_address_allowed("posix") is True


def test_a_port_held_by_another_program_is_not_bound():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        assert _bind_port(port) is None


def test_a_free_port_is_bound_on_loopback():
    server = _bind_port(0)
    try:
        assert server is not None
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_a_wildcard_listener_counts_as_holding_the_port_on_windows(monkeypatch):
    """Windows lets a 127.0.0.1 bind succeed over another program's 0.0.0.0
    listener, so the specific bind is faked to succeed as it would there."""
    monkeypatch.setattr(bootstrap, "reuse_address_allowed", lambda: False)
    monkeypatch.setattr(bootstrap, "_UiServer", lambda *args: SimpleNamespace())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("0.0.0.0", 0))
        holder.listen()
        port = holder.getsockname()[1]
        assert _bind_port(port) is None
    assert _bind_port(port) is not None


@pytest.fixture
def message_boxes(monkeypatch, caplog):
    shown: list[str] = []
    windll = SimpleNamespace(
        user32=SimpleNamespace(MessageBoxW=lambda owner, text, title, flags: shown.append(text))
    )
    monkeypatch.setattr(bootstrap.ctypes, "windll", windll, raising=False)
    monkeypatch.setattr(
        bootstrap, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr, __stderr__=None)
    )
    monkeypatch.setattr(logging.getLogger("oat_notes"), "propagate", True)
    return shown


def test_a_taken_port_is_shown_and_logged_and_no_journal_is_touched(
    tmp_path, monkeypatch, message_boxes, caplog
):
    journal = tmp_path / "standup_2026-01-01_0900.partial.txt"
    journal.write_text("line\n", encoding="utf-8")
    released = []
    instance = SimpleNamespace(acquire=lambda port: None, release=lambda: released.append(True))
    monkeypatch.setattr(bootstrap, "SingleInstance", lambda: instance)
    monkeypatch.setattr(
        bootstrap, "SettingsStore", lambda: SettingsStore(tmp_path / "settings.json")
    )
    monkeypatch.setattr(bootstrap, "SpeakerStore", lambda: None)
    for name in ("HotkeyListener", "Overlay", "DictationController"):
        monkeypatch.setattr(bootstrap, name, lambda *a, **k: SimpleNamespace(post_level=None))

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        args = argparse.Namespace(port=port, out_dir=tmp_path, model=None, no_overlay=True)
        with pytest.raises(SystemExit) as stopped:
            bootstrap.serve(Config(), args, open_browser=False)

    assert stopped.value.code == 1

    assert released == [True]
    assert len(message_boxes) == 1 and str(port) in message_boxes[0]
    assert str(port) in caplog.text
    assert journal.exists()


@pytest.mark.parametrize("winerror, number", [(10013, errno.EACCES), (None, errno.EACCES)])
def test_a_reserved_or_exclusively_held_port_is_reported_not_raised(
    monkeypatch, winerror, number
):
    def refuse(*args):
        error = OSError(number, "refused")
        error.winerror = winerror
        raise error

    monkeypatch.setattr(bootstrap, "_UiServer", refuse)
    assert _bind_port(8737) is None


def test_the_port_is_free_again_before_the_next_copy_may_start(monkeypatch):
    server = _bind_port(0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    free_at_release = []

    def release():
        again = _bind_port(port)
        free_at_release.append(again is not None)
        if again is not None:
            again.server_close()

    quiet = SimpleNamespace(stop=lambda: None)
    monkeypatch.setattr(bootstrap, "exit_backstop", lambda: None)
    monkeypatch.setattr(bootstrap.meeting, "save_before_quit", lambda state: True)
    bootstrap.shut_down(
        AppState(Config(), transcriber=None),
        SimpleNamespace(release=release),
        quiet,
        quiet,
        server,
    )
    assert free_at_release == [True]


@pytest.mark.parametrize(
    "flags",
    [["--no-file"], ["--seconds", "30"], ["--speakers", "A"], ["--name", "x"], ["--name", "meeting"], ["--wav", "a.wav"]],
)
def test_a_console_only_flag_stops_the_ui_with_a_message(monkeypatch, message_boxes, flags):
    served = []
    monkeypatch.setattr(bootstrap, "serve", lambda *a, **k: served.append(True))
    monkeypatch.setattr(cli, "configure_logging", lambda: None)
    monkeypatch.setattr(sys, "argv", ["oat-notes", "--ui", *flags])

    with pytest.raises(SystemExit):
        cli.main()

    assert served == []
    assert flags[0] in message_boxes[0]


def test_a_start_up_failure_with_a_console_is_only_printed(monkeypatch, message_boxes, caplog):
    monkeypatch.setattr(bootstrap.sys, "__stderr__", sys.stderr)

    bootstrap.tell_user("port taken")

    assert message_boxes == []
    assert "port taken" in caplog.text


def test_the_hud_loop_runs_even_when_the_setting_is_off_so_it_can_be_turned_on(
    tmp_path, monkeypatch
):
    store = SettingsStore(tmp_path / "settings.json")
    store.save(replace(store.load(), overlay_enabled=False))
    instance = SimpleNamespace(acquire=lambda port: None, release=lambda: None)
    quiet = SimpleNamespace(
        post_level=None,
        bind=lambda *a: None,
        start=lambda: None,
        stop=lambda: None,
        options=SimpleNamespace(enabled=False),
    )
    shown = []
    monkeypatch.setattr(bootstrap, "SingleInstance", lambda: instance)
    monkeypatch.setattr(bootstrap, "SettingsStore", lambda: store)
    monkeypatch.setattr(bootstrap, "SpeakerStore", lambda: None)
    for name in ("HotkeyListener", "Overlay", "DictationController"):
        monkeypatch.setattr(bootstrap, name, lambda *a, **k: quiet)
    monkeypatch.setattr(bootstrap, "initialize_models", lambda *a: None)
    monkeypatch.setattr(
        bootstrap, "await_shutdown", lambda state, overlay, show_overlay: shown.append(show_overlay)
    )
    monkeypatch.setattr(bootstrap, "shut_down", lambda *a: a[-1].shutdown() or a[-1].server_close())
    args = argparse.Namespace(port=0, out_dir=tmp_path, model=None, no_overlay=False)

    bootstrap.serve(Config(), args, open_browser=False)

    assert shown == [True]


def test_the_lock_is_kept_until_the_hook_and_dictation_have_stopped(monkeypatch):
    order = []
    monkeypatch.setattr(bootstrap, "exit_backstop", lambda: None)
    monkeypatch.setattr(bootstrap, "flush_pending_restore", lambda: order.append("clipboard"))
    monkeypatch.setattr(bootstrap.meeting, "save_before_quit", lambda state: True)
    bootstrap.shut_down(
        AppState(Config(), transcriber=None),
        SimpleNamespace(release=lambda: order.append("release")),
        SimpleNamespace(stop=lambda: order.append("dictation")),
        SimpleNamespace(stop=lambda: order.append("hook")),
        SimpleNamespace(shutdown=lambda: None, server_close=lambda: order.append("socket")),
    )
    assert order == ["socket", "hook", "dictation", "clipboard", "release"]


def test_back_to_back_events_of_one_phase_all_reach_the_page():
    published = []
    relay = bootstrap.DictationPhaseRelay(
        SimpleNamespace(post_phase=lambda *a: None),
        SimpleNamespace(publish=published.append),
    )
    relay("error", {"error": "first"})
    relay("error", {"error": "second"})
    relay("inserted", {"characters": 3})
    relay("inserted", {"characters": 9})
    assert [event.get("error", event.get("characters")) for event in published] == [
        "first", "second", 3, 9
    ]
