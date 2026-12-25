import os

import pytest

from oat_notes import inject
from oat_notes.config import Config
from oat_notes.webapp import transcript_api
from oat_notes.webapp.handler import POST_ROUTES
from oat_notes.webapp.requests import ApiError
from oat_notes.webapp.state import AppState


def state_with(**fields):
    state = AppState(Config(), transcriber=None)
    for name, value in fields.items():
        setattr(state, name, value)
    return state


def test_copy_writes_the_transcript_chronologically_to_the_private_clipboard(monkeypatch):
    written = []
    monkeypatch.setattr(
        inject, "write_clipboard_text", lambda text, private=True: written.append((text, private))
    )
    state = state_with()
    state.lines.append({"id": 0, "time": "00:00:01", "label": "Alex", "text": "first"})
    state.lines.add_note({"time": "00:00:03", "text": "follow up"})
    state.lines.append({"id": 1, "time": "00:00:05", "label": "", "text": "second"})

    assert POST_ROUTES["/api/transcript/copy"](state, {}) == {"copied": 3}

    assert written == [(
        "[00:00:01] Alex: first\r\n[00:00:03] NOTE: follow up\r\n[00:00:05] second",
        True,
    )]


def test_a_clipboard_failure_reports_its_kind_and_no_transcript_text(monkeypatch):
    def refuse(text, private=True):
        raise OSError(text)

    monkeypatch.setattr(inject, "write_clipboard_text", refuse)
    state = state_with()
    state.lines.append({"id": 0, "time": "00:00:01", "label": "Alex", "text": "secret"})

    with pytest.raises(ApiError, match="could not copy: OSError") as raised:
        transcript_api.copy_transcript(state, {})
    assert "secret" not in raised.value.message


def test_copy_with_nothing_said_is_refused():
    with pytest.raises(ApiError, match="nothing to copy"):
        transcript_api.copy_transcript(state_with(), {})


def test_open_and_folder_use_only_the_last_saved_transcript(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    saved = tmp_path / "standup.txt"
    saved.write_text("words", encoding="utf-8")
    state = state_with(last_saved=str(saved))

    transcript_api.open_transcript(state, {"path": "C:\\Windows\\System32\\calc.exe"})
    transcript_api.open_transcript_folder(state, {"path": "C:\\"})

    assert opened == [str(saved.resolve()), str(tmp_path.resolve())]


def test_open_is_refused_without_a_saved_transcript(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    for last_saved in (None, str(tmp_path / "gone.txt")):
        for route in (transcript_api.open_transcript, transcript_api.open_transcript_folder):
            with pytest.raises(ApiError, match="no saved transcript"):
                route(state_with(last_saved=last_saved), {})
    assert opened == []
