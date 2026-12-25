"""Getting the transcript out of the page: copy what has been said so far, or
open the last saved file. No path is ever taken from a request."""

from __future__ import annotations

import os
from pathlib import Path

from ..log import error_kind
from .requests import Body, conflict
from .state import AppState


def transcript_text(lines: list[dict], notes: list[dict]) -> str:
    """Lines and notes in the order they were said, formatted like the file."""
    entries = [
        (line["time"], f"{line['label']}: {line['text']}" if line.get("label") else line["text"])
        for line in lines
    ] + [(note["time"], f"NOTE: {note['text']}") for note in notes]
    entries.sort(key=lambda entry: entry[0])
    return "\r\n".join(f"[{time}] {text}" for time, text in entries)


def copy_transcript(state: AppState, body: Body) -> dict:
    lines, notes = state.lines.snapshot()
    if not lines and not notes:
        raise conflict("nothing to copy yet")
    from ..inject import write_clipboard_text

    try:
        write_clipboard_text(transcript_text(lines, notes))
    except Exception as error:
        raise conflict(f"could not copy: {error_kind(error)}") from error
    return {"copied": len(lines) + len(notes)}


def _last_saved(state: AppState) -> Path:
    saved = Path(state.last_saved).resolve() if state.last_saved else None
    if saved is None or not saved.is_file():
        raise conflict("no saved transcript to open")
    return saved


def _open_in_windows(path: Path) -> dict:
    start = getattr(os, "startfile", None)
    if start is None:
        raise conflict("opening files needs Windows")
    try:
        start(str(path))
    except OSError as error:
        raise conflict(f"could not open: {error_kind(error)}") from error
    return {"opened": True}


def open_transcript(state: AppState, body: Body) -> dict:
    return _open_in_windows(_last_saved(state))


def open_transcript_folder(state: AppState, body: Body) -> dict:
    return _open_in_windows(_last_saved(state).parent)
