"""Transcript formatting and the end-of-meeting file writer."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TextIO

from .log import error_kind
from .types import Channel, TranscriptSegment

log = logging.getLogger(__name__)

CHANNEL_LABELS = {Channel.MIC: "Microphone", Channel.LOOPBACK: "System audio"}
JOURNAL_SUFFIX = ".partial.txt"
MAX_SLUG_LENGTH = 80


def slugify(name: str) -> str:
    slug = re.sub(r"[^\w\-]+", "-", name.strip().lower()).strip("-")
    return slug[:MAX_SLUG_LENGTH].rstrip("-") or "meeting"


def _stem_for(started_at: datetime, name: str) -> str:
    return f"{slugify(name)}_{started_at:%Y-%m-%d_%H%M}"


def _unused_stem(directory: Path, started_at: datetime, name: str) -> str:
    """A stem no earlier meeting's transcript or journal is using: two meetings
    with one name can start within the same minute."""
    base = stem = _stem_for(started_at, name)
    counter = 1
    while any((directory / f"{stem}{suffix}").exists() for suffix in (".txt", JOURNAL_SUFFIX)):
        counter += 1
        stem = f"{base}_{counter}"
    return stem


def _force_to_disk(handle: TextIO) -> None:
    """``flush`` only hands the text to the operating system, which a power
    cut can still lose; ``fsync`` waits until the drive has it."""
    handle.flush()
    os.fsync(handle.fileno())


class TranscriptJournal:
    """Append-only crash-safety log for one meeting. Each finalized line is
    forced to disk as it lands so a crash or power loss keeps whatever was
    said; the file is deleted on a clean save. Written from both the
    transcription worker (lines) and the UI thread (notes), so appends are
    locked. A drive that refuses a write must not end the meeting: the lines
    are still in memory, so the failure is logged and the next append tries
    again."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._handle = None

    @property
    def stem(self) -> str:
        return self._path.name.removesuffix(JOURNAL_SUFFIX)

    def append(self, line: str) -> None:
        with self._lock:
            try:
                if self._handle is None:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    self._handle = self._path.open("a", encoding="utf-8")
                self._handle.write(line + "\n")
                _force_to_disk(self._handle)
            except OSError as error:
                log.warning("a line is only in memory, a crash would lose it: %s", error)

    def rewrite(self, lines: list[str]) -> None:
        """Replace what was appended with the lines as they stand now, for a
        transcript that could not be saved. The old journal survives a failure."""
        replacement = self._path.with_name(self._path.name + ".tmp")
        with self._lock:
            self._close_handle()
            try:
                with replacement.open("w", encoding="utf-8") as handle:
                    handle.write("\n".join(lines) + "\n")
                    _force_to_disk(handle)
                os.replace(replacement, self._path)
            except OSError as error:
                log.warning("edits are only in memory: %s", error_kind(error))
                try:
                    replacement.unlink(missing_ok=True)
                except OSError as leftover:
                    log.warning("an unfinished journal was left behind: %s", error_kind(leftover))

    def _close_handle(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except OSError as error:
                log.warning("the crash-safety journal did not close cleanly: %s", error)

    def close(self, delete: bool = False) -> None:
        with self._lock:
            self._close_handle()
            if delete:
                self._path.unlink(missing_ok=True)


def journal_path_for(directory: Path, started_at: datetime, name: str) -> Path:
    """Call once, when the meeting starts: the transcript takes the same stem."""
    return directory / f"{_unused_stem(directory, started_at, name)}{JOURNAL_SUFFIX}"


def recover_journals(directory: Path) -> list[Path]:
    """Turn journals orphaned by a crashed prior run into recovered
    transcripts. Empty journals are just cleaned up. Returns the paths of
    the recovered transcript files.

    A journal another process still holds open is not orphaned — it belongs
    to a live run — so it is left where it is. Startup must survive that:
    recovery is a courtesy, and no journal is worth refusing to launch over.
    """
    if not directory.exists():
        return []
    recovered: list[Path] = []
    for partial in sorted(directory.glob("*" + JOURNAL_SUFFIX)):
        try:
            if partial.stat().st_size == 0:
                partial.unlink(missing_ok=True)
                continue
            stem = partial.name[: -len(JOURNAL_SUFFIX)]
            target = directory / f"{stem}_recovered.txt"
            counter = 1
            while target.exists():
                counter += 1
                target = directory / f"{stem}_recovered_{counter}.txt"
            partial.rename(target)
        except OSError as error:
            log.warning("leaving %s in place: %s", partial.name, error)
            continue
        recovered.append(target)
    return recovered


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def line_for(segment: TranscriptSegment, label_channels: bool) -> str:
    label = ""
    if segment.speaker:
        label = f"{segment.speaker}: "
    elif label_channels:
        label = f"{CHANNEL_LABELS[segment.channel]}: "
    return f"[{format_timestamp(segment.start)}] {label}{segment.text}"


def _renamed(segment: TranscriptSegment, renames: dict[str, str]) -> TranscriptSegment:
    if segment.speaker not in renames:
        return segment
    return replace(segment, speaker=renames[segment.speaker])


class MeetingLog:
    """Lines arrive from the transcription worker while relabels, renames
    and notes come from HTTP and hotkey threads, so every method takes
    the lock; ``save`` and ``apply_cleanup`` still expect the pipeline to
    have finished."""

    def __init__(
        self, label_channels: bool, journal: TranscriptJournal | None = None
    ) -> None:
        self._label_channels = label_channels
        self._segments: list[TranscriptSegment] = []
        self._notes: list[tuple[float, str]] = []
        self._journal = journal
        self._lock = threading.Lock()

    def add(self, segment: TranscriptSegment) -> int:
        """Append a segment and return its line id for later cleanup."""
        with self._lock:
            self._segments.append(segment)
            line_id = len(self._segments) - 1
        if self._journal is not None:
            self._journal.append(line_for(segment, self._label_channels))
        return line_id

    def apply_cleanup(self, results: dict[int, str | None]) -> None:
        """Rewrite (or drop, for ``None``) lines by id. Call only after the
        pipeline and cleanup worker have finished — same single-threaded
        window as ``save``."""
        kept: list[TranscriptSegment] = []
        with self._lock:
            for index, segment in enumerate(self._segments):
                if index not in results:
                    kept.append(segment)
                    continue
                text = results[index]
                if text is not None:
                    kept.append(replace(segment, text=text))
            self._segments = kept

    def add_note(self, timestamp: float, text: str) -> None:
        with self._lock:
            self._notes.append((timestamp, text))
        if self._journal is not None:
            self._journal.append(f"[{format_timestamp(timestamp)}] NOTE: {text}")

    def speakers_with_lines(self) -> set[str]:
        with self._lock:
            return {
                segment.speaker for segment in self._segments if segment.speaker
            }

    def has_line(self, line_id: int) -> bool:
        with self._lock:
            return 0 <= line_id < len(self._segments)

    def relabel(self, line_id: int, speaker: str) -> bool:
        """Move one line to a different speaker, by id.

        ``rename`` is keyed by name, so it cannot express this: every
        unattributed line shares the name "Unknown" and renaming it would move
        all of them at once.

        The append-only journal keeps whatever it already flushed — it is a
        crash artifact, not the transcript. ``save`` rebuilds from
        ``_segments``, so the correction lands in the file that matters.
        """
        with self._lock:
            if not 0 <= line_id < len(self._segments):
                return False
            self._segments[line_id] = replace(self._segments[line_id], speaker=speaker)
            return True

    def drop_channel_labels(self) -> None:
        """Only one source is being recorded after all."""
        self._label_channels = False

    def rename(self, renames: dict[str, str]) -> None:
        with self._lock:
            self._segments = [_renamed(segment, renames) for segment in self._segments]

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return not self._segments and not self._notes

    def close_journal(self) -> None:
        if self._journal is not None:
            self._journal.close()

    def discard_journal(self) -> None:
        """Drop the crash-safety journal without saving (meeting discarded)."""
        if self._journal is not None:
            self._journal.close(delete=True)

    def save(
        self,
        directory: Path,
        started_at: datetime,
        name: str = "meeting",
        renames: dict[str, str] | None = None,
    ) -> Path:
        """Write the transcript beside its final name and swap it in, so a
        failed write never leaves half a transcript, then drop the journal.
        ``renames`` reach the log only once written, so a failed save leaves
        the guests still to be named."""
        directory.mkdir(parents=True, exist_ok=True)
        stem = (
            self._journal.stem
            if self._journal is not None
            else _unused_stem(directory, started_at, name)
        )
        path = directory / f"{stem}.txt"
        unfinished = path.with_name(path.name + ".tmp")
        renames = renames or {}
        with self._lock:
            entries = [
                (segment.start, line_for(_renamed(segment, renames), self._label_channels))
                for segment in self._segments
            ] + [
                (timestamp, f"[{format_timestamp(timestamp)}] NOTE: {text}")
                for timestamp, text in self._notes
            ]
        entries.sort(key=lambda entry: entry[0])
        lines = [line for _, line in entries]
        try:
            with unfinished.open("w", encoding="utf-8") as transcript:
                transcript.write("\n".join(lines) + "\n")
                _force_to_disk(transcript)
            os.replace(unfinished, path)
        except OSError:
            with contextlib.suppress(OSError):
                unfinished.unlink(missing_ok=True)
            if self._journal is not None:
                self._journal.rewrite(lines)
            raise
        self.rename(renames)
        if self._journal is not None:
            try:
                self._journal.close(delete=True)
            except OSError as error:
                log.warning("transcript saved, but its journal was not deleted: %s", error)
        return path
