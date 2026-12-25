"""Turns Session callbacks into browser events and LineFeed updates.

Every method here runs on a pipeline, cleanup or hotkey thread, some from
inside a call that already holds ``state.lock`` — so nothing here takes it."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..output import format_timestamp
from ..session import SessionEvents
from ..types import AttributionSource, Channel, TranscriptSegment
from .state import session_health

if TYPE_CHECKING:
    from ..line_feed import LineFeed
    from ..pipeline import ProfileLearningUpdate
    from ..session import Session
    from .state import AppState

HEALTH_POLL_SECONDS = 1.0


class SessionBridge:
    """Bound to the line feed of the meeting it was made for. Each meeting gets
    a new feed, so a late event from a superseded one is dropped."""

    def __init__(self, state: AppState) -> None:
        self._state = state
        self._lines: LineFeed = state.lines
        self._health = session_health(None)
        self._health_lock = threading.Lock()

    def publish_health(self) -> None:
        """Tell the browser how transcription is keeping up, when that changed."""
        if self._superseded():
            return
        with self._health_lock:
            health = session_health(self._state.session)
            if health != self._health:
                self._health = health
                self._state.hub.publish({"type": "health", **health})

    def watch_health(
        self,
        session: Session,
        pause: Callable[[], object] = lambda: time.sleep(HEALTH_POLL_SECONDS),
    ) -> None:
        """Poll for as long as ``session`` is recording: a stalled decode sends
        no other event."""
        while self._state.session is session:
            self.publish_health()
            pause()

    def _superseded(self) -> bool:
        return self._lines is not self._state.lines

    def events(self) -> SessionEvents:
        return SessionEvents(
            on_segment=self.on_segment,
            on_line_cleaned=self.on_line_cleaned,
            on_line_relabelled=self.on_line_relabelled,
            on_speaker=self.on_speaker,
            on_attribution=self.on_attribution,
            on_hotkey_bank=self.on_hotkey_bank,
            on_profile_learning=self.on_profile_learning,
            on_note=self.on_note,
        )

    def on_segment(
        self, segment: TranscriptSegment, label: str, latency: float, line_id: int
    ) -> None:
        if self._superseded():
            return
        session = self._state.session
        line = {
            "id": line_id,
            "time": format_timestamp(segment.start),
            "label": label,
            "text": segment.text,
            "channel": segment.channel.value,
            "speaker_id": segment.speaker_id,
            "speaker_index": segment.speaker_index,
            "active_speaker": (
                session.current_speaker if session is not None else segment.speaker_index
            ),
            "attribution": segment.attribution,
            "confidence": segment.confidence,
        }
        self._lines.append(line)
        self._state.hub.publish({"type": "line", **line})
        self.publish_health()

    def on_line_cleaned(self, line_id: int, text: str | None) -> None:
        if self._superseded():
            return
        if text is None:
            if self._lines.drop(line_id):
                self._state.hub.publish({"type": "line_drop", "id": line_id})
            return
        change = self._lines.update(line_id, text=text)
        if change is not None:
            before, updated = change
            heard = before.get("original", before["text"])
            self._lines.update(line_id, original=heard)
            self._state.hub.publish({"type": "line_update", **updated, "original": heard})

    def on_line_relabelled(self, line_id: int, name: str, index: int, score: float) -> None:
        self.relabel(line_id, name, index, "auto", score)
        if not self._superseded():
            self._state.publish_status()

    def relabel(
        self,
        line_id: int,
        name: str,
        index: int | None,
        source: AttributionSource,
        confidence: float | None,
    ) -> None:
        """Re-render one transcript line under a new speaker, riding the same
        line_update event the cleanup pass already uses."""
        if self._superseded():
            return
        change = self._lines.update(
            line_id, label=name, speaker_index=index, attribution=source, confidence=confidence
        )
        if change is not None:
            self._state.hub.publish({"type": "line_update", **change[1]})

    def on_speaker(self, index: int) -> None:
        session = self._state.session
        if self._superseded() or session is None or index >= len(session.roster):
            return
        if len(session.roster) != len(self._state.roster):
            self._state.sync_roster(session)
            self._state.publish_status()
        self._state.hub.publish({"type": "speaker", "index": index, "source": "manual"})

    def on_attribution(
        self,
        index: int | None,
        channel: Channel,
        source: AttributionSource,
        confidence: float | None,
    ) -> None:
        """Runs on every speaker turn, so it carries the one roster row that
        changed rather than making each tab refetch the whole state."""
        if self._superseded():
            return
        session = self._state.session
        event: dict[str, Any] = {
            "type": "speaker",
            "index": index,
            "active_index": session.current_speaker if session is not None else index,
            "channel": channel.value,
            "source": source,
            "confidence": confidence,
        }
        roster = self._state.roster
        if session is not None and index is not None and 0 <= index < len(roster):
            event["speaker"] = self._state.speaker_status(index, roster[index], session)
        self._state.hub.publish(event)

    def on_hotkey_bank(self, bank: int) -> None:
        if self._superseded():
            return
        self._state.hub.publish({"type": "hotkey_bank", "bank": bank})

    def on_profile_learning(self, update: ProfileLearningUpdate) -> None:
        if self._superseded():
            return
        self._state.hub.publish({"type": "profile_learning", **update.to_dict()})

    def on_note(self, note: dict) -> None:
        if self._superseded():
            return
        self._lines.add_note(note)
        self._state.hub.publish({"type": "note", **note})
