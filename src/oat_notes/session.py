"""One live meeting session, shared by the console and web front ends."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .attribution import Attributor, Speaker, SwitchLog
from .capture import AudioCapture, find_default_loopback
from .cleanup import CleanupWorker, LineCleaner
from .clock import SessionClock
from .config import Config
from .dictation.format import apply_vocabulary, vocabulary_hotwords
from .hotkeys import HotkeyListener
from .log import error_kind
from .output import (
    CHANNEL_LABELS,
    MeetingLog,
    TranscriptJournal,
    format_timestamp,
    journal_path_for,
)
from .pipeline import Pipeline, ProfileLearningUpdate
from .roster import (
    HOTKEYS_PER_BANK,
    assign_hotkey_slots,
    check_index,
    index_for,
    index_for_slot,
    next_free_slot,
)
from .speaker_id import SpeakerEmbeddingEngine, SpeakerResolver
from .speaker_store import MIN_SAMPLE_SPEECH_SECONDS, SpeakerProfile, SpeakerStore
from .transcriber import Transcriber, TranscriptionHints
from .types import AttributionSource, Channel, ProfileState, TranscriptSegment
from .unknown_turns import UnknownTurn, backfill_score, remember

log = logging.getLogger(__name__)

NO_SYSTEM_AUDIO = "system audio is unavailable: recording the microphone only"
STALLED_NOTE = "transcription stopped responding: the end of this meeting is missing"

CLEAN_TURN_QUALITY = 1.0
MAX_HOTWORD_CHARS = 400


class MicrophoneError(OSError):
    """The microphone would not open."""


@dataclass(frozen=True)
class SessionOptions:
    speakers: tuple[Speaker, ...] = ()
    meeting_name: str = "meeting"
    use_loopback: bool = True
    device_index: int | None = None
    loopback_index: int | None = None
    out_dir: Path = Path("transcripts")
    save_file: bool = True
    hotkeys: bool = True
    hotkey_modifiers: tuple[str, ...] = ("ctrl", "alt")
    hotkey_listener: HotkeyListener | None = None
    speaker_store: SpeakerStore | None = None
    embedding_engine: SpeakerEmbeddingEngine | None = None
    tracking_embedding_engine: SpeakerEmbeddingEngine | None = None
    cleaner: LineCleaner | None = None
    vocabulary: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SessionEvents:
    """Callbacks fire on pipeline/hotkey threads — keep them quick."""

    on_segment: Callable[[TranscriptSegment, str, float, int], None] = (
        lambda segment, label, latency, line_id: None
    )
    on_line_cleaned: Callable[[int, str | None], None] = (
        lambda line_id, text: None
    )
    on_line_relabelled: Callable[[int, str, int, float], None] = (
        lambda line_id, name, index, score: None
    )
    on_speaker: Callable[[int], None] = lambda index: None
    on_attribution: Callable[[int | None, Channel, AttributionSource, float | None], None] = (
        lambda index, channel, source, confidence: None
    )
    on_hotkey_bank: Callable[[int], None] = lambda bank: None
    on_profile_learning: Callable[[ProfileLearningUpdate], None] = lambda update: None
    on_note: Callable[[dict], None] = lambda note: None


NO_EVENTS = SessionEvents()


def _attempt(step: Callable[[], object], what: str) -> None:
    """One part of teardown failing must not stop the rest, or the save."""
    try:
        step()
    except Exception as error:
        log.error("%s failed: %s", what, error_kind(error))


class Session:
    _renames: Mapping[str, str] = MappingProxyType({})

    def __init__(
        self,
        config: Config,
        options: SessionOptions,
        transcriber: Transcriber,
        events: SessionEvents = NO_EVENTS,
    ) -> None:
        import pyaudiowpatch as pyaudio

        self._config = config
        self._options = options
        self._vocabulary = options.vocabulary
        self._events = events
        self._started_at = datetime.now()
        self._stopped = False
        self._saved = False
        self.clock = SessionClock()
        self.roster = assign_hotkey_slots(options.speakers)
        self.guest_indices: list[int] = []
        self._guests_created = 0
        self._unknown_turns: dict[int, UnknownTurn] = {}
        self._named_turns: dict[int, UnknownTurn] = {}
        self._turns_lock = threading.RLock()
        self.hotkey_bank = 0

        self._pa = pyaudio.PyAudio()
        try:
            self._open(transcriber)
        except Exception:
            _attempt(self._pa.terminate, "closing the audio host")
            raise

    def _open(self, transcriber: Transcriber) -> None:
        config, options = self._config, self._options
        loopback_info = None
        if options.use_loopback:
            if options.loopback_index is not None:
                try:
                    loopback_info = self._pa.get_device_info_by_index(
                        options.loopback_index
                    )
                except Exception as error:
                    log.warning("system audio device not found: %s", error_kind(error))
            else:
                loopback_info = find_default_loopback(self._pa)
                if loopback_info is None:
                    log.warning("no loopback device found — capturing mic only")
        self.warning = (
            NO_SYSTEM_AUDIO if options.use_loopback and loopback_info is None else None
        )
        self.channels = (
            (Channel.MIC, Channel.LOOPBACK) if loopback_info else (Channel.MIC,)
        )
        self._label_channels = len(self.channels) > 1

        self.active: dict[Channel, int | None] = {
            Channel.MIC: None,
            Channel.LOOPBACK: None,
        }
        self.current_speaker: int | None = None
        self._current_speaker_channel: Channel | None = None
        self.profile_learning: ProfileLearningUpdate | None = None
        self._manual_override_pending = {
            Channel.MIC: False,
            Channel.LOOPBACK: False,
        }
        first = 0 if self.roster else None
        self.active[Channel.MIC] = first
        self.active[Channel.LOOPBACK] = first
        self._attributor = Attributor(
            tuple(self.roster),
            mic_log=SwitchLog(initial=first if first is not None else 0),
            loopback_log=SwitchLog(initial=first if first is not None else 0),
        )
        self._speaker_resolver = (
            SpeakerResolver(
                self.roster,
                options.speaker_store,
                options.embedding_engine,
                config.sample_rate,
                tracking_engine=options.tracking_embedding_engine,
                channels=self.channels,
            )
            if options.speaker_store is not None
            else None
        )

        journal = (
            TranscriptJournal(
                journal_path_for(
                    options.out_dir, self._started_at, options.meeting_name
                )
            )
            if options.save_file
            else None
        )
        self.log = MeetingLog(label_channels=self._label_channels, journal=journal)
        self._cleanup = (
            CleanupWorker(
                options.cleaner,
                self._handle_line_cleaned,
                context_before=config.cleanup_context_before,
                context_after=config.cleanup_context_after,
                max_wait_seconds=config.cleanup_max_wait_seconds,
            )
            if options.cleaner is not None
            else None
        )
        self._pipeline = Pipeline(
            config,
            self.clock,
            transcriber,
            self._handle_segment,
            channels=self.channels,
            attributor=self._attributor,
            speaker_resolver=self._speaker_resolver,
            speaker_tracking_sink=self._handle_tracking_attribution,
            profile_learning_sink=self._handle_profile_learning,
            hints=self._hints,
            manual_release_sink=self._release_manual_override,
        )

        try:
            self.captures = [
                AudioCapture(
                    self._pa, options.device_index, Channel.MIC, self.clock, config,
                    self._pipeline.frame_queue,
                )
            ]
        except Exception as error:
            raise MicrophoneError("the microphone did not open") from error
        if loopback_info is not None:
            try:
                self.captures.append(
                    AudioCapture(
                        self._pa, int(loopback_info["index"]), Channel.LOOPBACK,
                        self.clock, config, self._pipeline.frame_queue,
                    )
                )
            except Exception as error:
                self._lose_system_audio(error)

        self._hotkeys = None
        self._owns_hotkeys = False
        if options.hotkeys:
            self._hotkeys = options.hotkey_listener
            if self._hotkeys is None:
                self._hotkeys = HotkeyListener()
                self._owns_hotkeys = True

    def start(self) -> None:
        if self._hotkeys is not None:
            self._hotkeys.bind_speaker_switch(
                self._options.hotkey_modifiers, self.switch_hotkey, self.page_hotkeys
            )
            if self._owns_hotkeys:
                self._hotkeys.start()
        if self._cleanup is not None:
            self._cleanup.start()
        self._pipeline.start()
        for capture in list(self.captures):
            try:
                capture.start()
            except Exception as error:
                if capture.channel is Channel.MIC:
                    raise MicrophoneError("the microphone did not start") from error
                _attempt(capture.stop, "closing system audio")
                self.captures.remove(capture)
                self._lose_system_audio(error)

    def _lose_system_audio(self, error: Exception) -> None:
        log.warning("system audio did not open: %s", error_kind(error))
        self.channels = (Channel.MIC,)
        self._label_channels = False
        self.log.drop_channel_labels()
        self.warning = NO_SYSTEM_AUDIO

    def switch_speaker(self, index: int) -> None:
        """Select a person for either audio source and cut in-flight chunks."""
        if not 0 <= index < len(self.roster) or not self.roster[index].active:
            return
        self.current_speaker = index
        self._current_speaker_channel = None
        timestamp = self.clock.now()
        for channel in self.channels:
            self._attributor.log_for(channel).record(timestamp, index)
            self.active[channel] = index
            if self._speaker_resolver is not None:
                self._manual_override_pending[channel] = (
                    self._pipeline.manual_override(channel, index, timestamp)
                )
            else:
                self._pipeline.split_channel(channel)
        if self._speaker_resolver is not None:
            self._pipeline.begin_profile_learning(index, timestamp)
        self._events.on_speaker(index)

    def _release_manual_override(self, channel: Channel) -> None:
        self._manual_override_pending[channel] = False

    def switch_hotkey(self, offset: int) -> None:
        slot = self.hotkey_bank * HOTKEYS_PER_BANK + offset
        index = index_for_slot(self.roster, slot)
        if index is None:
            index = self._create_guest(hotkey_slot=slot)
        self.switch_speaker(index)

    def page_hotkeys(self, direction: int) -> None:
        self.hotkey_bank = max(0, self.hotkey_bank + direction)
        self._events.on_hotkey_bank(self.hotkey_bank)

    def show_bank_of(self, index: int) -> None:
        """Page to the hotkey bank that holds this roster member."""
        slot = self.roster[index].hotkey_slot or 0
        direction = slot // HOTKEYS_PER_BANK - self.hotkey_bank
        if direction:
            self.page_hotkeys(direction)

    def add_guest(self) -> int:
        """Create a placeholder speaker mid-meeting and switch to them.

        The name is backfilled at save time via ``renames``.
        """
        index = self._create_guest(hotkey_slot=next_free_slot(self.roster, self.hotkey_bank))
        self.switch_speaker(index)
        return index

    def _create_guest(self, hotkey_slot: int | None = None) -> int:
        self._guests_created += 1
        guest = Speaker(
            f"Guest {self._guests_created}",
            hotkey_slot=hotkey_slot,
        )
        index = self._attributor.add(guest)
        self.roster.append(guest)
        self.guest_indices.append(index)
        return index

    def add_speaker(self, name: str, speaker_id: str | None = None) -> int:
        """Add a person to the live roster without switching to them. A name
        with no saved identity gets one, so whatever their voice teaches the
        meeting is kept rather than thrown away with the session."""
        if speaker_id is None:
            speaker_id = self._identity_for(name)
        slot = next_free_slot(self.roster, self.hotkey_bank)
        speaker = Speaker(name, speaker_id=speaker_id, hotkey_slot=slot)
        index = self._attributor.add(speaker)
        self.roster.append(speaker)
        return index

    def remove_speaker(self, index: int) -> str | None:
        """Deactivate a roster member who hasn't spoken yet — including one
        that's currently "active" because it was just created (a mis-clicked
        Guest) or manually selected but never actually spoke.

        Returns an error message, or ``None`` on success. Roster position is
        never reused for a different person mid-session — segments, hotkey
        state, and in-flight pipeline threads all reference it by index — so
        removal only flips ``active`` rather than shrinking the list.
        """
        blocked = check_index(self.roster, index) or self._learning_guard(index)
        if blocked:
            return blocked
        speaker = self.roster[index]
        if speaker.name in self.log.speakers_with_lines():
            return "speaker has already spoken"
        self.roster[index] = replace(speaker, active=False)
        self._forget_selection(index)
        self._pipeline.forget_speaker(index)
        return None

    def _learning_guard(self, index: int) -> str | None:
        learning = self.profile_learning
        if learning is not None and learning.speaker_index == index:
            return "a voice sample is being captured for this speaker"
        return None

    def _forget_selection(self, index: int) -> None:
        """Nothing keeps pointing at a person who was removed or reset."""
        if self.current_speaker == index:
            self.current_speaker = None
            self._current_speaker_channel = None
        for channel, active_index in list(self.active.items()):
            if active_index == index:
                self.active[channel] = None

    def rename_speaker(
        self, index: int, name: str, speaker_id: str | None = None
    ) -> str | None:
        """Rename a roster member mid-meeting, and for a Guest, identify them.

        Naming a Guest *is* identifying them — being asked who they were again
        at save time is the bug. So a rename links them to a saved person
        (creating one, or reusing an existing person of that name), flushes the
        voice samples collected while they were anonymous into that profile,
        and drops them from the backfill queue.

        A Guest named as someone already on the roster is that person: the two
        entries are merged rather than listed twice.

        Renames past lines and, for someone already enrolled, keeps the saved
        library profile name in sync. Returns an error message, or ``None`` on
        success.
        """
        name = name.strip()
        if not 0 <= index < len(self.roster):
            return "speaker not found"
        if not name:
            return "a name is required"
        speaker = self.roster[index]
        old = speaker.name
        if old == name and speaker_id in (None, speaker.speaker_id):
            return None

        is_guest = index in self.guest_indices
        if is_guest:
            others = list(self.roster)
            others[index] = replace(speaker, active=False)
            twin = index_for(others, name, speaker_id)
            if twin is not None:
                return self._merge_guest(index, twin)
        linked_id = speaker_id or speaker.speaker_id
        if linked_id is None and is_guest:
            try:
                linked_id = self._identity_for(name)
            except (KeyError, ValueError) as error:
                return str(error).strip("'")

        store = self._options.speaker_store
        if not is_guest and speaker.speaker_id and store is not None:
            try:
                store.rename_speaker(speaker.speaker_id, name)
            except (KeyError, ValueError) as error:
                return str(error).strip("'")

        self.roster[index] = replace(speaker, name=name, speaker_id=linked_id)
        self._attributor.rename(index, name)
        self.log.rename({old: name})
        if is_guest and linked_id is not None:
            self._flush_guest_samples(index, linked_id)
            self.guest_indices.remove(index)
            self._rescore_unknown_turns(index)
        return None

    def _merge_guest(self, guest: int, member: int) -> str | None:
        """Fold a Guest into the roster entry they turned out to be."""
        if member in self.guest_indices:
            return "that name is already on the roster"
        blocked = self._learning_guard(guest)
        if blocked:
            return blocked
        person = self.roster[member]
        if person.speaker_id is None:
            try:
                person = replace(person, speaker_id=self._identity_for(person.name))
            except (KeyError, ValueError) as error:
                return str(error).strip("'")
            self.roster[member] = person
        old = self.roster[guest].name
        self.roster[guest] = replace(
            self.roster[guest],
            name=person.name,
            speaker_id=person.speaker_id,
            active=False,
        )
        self._attributor.rename(guest, person.name)
        self.log.rename({old: person.name})
        for channel, active_index in list(self.active.items()):
            if active_index == guest:
                self.active[channel] = member
        if self.current_speaker == guest:
            self.current_speaker = member
        self._pipeline.retarget_speaker(guest, member)
        self.guest_indices.remove(guest)
        if person.speaker_id is not None:
            self._flush_guest_samples(guest, person.speaker_id)
            self._rescore_unknown_turns(member)
        return None

    def _flush_guest_samples(self, index: int, speaker_id: str) -> None:
        """A guest's voice samples move to the person they turned out to be;
        unusable samples are logged and dropped, never a reason to refuse the
        name."""
        if self._speaker_resolver is None:
            return
        try:
            self._speaker_resolver.persist_guest(index, speaker_id)
        except (KeyError, ValueError) as error:
            log.warning("guest voice samples not kept: %s", str(error).strip("'"))

    def _identity_for(self, name: str) -> str | None:
        """The saved person with this name, created if there isn't one."""
        store = self._options.speaker_store
        if store is None:
            return None
        existing = store.find_by_name(name)
        if existing is not None:
            return existing.speaker_id
        return store.create_speaker(name).speaker_id

    def reset_speaker_profile(self, index: int) -> str | None:
        """Wipe a person's voice profile without ending the meeting.

        A bad first clip otherwise poisons them for the whole call: every
        later sample is measured against that centroid and rejected as
        inconsistent. Deliberately does not start a new capture — pressing
        their hotkey is how you retrain, same as always. Returns an error
        message, or ``None`` on success.
        """
        blocked = check_index(self.roster, index) or self._learning_guard(index)
        if blocked:
            return blocked
        if self._speaker_resolver is None:
            return "speaker recognition is unavailable"
        try:
            self._speaker_resolver.reset_profile(index)
        except (KeyError, ValueError) as error:
            return str(error).strip("'")
        self._pipeline.reset_speaker_tracking()
        self._forget_selection(index)
        return None

    def cancel_profile_learning(self) -> None:
        self._pipeline.cancel_profile_learning()

    def add_note(self, text: str) -> dict:
        timestamp = self.clock.now()
        self.log.add_note(timestamp, text)
        note = {"time": format_timestamp(timestamp), "text": text}
        self._events.on_note(note)
        return note

    def profile_status(self, index: int) -> tuple[ProfileState, float]:
        if self._speaker_resolver is None:
            return "untrained", 0.0
        return self._speaker_resolver.profile_status(index)

    def persist_guest(self, guest_name: str, speaker_id: str) -> SpeakerProfile | None:
        if self._speaker_resolver is None:
            return None
        index = next(
            (
                item
                for item in self.guest_indices
                if self.roster[item].name == guest_name
            ),
            None,
        )
        if index is None:
            return None
        return self._speaker_resolver.persist_guest(index, speaker_id)

    def elapsed(self) -> float:
        return self.clock.now()

    @property
    def dropped_blocks(self) -> int:
        return sum(capture.dropped_blocks for capture in self.captures)

    @property
    def dropped_seconds(self) -> float:
        return self.dropped_blocks * self._config.window_seconds

    @property
    def seconds_behind(self) -> float:
        return self._pipeline.seconds_behind

    @property
    def seconds_left(self) -> float:
        return self._pipeline.seconds_left

    def stop(self) -> None:
        """Stop capture and drain the pipeline. Call ``save`` afterwards —
        it's separate so guest names can be backfilled first."""
        if self._stopped:
            return
        self._stopped = True
        if self._hotkeys is not None:
            _attempt(self._hotkeys.unbind_speaker_switch, "releasing hotkeys")
            if self._owns_hotkeys:
                _attempt(self._hotkeys.stop, "releasing hotkeys")
        for capture in self.captures:
            _attempt(capture.stop, "stopping audio capture")
        if self._pipeline.finish():
            _attempt(lambda: self.add_note(STALLED_NOTE), "noting the missing audio")
        if self._cleanup is not None:
            _attempt(self._cleanup.finish, "transcript cleanup")
            _attempt(self._apply_cleanup, "applying transcript cleanup")
        _attempt(self._pa.terminate, "closing the audio host")

    def cancel_cleanup(self) -> None:
        """For a meeting about to be discarded: don't wait on the model."""
        if self._cleanup is not None:
            self._cleanup.cancel()

    def discard(self) -> None:
        """Drop the meeting without saving — remove its crash-safety journal
        so it isn't recovered on the next launch."""
        self.log.discard_journal()

    def keep_journal(self) -> None:
        """Stop writing without saving, leaving the crash-safety journal for
        the next launch to recover."""
        self.log.close_journal()

    def save(self, renames: dict[str, str] | None = None) -> Path | None:
        """Apply guest-name backfills and write the transcript file. A save
        that raises can be tried again, and keeps the names it was given."""
        if self._saved or not self._options.save_file:
            return None
        self._apply_cleanup()
        if self.log.is_empty:
            _attempt(self.log.discard_journal, "removing the empty journal")
            return None
        if renames:
            self._renames = {**self._renames} | {
                old: new.strip() for old, new in renames.items() if new.strip()
            }
        path = self.log.save(
            self._options.out_dir,
            self._started_at,
            self._options.meeting_name,
            renames=dict(self._renames),
        )
        self._saved = True
        return path

    def _apply_cleanup(self) -> None:
        if self._cleanup is not None:
            self.log.apply_cleanup(self._cleanup.results())
            self._cleanup = None

    def _hints(self) -> TranscriptionHints:
        """Spellings for Whisper to lean towards: the people in the room
        first, then the user's vocabulary, cut to a whole entry."""
        names = [
            speaker.name
            for index, speaker in enumerate(self.roster)
            if speaker.active and index not in self.guest_indices
        ]
        hotwords = vocabulary_hotwords(
            [(name, name) for name in names] + list(self._vocabulary)
        )
        if hotwords and len(hotwords) > MAX_HOTWORD_CHARS:
            hotwords = hotwords[: MAX_HOTWORD_CHARS + 1].rpartition(", ")[0] or None
        return TranscriptionHints(hotwords=hotwords)

    def _handle_segment(
        self,
        segment: TranscriptSegment,
        latency: float,
        embedding: np.ndarray | None = None,
    ) -> None:
        pending_manual = self._manual_override_pending.get(segment.channel, False)
        if (
            segment.attribution == "manual"
            and segment.speaker_index is not None
            and (not pending_manual or segment.speaker_index == self.active[segment.channel])
        ):
            self.active[segment.channel] = segment.speaker_index
            self.current_speaker = segment.speaker_index
            self._current_speaker_channel = segment.channel
            self._show_attribution(
                segment.speaker_index,
                segment.channel,
                "manual",
                segment.confidence,
            )
        elif (
            segment.turn_end
            and segment.attribution == "unknown"
            and not pending_manual
        ):
            self.active[segment.channel] = None
            if self._current_speaker_channel == segment.channel:
                self.current_speaker = None
                self._current_speaker_channel = None
            self._show_attribution(
                None, segment.channel, "unknown", segment.confidence
            )
        elif (
            segment.turn_end
            and segment.speaker_index is not None
            and not pending_manual
        ):
            self.active[segment.channel] = segment.speaker_index
            self.current_speaker = segment.speaker_index
            self._current_speaker_channel = segment.channel
            self._show_attribution(
                segment.speaker_index,
                segment.channel,
                segment.attribution or "manual",
                segment.confidence,
            )
        text = apply_vocabulary(segment.text, self._vocabulary)
        if text != segment.text:
            text = text.strip()
            if not text.strip(" .,;:!?-…"):
                return
        segment = replace(segment, text=text)
        if not segment.text:
            return
        line_id = self.log.add(segment)
        if embedding is not None and segment.attribution != "manual":
            keep = (
                self._remember_unknown
                if segment.attribution == "unknown"
                else self._remember_named
            )
            keep(line_id, segment.channel, embedding, segment.end - segment.start)
        if segment.speaker:
            label = segment.speaker
        elif self._label_channels:
            label = CHANNEL_LABELS[segment.channel]
        else:
            label = ""
        self._events.on_segment(segment, label, latency, line_id)
        if self._cleanup is not None:
            self._cleanup.submit(line_id, segment.text)

    def _show_attribution(
        self,
        index: int | None,
        channel: Channel,
        source: AttributionSource,
        confidence: float | None,
    ) -> None:
        _attempt(
            lambda: self._events.on_attribution(index, channel, source, confidence),
            "showing the speaker",
        )

    def _handle_tracking_attribution(
        self,
        index: int,
        channel: Channel,
        source: AttributionSource,
        confidence: float | None,
    ) -> None:
        """Publish stable rolling matches without waiting for a VAD turn end."""
        if self._manual_override_pending.get(channel, False):
            return
        self.active[channel] = index
        self.current_speaker = index
        self._current_speaker_channel = channel
        self._events.on_attribution(index, channel, source, confidence)

    def _remember_unknown(
        self,
        line_id: int,
        channel: Channel,
        embedding: np.ndarray,
        speech_seconds: float,
    ) -> None:
        with self._turns_lock:
            remember(self._unknown_turns, line_id, channel, embedding, speech_seconds)

    def _remember_named(
        self,
        line_id: int,
        channel: Channel,
        embedding: np.ndarray,
        speech_seconds: float,
    ) -> None:
        with self._turns_lock:
            remember(self._named_turns, line_id, channel, embedding, speech_seconds)

    def _rescore_unknown_turns(self, index: int) -> None:
        """Name the earlier Unknown lines this person's new profile explains.
        Nothing here ever overwrites a line that already has a name."""
        with self._turns_lock:
            self._rescore_locked(index)

    def _rescore_locked(self, index: int) -> None:
        if not self._unknown_turns or self._speaker_resolver is None:
            return
        if not 0 <= index < len(self.roster):
            return
        speaker = self.roster[index]
        store = self._options.speaker_store
        if not speaker.active or not speaker.speaker_id or store is None:
            return
        rivals = [
            other.speaker_id
            for position, other in enumerate(self.roster)
            if position != index and other.speaker_id and other.active
        ]
        for line_id, turn in list(self._unknown_turns.items()):
            score = backfill_score(turn, store, speaker.speaker_id, rivals)
            if score is not None and self.log.relabel(line_id, speaker.name):
                self._named_turns[line_id] = self._unknown_turns.pop(line_id)
                self._events.on_line_relabelled(line_id, speaker.name, index, score)

    def assign_line(self, line_id: int, index: int | None) -> str | None:
        """Put one transcript line on a chosen person by hand. ``None`` puts it
        back to Unknown. Returns an error message, or ``None`` on success.

        The correction is also a lesson: the turn's voice goes into that
        person's profile, and any other Unknown line it now explains is named
        too — the point of fixing one line is not having to fix the next.
        Moving the line again takes that lesson back first."""
        with self._turns_lock:
            return self._assign_locked(line_id, index)

    def _assign_locked(self, line_id: int, index: int | None) -> str | None:
        if index is None:
            name = "Unknown"
        else:
            blocked = check_index(self.roster, index)
            if blocked:
                return blocked
            name = self.roster[index].name
        if not self.log.relabel(line_id, name):
            return "line not found"
        turn = self._unknown_turns.pop(line_id, None) or self._named_turns.pop(
            line_id, None
        )
        if turn is None:
            return None
        speaker_id = None if index is None else self.roster[index].speaker_id
        learner = index
        if turn.sample_id is not None:
            if speaker_id == turn.sample_owner:
                learner = None
            else:
                self._forget_sample(turn.sample_id)
                turn = replace(turn, sample_id=None, sample_owner=None)
        self._named_turns[line_id] = turn
        if learner is not None:
            self._learn_from_turn(line_id, learner, turn)
        return None

    def _forget_sample(self, sample_id: int) -> None:
        store = self._options.speaker_store
        if store is not None:
            store.delete_sample(sample_id)

    def assign_line_to_name(
        self, line_id: int, name: str, speaker_id: str | None = None
    ) -> tuple[int | None, str | None]:
        """Put a line on someone by name — already on the roster, saved in
        the library, or brand new — without switching the live speaker to
        them. Returns ``(roster index, error)``."""
        name = name.strip()
        if not name:
            return None, "a name is required"
        if not self.log.has_line(line_id):
            return None, "line not found"
        index = index_for(self.roster, name, speaker_id)
        if index is None:
            try:
                index = self.add_speaker(name, speaker_id)
            except ValueError as error:
                return None, str(error).strip("'")
        return index, self.assign_line(line_id, index)

    def _learn_from_turn(self, line_id: int, index: int, turn: UnknownTurn) -> None:
        speaker = self.roster[index]
        store = self._options.speaker_store
        if not speaker.speaker_id or store is None:
            return
        if turn.speech_seconds < MIN_SAMPLE_SPEECH_SECONDS:
            return
        try:
            sample_id = store.add_sample_row(
                speaker.speaker_id,
                turn.embedding,
                turn.channel,
                turn.speech_seconds,
                CLEAN_TURN_QUALITY,
            )
        except (KeyError, ValueError) as error:
            log.warning("assigned turn not kept as a sample: %s", str(error).strip("'"))
            return
        self._named_turns[line_id] = replace(
            turn, sample_id=sample_id, sample_owner=speaker.speaker_id
        )
        self._rescore_unknown_turns(index)

    def _handle_profile_learning(self, update: ProfileLearningUpdate) -> None:
        self.profile_learning = update if update.phase == "collecting" else None
        self._events.on_profile_learning(update)
        if update.phase == "saved":
            self._rescore_unknown_turns(update.speaker_index)

    def _handle_line_cleaned(self, line_id: int, text: str | None) -> None:
        """Fires on the cleanup worker or pipeline thread — forward only."""
        self._events.on_line_cleaned(line_id, text)
