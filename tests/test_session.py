import math
import threading
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from oat_notes.attribution import Speaker
from oat_notes.clock import SessionClock
from oat_notes.config import Config
from oat_notes.output import MeetingLog
from oat_notes.pipeline import Pipeline, ProfileLearningUpdate
from oat_notes.session import Session, SessionEvents
from oat_notes.transcriber import NO_HINTS, Transcriber, TranscriptionHints
from oat_notes.types import Channel, TranscriptSegment
from oat_notes.unknown_turns import MEMORY_LIMIT, UnknownTurn


def collecting(speaker_index):
    return ProfileLearningUpdate("collecting", speaker_index, None, 0.0, 3.0)


def bare_session():
    session = Session.__new__(Session)
    session.hotkey_bank = 0
    session.roster = []
    session._cleanup = None
    session._vocabulary = ()
    session._unknown_turns = {}
    session._named_turns = {}
    session._turns_lock = threading.RLock()
    session._pipeline = SimpleNamespace(
        forget_speaker=lambda index: None, retarget_speaker=lambda old, new: None
    )
    session._options = SimpleNamespace(speaker_store=None)
    session._events = SimpleNamespace(on_hotkey_bank=lambda bank: None)
    return session


def test_hotkey_banks_can_page_forward_without_a_roster():
    session = bare_session()
    seen = []
    session._events.on_hotkey_bank = seen.append

    for _ in range(25):
        session.page_hotkeys(1)
    assert session.hotkey_bank == 25
    assert seen[-1] == 25

    for _ in range(30):
        session.page_hotkeys(-1)
    assert session.hotkey_bank == 0


def test_switch_hotkey_creates_a_new_guest_when_the_slot_holder_was_removed():
    session = bare_session()
    session.hotkey_bank = 0
    session.roster = [Speaker("Guest 1", hotkey_slot=4, active=False)]
    created = []
    switched = []

    def create_guest(hotkey_slot):
        created.append(hotkey_slot)
        session.roster.append(Speaker("Guest 2", hotkey_slot=hotkey_slot))
        return len(session.roster) - 1

    session._create_guest = create_guest
    session.switch_speaker = switched.append
    session.switch_hotkey(4)

    assert created == [4]
    assert switched == [1]


def test_switch_speaker_ignores_a_removed_person():
    session = bare_session()
    session.roster = [Speaker("Alex", hotkey_slot=0, active=False)]
    session.current_speaker = None
    session.switch_speaker(0)
    assert session.current_speaker is None


def test_add_speaker_appends_with_next_free_hotkey_slot_without_switching():
    session = bare_session()
    session.roster = [Speaker("Alex", hotkey_slot=0)]
    session._attributor = SimpleNamespace(add=lambda speaker: len(session.roster))

    index = session.add_speaker("Jordan", speaker_id="sp-1")

    assert index == 1
    assert session.roster[1] == Speaker("Jordan", speaker_id="sp-1", hotkey_slot=1)


def test_remove_speaker_rejects_out_of_range_or_spoken():
    session = bare_session()
    session.roster = [Speaker("Alex", hotkey_slot=0), Speaker("Sam", hotkey_slot=1)]
    session.current_speaker = 0
    session.active = {Channel.MIC: 0, Channel.LOOPBACK: None}
    session.profile_learning = None
    session.log = SimpleNamespace(speakers_with_lines=lambda: {"Sam"})

    assert session.remove_speaker(5) == "speaker not found"
    assert session.remove_speaker(1) == "speaker has already spoken"


def test_remove_speaker_allows_removing_a_mistakenly_created_active_guest():
    session = bare_session()
    session.roster = [Speaker("Alex", hotkey_slot=0), Speaker("Guest 1", hotkey_slot=1)]
    session.current_speaker = 1
    session._current_speaker_channel = Channel.MIC
    session.active = {Channel.MIC: 1, Channel.LOOPBACK: 1}
    session.profile_learning = None
    session.log = SimpleNamespace(speakers_with_lines=set)

    assert session.remove_speaker(1) is None
    assert session.roster[1].active is False
    assert session.current_speaker is None
    assert session._current_speaker_channel is None
    assert session.active == {Channel.MIC: None, Channel.LOOPBACK: None}


def test_remove_speaker_blocks_while_sample_capture_in_progress():
    session = bare_session()
    session.roster = [Speaker("Alex", hotkey_slot=0), Speaker("Sam", hotkey_slot=1)]
    session.current_speaker = 0
    session.active = {Channel.MIC: 0, Channel.LOOPBACK: None}
    session.profile_learning = collecting(1)
    session.log = SimpleNamespace(speakers_with_lines=set)

    assert session.remove_speaker(1) == "a voice sample is being captured for this speaker"


def test_remove_speaker_succeeds_once_then_reports_already_removed():
    session = bare_session()
    session.roster = [Speaker("Alex", hotkey_slot=0), Speaker("Sam", hotkey_slot=1)]
    session.current_speaker = 0
    session.active = {Channel.MIC: 0, Channel.LOOPBACK: None}
    session.profile_learning = None
    session.log = SimpleNamespace(speakers_with_lines=set)

    assert session.remove_speaker(1) is None
    assert session.roster[1].active is False
    assert session.remove_speaker(1) == "speaker already removed"


def test_cancel_profile_learning_delegates_to_pipeline():
    session = bare_session()
    calls = []
    session._pipeline = SimpleNamespace(cancel_profile_learning=lambda: calls.append(True))

    session.cancel_profile_learning()

    assert calls == [True]


def _rename_session(roster, guest_indices=()):
    session = bare_session()
    session.roster = list(roster)
    session.guest_indices = list(guest_indices)
    session._speaker_resolver = None
    session.renamed = []
    session.log_renames = []
    session._attributor = SimpleNamespace(
        rename=lambda i, n: session.renamed.append((i, n))
    )
    session.log = SimpleNamespace(rename=session.log_renames.append)
    session._options = SimpleNamespace(speaker_store=None)
    return session


class FakeStore:
    """Stands in for SpeakerStore — the speaker directory, no SQLite."""

    def __init__(self, speakers=()):
        self.speakers = list(speakers)
        self.created = []

    def find_by_name(self, name):
        return next(
            (item for item in self.speakers if item.name.casefold() == name.casefold()),
            None,
        )

    def create_speaker(self, name):
        self.created.append(name)
        profile = SimpleNamespace(speaker_id=f"sp-{name.lower()}", name=name)
        self.speakers.append(profile)
        return profile


def test_rename_speaker_renames_roster_attributor_and_past_lines():
    session = _rename_session([Speaker("Guest 1", hotkey_slot=0)])

    assert session.rename_speaker(0, "  Sarah  ") is None
    assert session.roster[0].name == "Sarah"
    assert session.renamed == [(0, "Sarah")]
    assert session.log_renames == [{"Guest 1": "Sarah"}]


def test_rename_speaker_validates_index_and_name():
    session = _rename_session([Speaker("Guest 1", hotkey_slot=0)])
    assert session.rename_speaker(5, "Sarah") == "speaker not found"
    assert session.rename_speaker(0, "   ") == "a name is required"
    assert session.rename_speaker(0, "Guest 1") is None
    assert session.log_renames == []


def test_rename_speaker_syncs_the_library_profile_for_an_enrolled_speaker():
    session = _rename_session([Speaker("Bob", speaker_id="sp-bob", hotkey_slot=0)])
    store_calls = []
    session._options = SimpleNamespace(
        speaker_store=SimpleNamespace(
            rename_speaker=lambda sid, name: store_calls.append((sid, name))
        )
    )

    assert session.rename_speaker(0, "Bobby") is None
    assert store_calls == [("sp-bob", "Bobby")]


def test_add_note_timestamps_and_fires_event():
    session = bare_session()
    session.clock = SimpleNamespace(now=lambda: 75.0)
    notes = []
    session.log = SimpleNamespace(add_note=lambda ts, text: notes.append((ts, text)))
    fired = []
    session._events = SimpleNamespace(on_note=fired.append)

    note = session.add_note("check the budget numbers")

    assert notes == [(75.0, "check the budget numbers")]
    assert note == {"time": "00:01:15", "text": "check the budget numbers"}
    assert fired == [note]


def test_empty_hotkey_slot_creates_guest_at_exact_slot():
    session = bare_session()
    session.hotkey_bank = 3
    created = []
    switched = []

    def create_guest(hotkey_slot):
        created.append(hotkey_slot)
        session.roster.append(Speaker("Guest 1", hotkey_slot=hotkey_slot))
        return 0

    session._create_guest = create_guest
    session.switch_speaker = switched.append
    session.switch_hotkey(4)

    assert created == [31]
    assert switched == [0]


def test_selecting_person_applies_to_both_audio_sources():
    session = bare_session()
    session.roster = [Speaker("Alex"), Speaker("Taylor")]
    session.channels = (Channel.MIC, Channel.LOOPBACK)
    session.active = {Channel.MIC: 0, Channel.LOOPBACK: 0}
    session.current_speaker = None
    session._current_speaker_channel = None
    session.clock = SimpleNamespace(now=lambda: 4.0)
    recorded = []
    session._attributor = SimpleNamespace(
        log_for=lambda channel: SimpleNamespace(
            record=lambda timestamp, index: recorded.append((channel, timestamp, index))
        )
    )
    split = []
    session._pipeline = SimpleNamespace(split_channel=split.append)
    session._speaker_resolver = None
    selected = []
    session._events = SimpleNamespace(on_speaker=selected.append)

    session.switch_speaker(1)

    assert recorded == [
        (Channel.MIC, 4.0, 1),
        (Channel.LOOPBACK, 4.0, 1),
    ]
    assert split == [Channel.MIC, Channel.LOOPBACK]
    assert session.active == {Channel.MIC: 1, Channel.LOOPBACK: 1}
    assert session.current_speaker == 1
    assert selected == [1]


def test_delayed_old_attribution_cannot_override_manual_selection():
    session = bare_session()
    session.active = {Channel.MIC: 1, Channel.LOOPBACK: None}
    session.current_speaker = 1
    session._current_speaker_channel = None
    session._manual_override_pending = {
        Channel.MIC: True,
        Channel.LOOPBACK: False,
    }
    attributed = []
    emitted = []
    session._events = SimpleNamespace(
        on_attribution=lambda *args: attributed.append(args),
        on_segment=lambda *args: emitted.append(args),
    )
    session.log = SimpleNamespace(add=lambda segment: None)
    session._label_channels = False

    old_turn = TranscriptSegment(
        "old words",
        Channel.MIC,
        0.0,
        1.0,
        attribution="unknown",
    )
    session._handle_segment(old_turn, 0.1)
    assert session.active[Channel.MIC] == 1
    assert attributed == []

    selected_turn = TranscriptSegment(
        "new words",
        Channel.MIC,
        1.0,
        2.0,
        speaker="Bob",
        speaker_index=1,
        attribution="manual",
    )
    session._handle_segment(selected_turn, 0.1)
    assert attributed[-1][:3] == (1, Channel.MIC, "manual")
    assert session.current_speaker == 1


def test_rolling_attribution_updates_active_but_defers_to_manual_selection():
    session = bare_session()
    session.active = {Channel.MIC: 0, Channel.LOOPBACK: None}
    session.current_speaker = 0
    session._current_speaker_channel = Channel.MIC
    session._manual_override_pending = {
        Channel.MIC: False,
        Channel.LOOPBACK: False,
    }
    attributed = []
    session._events = SimpleNamespace(on_attribution=lambda *args: attributed.append(args))

    session._handle_tracking_attribution(1, Channel.MIC, "auto", 0.91)
    assert session.active[Channel.MIC] == 1
    assert session.current_speaker == 1
    assert attributed == [(1, Channel.MIC, "auto", 0.91)]

    session._manual_override_pending[Channel.MIC] = True
    session._handle_tracking_attribution(0, Channel.MIC, "auto", 0.95)
    assert session.active[Channel.MIC] == 1
    assert session.current_speaker == 1
    assert len(attributed) == 1


def test_unknown_on_other_channel_does_not_clear_current_speaker():
    session = bare_session()
    session.active = {Channel.MIC: 1, Channel.LOOPBACK: 0}
    session.current_speaker = 1
    session._current_speaker_channel = Channel.MIC
    session._manual_override_pending = {
        Channel.MIC: False,
        Channel.LOOPBACK: False,
    }
    attributed = []
    session._events = SimpleNamespace(
        on_attribution=lambda *args: attributed.append(args),
        on_segment=lambda *args: None,
    )
    session.log = SimpleNamespace(add=lambda segment: None)
    session._label_channels = False

    session._handle_segment(
        TranscriptSegment(
            "other channel ended",
            Channel.LOOPBACK,
            0.0,
            1.0,
            attribution="unknown",
        ),
        0.1,
    )

    assert session.active[Channel.LOOPBACK] is None
    assert session.current_speaker == 1
    assert attributed[-1][:3] == (None, Channel.LOOPBACK, "unknown")


def test_naming_a_guest_identifies_them_and_clears_the_backfill_queue():
    session = _rename_session([Speaker("Guest 1", hotkey_slot=0)], guest_indices=[0])
    store = FakeStore()
    session._options = SimpleNamespace(speaker_store=store)
    persisted = []
    session._speaker_resolver = SimpleNamespace(
        persist_guest=lambda index, sid: persisted.append((index, sid))
    )

    assert session.rename_speaker(0, "Sarah") is None
    assert session.roster[0].name == "Sarah"
    assert store.created == ["Sarah"]
    assert session.roster[0].speaker_id == "sp-sarah"
    assert persisted == [(0, "sp-sarah")]
    assert session.guest_indices == []


def test_naming_a_guest_an_existing_person_links_rather_than_duplicating():
    session = _rename_session([Speaker("Guest 1", hotkey_slot=0)], guest_indices=[0])
    store = FakeStore([SimpleNamespace(speaker_id="sp-priya", name="Priya")])
    session._options = SimpleNamespace(speaker_store=store)
    session._speaker_resolver = SimpleNamespace(persist_guest=lambda index, sid: None)

    assert session.rename_speaker(0, "priya") is None
    assert store.created == []
    assert session.roster[0].speaker_id == "sp-priya"
    assert session.guest_indices == []


def test_an_explicit_identity_wins_over_the_typed_name():
    session = _rename_session([Speaker("Guest 1", hotkey_slot=0)], guest_indices=[0])
    store = FakeStore()
    session._options = SimpleNamespace(speaker_store=store)
    session._speaker_resolver = SimpleNamespace(persist_guest=lambda index, sid: None)

    assert session.rename_speaker(0, "Sarah", speaker_id="sp-chosen") is None
    assert store.created == []
    assert session.roster[0].speaker_id == "sp-chosen"


def test_an_unusable_voice_sample_does_not_cost_the_guest_their_name():
    session = _rename_session([Speaker("Guest 1", hotkey_slot=0)], guest_indices=[0])
    session._options = SimpleNamespace(speaker_store=FakeStore())

    def explode(index, sid):
        raise ValueError("voice samples require at least one second of speech")

    session._speaker_resolver = SimpleNamespace(persist_guest=explode)

    assert session.rename_speaker(0, "Sarah") is None
    assert session.roster[0].name == "Sarah"
    assert session.guest_indices == []


def test_guest_numbering_survives_naming_an_earlier_guest():
    session = bare_session()
    session.roster = []
    session.guest_indices = []
    session._guests_created = 0
    session._attributor = SimpleNamespace(add=lambda s: len(session.roster))

    session._create_guest(hotkey_slot=0)
    session.guest_indices.remove(0)
    session._create_guest(hotkey_slot=1)

    assert [speaker.name for speaker in session.roster] == ["Guest 1", "Guest 2"]


def _reset_session(roster, resolver=None):
    session = bare_session()
    session.roster = list(roster)
    session.profile_learning = None
    session.current_speaker = 0
    session._current_speaker_channel = Channel.MIC
    session.active = {Channel.MIC: 0, Channel.LOOPBACK: 0}
    session._speaker_resolver = resolver
    session._pipeline = SimpleNamespace(
        reset_speaker_tracking=lambda index=None: session.tracking_resets.append(index)
    )
    session.tracking_resets = []
    return session


def test_resetting_a_profile_clears_it_and_the_live_tracking_state():
    reset = []
    session = _reset_session(
        [Speaker("Sarah", speaker_id="sp-1", hotkey_slot=0)],
        resolver=SimpleNamespace(reset_profile=reset.append),
    )

    assert session.reset_speaker_profile(0) is None

    assert reset == [0]
    assert session.tracking_resets == [None]
    assert session.current_speaker is None
    assert session._current_speaker_channel is None
    assert session.active == {Channel.MIC: None, Channel.LOOPBACK: None}


def test_resetting_a_profile_validates_the_target():
    session = _reset_session(
        [Speaker("Sarah", hotkey_slot=0), Speaker("Gone", hotkey_slot=1, active=False)],
        resolver=SimpleNamespace(reset_profile=lambda index: None),
    )

    assert session.reset_speaker_profile(9) == "speaker not found"
    assert session.reset_speaker_profile(1) == "speaker already removed"


def test_resetting_a_profile_waits_for_an_in_flight_sample():
    session = _reset_session(
        [Speaker("Sarah", hotkey_slot=0)],
        resolver=SimpleNamespace(reset_profile=lambda index: None),
    )
    session.profile_learning = collecting(0)

    assert session.reset_speaker_profile(0) == (
        "a voice sample is being captured for this speaker"
    )


def test_resetting_a_profile_needs_speaker_recognition():
    session = _reset_session([Speaker("Sarah", hotkey_slot=0)], resolver=None)
    assert session.reset_speaker_profile(0) == "speaker recognition is unavailable"


def _backfill_session(roster, store, unknowns):
    session = bare_session()
    session.roster = list(roster)
    session._options = SimpleNamespace(speaker_store=store)
    session._speaker_resolver = object()
    session._unknown_turns = dict(unknowns)
    session.relabelled = []
    session.log = SimpleNamespace(
        relabel=lambda line_id, name: (
            session.relabelled.append((line_id, name)) or True
        )
    )
    session._events = SimpleNamespace(
        on_line_relabelled=lambda line_id, name, index, score: None
    )
    return session


class VectorStore:
    """Stands in for SpeakerStore's matching surface."""

    def __init__(self, vectors):
        self.vectors = vectors

    def profile_vector(self, speaker_id, source):
        embedding = self.vectors.get(speaker_id)
        if embedding is None:
            return None
        return SimpleNamespace(speaker_id=speaker_id, embedding=embedding)

    def match_vectors(self, speaker_ids, source):
        return tuple(
            self.profile_vector(speaker_id, source)
            for speaker_id in speaker_ids
            if speaker_id in self.vectors
        )


def test_an_unknown_line_is_named_once_the_profile_explains_it():
    store = VectorStore({"sp-sarah": np.array([1.0, 0.0], dtype=np.float32)})
    session = _backfill_session(
        [Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=0)],
        store,
        {7: UnknownTurn(Channel.MIC, np.array([1.0, 0.0], dtype=np.float32), 2.0)},
    )

    session._rescore_unknown_turns(0)

    assert session.relabelled == [(7, "Sarah")]
    assert session._unknown_turns == {}


def test_a_near_miss_is_left_unknown_rather_than_guessed():
    weak = np.array([0.65, math.sqrt(1 - 0.65**2)], dtype=np.float32)
    store = VectorStore({"sp-sarah": np.array([1.0, 0.0], dtype=np.float32)})
    session = _backfill_session(
        [Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=0)],
        store,
        {7: UnknownTurn(Channel.MIC, weak, 2.0)},
    )

    session._rescore_unknown_turns(0)

    assert session.relabelled == []
    assert 7 in session._unknown_turns


def test_a_line_two_people_both_match_stays_unknown():
    store = VectorStore(
        {
            "sp-sarah": np.array([1.0, 0.0], dtype=np.float32),
            "sp-alex": np.array([0.99, 0.141], dtype=np.float32),
        }
    )
    session = _backfill_session(
        [
            Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=0),
            Speaker("Alex", speaker_id="sp-alex", hotkey_slot=1),
        ],
        store,
        {7: UnknownTurn(Channel.MIC, np.array([1.0, 0.0], dtype=np.float32), 2.0)},
    )

    session._rescore_unknown_turns(0)

    assert session.relabelled == []


def test_only_saved_samples_trigger_a_rescore():
    session = bare_session()
    rescored = []
    session._rescore_unknown_turns = rescored.append
    session.profile_learning = None
    session._events = SimpleNamespace(on_profile_learning=lambda update: None)

    session._handle_profile_learning(
        SimpleNamespace(phase="collecting", speaker_index=2, to_dict=dict)
    )
    assert rescored == []

    session._handle_profile_learning(
        SimpleNamespace(phase="saved", speaker_index=2, to_dict=dict)
    )
    assert rescored == [2]


def test_the_unknown_turn_memory_is_bounded():
    session = bare_session()
    session._unknown_turns = {}
    for line_id in range(MEMORY_LIMIT + 25):
        session._remember_unknown(
            line_id, Channel.MIC, np.array([1.0, 0.0], dtype=np.float32), 2.0
        )

    assert len(session._unknown_turns) == MEMORY_LIMIT
    assert 0 not in session._unknown_turns
    assert MEMORY_LIMIT + 24 in session._unknown_turns


def test_assigning_a_line_by_hand_validates_and_settles_it():
    session = bare_session()
    session.roster = [Speaker("Sarah", hotkey_slot=0), Speaker("Gone", hotkey_slot=1, active=False)]
    session._unknown_turns = {
        4: UnknownTurn(Channel.MIC, np.array([1.0, 0.0], dtype=np.float32), 2.0)
    }
    relabelled = []
    session.log = SimpleNamespace(
        relabel=lambda line_id, name: (relabelled.append((line_id, name)) or True)
    )

    assert session.assign_line(4, 9) == "speaker not found"
    assert session.assign_line(4, 1) == "speaker already removed"
    assert session.assign_line(4, 0) is None

    assert relabelled == [(4, "Sarah")]
    assert session._unknown_turns == {}


class LearningStore(VectorStore):
    def __init__(self, vectors, speakers=()):
        super().__init__(vectors)
        self.samples = []
        self.speakers = list(speakers)
        self.created = []

    def add_sample_row(self, speaker_id, embedding, source, speech_seconds, quality):
        if speech_seconds < 1.0:
            raise ValueError("voice samples require at least one second of speech")
        self.samples.append((speaker_id, source, speech_seconds, quality))
        self.vectors[speaker_id] = np.array(embedding, dtype=np.float32)
        return len(self.samples)

    def find_by_name(self, name):
        return next(
            (item for item in self.speakers if item.name.casefold() == name.casefold()),
            None,
        )

    def create_speaker(self, name):
        self.created.append(name)
        profile = SimpleNamespace(speaker_id=f"sp-{name.lower()}", name=name)
        self.speakers.append(profile)
        return profile


def _learning_session(roster, store, unknowns):
    session = _backfill_session(roster, store, unknowns)
    session.log.has_line = lambda line_id: True
    session._attributor = SimpleNamespace(add=lambda speaker: len(session.roster))
    return session


def unit(x, y):
    return np.array([x, y], dtype=np.float32)


def test_assigning_a_line_by_hand_teaches_the_profile_and_names_its_siblings():
    store = LearningStore({})
    session = _learning_session(
        [Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=0)],
        store,
        {4: UnknownTurn(Channel.MIC, unit(1.0, 0.0), 2.0), 5: UnknownTurn(Channel.MIC, unit(1.0, 0.0), 1.5)},
    )

    assert session.assign_line(4, 0) is None

    assert store.samples == [("sp-sarah", Channel.MIC, 2.0, 1.0)]
    assert session.relabelled == [(4, "Sarah"), (5, "Sarah")]
    assert session._unknown_turns == {}


def test_a_turn_too_short_to_be_a_sample_is_still_settled():
    store = LearningStore({})
    session = _learning_session(
        [Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=0)],
        store,
        {4: UnknownTurn(Channel.MIC, unit(1.0, 0.0), 0.4)},
    )

    assert session.assign_line(4, 0) is None
    assert store.samples == []
    assert session.relabelled == [(4, "Sarah")]


def test_putting_a_line_back_to_unknown_teaches_nothing():
    store = LearningStore({})
    session = _learning_session(
        [Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=0)],
        store,
        {4: UnknownTurn(Channel.MIC, unit(1.0, 0.0), 2.0)},
    )

    assert session.assign_line(4, None) is None
    assert store.samples == []


def test_assigning_a_line_to_a_new_name_saves_the_person_without_switching():
    store = LearningStore({})
    session = _learning_session(
        [Speaker("Alex", speaker_id="sp-alex", hotkey_slot=0)],
        store,
        {4: UnknownTurn(Channel.MIC, unit(1.0, 0.0), 2.0)},
    )
    session.current_speaker = 0

    index, error = session.assign_line_to_name(4, "  Sarah ")

    assert (index, error) == (1, None)
    assert store.created == ["Sarah"]
    assert session.roster[1] == Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=1)
    assert session.current_speaker == 0
    assert session.relabelled == [(4, "Sarah")]
    assert store.samples == [("sp-sarah", Channel.MIC, 2.0, 1.0)]


def test_assigning_a_line_to_a_name_already_on_the_roster_reuses_them():
    store = LearningStore({})
    session = _learning_session(
        [Speaker("Sarah", speaker_id="sp-sarah", hotkey_slot=0)],
        store,
        {4: UnknownTurn(Channel.MIC, unit(1.0, 0.0), 2.0)},
    )

    assert session.assign_line_to_name(4, "sarah") == (0, None)
    assert len(session.roster) == 1
    assert store.created == []


def test_assigning_a_line_to_a_library_person_links_rather_than_duplicating():
    store = LearningStore({}, [SimpleNamespace(speaker_id="sp-priya", name="Priya")])
    session = _learning_session(
        [], store, {4: UnknownTurn(Channel.MIC, unit(1.0, 0.0), 2.0)}
    )

    assert session.assign_line_to_name(4, "priya") == (0, None)
    assert store.created == []
    assert session.roster[0].speaker_id == "sp-priya"


def test_assigning_a_missing_line_to_a_name_adds_nobody():
    store = LearningStore({})
    session = _learning_session([], store, {})
    session.log.has_line = lambda line_id: False

    assert session.assign_line_to_name(9, "Sarah") == (None, "line not found")
    assert session.assign_line_to_name(9, "   ") == (None, "a name is required")
    assert session.roster == []


def test_adding_a_new_name_to_the_roster_gives_them_a_saved_identity():
    session = bare_session()
    store = FakeStore()
    session._options = SimpleNamespace(speaker_store=store)
    session._attributor = SimpleNamespace(add=lambda speaker: len(session.roster))

    index = session.add_speaker("Jordan")

    assert store.created == ["Jordan"]
    assert session.roster[index].speaker_id == "sp-jordan"


def test_naming_a_guest_rescores_the_unknown_lines_their_samples_explain():
    session = _rename_session([Speaker("Guest 1", hotkey_slot=0)], guest_indices=[0])
    session._options = SimpleNamespace(speaker_store=FakeStore())
    session._speaker_resolver = SimpleNamespace(persist_guest=lambda index, sid: None)
    rescored = []
    session._rescore_unknown_turns = rescored.append

    assert session.rename_speaker(0, "Sarah") is None
    assert rescored == [0]


def test_a_line_can_be_put_back_to_unknown():
    session = bare_session()
    session.roster = [Speaker("Sarah", hotkey_slot=0)]
    session._unknown_turns = {}
    relabelled = []
    session.log = SimpleNamespace(
        relabel=lambda line_id, name: (relabelled.append((line_id, name)) or True)
    )

    assert session.assign_line(4, None) is None
    assert relabelled == [(4, "Unknown")]


def test_a_save_that_failed_is_tried_again_without_cleaning_up_twice(tmp_path, monkeypatch):
    log = MeetingLog(label_channels=False)
    for start, text in enumerate(["um", "helo", "there"]):
        log.add(TranscriptSegment(text, Channel.MIC, float(start), start + 1.0))
    session = bare_session()
    session.log = log
    session._saved = False
    session._cleanup = SimpleNamespace(results=lambda: {0: None, 1: "hello"})
    session._started_at = datetime(2026, 7, 9, 14, 30)
    session._options = SimpleNamespace(
        save_file=True, out_dir=tmp_path, meeting_name="meeting"
    )

    def refuse(descriptor):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("oat_notes.output.os.fsync", refuse)
        with pytest.raises(OSError):
            session.save()

    saved = session.save()
    assert saved.read_text(encoding="utf-8") == "[00:00:01] hello\n[00:00:02] there\n"
    assert session.save() is None


def test_the_raw_line_is_shown_before_cleanup_sees_it():
    session = bare_session()
    order = []
    session._manual_override_pending = {}
    session._label_channels = False
    session.log = MeetingLog(label_channels=False)
    session._events = SimpleNamespace(on_segment=lambda *args: order.append("shown"))
    session._cleanup = SimpleNamespace(submit=lambda *args: order.append("cleanup"))

    session._handle_segment(TranscriptSegment("um hi", Channel.MIC, 0.0, 1.0), 0.1)

    assert order == ["shown", "cleanup"]


def test_meeting_hotwords_are_the_vocabulary_and_the_named_people_present():
    session = bare_session()
    session._vocabulary = (("pree ya", "Priya Raman"),)
    session.roster = [
        Speaker("Mason"),
        Speaker("Guest 1"),
        Speaker("Gone", active=False),
        Speaker("Priya Raman"),
    ]
    session.guest_indices = [1]
    assert session._hints().hotwords == "Mason, Priya Raman"


def test_meeting_hotwords_are_capped_at_whole_entries():
    session = bare_session()
    session._vocabulary = tuple((f"h{i}", f"Productname{i:03d}") for i in range(100))
    session.roster, session.guest_indices = [], []
    hotwords = session._hints().hotwords
    assert len(hotwords) <= 400
    assert hotwords.endswith(("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"))
    assert all(len(word) == len("Productname000") for word in hotwords.split(", "))


def test_vocabulary_substitutions_reach_the_saved_meeting_line():
    session = bare_session()
    session._vocabulary = (("pree ya", "Priya"),)
    session._manual_override_pending = {}
    session._cleanup = None
    session._label_channels = False
    session._unknown_turns = {}
    session.log = MeetingLog(label_channels=False)
    heard = []
    session._events = SessionEvents(
        on_segment=lambda segment, *rest: heard.append(segment.text)
    )
    session._handle_segment(
        TranscriptSegment("ask pree ya", Channel.MIC, 0.0, 1.0, turn_end=False), 0.0
    )
    assert heard == ["ask Priya"]


def test_the_pipeline_hands_meeting_hints_to_the_transcriber():
    seen = []

    class Listening(Transcriber):
        def transcribe(self, chunk, hints=NO_HINTS):
            seen.append(hints.hotwords)
            return TranscriptSegment("ok", chunk.channel, chunk.start, chunk.end)

    pipeline = Pipeline(
        Config(),
        SessionClock(),
        Listening(),
        lambda *_: None,
        vad_factory=lambda: SimpleNamespace(
            window_samples=512, speech_probability=lambda window: 1.0
        ),
        hints=lambda: TranscriptionHints(hotwords="Priya"),
    )
    pipeline.start()
    pipeline.frame_queue.put((Channel.MIC, 0.0, np.zeros(512 * 20, dtype=np.float32)))
    pipeline.finish()
    assert seen == ["Priya"]


@pytest.mark.parametrize(
    "said", ["Um.", "um um", "Um, um."]
)
def test_a_line_the_vocabulary_empties_is_not_written(said):
    session = bare_session()
    session._vocabulary = (("um", ""),)
    session._manual_override_pending = {}
    session._label_channels = False
    session.log = MeetingLog(label_channels=False)
    heard = []
    session._events = SimpleNamespace(
        on_segment=lambda *line: heard.append(line),
        on_attribution=lambda *args: None,
    )

    session._handle_segment(TranscriptSegment(said, Channel.MIC, 0.0, 1.0), 0.0)

    assert heard == []
    assert session.log.add(TranscriptSegment("next", Channel.MIC, 1.0, 2.0)) == 0


@pytest.mark.parametrize("slot, pages", [(4, []), (9, [1])])
def test_showing_a_members_bank_pages_only_when_they_are_off_it(slot, pages):
    session = bare_session()
    session.roster = [Speaker("Zed", hotkey_slot=slot)]
    seen = []
    session._events.on_hotkey_bank = seen.append

    session.show_bank_of(0)

    assert seen == pages
