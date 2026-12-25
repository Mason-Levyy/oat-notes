"""The right name on the right line: hotkey presses, weak and removed
candidates, corrections, and what happens around recording a voice."""

import sys
import threading
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from oat_notes.attribution import Speaker
from oat_notes.pipeline import Pipeline
from oat_notes.roster import next_free_slot
from oat_notes.session import Session, SessionEvents, SessionOptions
from oat_notes.speaker_id import SpeakerEmbeddingEngine, SpeakerResolver
from oat_notes.speaker_store import SpeakerStore
from oat_notes.types import AudioChunk, Channel, TranscriptSegment
from oat_notes.webapp import bootstrap, library
from oat_notes.webapp.requests import ApiError
from oat_notes.webapp.state import AppState
from test_enrollment import make_recorder, run_without_hardware, silence, speech
from test_pipeline import (
    CONFIG,
    WINDOW,
    EnergyFakeVad,
    FakeTranscriber,
    make_pipeline,
)
from test_server import FakeRecorder, start_meeting_with_fake_session
from test_session import bare_session

BOTH = (Channel.MIC, Channel.LOOPBACK)


def vec(*values):
    return np.array(values, dtype=np.float32)


def turn(channel=Channel.MIC):
    return AudioChunk(
        np.full(32_000, 0.2, dtype=np.float32), channel, 0.0, 2.0, speech_seconds=2.0
    )


class Engine(SpeakerEmbeddingEngine):
    def embed(self, samples, sample_rate):
        return vec(1.0, 0.0)


def enrolled(tmp_path, **people):
    store = SpeakerStore(tmp_path / "speakers.db")
    roster = []
    for name, embedding in people.items():
        profile = store.create_speaker(name)
        if embedding is not None:
            store.add_sample(profile.speaker_id, vec(*embedding), Channel.MIC, 10.0, 1.0)
        roster.append(Speaker(name, speaker_id=profile.speaker_id))
    return store, roster


def say(pipeline, channel, at):
    pipeline.frame_queue.put((channel, at, speech(20)))
    pipeline.frame_queue.put(
        (channel, at + 20 * WINDOW / CONFIG.sample_rate, silence(16))
    )


def manual_indices(pipeline):
    pipeline.frame_queue.put(None)
    pipeline._run_chunker()
    found = []
    while (item := pipeline._chunk_queue.get()) is not None:
        found.append((item.channel, item.manual_speaker_index))
    return found


def releasing_pipeline():
    pipeline, _ = make_pipeline(BOTH)
    released = []
    pipeline._manual_release_sink = released.append
    return pipeline, released


def test_a_press_is_taken_by_one_source_only():
    pipeline, released = releasing_pipeline()
    for channel in BOTH:
        pipeline.manual_override(channel, 1, 0.0)
    say(pipeline, Channel.LOOPBACK, 0.5)
    say(pipeline, Channel.MIC, 2.0)

    assert manual_indices(pipeline) == [(Channel.LOOPBACK, 1), (Channel.MIC, None)]
    assert released == [Channel.MIC]


def test_a_source_armed_after_the_press_was_taken_stays_disarmed():
    pipeline, released = releasing_pipeline()
    pipeline.manual_override(Channel.MIC, 1, 0.0)
    say(pipeline, Channel.MIC, 0.5)
    pipeline.manual_override(Channel.LOOPBACK, 1, 0.0)
    say(pipeline, Channel.LOOPBACK, 2.0)

    assert manual_indices(pipeline) == [(Channel.MIC, 1), (Channel.LOOPBACK, None)]
    assert released == [Channel.LOOPBACK]


def test_an_unused_press_expires():
    pipeline, released = releasing_pipeline()
    for channel in BOTH:
        pipeline.manual_override(channel, 1, 0.0)
    pipeline.frame_queue.put((Channel.MIC, 9.0, silence(2)))
    pipeline.frame_queue.put((Channel.MIC, 599.9, silence(2)))
    say(pipeline, Channel.MIC, 600.0)

    assert manual_indices(pipeline) == [(Channel.MIC, None)]
    assert set(released) == set(BOTH)


def test_a_turn_that_starts_in_time_keeps_a_press_even_if_it_runs_long():
    pipeline, released = releasing_pipeline()
    pipeline.manual_override(Channel.MIC, 1, 0.0)
    pipeline.frame_queue.put((Channel.MIC, 7.5, speech(20)))
    pipeline.frame_queue.put((Channel.MIC, 8.2, speech(20)))

    assert manual_indices(pipeline) == [(Channel.MIC, 1)]
    assert released == []


def test_releasing_a_source_lets_live_tracking_speak_for_it_again():
    session = bare_session()
    session._manual_override_pending = dict.fromkeys(BOTH, True)

    session._release_manual_override(Channel.MIC)

    assert session._manual_override_pending == {Channel.MIC: False, Channel.LOOPBACK: True}


@pytest.mark.parametrize(
    ("people", "heard"),
    [
        ({"Alice": (1.0, 0.0), "Carol": None}, (0.5, 0.866)),
        ({"Alice": (1.0, 0.0, 0.0), "Bob": (0.0, 1.0, 0.0)}, (0.50, 0.47, 0.727)),
    ],
    ids=["one candidate", "thin margin"],
)
def test_a_weak_match_is_not_guessed(tmp_path, people, heard):
    store, roster = enrolled(tmp_path, **people)
    resolver = SpeakerResolver(roster, store, Engine(), 16_000)

    assert resolver.resolve(turn(), vec(*heard)).source == "unknown"


def test_a_removed_person_neither_matches_nor_eats_the_margin(tmp_path):
    store, roster = enrolled(tmp_path, Gone=(1.0, 0.0), Here=(0.98, 0.2), Other=(0.0, 1.0))
    roster[0] = Speaker("Gone", speaker_id=roster[0].speaker_id, active=False)
    resolver = SpeakerResolver(roster, store, Engine(), 16_000)

    decision = resolver.resolve(turn(), vec(1.0, 0.0))

    assert (decision.name, decision.source) == ("Here", "auto")


def test_a_scrap_of_audio_on_one_source_does_not_override_a_good_profile(tmp_path):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0, 0.0), Bob=(0.0, 1.0, 0.0))
    store.add_sample(roster[0].speaker_id, vec(0.0, 0.0, 1.0), Channel.LOOPBACK, 1.1, 1.0)
    resolver = SpeakerResolver(roster, store, Engine(), 16_000)

    decision = resolver.resolve(turn(Channel.LOOPBACK), vec(1.0, 0.0, 0.0))

    assert (decision.name, decision.source) == ("Alice", "auto")


def test_a_lone_roster_name_is_not_put_on_the_far_side_of_a_call(tmp_path):
    store, roster = enrolled(tmp_path, Mason=(1.0, 0.0))
    resolver = SpeakerResolver(roster, store, Engine(), 16_000, channels=BOTH)

    assert resolver.resolve(turn(Channel.MIC), None).source == "single"
    assert resolver.wants_embedding(turn(Channel.LOOPBACK)) is True
    assert resolver.resolve(turn(Channel.LOOPBACK), vec(0.0, 1.0)).name == "Unknown"


def test_live_tracking_waits_for_a_ready_profile_and_notices_one(tmp_path):
    store, roster = enrolled(tmp_path, Alice=None, Bob=None)
    resolver = SpeakerResolver(roster, store, Engine(), 16_000)
    assert resolver.wants_tracking(turn()) is False

    store.add_sample(roster[0].speaker_id, vec(1.0, 0.0), Channel.MIC, 5.0, 1.0)
    assert resolver.wants_tracking(turn()) is True

    store.reset_profile(roster[0].speaker_id)
    assert resolver.wants_tracking(turn()) is False


def correcting_session(store, roster):
    session = bare_session()
    session.roster = roster
    session._options = SimpleNamespace(speaker_store=store)
    session._speaker_resolver = object()
    session._manual_override_pending = dict.fromkeys(BOTH, False)
    session.active = dict.fromkeys(BOTH)
    session.current_speaker = None
    session._current_speaker_channel = None
    session._label_channels = False
    session.log = SimpleNamespace(add=lambda segment: 4, relabel=lambda line_id, name: True)
    session._events = SimpleNamespace(
        on_segment=lambda *args: None,
        on_attribution=lambda *args: None,
        on_line_relabelled=lambda *args: None,
    )
    return session


def test_a_wrongly_named_line_can_be_corrected_and_corrected_again(tmp_path):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0), Bob=(0.0, 1.0), Cy=None)
    session = correcting_session(store, roster)
    session._handle_segment(
        TranscriptSegment(
            "words", Channel.MIC, 0.0, 2.0, speaker="Alice", speaker_index=0,
            attribution="auto",
        ),
        0.1,
        vec(0.6, 0.8),
    )

    def seconds():
        return [store.profile(person.speaker_id).enrollment_seconds for person in roster]

    session.assign_line(4, 1)
    assert seconds() == [10.0, 12.0, 0.0]
    session.assign_line(4, 1)
    assert seconds() == [10.0, 12.0, 0.0]
    session.assign_line(4, 2)
    assert seconds() == [10.0, 10.0, 2.0]
    session.assign_line(4, None)
    assert seconds() == [10.0, 10.0, 0.0]


class BrokenEngine(SpeakerEmbeddingEngine):
    def embed(self, samples, sample_rate):
        raise RuntimeError("boom")


def test_an_enrollment_error_stops_the_microphone(tmp_path):
    store, roster = enrolled(tmp_path, Alice=None)
    events = []
    recorder = make_recorder(
        store, roster[0].speaker_id, events.append, 10.0, engine=BrokenEngine()
    )
    stopped = []
    recorder._capture = SimpleNamespace(stop=lambda: stopped.append(True))
    thread = run_without_hardware(recorder)

    recorder.frame_queue.put((Channel.MIC, 0.0, speech(50)))
    recorder.frame_queue.put((Channel.MIC, 1.6, silence(16)))
    thread.join(timeout=3.0)

    assert not thread.is_alive()
    assert stopped == [True]
    assert [event.phase for event in events] == ["listening", "error"]


def test_a_microphone_that_will_not_open_releases_the_audio_host(tmp_path, monkeypatch):
    terminated = []
    host = SimpleNamespace(terminate=lambda: terminated.append(True))

    def refuse(*args, **kwargs):
        raise OSError("no device")

    monkeypatch.setitem(sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=lambda: host))
    monkeypatch.setattr("oat_notes.enrollment.AudioCapture", refuse)
    store, roster = enrolled(tmp_path, Alice=None)
    recorder = make_recorder(store, roster[0].speaker_id, lambda event: None, 8.0)

    with pytest.raises(OSError):
        recorder.start()
    assert terminated == [True]


def recording_state(tmp_path, monkeypatch, recorder_type):
    monkeypatch.setattr("oat_notes.enrollment.VoiceEnrollmentRecorder", recorder_type)
    store, roster = enrolled(tmp_path, Alice=None)
    state = AppState(
        CONFIG, transcriber=None, speaker_store=store, embedding_engine=object()
    )
    return state, roster[0].speaker_id


def test_a_recording_that_fails_to_start_can_be_tried_again(tmp_path, monkeypatch):
    class Refusing(FakeRecorder):
        def start(self):
            raise OSError("no device")

    state, speaker_id = recording_state(tmp_path, monkeypatch, Refusing)

    for _ in range(2):
        with pytest.raises(ApiError, match="could not open the microphone"):
            library.start_voice_recording(state, {"id": speaker_id})
    assert state.enrollment is None


@pytest.mark.parametrize("operation", [library.delete_speaker, library.reset_speaker])
def test_the_person_being_recorded_cannot_be_removed(tmp_path, monkeypatch, operation):
    state, speaker_id = recording_state(tmp_path, monkeypatch, FakeRecorder)
    library.start_voice_recording(state, {"id": speaker_id})

    with pytest.raises(ApiError, match="stop the voice recording"):
        operation(state, {"id": speaker_id})
    assert state.speaker_store.find(speaker_id) is not None


def test_a_meeting_with_a_roster_waits_for_the_speaker_model(tmp_path):
    state = AppState(
        CONFIG, transcriber=object(), speaker_store=SpeakerStore(tmp_path / "s.db")
    )
    with pytest.raises(ApiError, match="speaker recognition is still loading"):
        bootstrap.meeting.start_session(state, {"speakers": [{"name": "Alice"}]})
    assert state.session is None


def test_a_failed_speaker_model_does_not_block_meetings(monkeypatch, tmp_path):
    state = AppState(
        CONFIG, transcriber=object(), speaker_store=SpeakerStore(tmp_path / "s.db")
    )
    state.speaker_model_failed(RuntimeError("missing"))
    state.dictation = SimpleNamespace(rescan_audio_devices=lambda: True, rescans=0)
    state.dictation_status = dict
    start_meeting_with_fake_session(state, monkeypatch)
    assert state.session is not None


def test_the_speaker_model_loads_before_the_large_models(monkeypatch):
    order = []
    monkeypatch.setattr(bootstrap, "_load_speaker_model", lambda state: order.append("speaker"))
    monkeypatch.setattr(bootstrap, "load_transcriber", lambda *a: order.append("whisper"))
    monkeypatch.setattr(bootstrap, "_load_cleaner", lambda *a: order.append("cleanup"))

    bootstrap.initialize_models(threading.Event(), CONFIG)

    assert order == ["speaker", "whisper", "cleanup"]


SECONDS_PER_WINDOW = WINDOW / CONFIG.sample_rate


def talk(pipeline, channel, at, windows):
    pipeline.frame_queue.put((channel, at, speech(windows)))


def hush(pipeline, channel, at):
    pipeline.frame_queue.put((channel, at, silence(16)))


def press(pipeline, speaker_index, at):
    for channel in BOTH:
        pipeline.manual_override(channel, speaker_index, at)


def named(pipeline):
    return [item for item in manual_indices(pipeline) if item[1] is not None]


def test_a_backchannel_does_not_steal_the_press_from_whoever_spoke_first():
    pipeline, released = releasing_pipeline()
    press(pipeline, 1, 0.0)
    talk(pipeline, Channel.LOOPBACK, 0.5, 20)
    talk(pipeline, Channel.MIC, 0.8, 12)
    hush(pipeline, Channel.MIC, 0.8 + 12 * SECONDS_PER_WINDOW)
    talk(pipeline, Channel.LOOPBACK, 0.5 + 20 * SECONDS_PER_WINDOW, 60)
    hush(pipeline, Channel.LOOPBACK, 0.5 + 80 * SECONDS_PER_WINDOW)

    assert manual_indices(pipeline) == [(Channel.MIC, None), (Channel.LOOPBACK, 1)]
    assert released == [Channel.MIC]


@pytest.mark.parametrize("stops_first", BOTH)
def test_of_two_sources_mid_turn_at_a_press_the_far_side_takes_it(stops_first):
    pipeline, _ = releasing_pipeline()
    carries_on = next(channel for channel in BOTH if channel != stops_first)
    for channel in BOTH:
        talk(pipeline, channel, 0.0, 30)
    press(pipeline, 1, 30 * SECONDS_PER_WINDOW)
    resumed = 30 * SECONDS_PER_WINDOW
    for channel in BOTH:
        talk(pipeline, channel, resumed, 10)
    hush(pipeline, stops_first, resumed + 10 * SECONDS_PER_WINDOW)
    talk(pipeline, carries_on, resumed + 10 * SECONDS_PER_WINDOW, 60)
    hush(pipeline, carries_on, resumed + 70 * SECONDS_PER_WINDOW)

    assert named(pipeline) == [(Channel.LOOPBACK, 1)]


def test_a_source_mid_turn_at_a_press_keeps_it_from_one_that_starts_later():
    pipeline, _ = releasing_pipeline()
    talk(pipeline, Channel.MIC, 0.0, 30)
    press(pipeline, 1, 30 * SECONDS_PER_WINDOW)
    talk(pipeline, Channel.MIC, 30 * SECONDS_PER_WINDOW, 20)
    talk(pipeline, Channel.LOOPBACK, 1.2, 12)
    hush(pipeline, Channel.LOOPBACK, 1.2 + 12 * SECONDS_PER_WINDOW)
    talk(pipeline, Channel.MIC, 50 * SECONDS_PER_WINDOW, 40)
    hush(pipeline, Channel.MIC, 90 * SECONDS_PER_WINDOW)

    assert named(pipeline) == [(Channel.MIC, 1)]


def test_claiming_an_older_press_leaves_a_newer_one_armed():
    pipeline, _ = releasing_pipeline()
    press(pipeline, 0, 0.0)
    talk(pipeline, Channel.LOOPBACK, 0.5, 40)
    press(pipeline, 1, 2.0)
    say(pipeline, Channel.MIC, 5.0)

    assert named(pipeline) == [(Channel.LOOPBACK, 0), (Channel.MIC, 1)]


def test_a_removed_person_is_dropped_from_a_waiting_press():
    pipeline, released = releasing_pipeline()
    press(pipeline, 1, 0.0)
    pipeline.forget_speaker(1)
    say(pipeline, Channel.MIC, 0.5)

    assert named(pipeline) == []
    assert set(released) == set(BOTH)


def test_the_last_sliver_of_a_turn_does_not_spend_the_press():
    pipeline, _ = releasing_pipeline()
    talk(pipeline, Channel.LOOPBACK, 0.0, 60)
    press(pipeline, 1, 60 * SECONDS_PER_WINDOW)
    talk(pipeline, Channel.LOOPBACK, 60 * SECONDS_PER_WINDOW, 2)
    hush(pipeline, Channel.LOOPBACK, 62 * SECONDS_PER_WINDOW)
    say(pipeline, Channel.MIC, 3.0)

    assert named(pipeline) == [(Channel.MIC, 1)]


def test_someone_who_stopped_just_before_the_press_is_not_mid_turn():
    pipeline, _ = releasing_pipeline()
    talk(pipeline, Channel.LOOPBACK, 0.0, 60)
    pipeline.frame_queue.put((Channel.LOOPBACK, 60 * SECONDS_PER_WINDOW, silence(6)))
    press(pipeline, 1, 66 * SECONDS_PER_WINDOW)
    w = SECONDS_PER_WINDOW
    talk(pipeline, Channel.MIC, 66 * w, 8)
    pipeline.frame_queue.put((Channel.LOOPBACK, 66 * w, silence(4)))
    talk(pipeline, Channel.LOOPBACK, 70 * w, 30)
    talk(pipeline, Channel.MIC, 74 * w, 30)
    hush(pipeline, Channel.MIC, 104 * w)
    hush(pipeline, Channel.LOOPBACK, 100 * w)

    assert named(pipeline) == [(Channel.MIC, 1)]


@pytest.mark.parametrize("windows_at_press", [3, 20], ids=["cough", "backchannel"])
def test_a_turn_that_ended_after_the_press_no_longer_counts_as_mid_turn(windows_at_press):
    pipeline, _ = releasing_pipeline()
    talk(pipeline, Channel.MIC, 0.0, windows_at_press)
    at = windows_at_press * SECONDS_PER_WINDOW
    press(pipeline, 1, at)
    hush(pipeline, Channel.MIC, at)
    talk(pipeline, Channel.LOOPBACK, 2.0, 30)
    talk(pipeline, Channel.MIC, 2.3, 60)
    hush(pipeline, Channel.LOOPBACK, 2.0 + 30 * SECONDS_PER_WINDOW)
    hush(pipeline, Channel.MIC, 2.3 + 60 * SECONDS_PER_WINDOW)

    assert named(pipeline) == [(Channel.LOOPBACK, 1)]


class HintedTranscriber(FakeTranscriber):
    def transcribe(self, chunk, hints=None):
        return super().transcribe(chunk)


class FakeCapture:
    dropped_blocks = 0

    def __init__(self, pa, device, channel, clock, config, frames):
        self.channel = channel

    def start(self):
        pass

    def stop(self):
        pass


def test_a_session_wires_presses_and_both_channels_through(tmp_path, monkeypatch):
    host = SimpleNamespace(
        get_device_info_by_index=lambda index: {"index": index}, terminate=lambda: None
    )
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", SimpleNamespace(PyAudio=lambda: host))
    monkeypatch.setattr("oat_notes.session.AudioCapture", FakeCapture)
    monkeypatch.setattr(
        "oat_notes.session.Pipeline", partial(Pipeline, vad_factory=EnergyFakeVad)
    )
    store, roster = enrolled(tmp_path, Bob=None)
    lines, heard = [], []
    session = Session(
        CONFIG,
        SessionOptions(
            speakers=tuple(roster),
            loopback_index=1,
            hotkeys=False,
            save_file=False,
            speaker_store=store,
            embedding_engine=Engine(),
        ),
        HintedTranscriber(),
        SessionEvents(
            on_segment=lambda segment, *rest: lines.append(
                (segment.channel, segment.speaker, segment.attribution)
            ),
            on_attribution=lambda index, channel, source, confidence: heard.append(
                (channel, source)
            ),
        ),
    )
    session.start()
    session.switch_speaker(0)
    say(session._pipeline, Channel.MIC, 0.5)
    say(session._pipeline, Channel.LOOPBACK, 2.0)
    session.stop()

    assert lines == [
        (Channel.MIC, "Bob", "manual"),
        (Channel.LOOPBACK, "Unknown", "unknown"),
    ]
    assert heard[-1] == (Channel.LOOPBACK, "unknown")


def merging_session(tmp_path):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0))
    session = correcting_session(store, roster)
    session.roster = [*roster, Speaker("Guest 1", hotkey_slot=1)]
    session.guest_indices = [1]
    session._attributor = SimpleNamespace(rename=lambda index, name: None)
    session._speaker_resolver = SpeakerResolver(session.roster, store, Engine(), 16_000)
    session._speaker_resolver.add_manual_sample(
        1,
        AudioChunk(
            np.full(48_000, 0.2, dtype=np.float32), Channel.MIC, 0.0, 3.0, speech_seconds=3.0
        ),
        vec(1.0, 0.0),
    )
    session.profile_learning = None
    renames = []
    session.log = SimpleNamespace(rename=renames.append)
    session.active = {Channel.MIC: 1, Channel.LOOPBACK: None}
    session.current_speaker = 1
    return store, session, renames


def test_naming_a_guest_after_someone_on_the_roster_merges_them(tmp_path):
    store, session, renames = merging_session(tmp_path)

    assert session.rename_speaker(1, "alice") is None

    assert [speaker.name for speaker in session.roster if speaker.active] == ["Alice"]
    assert renames == [{"Guest 1": "Alice"}]
    assert session.roster[1].name == "Alice"
    assert (session.current_speaker, session.active[Channel.MIC]) == (0, 0)
    assert session.guest_indices == []
    assert store.profile(session.roster[0].speaker_id).enrollment_seconds == 13.0


def test_merging_a_guest_keeps_their_press_and_queued_lines(tmp_path):
    _, session, _ = merging_session(tmp_path)
    pipeline, _ = releasing_pipeline()
    pipeline._speaker_resolver = session._speaker_resolver
    session._pipeline = pipeline
    press(pipeline, 1, 0.0)
    say(pipeline, Channel.LOOPBACK, 0.5)
    pipeline.frame_queue.put(None)
    pipeline._run_chunker()
    queued = pipeline._chunk_queue.get()
    pipeline._chunk_queue.get()

    assert session.rename_speaker(1, "alice") is None
    segment, _ = pipeline._attribute(
        TranscriptSegment("words", queued.channel, queued.start, queued.end), queued, None
    )

    assert (segment.speaker, segment.speaker_index, segment.attribution) == (
        "Alice", 0, "manual",
    )


def test_a_removed_person_frees_their_hotkey_slot():
    roster = [Speaker("A", hotkey_slot=0, active=False), Speaker("B", hotkey_slot=1)]

    assert next_free_slot(roster, 0) == 0


def test_a_failed_second_model_leaves_one_lock_on_the_one_engine(tmp_path):
    store, roster = enrolled(tmp_path, Alice=None)
    engine = Engine()
    resolver = SpeakerResolver(roster, store, engine, 16_000, tracking_engine=engine)

    assert resolver._tracking_embed_lock is resolver._embed_lock


def test_live_tracking_honours_the_users_minimum_speech_setting(tmp_path):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0), Bob=(0.0, 1.0))
    resolver = SpeakerResolver(roster, store, Engine(), 16_000)
    short = AudioChunk(
        np.full(16_000, 0.2, dtype=np.float32), Channel.MIC, 0.0, 1.0, speech_seconds=0.6
    )

    assert resolver.wants_tracking(short) is True


def test_a_missing_saved_speaker_does_not_stop_the_others_matching(tmp_path):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0))

    found = store.match_vectors(["gone", roster[0].speaker_id], Channel.MIC)

    assert [vector.speaker_id for vector in found] == [roster[0].speaker_id]


def test_a_write_during_a_cache_fill_does_not_leave_a_stale_centroid(tmp_path):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0))
    speaker_id = roster[0].speaker_id
    read = store.profile_vector

    def reset_after_reading(*args):
        vector = read(*args)
        store.profile_vector = read
        store.reset_profile(speaker_id)
        return vector

    store.profile_vector = reset_after_reading
    store.match_vectors([speaker_id], Channel.MIC)

    assert store.match_vectors([speaker_id], Channel.MIC) == ()


def test_a_microphone_that_will_not_close_still_ends_the_recording(tmp_path):
    store, roster = enrolled(tmp_path, Alice=None)
    events = []
    recorder = make_recorder(store, roster[0].speaker_id, events.append, 10.0)

    def unplugged():
        raise OSError("unplugged")

    recorder._capture = SimpleNamespace(stop=unplugged)
    thread = run_without_hardware(recorder)
    recorder.stop()
    thread.join(timeout=3.0)

    assert [event.phase for event in events] == ["listening", "stopped"]


@pytest.mark.parametrize("operation", ["rescore", "remember", "assign"])
def test_remembered_turns_are_changed_under_one_lock(tmp_path, operation):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0))
    session = correcting_session(store, roster)
    act = {
        "rescore": lambda: session._rescore_unknown_turns(0),
        "remember": lambda: session._remember_unknown(1, Channel.MIC, vec(1.0, 0.0), 2.0),
        "assign": lambda: session.assign_line(1, None),
    }[operation]
    worker = threading.Thread(target=act)

    with session._turns_lock:
        worker.start()
        worker.join(timeout=0.2)
        assert worker.is_alive()
    worker.join(timeout=3.0)

    assert not worker.is_alive()


@pytest.mark.parametrize("cause", ["claimed", "expired"])
def test_finishing_with_an_old_press_does_not_release_a_newer_one(cause):
    pipeline, released = releasing_pipeline()
    press(pipeline, 0, 0.0)
    if cause == "claimed":
        talk(pipeline, Channel.MIC, 0.5, 40)
    else:
        hush(pipeline, Channel.MIC, 9.0)
    press(pipeline, 1, 9.0)

    manual_indices(pipeline)

    assert released == []


def test_an_older_presses_line_does_not_replace_the_newer_choice():
    session = correcting_session(None, [Speaker("A"), Speaker("B")])
    session._manual_override_pending[Channel.MIC] = True
    session.active[Channel.MIC] = session.current_speaker = 1

    session._handle_segment(
        TranscriptSegment(
            "words", Channel.MIC, 0.0, 2.0, speaker="A", speaker_index=0,
            attribution="manual",
        ),
        0.1,
    )

    assert (session.active[Channel.MIC], session.current_speaker) == (1, 1)
    assert session._manual_override_pending[Channel.MIC] is True


class FailingTranscriber(FakeTranscriber):
    def transcribe(self, chunk):
        raise RuntimeError("boom")


@pytest.mark.parametrize("transcriber", [FakeTranscriber(), FailingTranscriber()])
def test_a_named_turn_releases_its_source_however_transcription_goes(transcriber):
    pipeline, released = releasing_pipeline()
    pipeline._transcriber = transcriber
    pipeline.manual_override(Channel.MIC, 1, 0.0)
    say(pipeline, Channel.MIC, 0.5)
    pipeline.frame_queue.put(None)
    pipeline._run_chunker()
    assert released == []

    pipeline._run_worker()

    assert released == [Channel.MIC]


def test_removing_a_person_mid_turn_releases_their_source():
    pipeline, released = releasing_pipeline()
    pipeline.manual_override(Channel.MIC, 1, 0.0)
    long = int(CONFIG.max_chunk_seconds / SECONDS_PER_WINDOW) + 5
    for window in range(long):
        talk(pipeline, Channel.MIC, 0.5 + window * SECONDS_PER_WINDOW, 1)
    pipeline.forget_speaker(1)

    assert named(pipeline) == [(Channel.MIC, 1)]
    assert released == [Channel.MIC]


def test_a_press_dropped_by_a_full_queue_does_not_hold_tracking():
    session = bare_session()
    session.roster = [Speaker("A")]
    session.channels = BOTH
    session.clock = SimpleNamespace(now=lambda: 1.0)
    session.active = dict.fromkeys(BOTH)
    session._manual_override_pending = dict.fromkeys(BOTH, False)
    session._speaker_resolver = object()
    session._attributor = SimpleNamespace(
        log_for=lambda channel: SimpleNamespace(record=lambda *args: None)
    )
    session._pipeline = SimpleNamespace(
        manual_override=lambda *args: False, begin_profile_learning=lambda *args: None
    )
    session._events = SimpleNamespace(on_speaker=lambda index: None)

    session.switch_speaker(0)

    assert session._manual_override_pending == dict.fromkeys(BOTH, False)


def play(pipeline, voiced, press_at, windows):
    for window in range(windows):
        if window == press_at:
            press(pipeline, 1, window * SECONDS_PER_WINDOW)
        for channel, spans in voiced.items():
            block = speech if any(window in span for span in spans) else silence
            pipeline.frame_queue.put((channel, window * SECONDS_PER_WINDOW, block(1)))


@pytest.mark.parametrize(
    "on_mic_at_the_press", [range(40), range(28, 32)], ids=["sentence", "cough"]
)
def test_a_turn_over_since_the_press_gives_its_source_no_head_start(on_mic_at_the_press):
    pipeline, _ = releasing_pipeline()
    voiced = {
        Channel.MIC: [on_mic_at_the_press, range(65, 140)],
        Channel.LOOPBACK: [range(100)],
    }
    play(pipeline, voiced, 30, 160)

    assert named(pipeline) == [(Channel.LOOPBACK, 1)]


def test_long_good_speech_outweighs_short_noisy_samples(tmp_path):
    store, roster = enrolled(tmp_path, Alice=(1.0, 0.0))
    for _ in range(3):
        store.add_sample(roster[0].speaker_id, vec(0.0, 1.0), Channel.MIC, 1.1, 1.0)
    resolver = SpeakerResolver([*roster, Speaker("Bob")], store, Engine(), 16_000)

    decision = resolver.resolve(turn(), vec(1.0, 0.0))

    assert (decision.name, decision.source) == ("Alice", "auto")


def test_a_capture_finishing_after_removal_teaches_and_relabels_nothing(tmp_path):
    store, roster = enrolled(tmp_path, Alice=None)
    session = correcting_session(store, roster)
    resolver = SpeakerResolver(session.roster, store, Engine(), 16_000)
    session._speaker_resolver = resolver
    store.add_sample(roster[0].speaker_id, vec(1.0, 0.0), Channel.MIC, 5.0, 1.0)
    session._remember_unknown(1, Channel.MIC, vec(1.0, 0.0), 2.0)
    session.roster[0] = Speaker("Alice", speaker_id=roster[0].speaker_id, active=False)
    chunk = AudioChunk(
        np.full(48_000, 0.2, dtype=np.float32), Channel.MIC, 0.0, 3.0, speech_seconds=3.0
    )

    result = resolver.add_manual_sample(0, chunk, vec(1.0, 0.0))
    session._rescore_unknown_turns(0)

    assert (result.accepted, result.reason) == (False, "speaker_missing")
    assert store.profile(session.roster[0].speaker_id).enrollment_seconds == 5.0
    assert list(session._unknown_turns) == [1]
