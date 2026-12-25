import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from oat_notes import output, transcriber
from oat_notes.attribution import Speaker
from oat_notes.cleanup import CleanupWorker
from oat_notes.clock import SessionClock
from oat_notes.config import Config
from oat_notes.enrollment import VoiceEnrollmentRecorder
from oat_notes.output import MeetingLog, TranscriptJournal, recover_journals
from oat_notes.pipeline import Pipeline
from oat_notes.speaker_id import AttributionDecision, SpeakerChangeGate, SpeakerResolver
from oat_notes.speaker_store import SpeakerStore
from oat_notes.types import AudioChunk, Channel, TranscriptSegment
from oat_notes.webapp import meeting
from oat_notes.webapp.requests import ApiError
from oat_notes.webapp.state import AppState, guests_with_lines
from test_enrollment import ConstantEngine, EnergyFakeVad, run_without_hardware, speech
from test_meeting_lifecycle import SlowStop, stopping
from test_pipeline import FakeTranscriber
from test_pipeline_survival import feed, finish, make
from test_server import FakeSession
from test_session import bare_session


def waiting_for_names(tmp_path):
    store = SpeakerStore(tmp_path / "speakers.db")
    state = AppState(Config(), transcriber=object(), speaker_store=store)
    session = FakeSession()
    session.persisted = []
    session.persist_guest = lambda name, speaker_id: session.persisted.append(name)
    state.awaiting_backfill = session
    return state, store, session


def test_typing_a_saved_persons_name_for_a_guest_means_that_person(tmp_path):
    state, store, session = waiting_for_names(tmp_path)
    saved = store.create_speaker("Alice")

    meeting.finalize(
        state, {"guest_profiles": {"Guest 1": {"name": "Sam"}, "Guest 2": {"name": "alice"}}}
    )

    assert session.saved_calls == [{"Guest 1": "Sam", "Guest 2": "Alice"}]
    assert store.find_by_name("Alice").speaker_id == saved.speaker_id
    assert state.awaiting_backfill is None


def test_one_bad_guest_name_leaves_nothing_half_done(tmp_path):
    state, store, session = waiting_for_names(tmp_path)

    with pytest.raises(ApiError, match="120 characters"):
        meeting.finalize(
            state,
            {"guest_profiles": {"Guest 1": {"name": "Sam"}, "Guest 2": {"name": "x" * 121}}},
        )

    assert store.list_speakers() == ()
    assert session.persisted == []
    assert state.awaiting_backfill is session


def test_a_transcript_that_cannot_be_saved_leaves_the_edits_in_the_journal(tmp_path, monkeypatch):
    log = MeetingLog(False, TranscriptJournal(tmp_path / "standup.partial.txt"))
    log.add(TranscriptSegment("um hello", Channel.MIC, 0.0, 1.0, speaker="Guest 1"))
    log.add(TranscriptSegment("uh", Channel.MIC, 1.0, 2.0, speaker="Guest 1"))
    log.apply_cleanup({0: "hello", 1: None})
    log.rename({"Guest 1": "Sam"})
    real_replace = output.os.replace

    def locked(source, target):
        if Path(target).name == "standup.txt":
            raise PermissionError(13, "Permission denied")
        real_replace(source, target)

    monkeypatch.setattr(output.os, "replace", locked)

    with pytest.raises(PermissionError):
        log.save(tmp_path, datetime(2026, 1, 1))
    assert not list(tmp_path.glob("*.tmp"))
    log.close_journal()

    (recovered,) = recover_journals(tmp_path)
    assert recovered.read_text(encoding="utf-8") == "[00:00:00] Sam: hello\n"


def stopped_session(tmp_path, results):
    log = MeetingLog(False, TranscriptJournal(tmp_path / "standup.partial.txt"))
    log.add(TranscriptSegment("um", Channel.MIC, 0.0, 1.0, speaker="Guest 1"))
    session = bare_session()
    session.log = log
    session.roster = [Speaker("Guest 1")]
    session.guest_indices = [0]
    session._saved = session._stopped = False
    session._hotkeys = None
    session.captures = []
    session._pipeline = SimpleNamespace(finish=lambda: False)
    session._pa = SimpleNamespace(terminate=lambda: None)
    session._cleanup = SimpleNamespace(finish=lambda: None, results=lambda: results)
    session._started_at = datetime(2026, 1, 1)
    session._options = SimpleNamespace(save_file=True, out_dir=tmp_path, meeting_name="standup")
    return session


def test_a_guest_who_only_said_filler_is_not_asked_for_a_name(tmp_path):
    session = stopped_session(tmp_path, {0: None})

    session.stop()

    assert guests_with_lines(session) == []


def test_a_meeting_cleanup_emptied_writes_no_file(tmp_path):
    session = stopped_session(tmp_path, {0: None})

    session.stop()

    assert session.save() is None
    assert list(tmp_path.iterdir()) == []


def test_a_meeting_cannot_start_while_a_voice_sample_is_recording():
    state = AppState(Config(), transcriber=object())
    state.enrollment = SimpleNamespace(speaker_id="a")

    with pytest.raises(ApiError, match="stop the voice recording"):
        meeting.start_session(state, {})

    assert state.session is None


@pytest.mark.parametrize(("heard", "accepted"), [((0.55, 0.835), True), ((0.2, 0.98), False)])
def test_a_person_trained_on_the_microphone_can_be_trained_on_system_audio(
    tmp_path, heard, accepted
):
    store = SpeakerStore(tmp_path / "speakers.db")
    alice = store.create_speaker("Alice")
    store.add_sample(alice.speaker_id, np.array([1.0, 0.0]), Channel.MIC, 10.0, 1.0)
    resolver = SpeakerResolver(
        [Speaker("Alice", speaker_id=alice.speaker_id)], store, None, 16_000
    )
    press = AudioChunk(
        np.full(48_000, 0.2, dtype=np.float32), Channel.LOOPBACK, 0.0, 3.0, speech_seconds=3.0
    )

    result = resolver.add_manual_sample(0, press, np.array(heard, dtype=np.float32))

    assert result.accepted is accepted


def test_a_long_save_reports_how_much_audio_is_left(monkeypatch):
    monkeypatch.setattr(meeting, "SAVING_PROGRESS_SECONDS", 0.01)
    state = AppState(Config(), transcriber=object())
    session = SlowStop()
    session.seconds_left = 42.0
    events = state.hub.subscribe()
    thread = stopping(state, session)

    assert state.status()["saving_seconds_left"] == 42.0
    event = events.get(timeout=5)
    while event["type"] != "saving":
        event = events.get(timeout=5)
    assert event["seconds_left"] == 42.0

    session.release.set()
    thread.join(5)
    assert state.status()["saving_seconds_left"] == 0.0


def test_the_pipeline_counts_the_audio_still_to_transcribe():
    release = threading.Event()

    class Held(FakeTranscriber):
        def transcribe(self, chunk):
            release.wait(5)
            return super().transcribe(chunk)

    pipeline = make(lambda *a: None, transcriber=Held())
    feed(pipeline, 2)
    deadline = time.monotonic() + 5
    while pipeline.seconds_left < 1.0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pipeline.seconds_left >= 1.0

    release.set()
    finish(pipeline)
    assert pipeline.seconds_left == 0.0


def test_scoring_many_old_lines_reads_a_profile_once(tmp_path, monkeypatch):
    store = SpeakerStore(tmp_path / "speakers.db")
    alice = store.create_speaker("Alice")
    store.add_sample(alice.speaker_id, np.array([1.0, 0.0]), Channel.MIC, 10.0, 1.0)
    opened = []
    real_connect = store._connect
    monkeypatch.setattr(store, "_connect", lambda: opened.append(True) or real_connect())

    for _ in range(100):
        store.profile_vector(alice.speaker_id, Channel.MIC)

    assert len(opened) == 1

    store.reset_profile(alice.speaker_id)
    assert store.profile_vector(alice.speaker_id, Channel.MIC) is None


@pytest.mark.parametrize(
    ("channels", "name"), [((Channel.MIC, Channel.LOOPBACK), None), ((Channel.MIC,), None)]
)
def test_with_no_roster_the_two_sides_of_a_call_stay_apart(tmp_path, channels, name):
    store = SpeakerStore(tmp_path / "speakers.db")
    resolver = SpeakerResolver([], store, None, 16_000, channels=channels)
    chunk = AudioChunk(np.zeros(16_000, dtype=np.float32), channels[-1], 0.0, 1.0)

    assert resolver.resolve(chunk, None).name == name


def test_a_voice_sample_says_when_it_hears_nothing(tmp_path):
    store = SpeakerStore(tmp_path / "speakers.db")
    alice = store.create_speaker("Alice")
    noticed = threading.Event()
    events = []

    def on_progress(progress):
        events.append(progress)
        if progress.reason == "nothing heard":
            noticed.set()

    recorder = VoiceEnrollmentRecorder(
        store,
        ConstantEngine(),
        alice.speaker_id,
        Config(),
        on_progress,
        vad_factory=EnergyFakeVad,
        quiet_seconds=0.05,
    )
    thread = run_without_hardware(recorder)

    assert noticed.wait(5)
    time.sleep(0.2)
    recorder.stop()
    thread.join(5)

    assert [event.reason for event in events].count("nothing heard") == 1


def openvino_model(monkeypatch, generate):
    class Pipeline:
        def __init__(self, model_dir, **options):
            pass

        def generate(self, samples, **options):
            return generate(options)

    monkeypatch.setitem(sys.modules, "openvino_genai", SimpleNamespace(WhisperPipeline=Pipeline))
    monkeypatch.setattr(transcriber, "resolve_openvino_model", lambda *_: "model")
    monkeypatch.setattr(transcriber, "openvino_cache_dir", lambda: Path("model-cache"))
    monkeypatch.setattr(
        transcriber, "load_on_device_or_fall_back", lambda build, *_: (build("NPU"), "NPU")
    )
    return transcriber.OpenVinoTranscriber(Config(backend="openvino"))


TWO_SECONDS = AudioChunk(np.zeros(32_000, dtype=np.float32), Channel.MIC, 0.0, 2.0)
CAPPED = {"max_new_tokens": 40}


@pytest.mark.parametrize("refuses", [False, True])
def test_openvino_decodes_are_bounded_by_the_length_of_the_audio(monkeypatch, refuses):
    calls = []

    def generate(options):
        calls.append(options)
        if refuses and options:
            raise RuntimeError("unsupported")
        return SimpleNamespace(texts=["hello"])

    model = openvino_model(monkeypatch, generate)

    assert [model.transcribe(TWO_SECONDS).text for _ in range(4)] == ["hello"] * 4

    assert calls == ([CAPPED, {}] * 3 + [{}] if refuses else [CAPPED] * 4)


def test_passing_device_errors_do_not_lift_the_token_cap(monkeypatch):
    calls = []

    def generate(options):
        calls.append(options)
        if len(calls) in (1, 4, 7):
            raise RuntimeError("device busy")
        return SimpleNamespace(texts=["hello"])

    model = openvino_model(monkeypatch, generate)

    for _ in range(6):
        model.transcribe(TWO_SECONDS)

    assert calls[-1] == CAPPED


@pytest.mark.parametrize(
    ("loopback_seconds", "accepted"), [(3.0, False), (0.0, True)]
)
def test_the_lower_bar_is_only_for_a_channel_the_person_has_not_been_heard_on(
    tmp_path, loopback_seconds, accepted
):
    store = SpeakerStore(tmp_path / "speakers.db")
    alice = store.create_speaker("Alice")
    trained = Channel.LOOPBACK
    store.add_sample(alice.speaker_id, np.array([1.0, 0.0]), trained, 6.0, 1.0)
    pressed = Channel.MIC
    if loopback_seconds:
        store.reset_profile(alice.speaker_id)
        for channel in (Channel.MIC, Channel.LOOPBACK):
            store.add_sample(alice.speaker_id, np.array([1.0, 0.0]), channel, 3.0, 1.0)
    resolver = SpeakerResolver(
        [Speaker("Alice", speaker_id=alice.speaker_id)], store, None, 16_000
    )
    press = AudioChunk(
        np.full(48_000, 0.2, dtype=np.float32), pressed, 0.0, 3.0, speech_seconds=3.0
    )

    result = resolver.add_manual_sample(0, press, np.array([0.5, 0.866], dtype=np.float32))

    assert result.accepted is accepted


@pytest.mark.parametrize(("unmatched", "changed"), [(3, True), (1, False), (0, False)])
def test_an_unmatched_voice_then_an_enrolled_one_is_a_change_of_voice(unmatched, changed):
    gate = SpeakerChangeGate(2)
    stranger = AttributionDecision("Unknown", None, None, "unknown")
    alice = AttributionDecision("Alice", 0, "alice", "auto", 0.9)

    for decision in [stranger] * unmatched + [alice] * 2:
        gate.observe(decision)

    assert gate.changed_voice is changed


@pytest.mark.parametrize(("heard", "kept"), [((1.0, 0.0), 13.0), ((0.0, 1.0), 10.0)])
def test_a_guest_given_a_saved_name_only_adds_a_matching_voice(tmp_path, heard, kept):
    store = SpeakerStore(tmp_path / "speakers.db")
    sam = store.create_speaker("Sam")
    store.add_sample(sam.speaker_id, np.array([1.0, 0.0]), Channel.MIC, 10.0, 1.0)
    resolver = SpeakerResolver([Speaker("Guest 1")], store, None, 16_000)
    press = AudioChunk(
        np.full(48_000, 0.2, dtype=np.float32), Channel.MIC, 0.0, 3.0, speech_seconds=3.0
    )
    resolver.add_manual_sample(0, press, np.array(heard, dtype=np.float32))

    resolver.persist_guest(0, sam.speaker_id)

    assert store.profile(sam.speaker_id).enrollment_seconds == kept


def test_a_new_person_keeps_every_sample_taken_while_they_were_a_guest(tmp_path):
    store = SpeakerStore(tmp_path / "speakers.db")
    sam = store.create_speaker("Sam")
    resolver = SpeakerResolver([Speaker("Guest 1")], store, None, 16_000)
    press = AudioChunk(
        np.full(96_000, 0.2, dtype=np.float32), Channel.MIC, 0.0, 6.0, speech_seconds=6.0
    )
    for heard in ([1.0, 0.0], [0.0, 1.0]):
        resolver.add_manual_sample(0, press, np.array(heard, dtype=np.float32))

    resolver.persist_guest(0, sam.speaker_id)

    assert store.profile(sam.speaker_id).enrollment_seconds == 12.0


ALICE = AttributionDecision("Alice", 0, "alice", "auto", 0.9)


def test_a_best_guess_at_someone_else_is_another_voice():
    gate = SpeakerChangeGate(2)
    bob = AttributionDecision("Bob", 1, "bob", "nearest", 0.5)

    for decision in [bob, ALICE, ALICE]:
        gate.observe(decision, turn=1)

    assert gate.changed_voice is True


@pytest.mark.parametrize(("turns", "changed"), [((1, 1, 2, 2), False), ((1, 1, 1, 1), True)])
def test_only_voices_heard_in_this_turn_cut_an_opening_sentence(turns, changed):
    gate = SpeakerChangeGate(2)
    stranger = AttributionDecision("Unknown", None, None, "unknown")

    for decision, turn in zip([stranger] * 2 + [ALICE] * 2, turns, strict=True):
        gate.observe(decision, turn=turn)

    assert gate.changed_voice is changed


def test_live_tracking_tells_the_gate_which_turn_it_is_hearing():
    seen = []
    pipeline = Pipeline(
        Config(), SessionClock(), FakeTranscriber(), lambda *a: None, vad_factory=EnergyFakeVad
    )
    pipeline._tracking_queue = queue.Queue()
    pipeline._tracking_buffers = {Channel.MIC: SimpleNamespace(push=lambda *a: "window")}
    pipeline._chunkers = {Channel.MIC: SimpleNamespace(turn=7)}
    pipeline._tracking_gates = {
        Channel.MIC: SimpleNamespace(
            observe=lambda decision, turn: seen.append(turn), changed_voice=False
        )
    }
    resolver = SimpleNamespace(
        wants_tracking=lambda chunk: True,
        embed_for_tracking=lambda chunk: None,
        resolve=lambda *a: ALICE,
    )

    pipeline._track_window(Channel.MIC, 0.0, None, True)
    generation, turn, _ = pipeline._tracking_queue.get_nowait()
    pipeline._track_chunk(
        generation, turn, SimpleNamespace(channel=Channel.MIC), resolver, lambda *a: None
    )

    assert seen == [7]


def test_names_typed_for_a_failed_save_can_be_corrected(tmp_path, monkeypatch):
    session = stopped_session(tmp_path, {0: "hello"})
    session.persist_guest = lambda name, speaker_id: None
    session.stop()
    state = AppState(
        Config(), transcriber=object(), speaker_store=SpeakerStore(tmp_path / "speakers.db")
    )
    state.awaiting_backfill = session
    state.lines.append({"id": 0, "label": "Guest 1", "text": "hello"})
    real_replace = output.os.replace

    def locked(source, target):
        if Path(target).name == "standup.txt":
            raise PermissionError(13, "Permission denied")
        real_replace(source, target)

    monkeypatch.setattr(output.os, "replace", locked)
    with pytest.raises(ApiError, match="not saved"):
        meeting.finalize(state, {"guest_profiles": {"Guest 1": {"name": "Sma"}}})

    assert guests_with_lines(session) == ["Guest 1"]
    assert "Sma: hello" in (tmp_path / "standup.partial.txt").read_text(encoding="utf-8")
    monkeypatch.setattr(output.os, "replace", real_replace)
    meeting.finalize(state, {"guest_profiles": {"Guest 1": {"name": "Sam"}}})

    assert (tmp_path / "standup.txt").read_text(encoding="utf-8") == "[00:00:00] Sam: hello\n"
    assert [line["label"] for line in state.lines.snapshot()[0]] == ["Sam"]


@pytest.mark.parametrize("by", ["give_up", "quit"])
def test_leaving_a_failed_save_writes_the_edited_transcript_if_the_drive_is_back(tmp_path, by):
    session = stopped_session(tmp_path, {0: "hello"})
    session.stop()
    state = AppState(Config(), transcriber=object())
    state.awaiting_backfill = session
    state.save_failed = True

    if by == "quit":
        assert meeting.save_before_quit(state)
    else:
        meeting.give_up_save(state, {})

    assert (tmp_path / "standup.txt").read_text(encoding="utf-8") == "[00:00:00] Guest 1: hello\n"
    assert state.last_saved == str(tmp_path / "standup.txt")
    assert not list(tmp_path.glob("*.partial.txt"))


def test_a_line_added_while_the_journal_is_rewritten_is_not_lost(tmp_path, monkeypatch):
    journal = TranscriptJournal(tmp_path / "standup.partial.txt")
    journal.append("first")
    real_replace = output.os.replace

    class NoteAtTheFirstChance:
        def __init__(self):
            self.lock = threading.Lock()
            self.added = False

        def __enter__(self):
            self.lock.acquire()

        def __exit__(self, *failure):
            self.lock.release()
            if not self.added:
                self.added = True
                journal.append("late")

    def replace_a_closed_file(source, target):
        assert journal._handle is None
        real_replace(source, target)

    monkeypatch.setattr(output.os, "replace", replace_a_closed_file)
    journal._lock = NoteAtTheFirstChance()

    journal.rewrite(["edited"])
    journal.close()

    assert (tmp_path / "standup.partial.txt").read_text(encoding="utf-8") == "edited\nlate\n"


def test_an_empty_meeting_is_done_even_if_its_journal_will_not_delete(tmp_path, monkeypatch):
    session = stopped_session(tmp_path, {0: None})
    session.stop()

    def locked(self, missing_ok=False):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "unlink", locked)
    state = AppState(Config(), transcriber=object())
    state.session = session

    meeting.stop_session(state, {})

    assert state.awaiting_backfill is None
    assert state.save_failed is False


def test_lifting_the_token_cap_is_logged_once(monkeypatch, caplog):
    def generate(options):
        if options:
            raise RuntimeError("unsupported")
        return SimpleNamespace(texts=["spoken words"])

    model = openvino_model(monkeypatch, generate)

    for _ in range(6):
        model.transcribe(TWO_SECONDS)

    assert caplog.text.count("no longer capping") == 1
    assert "spoken words" not in caplog.text


def test_a_notice_of_silence_is_withdrawn_as_soon_as_speech_starts(tmp_path):
    store = SpeakerStore(tmp_path / "speakers.db")
    alice = store.create_speaker("Alice")
    noticed, withdrawn = threading.Event(), threading.Event()
    events = []

    def on_progress(progress):
        events.append((progress.phase, progress.reason))
        if progress.reason == "nothing heard":
            noticed.set()
        elif noticed.is_set() and progress.phase == "listening":
            withdrawn.set()

    recorder = VoiceEnrollmentRecorder(
        store,
        ConstantEngine(),
        alice.speaker_id,
        Config(),
        on_progress,
        vad_factory=EnergyFakeVad,
        quiet_seconds=0.05,
    )
    thread = run_without_hardware(recorder)
    assert noticed.wait(5)

    recorder.frame_queue.put((Channel.MIC, 0.0, speech(50)))

    assert withdrawn.wait(5)
    assert ("captured", None) not in events
    recorder.stop()
    thread.join(5)


def test_one_line_the_page_cannot_show_does_not_stop_cleanup():
    shown = []

    def on_cleaned(line_id, text):
        if line_id == 0:
            raise RuntimeError("page gone")
        shown.append(line_id)

    worker = CleanupWorker(
        SimpleNamespace(clean=lambda text, before, after: text.upper()),
        on_cleaned,
        needs_model=lambda text: True,
    )
    worker.start()
    worker.submit(0, "first line")
    worker.submit(1, "second line")
    worker.finish()

    assert worker.results() == {0: "FIRST LINE", 1: "SECOND LINE"}
    assert shown == [1]
