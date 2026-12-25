import os
import threading
from datetime import datetime
from pathlib import Path

import pytest

from oat_notes.output import (
    JOURNAL_SUFFIX,
    MeetingLog,
    TranscriptJournal,
    format_timestamp,
    journal_path_for,
    line_for,
    recover_journals,
)
from oat_notes.types import Channel, TranscriptSegment


def segment(text, start, channel=Channel.MIC, speaker=None):
    return TranscriptSegment(
        text=text, channel=channel, start=start, end=start + 2.0, speaker=speaker
    )


def _refuse(*_args, **_kwargs):
    raise OSError(28, "No space left on device")


def test_format_timestamp():
    assert format_timestamp(0.4) == "00:00:00"
    assert format_timestamp(192.7) == "00:03:12"
    assert format_timestamp(3723.0) == "01:02:03"


def test_line_labels():
    mic = segment("hello", 5.0)
    system = segment("hi there", 6.0, channel=Channel.LOOPBACK)
    named = segment("agreed", 7.0, speaker="Sarah")

    assert line_for(mic, label_channels=False) == "[00:00:05] hello"
    assert line_for(mic, label_channels=True) == "[00:00:05] Microphone: hello"
    assert line_for(system, label_channels=True) == "[00:00:06] System audio: hi there"
    assert line_for(named, label_channels=True) == "[00:00:07] Sarah: agreed"


def test_slugify():
    from oat_notes.output import slugify

    assert slugify("Stand-up Meeting!") == "stand-up-meeting"
    assert slugify("  Q3 budget: review  ") == "q3-budget-review"
    assert slugify("///") == "meeting"
    assert slugify("") == "meeting"


def test_meeting_log_named_file(tmp_path):
    from datetime import datetime

    log = MeetingLog(label_channels=False)
    log.add(segment("hello", 1.0))
    path = log.save(tmp_path, datetime(2026, 7, 9, 14, 30), "Stand-up Meeting")
    assert path.name == "stand-up-meeting_2026-07-09_1430.txt"


def test_meeting_log_sorts_and_writes(tmp_path):
    log = MeetingLog(label_channels=True)
    log.add(segment("second", 10.0, channel=Channel.LOOPBACK))
    log.add(segment("first", 3.0))
    log.add(segment("third", 20.0))

    path = log.save(tmp_path, datetime(2026, 7, 9, 14, 30))

    assert path.name == "meeting_2026-07-09_1430.txt"
    assert path.read_text(encoding="utf-8") == (
        "[00:00:03] Microphone: first\n"
        "[00:00:10] System audio: second\n"
        "[00:00:20] Microphone: third\n"
    )


def test_meeting_log_rename_backfills_guests(tmp_path):
    from datetime import datetime

    log = MeetingLog(label_channels=False)
    log.add(segment("hello", 1.0, speaker="Guest 1"))
    log.add(segment("hi", 2.0, speaker="Mason"))
    log.add(segment("more", 3.0, speaker="Guest 1"))
    log.rename({"Guest 1": "Tom"})

    path = log.save(tmp_path, datetime(2026, 7, 9, 14, 30))
    content = path.read_text(encoding="utf-8")
    assert "Tom: hello" in content
    assert "Tom: more" in content
    assert "Mason: hi" in content
    assert "Guest" not in content


def test_speakers_with_lines():
    log = MeetingLog(label_channels=False)
    log.add(segment("hello", 1.0, speaker="Mason"))
    log.add(segment("hi", 2.0, speaker="Guest 1"))
    log.add(segment("unlabeled", 3.0))
    assert log.speakers_with_lines() == {"Mason", "Guest 1"}


def test_lines_added_while_renaming_are_neither_lost_nor_skipped():
    log = MeetingLog(label_channels=False)
    stop = threading.Event()

    def rename_forever():
        while not stop.is_set():
            log.rename({"Guest 1": "Sarah", "Sarah": "Guest 1"})

    worker = threading.Thread(target=rename_forever)
    worker.start()
    ids = [log.add(segment(str(index), float(index), speaker="Guest 1")) for index in range(300)]
    stop.set()
    worker.join()
    assert ids == list(range(300))
    assert all(log.relabel(line_id, "Mason") for line_id in ids)
    assert log.speakers_with_lines() == {"Mason"}


def test_apply_cleanup_rewrites_and_drops_lines(tmp_path):
    log = MeetingLog(label_channels=False)
    first = log.add(segment("um, hello there", 1.0, speaker="Mason"))
    second = log.add(segment("asdfjkl noise", 2.0))
    third = log.add(segment("unchanged", 3.0))
    assert (first, second, third) == (0, 1, 2)

    log.apply_cleanup({first: "hello there", second: None})

    path = log.save(tmp_path, datetime(2026, 7, 9, 14, 30))
    content = path.read_text(encoding="utf-8")
    assert "Mason: hello there\n" in content
    assert "asdfjkl" not in content
    assert "unchanged" in content


def test_meeting_log_empty(tmp_path):
    log = MeetingLog(label_channels=False)
    assert log.is_empty
    log.add(segment("something", 1.0))
    assert not log.is_empty


def test_meeting_log_empty_considers_notes_too():
    log = MeetingLog(label_channels=False)
    assert log.is_empty
    log.add_note(1.0, "action item")
    assert not log.is_empty


def test_meeting_log_merges_notes_with_transcript_by_timestamp(tmp_path):
    log = MeetingLog(label_channels=False)
    log.add(segment("first", 3.0))
    log.add_note(10.0, "follow up with finance")
    log.add(segment("third", 20.0))
    log.add_note(1.0, "kickoff")

    path = log.save(tmp_path, datetime(2026, 7, 9, 14, 30))

    assert path.read_text(encoding="utf-8") == (
        "[00:00:01] NOTE: kickoff\n"
        "[00:00:03] first\n"
        "[00:00:10] NOTE: follow up with finance\n"
        "[00:00:20] third\n"
    )


def test_journal_flushes_lines_and_notes_as_they_land(tmp_path):
    path = journal_path_for(tmp_path, datetime(2026, 7, 9, 14, 30), "Stand-up")
    assert path.name == f"stand-up_2026-07-09_1430{JOURNAL_SUFFIX}"
    log = MeetingLog(label_channels=False, journal=TranscriptJournal(path))
    log.add(segment("hello", 5.0, speaker="Mason"))
    log.add_note(6.0, "ship it")

    assert path.read_text(encoding="utf-8") == (
        "[00:00:05] Mason: hello\n[00:00:06] NOTE: ship it\n"
    )


def test_each_line_and_the_transcript_are_forced_to_disk(tmp_path, monkeypatch):
    """The journal must still exist when the transcript is synced, or a power
    cut in between would lose both."""
    path = journal_path_for(tmp_path, datetime(2026, 7, 9, 14, 30), "meeting")
    synced = []

    def record(descriptor):
        open_file = os.fstat(descriptor)
        [name] = [
            file.name
            for file in tmp_path.iterdir()
            if os.path.samestat(file.stat(), open_file)
        ]
        synced.append((name, path.exists(), (tmp_path / name).read_text(encoding="utf-8")))

    monkeypatch.setattr("oat_notes.output.os.fsync", record)
    log = MeetingLog(label_channels=False, journal=TranscriptJournal(path))
    log.add(segment("first", 1.0))
    log.add_note(2.0, "second")
    log.save(tmp_path, datetime(2026, 7, 9, 14, 30))
    first = "[00:00:01] first\n"
    both = first + "[00:00:02] NOTE: second\n"
    assert synced == [
        (path.name, True, first),
        (path.name, True, both),
        ("meeting_2026-07-09_1430.txt.tmp", True, both),
    ]


def test_a_drive_that_refuses_the_journal_does_not_end_the_meeting(tmp_path, monkeypatch):
    started_at = datetime(2026, 7, 9, 14, 30)
    path = journal_path_for(tmp_path, started_at, "meeting")
    log = MeetingLog(label_channels=False, journal=TranscriptJournal(path))
    monkeypatch.setattr("oat_notes.output.os.fsync", _refuse)
    log.add(segment("first", 1.0))
    log.add_note(2.0, "second")
    monkeypatch.undo()

    saved = log.save(tmp_path, started_at)
    assert saved.read_text(encoding="utf-8") == "[00:00:01] first\n[00:00:02] NOTE: second\n"


def test_a_failed_save_keeps_the_journal_and_can_be_tried_again(tmp_path, monkeypatch):
    started_at = datetime(2026, 7, 9, 14, 30)
    path = journal_path_for(tmp_path, started_at, "meeting")
    log = MeetingLog(label_channels=False, journal=TranscriptJournal(path))
    log.add(segment("hello", 1.0))
    monkeypatch.setattr("oat_notes.output.os.fsync", _refuse)
    with pytest.raises(OSError):
        log.save(tmp_path, started_at)
    assert path.read_text(encoding="utf-8") == "[00:00:01] hello\n"
    assert not (tmp_path / "meeting_2026-07-09_1430.txt").exists()
    monkeypatch.undo()

    assert log.save(tmp_path, started_at).read_text(encoding="utf-8") == "[00:00:01] hello\n"
    assert [file.name for file in tmp_path.iterdir()] == ["meeting_2026-07-09_1430.txt"]


def test_a_journal_that_cannot_be_deleted_does_not_fail_the_save(tmp_path, monkeypatch):
    started_at = datetime(2026, 7, 9, 14, 30)
    path = journal_path_for(tmp_path, started_at, "meeting")
    log = MeetingLog(label_channels=False, journal=TranscriptJournal(path))
    log.add(segment("hello", 1.0))
    monkeypatch.setattr(Path, "unlink", _refuse)
    assert log.save(tmp_path, started_at).exists()


def test_save_removes_the_journal(tmp_path):
    path = journal_path_for(tmp_path, datetime(2026, 7, 9, 14, 30), "meeting")
    log = MeetingLog(label_channels=False, journal=TranscriptJournal(path))
    log.add(segment("hello", 1.0))
    assert path.exists()

    log.save(tmp_path, datetime(2026, 7, 9, 14, 30), "meeting")
    assert not path.exists()


def test_discard_journal_removes_it_without_saving(tmp_path):
    path = journal_path_for(tmp_path, datetime(2026, 7, 9, 14, 30), "meeting")
    log = MeetingLog(label_channels=False, journal=TranscriptJournal(path))
    log.add(segment("hello", 1.0))
    assert path.exists()

    log.discard_journal()
    assert not path.exists()


def test_recover_journals_promotes_orphans_and_clears_empties(tmp_path):
    live = journal_path_for(tmp_path, datetime(2026, 7, 9, 14, 30), "crashed")
    TranscriptJournal(live).append("[00:00:01] Mason: unsaved words")
    empty = tmp_path / f"empty_2026-07-09_1200{JOURNAL_SUFFIX}"
    empty.write_text("", encoding="utf-8")

    recovered = recover_journals(tmp_path)

    assert recovered == [tmp_path / "crashed_2026-07-09_1430_recovered.txt"]
    assert recovered[0].read_text(encoding="utf-8") == "[00:00:01] Mason: unsaved words\n"
    assert not live.exists()
    assert not empty.exists()
    assert recover_journals(tmp_path) == []


def test_a_journal_another_process_holds_open_does_not_stop_startup(tmp_path, monkeypatch):
    locked = journal_path_for(tmp_path, datetime(2026, 7, 9, 11, 12), "live")
    TranscriptJournal(locked).append("[00:00:01] Mason: still being written")
    orphan = journal_path_for(tmp_path, datetime(2026, 7, 9, 14, 30), "crashed")
    TranscriptJournal(orphan).append("[00:00:01] Mason: unsaved words")

    real_rename = Path.rename

    def rename(self, target):
        if self == locked:
            raise PermissionError(32, "The process cannot access the file")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    recovered = recover_journals(tmp_path)

    assert recovered == [tmp_path / "crashed_2026-07-09_1430_recovered.txt"]
    assert locked.exists()


def test_relabel_moves_one_line_not_every_line_of_that_name():
    log = MeetingLog(label_channels=False)
    first = log.add(segment("who is this", 0.0, speaker="Unknown"))
    second = log.add(segment("and this", 1.0, speaker="Unknown"))

    assert log.relabel(first, "Sarah") is True

    saved = [line_for(item, False) for item in log._segments]
    assert "Sarah: who is this" in saved[0]
    assert "Unknown: and this" in saved[1]
    assert second == 1


def test_relabel_reports_an_unknown_line_id():
    log = MeetingLog(label_channels=False)
    log.add(segment("hello", 0.0, speaker="Unknown"))
    assert log.relabel(9, "Sarah") is False


def test_a_relabelled_line_is_saved_under_the_new_speaker(tmp_path):
    log = MeetingLog(label_channels=False)
    line_id = log.add(segment("the churn number", 0.0, speaker="Unknown"))
    log.relabel(line_id, "Priya")

    path = log.save(tmp_path, datetime(2026, 7, 28, 9, 30), "standup")

    assert "Priya: the churn number" in path.read_text(encoding="utf-8")


def test_two_meetings_with_one_name_in_one_minute_keep_both_transcripts(tmp_path):
    started_at = datetime(2026, 7, 9, 14, 30)
    saved = []
    for text in ("first", "second"):
        log = MeetingLog(
            label_channels=False,
            journal=TranscriptJournal(journal_path_for(tmp_path, started_at, "meeting")),
        )
        log.add(segment(text, 0.0))
        saved.append(log.save(tmp_path, started_at, "meeting"))
    assert [path.name for path in saved] == [
        "meeting_2026-07-09_1430.txt",
        "meeting_2026-07-09_1430_2.txt",
    ]
    assert "first" in saved[0].read_text(encoding="utf-8")
    assert log.save(tmp_path, started_at, "meeting") == saved[1]


def test_an_unsaved_journal_is_not_shared_with_a_new_meeting(tmp_path):
    started_at = datetime(2026, 7, 9, 14, 30)
    first = journal_path_for(tmp_path, started_at, "meeting")
    TranscriptJournal(first).append("kept")
    assert journal_path_for(tmp_path, started_at, "meeting") != first


def test_a_very_long_meeting_name_can_still_be_saved(tmp_path):
    log = MeetingLog(label_channels=False)
    log.add(segment("hello", 0.0))
    path = log.save(tmp_path, datetime(2026, 7, 9, 14, 30), "standup " * 60)
    assert len(path.name) < 110
