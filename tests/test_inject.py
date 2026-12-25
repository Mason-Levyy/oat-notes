import ctypes
import sys

import pytest

from fake_win32 import EXCLUDE, FakeWin32
from oat_notes import inject

windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="Win32 input injection"
)


@windows_only
def test_input_struct_matches_the_win32_layout():
    assert ctypes.sizeof(inject.INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)


@windows_only
def test_empty_injection_is_a_no_op(monkeypatch):
    monkeypatch.setattr(inject, "_send", _fail)
    inject.inject("")


def _fail(*_args, **_kwargs):
    raise AssertionError("should not have sent input")


@windows_only
def test_release_modifiers_forces_up_only_held_keys(monkeypatch):
    sent = []
    monkeypatch.setattr(inject, "held_modifiers", lambda: [inject.VK_CONTROL])
    monkeypatch.setattr(inject, "_send", sent.extend)
    inject.release_modifiers(timeout=0.02)
    assert [event.ki.wVk for event in sent] == [inject.VK_CONTROL]
    assert all(event.ki.dwFlags & inject._KEYEVENTF_KEYUP for event in sent)


@windows_only
def test_release_modifiers_sends_nothing_when_already_clear(monkeypatch):
    monkeypatch.setattr(inject, "held_modifiers", list)
    monkeypatch.setattr(inject, "_send", _fail)
    inject.release_modifiers(timeout=0.02)


@windows_only
@pytest.mark.parametrize("windows_key", [inject.VK_LWIN, inject.VK_RWIN])
def test_forced_windows_release_is_masked_in_the_same_batch(monkeypatch, windows_key):
    batches = []
    monkeypatch.setattr(inject, "held_modifiers", lambda: [inject.VK_CONTROL, windows_key])
    monkeypatch.setattr(inject, "_send", batches.append)
    inject.release_modifiers(timeout=0)
    assert len(batches) == 1
    assert [(event.ki.wVk, bool(event.ki.dwFlags & 2)) for event in batches[0]] == [
        (inject.VK_NONAME, False), (inject.VK_NONAME, True),
        (inject.VK_CONTROL, True), (windows_key, True),
    ]


@windows_only
def test_masked_windows_release_is_tagged_for_one_hotkey_callback(monkeypatch):
    sent = []
    monkeypatch.setattr(inject, "_send", sent.extend)
    inject.release_windows_key(inject.VK_LWIN)
    assert [event.ki.dwExtraInfo for event in sent] == [
        inject.INPUT_TAG, inject.INPUT_TAG, inject.WINDOWS_RELEASE_TAG
    ]


@windows_only
def test_paste_releases_modifiers_before_sending_ctrl_v(monkeypatch):
    order = []
    monkeypatch.setattr(inject, "read_clipboard_text", lambda: None)
    monkeypatch.setattr(
        inject, "_write_text", lambda text, private=True: order.append("write")
    )
    monkeypatch.setattr(
        inject, "release_modifiers", lambda *a, **k: order.append("release")
    )
    monkeypatch.setattr(inject, "_send", lambda events: order.append("send"))
    inject.paste_text("hello", restore_clipboard=False)
    assert order == ["write", "release", "send"]


@windows_only
def test_paste_sends_a_ctrl_v_chord(monkeypatch):
    sent = []
    monkeypatch.setattr(inject, "read_clipboard_text", lambda: None)
    monkeypatch.setattr(inject, "_write_text", lambda *a, **k: None)
    monkeypatch.setattr(inject, "release_modifiers", lambda *a, **k: None)
    monkeypatch.setattr(inject, "_send", sent.extend)
    inject.paste_text("hello", restore_clipboard=False)
    assert [event.ki.wVk for event in sent] == [
        inject.VK_CONTROL, inject.VK_V, inject.VK_V, inject.VK_CONTROL
    ]
    assert not sent[0].ki.dwFlags & inject._KEYEVENTF_KEYUP
    assert sent[3].ki.dwFlags & inject._KEYEVENTF_KEYUP


@pytest.fixture
def win32(monkeypatch):
    return FakeWin32().install(monkeypatch)


def test_clipboard_is_restored_after_pasting(win32):
    win32.put_text("previous contents")
    inject.paste_text("dictated")
    assert win32.pasted == ["dictated"]
    assert win32.is_private()
    win32.fire_timers()
    assert win32.text() == "previous contents"
    assert win32.is_private()


def test_restore_delay_outlasts_a_slow_target(win32):
    win32.put_text("previous contents")
    inject.paste_text("dictated")
    assert win32.timers[0].interval >= 1.0


def test_two_quick_pastes_keep_the_original_clipboard(win32):
    win32.put_text("user clip")
    inject.paste_text("one")
    first = win32.timers[0]
    inject.paste_text("two")
    assert first.cancelled
    first.fire()
    assert win32.text() == "two", "a late first timer must not swap the clipboard"
    win32.fire_timers()
    assert win32.pasted == ["one", "two"]
    assert win32.text() == "user clip"


def test_a_copy_made_after_the_paste_is_not_overwritten(win32):
    win32.put_text("previous contents")
    inject.paste_text("dictated")
    win32.put_text("copied since")
    win32.fire_timers()
    assert win32.text() == "copied since"


def test_a_copy_made_between_pastes_becomes_the_one_restored(win32):
    win32.put_text("old")
    inject.paste_text("one")
    win32.put_text("newer")
    inject.paste_text("two")
    win32.fire_timers()
    assert win32.text() == "newer"


def test_rich_and_non_text_formats_survive_a_dictation(win32):
    contents = {
        15: b"files\0\0",
        8: b"device independent bitmap",
        "HTML Format": b"<b>cells</b>",
    }
    win32.put(contents)
    inject.paste_text("dictated")
    win32.fire_timers()
    assert {key: win32.data(key) for key in contents} == contents
    assert win32.text() is None
    assert win32.is_private()


def test_gdi_and_ole_formats_are_not_copied(win32):
    win32.put({2: b"hbitmap", 14: b"hemf", "DataObject": b"hwnd", 8: b"dib"})
    inject.paste_text("dictated")
    win32.fire_timers()
    assert win32.data(8) == b"dib"
    assert [win32.data(key) for key in (2, 14, "DataObject")] == [None] * 3


def test_oversized_formats_are_left_out(win32, monkeypatch):
    monkeypatch.setattr(inject, "_SNAPSHOT_LIMIT_BYTES", 16)
    win32.put({8: bytes(32), 15: b"small"})
    inject.paste_text("dictated")
    win32.fire_timers()
    assert win32.data(15) == b"small"
    assert win32.data(8) is None


def test_copied_files_are_kept_ahead_of_a_bitmap(win32, monkeypatch):
    monkeypatch.setattr(inject, "_SNAPSHOT_LIMIT_BYTES", 16)
    win32.put({8: bytes(12), 15: b"files\0\0\0"})
    inject.paste_text("dictated")
    win32.fire_timers()
    assert win32.data(15) == b"files\0\0\0"
    assert win32.data(8) is None


def test_dictation_stays_when_nothing_could_be_saved(win32, monkeypatch):
    monkeypatch.setattr(inject, "_SNAPSHOT_LIMIT_BYTES", 16)
    win32.put({8: bytes(32)})
    inject.paste_text("dictated")
    assert win32.timers == []
    assert win32.text() == "dictated"
    assert win32.is_private()


def test_a_refused_clipboard_write_raises_and_frees_the_memory(win32):
    win32.put_text("previous contents")
    win32.refused_formats = {13}
    with pytest.raises(inject.InjectionError, match="write the clipboard"):
        inject.write_clipboard_text("dictated")
    assert win32.freed


def test_a_refused_write_sends_no_paste(win32):
    win32.refused_formats = {13}
    with pytest.raises(inject.InjectionError):
        inject.paste_text("dictated")
    assert win32.pasted == []


def test_nothing_is_written_unmarked_when_marking_fails(win32):
    win32.refused_formats = {win32.RegisterClipboardFormatW(EXCLUDE)}
    with pytest.raises(inject.InjectionError):
        inject.write_clipboard_text("dictated")
    assert win32.text() is None


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_newlines_are_written_as_crlf(win32, newline):
    inject.write_clipboard_text(f"Hi,{newline}{newline}Thanks")
    assert win32.text() == "Hi,\r\n\r\nThanks"


@pytest.mark.parametrize("denied", [False, True], ids=["elevated", "token denied"])
def test_an_admin_window_is_an_error_not_a_silent_success(win32, denied):
    if denied:
        win32.token_denied = {"target"}
    else:
        win32.elevated["target"] = True
    win32.put_text("previous contents")
    with pytest.raises(inject.InjectionError, match="administrator"):
        inject.inject("dictated", hwnd=1234)
    assert win32.pasted == []
    assert win32.text() == "previous contents"


def test_a_process_that_cannot_be_opened_is_treated_as_an_admin_window(win32):
    win32.open_process_error = 5
    with pytest.raises(inject.InjectionError, match="administrator"):
        inject.inject("dictated", hwnd=1234)
    assert win32.pasted == []


def test_a_process_that_has_gone_is_not_called_an_admin_window(win32):
    win32.open_process_error = 87
    inject.inject("dictated", hwnd=1234)
    assert win32.pasted == ["dictated"]


@pytest.mark.parametrize("ours", [False, True])
def test_ordinary_or_equally_elevated_windows_are_pasted_into(win32, ours):
    win32.elevated = {"ours": ours, "target": ours}
    inject.inject("dictated", hwnd=1234)
    assert win32.pasted == ["dictated"]


def test_back_to_back_pastes_wait_for_the_target_and_restore_the_original(win32):
    win32.put_text("user clip")
    win32.text_writes.clear()
    inject.paste_text("one")
    pasted_at = win32.clock.now
    win32.clock.now += 0.005
    inject.paste_text("two")
    second_write = next(at for at, text, _ in win32.text_writes if text == "two")
    assert second_write - pasted_at >= inject._CLIPBOARD_RESTORE_SECONDS - 1e-9
    win32.fire_timers()
    assert win32.pasted == ["one", "two"]
    assert win32.text() == "user clip"
    assert all(private for _, _, private in win32.text_writes)


def test_a_late_second_paste_does_not_wait(win32):
    inject.paste_text("one")
    win32.clock.now += 5
    before = win32.clock.now
    inject.paste_text("two")
    assert win32.clock.now == before


def test_a_requested_copy_waits_for_the_paste_and_beats_the_restore(win32):
    win32.put_text("user clip")
    inject.paste_text("dictated")
    pasted_at = win32.clock.now
    inject.write_clipboard_text("copied by button")
    assert win32.clock.now - pasted_at >= inject._CLIPBOARD_RESTORE_SECONDS - 1e-9
    assert win32.timers[0].cancelled
    win32.timers[0].fire()
    assert win32.text() == "copied by button"


def test_a_requested_copy_takes_the_clipboard_lock(win32, monkeypatch):
    held = []
    monkeypatch.setattr(
        inject, "_write_text", lambda *a: held.append(inject._clipboard_lock.locked())
    )
    inject.write_clipboard_text("copy")
    assert held == [True]


def test_flushing_restores_now_and_only_once(win32):
    win32.put_text("user clip")
    inject.paste_text("dictated")
    pasted_at = win32.clock.now
    inject.flush_pending_restore()
    assert win32.clock.now - pasted_at >= inject._CLIPBOARD_RESTORE_SECONDS - 1e-9
    assert win32.text() == "user clip"
    assert win32.is_private()
    assert win32.timers[0].cancelled
    win32.put_text("copied since")
    inject.flush_pending_restore()
    win32.timers[0].fire()
    assert win32.text() == "copied since"


def test_flushing_leaves_a_later_copy_alone(win32):
    win32.put_text("user clip")
    inject.paste_text("dictated")
    win32.put_text("copied since")
    inject.flush_pending_restore()
    assert win32.text() == "copied since"


def test_a_write_that_never_opened_the_clipboard_restores_nothing(win32, monkeypatch):
    win32.put({14: b"metafile", 8: b"dib"})
    real = inject._write_text

    def busy(*args):
        win32.open_refused = True
        try:
            real(*args)
        finally:
            win32.open_refused = False

    monkeypatch.setattr(inject, "_write_text", busy)
    with pytest.raises(inject.InjectionError, match="open the clipboard"):
        inject.paste_text("dictated")
    assert win32.data(14) == b"metafile"
    assert not win32.is_private()


def test_a_failed_second_write_keeps_the_first_restore(win32):
    win32.put_text("user clip")
    inject.paste_text("one")
    win32.open_refused = True
    with pytest.raises(inject.InjectionError):
        inject.paste_text("two")
    win32.open_refused = False
    win32.fire_timers()
    assert win32.text() == "user clip"


def test_a_write_that_failed_part_way_is_restored(win32):
    win32.put({8: b"dib"})
    win32.refused_formats = {13}
    with pytest.raises(inject.InjectionError):
        inject.paste_text("dictated")
    assert win32.data(8) == b"dib"
    assert win32.is_private()


@pytest.mark.parametrize("failing", ["release_modifiers", "_send"])
def test_the_restore_is_scheduled_when_the_keystrokes_fail(win32, monkeypatch, failing):
    def refuse(*_args):
        raise inject.InjectionError("input rejected")

    monkeypatch.setattr(inject, failing, refuse)
    win32.put_text("user clip")
    with pytest.raises(inject.InjectionError, match="rejected"):
        inject.paste_text("dictated")
    win32.fire_timers()
    assert win32.text() == "user clip"


def test_slow_formats_stop_the_snapshot_but_text_and_bitmaps_come_first(
    win32, monkeypatch
):
    win32.put(
        {"Slow": b"slow", "Later": b"later", 17: b"v5", 8: b"dib", 13: b"t\0\0\0"}
    )
    fetched = []
    read = win32.GetClipboardData

    def render(fmt):
        fetched.append(fmt)
        if fmt == win32.names["Slow"]:
            win32.clock.now += 1.0
        return read(fmt)

    monkeypatch.setattr(win32, "GetClipboardData", render)
    inject.paste_text("dictated")
    assert fetched == [13, 8, 17, win32.names["Slow"], 13]
    win32.fire_timers()
    assert list(win32.clipboard)[-4:] == [win32.names["Slow"], 17, 8, 13]
    assert win32.data("Later") is None


def test_one_refused_format_does_not_cost_the_later_ones(win32):
    win32.put({"First": b"first", 8: b"dib", "Last": b"last"})
    inject.paste_text("dictated")
    win32.refused_formats = {8}
    win32.fire_timers()
    assert (win32.data("First"), win32.data("Last")) == (b"first", b"last")
    assert win32.is_private()


def test_a_copy_landing_as_the_dictation_is_written_is_not_overwritten(
    win32, monkeypatch
):
    win32.put_text("previous contents")
    close = win32.CloseClipboard

    def copy_after_our_write():
        close()
        if win32.text() == "dictated":
            win32.put_text("copied since")
        return 1

    monkeypatch.setattr(win32, "CloseClipboard", copy_after_our_write)
    inject.paste_text("dictated")
    win32.fire_timers()
    assert win32.text() == "copied since"


@pytest.mark.parametrize(
    "write",
    [
        inject.write_clipboard_text,
        lambda text: inject.paste_text(text, restore_clipboard=False),
    ],
    ids=["copy button", "paste without restore"],
)
def test_a_write_failing_part_way_restores_the_pending_original(win32, write):
    win32.put({8: b"dib"})
    inject.paste_text("one")
    win32.refused_formats = {13}
    with pytest.raises(inject.InjectionError):
        write("two")
    assert win32.data(8) == b"dib"


_release_modifiers = inject.release_modifiers


@pytest.mark.parametrize(
    "key, extended",
    [
        (inject.VK_RCONTROL, True),
        (inject.VK_RMENU, True),
        (inject.VK_RSHIFT, False),
        (inject.VK_LMENU, False),
    ],
)
def test_a_held_modifier_is_released_on_its_own_side(
    win32, monkeypatch, key, extended
):
    sent = []
    monkeypatch.setattr(inject, "_send", sent.extend)
    win32.down = {key}
    _release_modifiers(timeout=0)
    release = sent[-1].ki
    assert (release.wVk, release.dwFlags) == (key, 3 if extended else 2)
    masked = key in (inject.VK_LMENU, inject.VK_RMENU)
    assert [event.ki.wVk for event in sent[:-1]] == [inject.VK_NONAME] * 2 * masked


@pytest.mark.parametrize("front", [999, 1234])
def test_focus_is_taken_back_through_the_window_in_front(win32, front):
    win32.foreground = front
    win32.threads = {999: 9, 1234: 5}
    win32.focus_locked = True
    assert inject.restore_foreground(1234)
    assert win32.foreground == 1234
    assert win32.attached == set()


@windows_only
def test_inject_restores_focus_first(monkeypatch):
    order = []
    monkeypatch.setattr(inject, "release_modifiers", lambda: order.append("release"))

    def restore(hwnd):
        order.append(("focus", hwnd))
        return True

    monkeypatch.setattr(inject, "restore_foreground", restore)
    monkeypatch.setattr(inject, "paste_text", lambda text, **k: order.append("paste"))
    inject.inject("hello", hwnd=1234)
    assert order == ["release", ("focus", 1234), "paste"]


@windows_only
def test_inject_refuses_when_focus_cannot_be_restored(monkeypatch):
    """Better to insert nothing than to type a dictation into Windows Search."""
    monkeypatch.setattr(inject, "restore_foreground", lambda hwnd: False)
    monkeypatch.setattr(inject, "release_modifiers", lambda: None)
    monkeypatch.setattr(inject, "paste_text", _fail)
    with pytest.raises(inject.InjectionError, match="took focus"):
        inject.inject("hello", hwnd=1234)


@windows_only
def test_clipboard_round_trip_against_the_real_clipboard():
    original = inject.read_clipboard_text()
    try:
        inject.write_clipboard_text("oat notes injection probe ✓")
        assert inject.read_clipboard_text() == "oat notes injection probe ✓"
    finally:
        if original is not None:
            inject.write_clipboard_text(original, private=False)


@windows_only
def test_formats_round_trip_through_the_real_clipboard():
    original = inject._snapshot_clipboard()
    try:
        inject.write_clipboard_text("line one\nline two ✓")
        custom = inject._registered_format("OatNotesTestFormat")
        saved = inject._snapshot_clipboard()
        saved.append((custom, b"custom bytes"))
        inject._replace_clipboard(saved, private=True)
        restored = dict(inject._snapshot_clipboard())
        assert restored[custom].startswith(b"custom bytes")
        assert inject.read_clipboard_text() == "line one\r\nline two ✓"
    finally:
        inject._replace_clipboard(original, private=True)


@windows_only
def test_a_stale_sequence_number_leaves_the_real_clipboard_alone():
    original = inject._snapshot_clipboard()
    try:
        inject.write_clipboard_text("first")
        stale = inject._user32.GetClipboardSequenceNumber()
        inject.write_clipboard_text("copied since")
        inject._replace_clipboard([], True, only_if_sequence=stale)
        assert inject.read_clipboard_text() == "copied since"
    finally:
        inject._replace_clipboard(original, private=True)


@windows_only
def test_elevation_is_readable_for_this_process():
    process = inject._kernel32.GetCurrentProcess()
    assert inject._token_is_elevated(process) in (True, False)


def test_all_three_documented_privacy_formats_are_written(monkeypatch):
    win32 = FakeWin32().install(monkeypatch)
    inject.write_clipboard_text("dictated")
    assert win32.data("ExcludeClipboardContentFromMonitorProcessing") is not None
    assert win32.data("CanIncludeInClipboardHistory") == bytes(4)
    assert win32.data("CanUploadToCloudClipboard") == bytes(4)


@pytest.mark.parametrize("rich", ["HTML Format", "Rich Text Format"])
def test_rich_text_is_saved_before_bitmaps_and_slow_formats(win32, monkeypatch, rich):
    win32.put({"Slow": b"slow", 8: b"dib", rich: b"styled", 13: b"t\0\0\0"})
    read = win32.GetClipboardData

    def render(fmt):
        if fmt in (win32.names["Slow"], 8):
            win32.clock.now += 1.0
        return read(fmt)

    monkeypatch.setattr(win32, "GetClipboardData", render)
    monkeypatch.setattr(inject, "_SNAPSHOT_LIMIT_BYTES", 12)
    inject.paste_text("dictated")
    win32.fire_timers()
    assert win32.data(rich) == b"styled"
