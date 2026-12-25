"""Insert dictated text into whatever window currently has focus, by putting
it on the clipboard and sending Ctrl+V through Win32 ``SendInput``.

Ordering matters: at commit time the dictation chord's own modifiers may
still be held, and Ctrl+V with the Windows key down opens Clipboard History
instead of pasting. So held modifiers are cleared before anything is sent.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass

from .log import error_kind

log = logging.getLogger(__name__)

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_LWIN = 0x5B
VK_RWIN = 0x5C
VK_LSHIFT = 0xA0
VK_RSHIFT = 0xA1
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_LMENU = 0xA4
VK_RMENU = 0xA5
VK_V = 0x56
VK_NONAME = 0xFC
INPUT_TAG = 0x4F41544E
WINDOWS_RELEASE_TAG = 0x4F415452

_CHORD_MODIFIER_KEYS = (
    VK_LCONTROL, VK_RCONTROL, VK_LMENU, VK_RMENU,
    VK_LSHIFT, VK_RSHIFT, VK_LWIN, VK_RWIN,
)
_EXTENDED_KEYS = (VK_RCONTROL, VK_RMENU)
_MENU_OPENING_KEYS = (VK_LMENU, VK_RMENU, VK_LWIN, VK_RWIN)

_INPUT_KEYBOARD = 1
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002

_CF_DIB = 8
_CF_UNICODETEXT = 13
_CF_HDROP = 15
_CF_DIBV5 = 17
_GMEM_MOVEABLE = 0x0002

# Formats whose handle is not an HGLOBAL (GDI objects, metafiles, owner-drawn
# and private ranges), so copying their bytes would restore a dangling handle.
# CF_DIB still carries images.
_UNCOPYABLE_FORMATS = frozenset(
    {2, 3, 9, 14, 0x80, 0x82, 0x83, 0x8E, *range(0x200, 0x400)}
)
# OLE's pointers back into the source application: stale once replayed.
_OLE_FORMATS = ("DataObject", "Ole Private Data")
_RICH_TEXT_FORMATS = ("HTML Format", "Rich Text Format")
_EXCLUDE_FROM_MONITORS = "ExcludeClipboardContentFromMonitorProcessing"
_CAN_INCLUDE_IN_HISTORY = "CanIncludeInClipboardHistory"
_CAN_UPLOAD_TO_CLOUD = "CanUploadToCloudClipboard"
_SNAPSHOT_LIMIT_BYTES = 128 * 1024 * 1024
_SNAPSHOT_SECONDS = 0.5

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION = 20
_ERROR_ACCESS_DENIED = 5

_MODIFIER_WAIT_SECONDS = 0.25
_MODIFIER_POLL_SECONDS = 0.01
_CLIPBOARD_RESTORE_SECONDS = 1.0
_CLIPBOARD_OPEN_ATTEMPTS = 10
_CLIPBOARD_RETRY_SECONDS = 0.02

_IS_WINDOWS = sys.platform == "win32"
_user32 = ctypes.WinDLL("user32", use_last_error=True) if _IS_WINDOWS else None
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) if _IS_WINDOWS else None
_advapi32 = ctypes.WinDLL("advapi32", use_last_error=True) if _IS_WINDOWS else None
_last_error = getattr(ctypes, "get_last_error", lambda: 0)

_Formats = list[tuple[int, bytes]]


@dataclass(eq=False)
class _PendingRestore:
    """The user's clipboard, waiting to replace the dictation that carries
    ``sequence``."""

    original: _Formats
    sequence: int
    timer: threading.Timer | None = None


@dataclass
class _RestoreState:
    pending: _PendingRestore | None = None
    target_reads_by: float = 0.0


_clipboard_lock = threading.Lock()
_restore_state = _RestoreState()


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", _MouseInput), ("ki", _KeyboardInput), ("hi", _HardwareInput)]


class INPUT(ctypes.Structure):
    """The union must carry all three members: a keyboard-only definition is
    16 bytes short on x64 and SendInput rejects it."""

    _anonymous_ = ("union",)
    _fields_ = [("type", wintypes.DWORD), ("union", _InputUnion)]


class InjectionError(RuntimeError):
    changed_clipboard = False


def _declare_prototypes() -> None:
    """ctypes defaults every return type to 32-bit int, silently truncating
    the 64-bit handles and pointers these functions return. The corrupt
    pointer then faults the interpreter on first dereference."""
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetForegroundWindow.argtypes = []
    _user32.SetForegroundWindow.restype = wintypes.BOOL
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.GetAsyncKeyState.restype = ctypes.c_short
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, wintypes.LPDWORD]
    _user32.AttachThreadInput.restype = wintypes.BOOL
    _user32.AttachThreadInput.argtypes = [
        wintypes.DWORD, wintypes.DWORD, wintypes.BOOL
    ]
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    _kernel32.GetCurrentThreadId.argtypes = []
    _user32.SendInput.restype = wintypes.UINT
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]

    _user32.OpenClipboard.restype = wintypes.BOOL
    _user32.OpenClipboard.argtypes = [wintypes.HWND]
    _user32.CloseClipboard.restype = wintypes.BOOL
    _user32.CloseClipboard.argtypes = []
    _user32.EmptyClipboard.restype = wintypes.BOOL
    _user32.EmptyClipboard.argtypes = []
    _user32.GetClipboardData.restype = wintypes.HANDLE
    _user32.GetClipboardData.argtypes = [wintypes.UINT]
    _user32.SetClipboardData.restype = wintypes.HANDLE
    _user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    _user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    _user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    _user32.RegisterClipboardFormatW.restype = wintypes.UINT
    _user32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
    _user32.EnumClipboardFormats.restype = wintypes.UINT
    _user32.EnumClipboardFormats.argtypes = [wintypes.UINT]
    _user32.GetClipboardSequenceNumber.restype = wintypes.DWORD
    _user32.GetClipboardSequenceNumber.argtypes = []

    _kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    _kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    _kernel32.GlobalLock.restype = wintypes.LPVOID
    _kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalUnlock.restype = wintypes.BOOL
    _kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalFree.restype = wintypes.HGLOBAL
    _kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    _kernel32.GlobalSize.restype = ctypes.c_size_t
    _kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]

    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.GetCurrentProcess.argtypes = []
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _advapi32.OpenProcessToken.restype = wintypes.BOOL
    _advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)
    ]
    _advapi32.GetTokenInformation.restype = wintypes.BOOL
    _advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPDWORD,
    ]


if _IS_WINDOWS:
    _declare_prototypes()


def _require_windows() -> None:
    if not _IS_WINDOWS:
        raise InjectionError("text injection is only implemented for Windows")


def foreground_window() -> int:
    """The window to insert into, captured when the chord arms. Zero when
    nothing is focused: an HWND restype yields None rather than 0."""
    _require_windows()
    return int(_user32.GetForegroundWindow() or 0)


def restore_foreground(hwnd: int) -> bool:
    """Put focus back, reporting whether it actually worked.

    Windows refuses SetForegroundWindow from a process that is not already in
    front, and it fails silently. Attaching to the input queue of the window
    that is in front lifts that restriction, which is what makes this work
    when Search or Start has stolen focus mid-dictation.
    """
    _require_windows()
    if not hwnd:
        return False
    if foreground_window() == hwnd:
        return True

    _user32.SetForegroundWindow(wintypes.HWND(hwnd))
    if foreground_window() == hwnd:
        return True

    front = foreground_window()
    if not front:
        return False
    holder = _user32.GetWindowThreadProcessId(wintypes.HWND(front), None)
    ours = _kernel32.GetCurrentThreadId()
    if not holder or holder == ours:
        return False
    _user32.AttachThreadInput(ours, holder, True)
    try:
        _user32.SetForegroundWindow(wintypes.HWND(hwnd))
    finally:
        _user32.AttachThreadInput(ours, holder, False)
    return foreground_window() == hwnd


def _key_input(vk: int, up: bool = False, tag: int = INPUT_TAG) -> INPUT:
    event = INPUT(type=_INPUT_KEYBOARD)
    flags = _KEYEVENTF_KEYUP if up else 0
    if vk in _EXTENDED_KEYS:
        flags |= _KEYEVENTF_EXTENDEDKEY
    event.ki = _KeyboardInput(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=tag)
    return event


def _send(events: list[INPUT]) -> None:
    if not events:
        return
    array = (INPUT * len(events))(*events)
    sent = _user32.SendInput(len(events), array, ctypes.sizeof(INPUT))
    if sent != len(events):
        raise InjectionError(
            f"SendInput delivered {sent}/{len(events)} events"
            f" (error {ctypes.get_last_error()})"
        )


def held_modifiers() -> list[int]:
    _require_windows()
    return [
        vk for vk in _CHORD_MODIFIER_KEYS if _user32.GetAsyncKeyState(vk) & 0x8000
    ]


def key_is_down(vk: int) -> bool:
    """True off Windows, where there is nothing to check a tracked key against."""
    return not _IS_WINDOWS or bool(_user32.GetAsyncKeyState(vk) & 0x8000)


def release_modifiers(timeout: float = _MODIFIER_WAIT_SECONDS) -> None:
    """Wait for the user to lift the chord, then force up what is left. Only
    genuinely-held keys are released: a spurious Win keyup pops the Start menu.
    Each side is named, because a generic keyup only lifts the left key, and a
    lone Alt or Win release is masked so it opens no menu."""
    _require_windows()
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if not held_modifiers():
            return
        time.sleep(_MODIFIER_POLL_SECONDS)
    stuck = held_modifiers()
    if stuck:
        events = [_key_input(vk, up=True) for vk in stuck]
        if any(vk in _MENU_OPENING_KEYS for vk in stuck):
            events = _menu_mask_inputs() + events
        _send(events)


def _menu_mask_inputs() -> list[INPUT]:
    return [_key_input(VK_NONAME), _key_input(VK_NONAME, up=True)]


def mask_menu_keys() -> None:
    """Keeps a following lone Alt or Win release from opening a menu."""
    _send(_menu_mask_inputs())


def release_windows_key(vk: int) -> None:
    """Replace a consumed Win release with a mask and keyup in one batch.

    SendInput preserves the order of this batch. The hook suppresses the
    original release only after the replacement was successfully queued;
    the tagged replacement still reaches its ordinary release callback.
    """
    _require_windows()
    if vk not in (VK_LWIN, VK_RWIN):
        raise ValueError("expected a Windows virtual key")
    _send([*_menu_mask_inputs(), _key_input(vk, up=True, tag=WINDOWS_RELEASE_TAG)])


def _open_clipboard() -> None:
    for attempt in range(_CLIPBOARD_OPEN_ATTEMPTS):
        if _user32.OpenClipboard(None):
            return
        time.sleep(_CLIPBOARD_RETRY_SECONDS * (attempt + 1))
    raise InjectionError("could not open the clipboard")


def _global_bytes(data: bytes) -> int:
    handle = _kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
    if not handle:
        raise InjectionError("could not allocate clipboard memory")
    pointer = _kernel32.GlobalLock(handle)
    if not pointer:
        _kernel32.GlobalFree(handle)
        raise InjectionError("could not lock clipboard memory")
    ctypes.memmove(pointer, data, len(data))
    _kernel32.GlobalUnlock(handle)
    return handle


def _set_clipboard_data(clipboard_format: int, data: bytes) -> None:
    """The clipboard owns the handle only if SetClipboardData succeeds."""
    handle = _global_bytes(data)
    if not _user32.SetClipboardData(clipboard_format, handle):
        error = _last_error()
        _kernel32.GlobalFree(handle)
        raise InjectionError(f"could not write the clipboard (error {error})")


def read_clipboard_text() -> str | None:
    """Current CF_UNICODETEXT contents, or None when the clipboard holds
    something this module cannot preserve."""
    _require_windows()
    _open_clipboard()
    try:
        if not _user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
            return None
        handle = _user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return None
        pointer = _kernel32.GlobalLock(handle)
        if not pointer:
            return None
        try:
            return ctypes.c_wchar_p(pointer).value
        finally:
            _kernel32.GlobalUnlock(handle)
    finally:
        _user32.CloseClipboard()


def _registered_format(name: str) -> int:
    fmt = _user32.RegisterClipboardFormatW(name)
    if not fmt:
        raise InjectionError("could not register a clipboard format")
    return fmt


def _mark_private() -> None:
    """Keep the contents out of Win+V history and cloud clipboard sync."""
    _set_clipboard_data(_registered_format(_EXCLUDE_FROM_MONITORS), b"\0")
    _set_clipboard_data(_registered_format(_CAN_INCLUDE_IN_HISTORY), bytes(4))
    _set_clipboard_data(_registered_format(_CAN_UPLOAD_TO_CLOUD), bytes(4))


def _replace_clipboard(
    formats: _Formats, private: bool, only_if_sequence: int | None = None
) -> None:
    """Swap the clipboard contents. The exclusion marks go on first, so a
    failure part way never leaves unmarked text behind. With
    ``only_if_sequence``, a clipboard that changed since is left alone. A
    format that is refused does not stop the ones after it, and a failure says
    whether the clipboard was changed before it."""
    _open_clipboard()
    before = _user32.GetClipboardSequenceNumber()
    try:
        try:
            if only_if_sequence is not None and before != only_if_sequence:
                return
            if not _user32.EmptyClipboard():
                raise InjectionError("could not empty the clipboard")
            if private:
                _mark_private()
            refused = None
            for clipboard_format, data in formats:
                try:
                    _set_clipboard_data(clipboard_format, data)
                except InjectionError as error:
                    refused = error
            if refused is not None:
                raise refused
        finally:
            _user32.CloseClipboard()
    except InjectionError as error:
        error.changed_clipboard = _user32.GetClipboardSequenceNumber() != before
        raise


def wait_for_paste_target() -> None:
    """Ctrl+V only queues the paste, so the clipboard must not change until the
    target has had the restore delay to read it."""
    remaining = _restore_state.target_reads_by - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)


def write_clipboard_text(text: str, private: bool = True) -> None:
    """Copy text because the user asked to. It waits for a paste in flight and
    replaces any pending restore, so the copy is what stays."""
    _require_windows()
    with _clipboard_lock:
        wait_for_paste_target()
        _write_or_restore(text, private)
        _drop_pending()


def _write_or_restore(text: str, private: bool, original: _Formats | None = None) -> None:
    """Write the text. A write that fails after changing the clipboard puts
    back ``original``, or what a pending restore was holding."""
    pending = _restore_state.pending
    if pending and _user32.GetClipboardSequenceNumber() == pending.sequence:
        original = pending.original
    try:
        _write_text(text, private)
    except InjectionError as error:
        if error.changed_clipboard:
            _drop_pending()
            if original:
                _restore(original)
        raise


def _unicode_text(text: str) -> bytes:
    lines = text.replace("\r\n", "\n").replace("\r", "\n")
    return lines.replace("\n", "\r\n").encode("utf-16-le") + b"\x00\x00"


def _sequence_of_write(text: str) -> int | None:
    """The sequence number of the write of ``text``, or None when something
    else has been copied since. The number is read before the contents, so a
    copy landing between the two cannot pass for ours."""
    sequence = _user32.GetClipboardSequenceNumber()
    try:
        _open_clipboard()
    except InjectionError:
        return sequence
    try:
        handle = _user32.GetClipboardData(_CF_UNICODETEXT)
        current = _read_global(handle, sys.maxsize) if handle else None
    finally:
        _user32.CloseClipboard()
    if current is None or not current.startswith(_unicode_text(text)):
        return None
    return sequence


def _write_text(text: str, private: bool = True) -> None:
    _replace_clipboard([(_CF_UNICODETEXT, _unicode_text(text))], private)


def _read_global(handle: int, limit: int) -> bytes | None:
    size = _kernel32.GlobalSize(handle)
    if not size or size > limit:
        return None
    pointer = _kernel32.GlobalLock(handle)
    if not pointer:
        return None
    try:
        return ctypes.string_at(pointer, size)
    finally:
        _kernel32.GlobalUnlock(handle)


def _snapshot_clipboard() -> _Formats:
    """Every clipboard format that can be copied byte for byte.

    A format that is not plain memory, cannot be read, or would push the total
    past the size limit is left out. Reading a format can make its owner render
    it, so text, files, rich text and bitmaps are read first and no further
    format is started after the time limit. A source application that hangs
    while rendering one cannot be interrupted. When nothing can be saved the result is
    empty and the dictation simply stays on the clipboard, still excluded from
    history and sync.
    """
    _open_clipboard()
    try:
        skipped = {
            _user32.RegisterClipboardFormatW(name)
            for name in (
                *_OLE_FORMATS,
                _EXCLUDE_FROM_MONITORS,
                _CAN_INCLUDE_IN_HISTORY,
                _CAN_UPLOAD_TO_CLOUD,
            )
        } | _UNCOPYABLE_FORMATS
        listed: list[int] = []
        clipboard_format = _user32.EnumClipboardFormats(0)
        while clipboard_format:
            if clipboard_format not in skipped:
                listed.append(clipboard_format)
            clipboard_format = _user32.EnumClipboardFormats(clipboard_format)
        rich = map(_user32.RegisterClipboardFormatW, _RICH_TEXT_FORMATS)
        first = (_CF_UNICODETEXT, _CF_HDROP, *rich, _CF_DIB, _CF_DIBV5)
        saved: dict[int, bytes] = {}
        remaining = _SNAPSHOT_LIMIT_BYTES
        deadline = time.monotonic() + _SNAPSHOT_SECONDS
        for wanted in sorted(
            listed,
            key=lambda fmt: first.index(fmt) if fmt in first else len(first),
        ):
            if wanted not in first and time.monotonic() >= deadline:
                break
            handle = _user32.GetClipboardData(wanted)
            data = _read_global(handle, remaining) if handle else None
            if data is not None:
                saved[wanted] = data
                remaining -= len(data)
        return [(fmt, saved[fmt]) for fmt in listed if fmt in saved]
    finally:
        _user32.CloseClipboard()


def _drop_pending() -> _PendingRestore | None:
    pending, _restore_state.pending = _restore_state.pending, None
    if pending is not None and pending.timer is not None:
        pending.timer.cancel()
    return pending


def _original_to_restore() -> _Formats:
    """What the next restore should put back. While our last dictation is
    still on the clipboard, that is what preceded it, not the dictation."""
    pending = _restore_state.pending
    if pending and _user32.GetClipboardSequenceNumber() == pending.sequence:
        return pending.original
    return _snapshot_clipboard()


def paste_text(text: str, restore_clipboard: bool = True) -> None:
    """Put the text on the clipboard and send Ctrl+V.

    The previous clipboard contents are put back shortly afterwards, unless
    something else was copied meanwhile. The delay is unavoidable — the target
    app reads the clipboard asynchronously — so the restore is best-effort.
    The restored contents are always excluded from history and sync, because
    they may be a password that was excluded when it was copied.
    """
    _require_windows()
    if not text:
        return
    with _clipboard_lock:
        wait_for_paste_target()
        original = _original_to_restore() if restore_clipboard else []
        _write_or_restore(text, True, original)
        _drop_pending()
        pending = None
        sequence = _sequence_of_write(text) if original else None
        if sequence is not None:
            pending = _PendingRestore(original, sequence)
            _restore_state.pending = pending
        try:
            release_modifiers()
            _send(
                [
                    _key_input(VK_CONTROL),
                    _key_input(VK_V),
                    _key_input(VK_V, up=True),
                    _key_input(VK_CONTROL, up=True),
                ]
            )
        finally:
            _restore_state.target_reads_by = (
                time.monotonic() + _CLIPBOARD_RESTORE_SECONDS
            )
            if pending is not None:
                _schedule_restore(pending)


def _schedule_restore(pending: _PendingRestore) -> None:
    pending.timer = threading.Timer(
        _CLIPBOARD_RESTORE_SECONDS, _restore_clipboard, args=(pending,)
    )
    pending.timer.name = "clipboard-restore"
    pending.timer.daemon = True
    pending.timer.start()


def flush_pending_restore() -> None:
    """Restore the user's clipboard without waiting for the timer, for use at
    quit. It still lets a paste in flight finish reading first."""
    with _clipboard_lock:
        if _restore_state.pending is None:
            return
        wait_for_paste_target()
        pending = _drop_pending()
        _restore(pending.original, pending.sequence)


def _restore(original: _Formats, only_if_sequence: int | None = None) -> None:
    try:
        _replace_clipboard(original, True, only_if_sequence)
    except Exception as error:
        log.warning("could not restore the clipboard: %s", error_kind(error))


def _restore_clipboard(pending: _PendingRestore) -> None:
    with _clipboard_lock:
        if pending is not _restore_state.pending:
            return
        _restore_state.pending = None
        _restore(pending.original, pending.sequence)


def _token_is_elevated(process: int) -> bool | None:
    """None when it cannot be told. Windows may refuse a non-elevated caller
    the token of an elevated process, so access denied counts as elevated."""
    token = wintypes.HANDLE()
    if not _advapi32.OpenProcessToken(process, _TOKEN_QUERY, ctypes.byref(token)):
        return True if _last_error() == _ERROR_ACCESS_DENIED else None
    try:
        elevated = wintypes.DWORD()
        returned = wintypes.DWORD()
        if not _advapi32.GetTokenInformation(
            token,
            _TOKEN_ELEVATION,
            ctypes.byref(elevated),
            ctypes.sizeof(elevated),
            ctypes.byref(returned),
        ):
            return None
        return bool(elevated.value)
    finally:
        _kernel32.CloseHandle(token)


def _blocked_by_elevation(hwnd: int) -> bool:
    """Whether UIPI will silently swallow input sent to this window."""
    if not hwnd or _token_is_elevated(_kernel32.GetCurrentProcess()) is not False:
        return False
    pid = wintypes.DWORD()
    _user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    if not pid.value:
        return False
    process = _kernel32.OpenProcess(
        _PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value
    )
    if not process:
        return _last_error() == _ERROR_ACCESS_DENIED
    try:
        return _token_is_elevated(process) is True
    finally:
        _kernel32.CloseHandle(process)


def inject(
    text: str, hwnd: int | None = None, restore_clipboard: bool = True
) -> None:
    """Insert ``text`` into ``hwnd``, or whatever has focus now.

    If the target window can't be brought back, this raises rather than
    pasting. Something else has focus — Search or Start, usually — and typing
    a dictation into it is worse than not typing it at all.

    A non-elevated process cannot send input to an elevated window, and
    Windows reports success while discarding it (UIPI), so that case raises
    too.
    """
    _require_windows()
    if not text:
        return
    wait_for_paste_target()
    release_modifiers()
    if _blocked_by_elevation(hwnd or foreground_window()):
        raise InjectionError(
            "that window runs as administrator — text kept, use the replay"
            " shortcut elsewhere"
        )
    if hwnd and not restore_foreground(hwnd):
        raise InjectionError(
            "another window took focus — text kept, use the replay shortcut"
        )
    paste_text(text, restore_clipboard=restore_clipboard)
