"""An in-memory clipboard and process table standing in for user32, kernel32
and advapi32, so the injection rules are exercised on any platform."""

import ctypes

from oat_notes import inject

CF_UNICODETEXT = 13
EXCLUDE = "ExcludeClipboardContentFromMonitorProcessing"


class FakeTimer:
    def __init__(self, interval, function, args=()):
        self.interval = interval
        self._function = function
        self._args = args
        self.cancelled = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self._function(*self._args)


class FakeClock:
    """Stands in for the time module: sleeping only moves the clock."""

    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    perf_counter = monotonic

    def sleep(self, seconds):
        self.now += seconds


class FakeWin32:
    """One object for all three DLLs: the method names do not collide."""

    def __init__(self):
        self.memory = {}
        self.freed = []
        self.clipboard = {}
        self.names = {}
        self.sequence = 1
        self.refused_formats = set()
        self.timers = []
        self.pasted = []
        self.window_pid = 77
        self.elevated = {"ours": False, "target": False}
        self.token_denied = set()
        self.open_process_error = 0
        self.last_error = 0
        self.clock = FakeClock()
        self.open_refused = False
        self.text_writes = []
        self.down = set()
        self.foreground = 1234
        self.threads = {}
        self.attached = set()
        self.focus_locked = False

    def install(self, monkeypatch):
        for name in ("_user32", "_kernel32", "_advapi32"):
            monkeypatch.setattr(inject, name, self, raising=False)
        monkeypatch.setattr(inject, "_IS_WINDOWS", True)
        monkeypatch.setattr(
            inject, "_restore_state", inject._RestoreState(), raising=False
        )
        monkeypatch.setattr(inject, "_last_error", lambda: self.last_error, raising=False)
        monkeypatch.setattr(inject.threading, "Timer", self._timer)
        monkeypatch.setattr(inject, "time", self.clock)
        monkeypatch.setattr(inject, "release_modifiers", lambda *a, **k: None)
        monkeypatch.setattr(inject, "_send", self._paste)
        return self

    def _timer(self, *args, **kwargs):
        timer = FakeTimer(*args, **kwargs)
        self.timers.append(timer)
        return timer

    def fire_timers(self):
        for timer in self.timers:
            if not timer.cancelled:
                timer.fire()
        self.timers.clear()

    def _paste(self, _events):
        self.pasted.append(self.text())

    def put(self, contents):
        """What another application copying would do."""
        self.EmptyClipboard()
        for name_or_id, data in contents.items():
            fmt = (
                self.RegisterClipboardFormatW(name_or_id)
                if isinstance(name_or_id, str)
                else name_or_id
            )
            self.SetClipboardData(fmt, self._allocate(data))

    def put_text(self, text):
        self.put({CF_UNICODETEXT: text.encode("utf-16-le") + b"\0\0"})

    def data(self, name_or_id):
        fmt = self.names.get(name_or_id, name_or_id)
        handle = self.clipboard.get(fmt)
        return None if handle is None else self.memory[handle].raw

    def text(self):
        data = self.data(CF_UNICODETEXT)
        return None if data is None else data.decode("utf-16-le").split("\0")[0]

    def is_private(self):
        return self.data(EXCLUDE) is not None

    def _allocate(self, data):
        handle = self.GlobalAlloc(0, len(data))
        self.memory[handle].raw = data
        return handle

    def OpenClipboard(self, _hwnd):
        return 0 if self.open_refused else 1

    def CloseClipboard(self):
        return 1

    def EmptyClipboard(self):
        self.clipboard = {}
        self.sequence += 1
        return 1

    def SetClipboardData(self, fmt, handle):
        if fmt in self.refused_formats:
            return None
        self.clipboard[fmt] = handle
        self.sequence += 1
        if fmt == CF_UNICODETEXT:
            self.text_writes.append((self.clock.now, self.text(), self.is_private()))
        return handle

    def GetClipboardData(self, fmt):
        return self.clipboard.get(fmt)

    def IsClipboardFormatAvailable(self, fmt):
        return fmt in self.clipboard

    def EnumClipboardFormats(self, previous):
        formats = list(self.clipboard)
        index = formats.index(previous) + 1 if previous else 0
        return formats[index] if index < len(formats) else 0

    def GetClipboardSequenceNumber(self):
        return self.sequence

    def RegisterClipboardFormatW(self, name):
        return self.names.setdefault(name, 0xC000 + len(self.names))

    def GlobalAlloc(self, _flags, size):
        handle = len(self.memory) + 1
        self.memory[handle] = ctypes.create_string_buffer(size)
        return handle

    def GlobalLock(self, handle):
        return ctypes.addressof(self.memory[handle])

    def GlobalUnlock(self, _handle):
        return 1

    def GlobalSize(self, handle):
        return len(self.memory[handle]) if handle in self.memory else 0

    def GlobalFree(self, handle):
        self.freed.append(handle)

    def GetForegroundWindow(self):
        return self.foreground

    def SetForegroundWindow(self, hwnd):
        holder = self.threads.get(self.foreground, 5)
        if self.focus_locked and holder not in self.attached:
            return 0
        self.foreground = hwnd.value
        return 1

    def GetWindowThreadProcessId(self, hwnd, pid_out):
        if pid_out is not None:
            pid_out._obj.value = self.window_pid
        return self.threads.get(hwnd.value, 5)

    def GetCurrentThreadId(self):
        return 1

    def AttachThreadInput(self, _ours, other, attach):
        (self.attached.add if attach else self.attached.discard)(other)
        return 1

    def GetAsyncKeyState(self, vk):
        return -32768 if vk in self.down else 0

    def GetCurrentProcess(self):
        return "ours"

    def OpenProcess(self, _access, _inherit, _pid):
        if self.open_process_error:
            self.last_error = self.open_process_error
            return None
        return "target"

    def OpenProcessToken(self, process, _access, token_out):
        if process in self.token_denied:
            self.last_error = 5
            return 0
        token_out._obj.value = 1 if process == "ours" else 2
        return 1

    def GetTokenInformation(self, token, _kind, value_out, _size, _returned):
        value_out._obj.value = self.elevated["ours" if token.value == 1 else "target"]
        return 1

    def CloseHandle(self, _handle):
        return 1
