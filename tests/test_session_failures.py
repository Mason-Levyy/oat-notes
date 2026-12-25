from types import SimpleNamespace

import pytest

from oat_notes.output import MeetingLog
from oat_notes.types import Channel
from test_session import bare_session


class Capture:
    def __init__(self, channel, fails=()):
        self.channel = channel
        self.fails = fails
        self.stopped = False

    def start(self):
        if "start" in self.fails:
            raise OSError("cannot open")

    def stop(self):
        self.stopped = True
        if "stop" in self.fails:
            raise OSError("device removed")


def session_with(*captures):
    session = bare_session()
    session.captures = list(captures)
    session.channels = tuple(capture.channel for capture in captures)
    session.warning = None
    session.log = MeetingLog(label_channels=True)
    session._hotkeys = None
    session._stopped = False
    session.finished = []
    session._pipeline = SimpleNamespace(
        start=lambda: None, finish=lambda: session.finished.append(True)
    )
    session._pa = SimpleNamespace(terminate=lambda: None)
    return session


def test_a_capture_that_will_not_stop_does_not_skip_the_drain():
    mic = Capture(Channel.MIC, fails=("stop",))
    loopback = Capture(Channel.LOOPBACK)
    session = session_with(mic, loopback)
    session.stop()
    assert loopback.stopped
    assert session.finished == [True]


def test_without_system_audio_the_meeting_goes_on_with_the_microphone():
    mic = Capture(Channel.MIC)
    session = session_with(mic, Capture(Channel.LOOPBACK, fails=("start",)))
    session.start()
    assert session.captures == [mic]
    assert session.channels == (Channel.MIC,)
    assert "microphone only" in session.warning


def test_a_microphone_that_will_not_open_fails_the_start():
    session = session_with(Capture(Channel.MIC, fails=("start",)))
    with pytest.raises(OSError):
        session.start()
