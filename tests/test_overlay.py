import queue
import threading
from itertools import pairwise
from types import SimpleNamespace

import pytest

from oat_notes import overlay as hud
from oat_notes.overlay import (
    Overlay,
    OverlayState,
    meter_heights,
    phase_label,
    pixel_rounded_rows,
)


def test_recording_phases_show_the_pill():
    for phase in (hud.LISTENING, hud.LATCHED, hud.TRANSCRIBING, hud.FORMATTING):
        assert phase in hud._VISIBLE


def test_idle_hides_the_pill():
    assert hud.IDLE not in hud._VISIBLE
    assert hud.CANCELLED not in hud._VISIBLE


@pytest.mark.parametrize(
    "phase, expected",
    [
        (hud.LISTENING, "REC"),
        (hud.TRANSCRIBING, "THINKING"),
        (hud.INSERTED, "INSERTED"),
        (hud.ERROR, "ERROR"),
        (hud.LOADING, "LOADING"),
        (hud.IDLE, ""),
    ],
)
def test_phase_labels(phase, expected):
    assert phase_label(OverlayState(phase=phase)) == expected


def test_formatting_label_reflects_email_mode():
    assert phase_label(OverlayState(phase=hud.FORMATTING, email=True)) == "EMAIL"
    assert phase_label(OverlayState(phase=hud.FORMATTING, email=False)) == "CLEANING"


def test_explicit_label_wins():
    assert phase_label(OverlayState(phase=hud.LISTENING, label="CUSTOM")) == "CUSTOM"


def test_recording_in_email_mode_says_so():
    assert phase_label(OverlayState(phase=hud.LISTENING, email=True)) == "REC EMAIL"
    assert phase_label(OverlayState(phase=hud.LATCHED, email=True)) == "LOCKED EMAIL"


def test_email_suffix_is_only_for_recording_phases():
    assert phase_label(OverlayState(phase=hud.INSERTED, email=True)) == "INSERTED"


def test_every_label_fits_beside_the_meter():
    phases = (
        hud.LISTENING, hud.LATCHED, hud.TRANSCRIBING, hud.FORMATTING,
        hud.INSERTED, hud.CANCELLED, hud.ERROR, hud.LOADING,
    )
    for phase in phases:
        for email in (False, True):
            label = phase_label(OverlayState(phase=phase, email=email))
            assert len(label) <= hud.LABEL_BUDGET, f"{label!r} overruns the meter"


def test_corners_step_inward_and_the_middle_is_full_width():
    rows = pixel_rounded_rows(60, 30, step=3, corner_steps=2)
    assert rows[0][0] == 6
    assert rows[1][0] == 3
    assert rows[2][0] == 0
    assert rows[-1][0] == 6
    assert rows[-2][0] == 3


def test_body_is_symmetric_top_to_bottom():
    rows = pixel_rounded_rows(60, 30, step=3, corner_steps=2)
    insets = [left for left, _, _, _ in rows]
    assert insets == insets[::-1]


def test_rows_are_horizontally_centred():
    for left, _, right, _ in pixel_rounded_rows(60, 30, step=3, corner_steps=2):
        assert left == 60 - right


def test_rows_tile_the_full_height():
    rows = pixel_rounded_rows(60, 30, step=3, corner_steps=2)
    assert rows[0][1] == 0
    assert rows[-1][3] == 30
    for previous, current in pairwise(rows):
        assert previous[3] == current[1]


def test_a_height_that_is_not_a_multiple_of_the_step_still_fits():
    rows = pixel_rounded_rows(60, 31, step=3, corner_steps=2)
    assert rows[-1][3] == 31


def test_square_corners_when_no_stepping_is_asked_for():
    rows = pixel_rounded_rows(60, 30, step=3, corner_steps=0)
    assert all(left == 0 and right == 60 for left, _, right, _ in rows)


def test_meter_is_flat_at_silence():
    heights = meter_heights(0.0)
    assert len(heights) == hud._METER_BARS
    assert all(height == pytest.approx(0.08) for height in heights)


def test_meter_rises_with_level():
    quiet = meter_heights(0.02)
    loud = meter_heights(0.4)
    assert max(loud) > max(quiet)


def test_meter_stays_within_bounds():
    for level in (-1.0, 0.0, 0.001, 0.5, 1.0, 50.0):
        assert all(0.0 <= height <= 1.0 for height in meter_heights(level))


def test_meter_arches_toward_the_middle():
    heights = meter_heights(0.3)
    middle = len(heights) // 2
    assert heights[middle] > heights[0]


def test_post_is_lossy_rather_than_blocking():
    overlay = Overlay()
    overlay._queue = queue.Queue(maxsize=2)
    for _ in range(50):
        overlay.post(OverlayState(phase=hud.LISTENING))
    assert overlay._queue.qsize() == 2


def test_drain_keeps_only_the_newest_state():
    overlay = Overlay()
    overlay._render = lambda: None
    for level in (0.1, 0.2, 0.9):
        overlay.post(OverlayState(phase=hud.LISTENING, level=level))
    overlay._drain()
    assert overlay._state.level == 0.9


def test_drain_with_nothing_queued_keeps_the_current_state():
    overlay = Overlay()
    overlay._render = lambda: None
    overlay._state = OverlayState(phase=hud.LISTENING, level=0.5)
    overlay._drain()
    assert overlay._state.level == 0.5


def test_post_phase_carries_the_email_flag():
    overlay = Overlay()
    overlay._render = lambda: None
    overlay.post_phase(hud.FORMATTING, {"email": True})
    overlay._drain()
    assert overlay._state.email is True


def test_post_phase_reads_email_from_an_inserted_mode():
    overlay = Overlay()
    overlay._render = lambda: None
    overlay.post_phase(hud.INSERTED, {"mode": "email"})
    overlay._drain()
    assert overlay._state.email is True


def test_levels_are_ignored_when_not_recording():
    overlay = Overlay()
    overlay._render = lambda: None
    overlay._state = OverlayState(phase=hud.IDLE)
    overlay.post_level(0.9)
    overlay._drain()
    assert overlay._state.level == 0.0

    overlay._state = OverlayState(phase=hud.LISTENING)
    overlay.post_level(0.9)
    overlay._drain()
    assert overlay._state.level == 0.9


@pytest.mark.parametrize("phase", [hud.LATCHED, hud.TRANSCRIBING])
def test_a_level_update_never_replaces_a_newer_phase(phase):
    overlay = Overlay()
    overlay._render = lambda: None
    overlay._state = OverlayState(phase=hud.LISTENING)
    overlay.post_phase(phase)
    overlay.post_level(0.9)
    overlay._drain()
    assert overlay._state.phase == phase


def test_loading_dismisses_itself():
    assert hud.LOADING in hud._SELF_DISMISSING


@pytest.mark.parametrize(
    "reason", ["PARTIAL TEXT", "TIMED OUT", "AUDIO LOST", "MIC ERROR", "NOT PASTED"]
)
def test_a_short_error_reason_is_shown(reason):
    overlay = Overlay()
    overlay._render = lambda: None
    overlay.post_phase(hud.ERROR, {"reason": reason})
    overlay._drain()
    assert phase_label(overlay._state) == reason
    assert len(reason) <= hud.LABEL_BUDGET


def test_work_area_is_sane():
    (left, top, right, bottom), scale = hud.target_monitor()
    assert right > left and bottom > top and scale >= 1.0


def test_focus_guard_tolerates_a_missing_window():
    hud.make_click_through_and_unfocusable(0)


def test_dpi_awareness_is_idempotent():
    hud.set_dpi_awareness()
    hud.set_dpi_awareness()


def test_shutdown_falls_back_when_the_overlay_cannot_start():
    from oat_notes.webapp.bootstrap import await_shutdown

    class BrokenOverlay:
        def run(self, should_stop):
            raise RuntimeError("no display")

    class FakeState:
        shutdown = threading.Event()

    state = FakeState()
    threading.Timer(0.05, state.shutdown.set).start()
    await_shutdown(state, BrokenOverlay(), show_overlay=True)


def test_shutdown_skips_the_overlay_when_disabled():
    from oat_notes.webapp.bootstrap import await_shutdown

    class ExplodingOverlay:
        def run(self, should_stop):
            raise AssertionError("overlay should not have been started")

    class FakeState:
        shutdown = threading.Event()

    state = FakeState()
    state.shutdown.set()
    await_shutdown(state, ExplodingOverlay(), show_overlay=False)


def test_turning_the_hud_off_hides_it_and_turning_it_on_shows_it_again():
    wanted = [True]
    drawn = []
    overlay = Overlay(enabled=lambda: wanted[0])
    overlay._render = lambda: drawn.append(overlay._state.phase)
    overlay._hide = lambda: drawn.append("hidden")
    overlay.post_phase(hud.LATCHED)
    overlay._drain()
    wanted[0] = False
    overlay._drain()
    wanted[0] = True
    overlay.post_level(0.5)
    overlay._drain()
    assert drawn == [hud.LATCHED, "hidden", hud.LATCHED]


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("work", [(0, 0, 1920, 1040), (-2560, -200, 0, 1200)])
def test_the_pill_grows_with_display_scaling_and_stays_on_its_monitor(work, scale):
    width, height, x, y = hud.placement(work, scale)
    assert (width, height) == (round(174 * scale), round(30 * scale))
    assert work[0] <= x and x + width <= work[2]
    assert work[1] <= y and y + height <= work[3]


class FakeRoot:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append(name)

    def wm_frame(self):
        return "0x10"


class FakeUser32:
    def __init__(self):
        self.shown = []
        self.GetForegroundWindow = lambda: 0

    def SetWindowPos(self, hwnd, after, x, y, cx, cy, flags):
        self.shown.append(("pos", flags & 0x0010))

    def ShowWindow(self, hwnd, how):
        self.shown.append(("show", how))


def test_showing_and_hiding_on_windows_never_activates_the_hud(monkeypatch):
    user32 = FakeUser32()
    monkeypatch.setattr(hud.sys, "platform", "win32")
    monkeypatch.setattr(
        hud.ctypes, "windll", SimpleNamespace(user32=user32), raising=False
    )
    overlay = Overlay()
    overlay._root = FakeRoot()
    overlay._position = lambda: None
    overlay._show()
    overlay._hide()
    assert user32.shown == [("pos", 0x0010), ("show", 0)]
    assert "deiconify" not in overlay._root.calls
    assert "withdraw" not in overlay._root.calls


class FakeCanvas:
    def __init__(self):
        self.fonts = []
        self.scaled = []

    def create_text(self, *a, **k):
        self.fonts.append(k["font"])

    def scale(self, *a):
        self.scaled.append(a)

    def create_rectangle(self, *a, **k):
        pass

    def delete(self, *a):
        pass


def test_text_is_sized_in_pixels_so_it_scales_with_the_pill():
    overlay = Overlay()
    overlay._canvas = FakeCanvas()
    overlay._scale = 2.0
    overlay._draw()
    assert overlay._canvas.fonts == [("Consolas", -22, "bold")]
    assert overlay._canvas.scaled == [("all", 0, 0, 2.0, 2.0)]


def test_the_pill_moves_to_the_monitor_where_the_next_dictation_starts():
    overlay = Overlay()
    moves = []
    overlay._position = lambda: moves.append(overlay._state.phase)
    overlay._draw = lambda: None
    overlay._schedule_hide = lambda: None
    overlay._visible = True
    overlay._state = OverlayState(phase=hud.INSERTED)
    overlay.post_phase(hud.LISTENING)
    overlay._drain()
    overlay.post_level(0.5)
    overlay._drain()
    assert moves == [hud.LISTENING]


def test_a_hud_that_is_off_is_not_mapped_until_it_is_turned_on():
    wanted = [False]
    mapped = []
    overlay = Overlay(enabled=lambda: wanted[0])
    overlay._hide = lambda: None

    def prepare():
        overlay._needs_preparing = False
        mapped.append(True)

    overlay._prepare_hidden_window = prepare
    overlay._needs_preparing = True
    overlay._drain()
    assert mapped == []
    wanted[0] = True
    overlay._drain()
    overlay._drain()
    assert mapped == [True]
