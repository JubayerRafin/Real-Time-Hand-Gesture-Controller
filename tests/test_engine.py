import pytest

from gesture_controller.config import DEFAULT_BINDINGS, ActionsConfig, CursorConfig, ScrollConfig
from gesture_controller.cursor import CursorMapper, Region
from gesture_controller.engine import ControlEngine
from gesture_controller.gestures import Gesture
from gesture_controller.smoothing import make_point_filter
from handfactory import at_tip, make_hand


class RecordingBackend:
    def __init__(self):
        self.calls = []

    def screen_size(self):
        return (1000, 1000)

    def move_to(self, x, y):
        self.calls.append(("move", x, y))

    def mouse_down(self):
        self.calls.append(("down",))

    def mouse_up(self):
        self.calls.append(("up",))

    def click(self, button="left"):
        self.calls.append(("click", button))

    def scroll(self, clicks):
        self.calls.append(("scroll", clicks))

    def press(self, key):
        self.calls.append(("press", key))

    def kinds(self):
        return [c[0] for c in self.calls if c[0] != "move"]


@pytest.fixture
def setup():
    backend = RecordingBackend()
    engine = ControlEngine(
        backend,
        CursorMapper(Region(0.0, 0.0, 1.0, 1.0), (1000, 1000), edge_margin_px=0),
        make_point_filter(CursorConfig(filter="none")),
        DEFAULT_BINDINGS,
        ActionsConfig(drag_hold_s=0.3, cooldown_s=0.8, repeat_interval_s=0.25),
        ScrollConfig(speed=100.0, deadzone=0.01),
    )
    return engine, backend


POINT = make_hand(index=True)
PINCH = make_hand(index=True, pinch_with="index")
VICTORY = make_hand(index=True, middle=True)


def test_point_moves_cursor_to_fingertip(setup):
    engine, backend = setup
    engine.update(Gesture.POINT, at_tip(POINT, 0.25, 0.75), 0.0)
    assert backend.calls[-1] == ("move", 250, 749)  # 0.75 * 999
    engine.update(Gesture.POINT, at_tip(POINT, 0.5, 0.5), 0.03)
    assert backend.calls[-1] == ("move", 500, 500)


def test_quick_pinch_clicks_on_release_without_moving(setup):
    engine, backend = setup
    engine.update(Gesture.POINT, at_tip(POINT, 0.3, 0.3), 0.0)
    moves_before = len([c for c in backend.calls if c[0] == "move"])
    engine.update(Gesture.PINCH, at_tip(PINCH, 0.35, 0.35), 0.05)
    engine.update(Gesture.PINCH, at_tip(PINCH, 0.36, 0.36), 0.10)
    assert backend.kinds() == []
    engine.update(Gesture.POINT, at_tip(POINT, 0.3, 0.3), 0.20)
    assert backend.kinds() == ["click"]
    assert backend.calls[moves_before] == ("click", "left")


def test_held_pinch_drags_then_releases(setup):
    engine, backend = setup
    engine.update(Gesture.POINT, at_tip(POINT, 0.5, 0.5), 0.0)
    engine.update(Gesture.PINCH, at_tip(PINCH, 0.5, 0.5), 0.1)
    events = engine.update(Gesture.PINCH, at_tip(PINCH, 0.5, 0.5), 0.45)
    assert events == ["drag_start"] and engine.dragging
    engine.update(Gesture.PINCH, at_tip(PINCH, 0.6, 0.5), 0.5)
    assert backend.calls[-1] == ("move", 600, 500)  # moved relative to the frozen cursor
    engine.update(Gesture.OPEN_PALM, at_tip(POINT, 0.6, 0.5), 0.6)
    assert backend.kinds() == ["down", "up"]


def test_losing_hand_mid_pinch_does_not_click(setup):
    engine, backend = setup
    engine.update(Gesture.PINCH, PINCH, 0.0)
    engine.update(Gesture.NONE, None, 0.1)
    assert backend.kinds() == []


def test_losing_hand_while_dragging_releases_button(setup):
    engine, backend = setup
    engine.update(Gesture.PINCH, PINCH, 0.0)
    engine.update(Gesture.PINCH, PINCH, 0.5)
    engine.update(Gesture.NONE, None, 0.6)
    assert backend.kinds() == ["down", "up"]


def test_trigger_fires_once_and_respects_cooldown(setup):
    engine, backend = setup
    engine.update(Gesture.FIST, POINT, 0.0)
    engine.update(Gesture.FIST, POINT, 0.5)
    engine.update(Gesture.OPEN_PALM, POINT, 0.6)
    engine.update(Gesture.FIST, POINT, 0.7)  # within cooldown
    engine.update(Gesture.OPEN_PALM, POINT, 0.9)
    engine.update(Gesture.FIST, POINT, 1.0)  # after cooldown
    assert backend.calls == [("press", "playpause"), ("press", "playpause")]


def test_right_click_trigger(setup):
    engine, backend = setup
    engine.update(Gesture.MIDDLE_PINCH, POINT, 0.0)
    assert backend.calls == [("click", "right")]


def test_volume_repeats_while_held(setup):
    engine, backend = setup
    for i in range(11):  # 0.0 .. 0.5 s
        engine.update(Gesture.THUMBS_UP, POINT, i * 0.05)
    assert backend.calls == [("press", "volumeup")] * 3


def test_scroll_up_when_hand_moves_up(setup):
    engine, backend = setup
    engine.update(Gesture.VICTORY, at_tip(VICTORY, 0.5, 0.6), 0.0)
    engine.update(Gesture.VICTORY, at_tip(VICTORY, 0.5, 0.55), 0.03)  # up by 0.05 -> 5 clicks
    engine.update(Gesture.VICTORY, at_tip(VICTORY, 0.5, 0.555), 0.06)  # within dead zone
    engine.update(Gesture.VICTORY, at_tip(VICTORY, 0.5, 0.60), 0.09)  # down by 0.05 -> -5
    assert backend.calls == [("scroll", 5), ("scroll", -5)]


def test_scroll_invert():
    backend = RecordingBackend()
    engine = ControlEngine(
        backend,
        CursorMapper(Region(), (1000, 1000)),
        make_point_filter(CursorConfig(filter="none")),
        DEFAULT_BINDINGS,
        scroll_cfg=ScrollConfig(speed=100.0, invert=True),
    )
    engine.update(Gesture.VICTORY, at_tip(VICTORY, 0.5, 0.6), 0.0)
    engine.update(Gesture.VICTORY, at_tip(VICTORY, 0.5, 0.5), 0.03)
    assert backend.calls == [("scroll", -10)]


def test_pause_blocks_actions_and_releases_drag(setup):
    engine, backend = setup
    engine.update(Gesture.PINCH, PINCH, 0.0)
    engine.update(Gesture.PINCH, PINCH, 0.5)
    engine.set_paused(True)
    engine.update(Gesture.FIST, POINT, 1.0)
    assert backend.kinds() == ["down", "up"]
    engine.set_paused(False)
    engine.update(Gesture.FIST, POINT, 2.0)
    assert backend.kinds()[-1] == "press"


def test_unbound_and_none_gestures_do_nothing(setup):
    engine, backend = setup
    engine.bindings.pop("rock")
    engine.update(Gesture.ROCK, POINT, 0.0)
    engine.update(Gesture.OPEN_PALM, POINT, 0.1)
    engine.update(Gesture.NONE, POINT, 0.2)
    assert backend.calls == []


def test_release_without_drag_is_noop(setup):
    engine, _ = setup
    assert engine.release() == []
