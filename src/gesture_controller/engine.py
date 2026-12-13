"""Control state machine: turns stable gestures into actions.

See docs/LLD.md section 3.8 for the behaviour of each action kind.
"""

from __future__ import annotations

from collections.abc import Mapping

from gesture_controller.actions import ACTIONS, ActionBackend, ActionSpec
from gesture_controller.config import ActionsConfig, ScrollConfig
from gesture_controller.cursor import CursorMapper
from gesture_controller.gestures import Gesture
from gesture_controller.landmarks import Hand
from gesture_controller.landmarks import HandLandmark as L
from gesture_controller.smoothing import PointFilter


def _midpoint(hand: Hand, a: int, b: int) -> tuple[float, float]:
    pa, pb = hand[a], hand[b]
    return (pa.x + pb.x) / 2, (pa.y + pb.y) / 2


class ControlEngine:
    def __init__(
        self,
        backend: ActionBackend,
        mapper: CursorMapper,
        point_filter: PointFilter,
        bindings: Mapping[str, str],
        actions_cfg: ActionsConfig | None = None,
        scroll_cfg: ScrollConfig | None = None,
    ) -> None:
        self.backend = backend
        self.mapper = mapper
        self.filter = point_filter
        self.bindings = dict(bindings)
        self.actions_cfg = actions_cfg or ActionsConfig()
        self.scroll_cfg = scroll_cfg or ScrollConfig()

        self.paused = False
        self.active = Gesture.NONE
        self.active_since = 0.0
        self.cursor: tuple[int, int] | None = None
        self.dragging = False
        self._drag_origin: tuple[float, float] = (0.0, 0.0)
        self._drag_ref: tuple[float, float] = (0.0, 0.0)
        self._scroll_anchor: float | None = None
        self._last_fire: dict[str, float] = {}
        self._last_repeat = 0.0
        self.last_event = ""

    # ------------------------------------------------------------------ public
    def action_for(self, gesture: Gesture) -> tuple[str, ActionSpec]:
        name = self.bindings.get(gesture.value, "none")
        return name, ACTIONS[name]

    def set_paused(self, paused: bool) -> list[str]:
        events: list[str] = []
        if paused and not self.paused:
            events += self.release()
            self.active = Gesture.NONE
        self.paused = paused
        return events

    def release(self) -> list[str]:
        """Release a held mouse button (on pause or shutdown)."""
        if self.dragging:
            self.backend.mouse_up()
            self.dragging = False
            return self._emit("mouse_up")
        return []

    def update(self, gesture: Gesture, hand: Hand | None, t: float) -> list[str]:
        """Process one frame. Returns short descriptions of actions performed."""
        if self.paused:
            return []
        events: list[str] = []
        if hand is None:
            self.filter.reset()
            if self.active is not Gesture.NONE:
                events += self._end(self.active, t, hand_visible=False)
                self.active = Gesture.NONE
            return events
        if gesture != self.active:
            events += self._end(self.active, t, hand_visible=True)
            self.active = gesture
            self.active_since = t
            events += self._start(gesture, hand, t)
        else:
            events += self._hold(gesture, hand, t)
        return events

    # ----------------------------------------------------------------- helpers
    def _emit(self, text: str) -> list[str]:
        self.last_event = text
        return [text]

    def _move(self, x: float, y: float, t: float) -> None:
        fx, fy = self.filter(x, y, t)
        pos = (round(fx), round(fy))
        if pos != self.cursor:
            self.backend.move_to(*pos)
            self.cursor = pos

    def _fire(self, name: str, spec: ActionSpec) -> list[str]:
        if spec.button:
            self.backend.click(spec.button)
        elif spec.key:
            self.backend.press(spec.key)
        return self._emit(name)

    def _start(self, gesture: Gesture, hand: Hand, t: float) -> list[str]:
        name, spec = self.action_for(gesture)
        if spec.kind == "cursor":
            tip = hand[L.INDEX_TIP]
            self._move(*self.mapper.to_screen(tip.x, tip.y), t)
        elif spec.kind == "click":
            self.dragging = False  # cursor stays frozen until a drag starts
        elif spec.kind == "scroll":
            self._scroll_anchor = _midpoint(hand, L.INDEX_TIP, L.MIDDLE_TIP)[1]
        elif spec.kind == "trigger":
            last = self._last_fire.get(name)
            if last is None or t - last >= self.actions_cfg.cooldown_s:
                self._last_fire[name] = t
                return self._fire(name, spec)
        elif spec.kind == "repeat":
            self._last_repeat = t
            return self._fire(name, spec)
        return []

    def _hold(self, gesture: Gesture, hand: Hand, t: float) -> list[str]:
        name, spec = self.action_for(gesture)
        if spec.kind == "cursor":
            tip = hand[L.INDEX_TIP]
            self._move(*self.mapper.to_screen(tip.x, tip.y), t)
        elif spec.kind == "click":
            mid = self.mapper.to_screen(*_midpoint(hand, L.THUMB_TIP, L.INDEX_TIP))
            if not self.dragging and t - self.active_since >= self.actions_cfg.drag_hold_s:
                self.backend.mouse_down()
                self.dragging = True
                self._drag_origin = self.cursor or mid
                self._drag_ref = mid
                self.filter.reset()
                return self._emit("drag_start")
            if self.dragging:
                ox, oy = self._drag_origin
                rx, ry = self._drag_ref
                tx = min(max(ox + mid[0] - rx, 0), self.mapper.width - 1)
                ty = min(max(oy + mid[1] - ry, 0), self.mapper.height - 1)
                self._move(tx, ty, t)
        elif spec.kind == "scroll" and self._scroll_anchor is not None:
            y = _midpoint(hand, L.INDEX_TIP, L.MIDDLE_TIP)[1]
            delta = self._scroll_anchor - y  # hand moved up -> positive -> scroll up
            if abs(delta) >= self.scroll_cfg.deadzone:
                # round() first so float noise (0.05 * 100 = 4.999...) does not lose a click
                clicks = int(round(delta * self.scroll_cfg.speed, 6))
                if clicks:
                    self._scroll_anchor -= clicks / self.scroll_cfg.speed
                    self.backend.scroll(-clicks if self.scroll_cfg.invert else clicks)
                    return self._emit(f"scroll {clicks:+d}")
        elif spec.kind == "repeat" and t - self._last_repeat >= self.actions_cfg.repeat_interval_s:
            self._last_repeat = t
            return self._fire(name, spec)
        return []

    def _end(self, gesture: Gesture, t: float, hand_visible: bool) -> list[str]:
        _, spec = self.action_for(gesture)
        events: list[str] = []
        if spec.kind == "click":
            if self.dragging:
                self.backend.mouse_up()
                self.dragging = False
                events += self._emit("drag_end")
            elif hand_visible:
                self.backend.click("left")
                events += self._emit("left_click")
        elif spec.kind == "scroll":
            self._scroll_anchor = None
        if spec.kind != "cursor":
            # The pointing fingertip moved while doing something else; start smoothing afresh.
            self.filter.reset()
        return events
