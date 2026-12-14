"""On-screen preview: skeleton, active region, gesture and status."""

from __future__ import annotations

from typing import Any

from gesture_controller.cursor import Region
from gesture_controller.gestures import Gesture
from gesture_controller.landmarks import HAND_CONNECTIONS, Hand

GREEN = (80, 220, 100)
CYAN = (230, 200, 40)
WHITE = (255, 255, 255)
GREY = (160, 160, 160)
RED = (60, 60, 230)
NAVY = (60, 30, 10)


def _text(cv2: Any, frame: Any, text: str, org: tuple[int, int], color=WHITE, scale=0.6) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_overlay(
    frame: Any,
    hand: Hand | None,
    gesture: Gesture,
    action: str,
    last_event: str,
    fps: float,
    region: Region,
    paused: bool = False,
    timings: dict[str, float] | None = None,
) -> Any:
    import cv2

    h, w = frame.shape[:2]
    cv2.rectangle(
        frame,
        (int(region.x_min * w), int(region.y_min * h)),
        (int(region.x_max * w), int(region.y_max * h)),
        CYAN,
        1,
    )
    if hand is not None:
        pts = [(int(p.x * w), int(p.y * h)) for p in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], GREEN, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(frame, p, 5 if i in (4, 8, 12, 16, 20) else 3, CYAN, -1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (w, 64), NAVY, -1)
    state = "PAUSED" if paused else gesture.value.replace("_", " ")
    _text(cv2, frame, f"Gesture: {state}", (10, 24), RED if paused else WHITE, 0.7)
    _text(cv2, frame, f"Action: {action}", (10, 52), GREY)
    _text(cv2, frame, f"{fps:5.1f} FPS", (w - 120, 24), GREEN)
    if last_event:
        _text(cv2, frame, last_event, (w - 200, 52), CYAN)
    if timings:
        y = 90
        for stage, ms in timings.items():
            _text(cv2, frame, f"{stage}: {ms:5.1f} ms", (10, y), GREY, 0.5)
            y += 20
    _text(cv2, frame, "p: pause   q/Esc: quit", (10, h - 12), GREY, 0.5)
    return frame
