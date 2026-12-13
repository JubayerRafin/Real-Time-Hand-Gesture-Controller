"""Builds synthetic 21-point hands with chosen finger states for tests.

Geometry is an upright right hand seen palm-on (image y grows downwards).
Fingers are either straight ("extended") or curled forward towards the camera
and back towards the palm ("curled"), using z like MediaPipe does.
"""

from __future__ import annotations

import math

from gesture_controller.landmarks import Hand, Point

WRIST = (0.50, 0.80, 0.0)
MCP = {
    "index": (0.44, 0.60, 0.0),
    "middle": (0.50, 0.58, 0.0),
    "ring": (0.56, 0.60, 0.0),
    "pinky": (0.61, 0.63, 0.0),
}
EXTENDED = ((0.0, -0.06, 0.0), (0.0, -0.10, 0.0), (0.0, -0.13, 0.0))  # pip, dip, tip offsets
CURLED = ((0.0, -0.03, -0.05), (0.0, 0.01, -0.06), (0.0, 0.03, -0.03))
THUMB_CMC = (0.45, 0.76, 0.0)
THUMB_MCP = (0.40, 0.71, 0.0)
THUMB = {
    "out": ((0.35, 0.67, 0.0), (0.30, 0.63, 0.0)),  # ip, tip
    "up": ((0.37, 0.56, 0.0), (0.34, 0.42, 0.0)),
    "folded": ((0.44, 0.68, 0.0), (0.49, 0.66, 0.0)),
}


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def make_hand(
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    thumb: str = "folded",
    pinch_with: str | None = None,
) -> Hand:
    """Build a hand. ``pinch_with`` puts the thumb tip on that finger's tip."""
    pts: list[tuple[float, float, float]] = [WRIST, THUMB_CMC, THUMB_MCP, *THUMB[thumb]]
    tips = {}
    for finger, extended in (("index", index), ("middle", middle), ("ring", ring), ("pinky", pinky)):
        base = MCP[finger]
        offsets = EXTENDED if extended else CURLED
        chain = [base, *(_add(base, o) for o in offsets)]
        pts.extend(chain)
        tips[finger] = chain[-1]
    if pinch_with is not None:
        tip = tips[pinch_with]
        pts[4] = (tip[0] - 0.008, tip[1] + 0.008, tip[2])
        pts[3] = (tip[0] - 0.05, tip[1] + 0.06, tip[2])
    return Hand(tuple(Point(*p) for p in pts))


def transform(hand: Hand, angle_deg: float = 0.0, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> Hand:
    """Rotate (image plane) and scale about the wrist, then translate."""
    cx, cy = hand[0].x, hand[0].y
    a = math.radians(angle_deg)
    cos_a, sin_a = math.cos(a), math.sin(a)
    out = []
    for p in hand.landmarks:
        x, y = (p.x - cx) * scale, (p.y - cy) * scale
        out.append(Point(cx + x * cos_a - y * sin_a + dx, cy + x * sin_a + y * cos_a + dy, p.z * scale))
    return Hand(tuple(out), hand.handedness, hand.score)


def mirror(hand: Hand) -> Hand:
    """Left hand from a right hand (horizontal flip)."""
    return Hand(tuple(Point(1.0 - p.x, p.y, p.z) for p in hand.landmarks), "Left", hand.score)


def at_tip(hand: Hand, x: float, y: float) -> Hand:
    """Translate the hand so the index fingertip lands at (x, y)."""
    tip = hand[8]
    return transform(hand, dx=x - tip.x, dy=y - tip.y)
