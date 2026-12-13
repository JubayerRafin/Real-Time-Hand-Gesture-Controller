"""Rotation- and scale-invariant geometric features from 21 hand landmarks.

See docs/LLD.md section 3 for the definitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from gesture_controller.config import ClassifierConfig
from gesture_controller.landmarks import FINGER_JOINTS, FINGERS, Hand, distance
from gesture_controller.landmarks import HandLandmark as L

_EPS = 1e-9


@dataclass(frozen=True)
class HandFeatures:
    straightness: dict[str, float]
    reach: dict[str, float]
    extended: dict[str, bool]
    palm_size: float
    pinch_index: float
    pinch_middle: float
    thumb_direction: str  # "up" | "down" | "side"

    @property
    def finger_pattern(self) -> tuple[bool, bool, bool, bool]:
        """Extended state of index, middle, ring and pinky."""
        e = self.extended
        return (e["index"], e["middle"], e["ring"], e["pinky"])


def finger_straightness(hand: Hand, finger: str) -> float:
    """|first joint -> tip| divided by the length along the joints (1.0 = straight)."""
    joints = [hand[j] for j in FINGER_JOINTS[finger]]
    path = sum(distance(a, b) for a, b in pairwise(joints))
    if path < _EPS:
        return 0.0
    return distance(joints[0], joints[-1]) / path


def finger_reach(hand: Hand, finger: str) -> float:
    """|wrist -> tip| divided by |wrist -> MCP| (~2 extended, ~1 or less curled)."""
    joints = FINGER_JOINTS[finger]
    wrist = hand[L.WRIST]
    return distance(wrist, hand[joints[-1]]) / max(distance(wrist, hand[joints[0]]), _EPS)


def palm_size(hand: Hand) -> float:
    return max(distance(hand[L.WRIST], hand[L.MIDDLE_MCP]), _EPS)


def thumb_direction(hand: Hand, vertical_ratio: float) -> str:
    base, tip = hand[L.THUMB_MCP], hand[L.THUMB_TIP]
    dx, dy = tip.x - base.x, tip.y - base.y
    if -dy > abs(dx) * vertical_ratio:
        return "up"
    if dy > abs(dx) * vertical_ratio:
        return "down"
    return "side"


def extract_features(hand: Hand, cfg: ClassifierConfig) -> HandFeatures:
    size = palm_size(hand)
    straightness = {f: finger_straightness(hand, f) for f in FINGERS}
    reach = {f: finger_reach(hand, f) for f in FINGERS[1:]}

    extended: dict[str, bool] = {
        f: straightness[f] >= cfg.extend_threshold and reach[f] >= cfg.reach_threshold for f in FINGERS[1:]
    }
    # The thumb counts as extended when it is straight and its tip is well away from
    # the index finger's middle joint (a thumb tucked over a fist is close to it).
    thumb_away = distance(hand[L.THUMB_TIP], hand[L.INDEX_PIP]) / size >= cfg.thumb_out_ratio
    extended["thumb"] = straightness["thumb"] >= cfg.thumb_extend_threshold and thumb_away

    return HandFeatures(
        straightness=straightness,
        reach=reach,
        extended={f: extended[f] for f in FINGERS},
        palm_size=size,
        pinch_index=distance(hand[L.THUMB_TIP], hand[L.INDEX_TIP]) / size,
        pinch_middle=distance(hand[L.THUMB_TIP], hand[L.MIDDLE_TIP]) / size,
        thumb_direction=thumb_direction(hand, cfg.thumb_vertical_ratio),
    )
