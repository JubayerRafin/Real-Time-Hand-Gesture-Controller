"""Gesture labels and the two classifier backends.

* ``RuleClassifier``: finger-state rules on landmark geometry (default).
* ``recognizer_to_gesture``: maps MediaPipe Gesture Recognizer labels, used by the
  ``mediapipe`` backend together with the geometric pinch rules.
"""

from __future__ import annotations

from enum import Enum

from gesture_controller.config import ClassifierConfig
from gesture_controller.features import HandFeatures, extract_features
from gesture_controller.landmarks import Hand


class Gesture(str, Enum):
    NONE = "none"
    OPEN_PALM = "open_palm"
    FIST = "fist"
    POINT = "point"
    VICTORY = "victory"
    THREE = "three"
    ROCK = "rock"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    PINCH = "pinch"
    MIDDLE_PINCH = "middle_pinch"

    def __str__(self) -> str:
        return self.value


_PATTERNS: dict[tuple[bool, bool, bool, bool], Gesture] = {
    (True, True, True, True): Gesture.OPEN_PALM,
    (True, False, False, False): Gesture.POINT,
    (True, True, False, False): Gesture.VICTORY,
    (True, True, True, False): Gesture.THREE,
    (True, False, False, True): Gesture.ROCK,
}

#: MediaPipe Gesture Recognizer canned labels -> our gestures.
RECOGNIZER_LABELS: dict[str, Gesture] = {
    "None": Gesture.NONE,
    "Closed_Fist": Gesture.FIST,
    "Open_Palm": Gesture.OPEN_PALM,
    "Pointing_Up": Gesture.POINT,
    "Thumb_Up": Gesture.THUMBS_UP,
    "Thumb_Down": Gesture.THUMBS_DOWN,
    "Victory": Gesture.VICTORY,
    "ILoveYou": Gesture.NONE,
}


def pinch_gesture(features: HandFeatures, cfg: ClassifierConfig) -> Gesture | None:
    """Pinch decisions shared by both backends (the recognizer has no pinch class).

    When the thumb is close to both fingertips, the closer one wins.
    """
    r = features.reach
    index_ok = features.pinch_index < cfg.pinch_threshold and r["index"] >= cfg.pinch_min_reach
    middle_ok = features.pinch_middle < cfg.pinch_threshold and r["middle"] >= cfg.pinch_min_reach
    if index_ok and (not middle_ok or features.pinch_index <= features.pinch_middle):
        return Gesture.PINCH
    if middle_ok:
        return Gesture.MIDDLE_PINCH
    return None


def classify_features(features: HandFeatures, cfg: ClassifierConfig) -> Gesture:
    pinch = pinch_gesture(features, cfg)
    if pinch is not None:
        return pinch
    pattern = features.finger_pattern
    if pattern == (False, False, False, False):
        if features.extended["thumb"] and features.thumb_direction == "up":
            return Gesture.THUMBS_UP
        if features.extended["thumb"] and features.thumb_direction == "down":
            return Gesture.THUMBS_DOWN
        return Gesture.FIST
    return _PATTERNS.get(pattern, Gesture.NONE)


class RuleClassifier:
    """Default backend: geometry rules, no training data needed."""

    name = "rules"

    def __init__(self, cfg: ClassifierConfig) -> None:
        self.cfg = cfg

    def classify(self, hand: Hand | None, recognizer_label: tuple[str, float] | None = None) -> Gesture:
        if hand is None:
            return Gesture.NONE
        return classify_features(extract_features(hand, self.cfg), self.cfg)


def recognizer_to_gesture(label: str, score: float, min_score: float) -> Gesture:
    if score < min_score:
        return Gesture.NONE
    return RECOGNIZER_LABELS.get(label, Gesture.NONE)


class RecognizerClassifier:
    """MediaPipe Gesture Recognizer labels, plus geometry for pinch, three and rock."""

    name = "mediapipe"

    def __init__(self, cfg: ClassifierConfig) -> None:
        self.cfg = cfg

    def classify(self, hand: Hand | None, recognizer_label: tuple[str, float] | None = None) -> Gesture:
        if hand is None:
            return Gesture.NONE
        features = extract_features(hand, self.cfg)
        pinch = pinch_gesture(features, self.cfg)
        if pinch is not None:
            return pinch
        gesture = Gesture.NONE
        if recognizer_label is not None:
            gesture = recognizer_to_gesture(*recognizer_label, self.cfg.min_recognizer_score)
        if gesture is Gesture.NONE:
            fallback = classify_features(features, self.cfg)
            if fallback in (Gesture.THREE, Gesture.ROCK):
                return fallback
        return gesture


def make_classifier(cfg: ClassifierConfig) -> RuleClassifier | RecognizerClassifier:
    if cfg.backend == "mediapipe":
        return RecognizerClassifier(cfg)
    return RuleClassifier(cfg)
