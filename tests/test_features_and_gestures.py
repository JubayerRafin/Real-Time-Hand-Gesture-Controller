import pytest

from gesture_controller.config import ClassifierConfig
from gesture_controller.features import extract_features, finger_reach, finger_straightness
from gesture_controller.gestures import (
    Gesture,
    RecognizerClassifier,
    RuleClassifier,
    make_classifier,
    recognizer_to_gesture,
)
from gesture_controller.landmarks import Hand, Point
from handfactory import make_hand, mirror, transform

CFG = ClassifierConfig()

CASES = {
    Gesture.OPEN_PALM: dict(index=True, middle=True, ring=True, pinky=True, thumb="out"),
    Gesture.FIST: dict(),
    Gesture.POINT: dict(index=True),
    Gesture.VICTORY: dict(index=True, middle=True),
    Gesture.THREE: dict(index=True, middle=True, ring=True),
    Gesture.ROCK: dict(index=True, pinky=True),
    Gesture.THUMBS_UP: dict(thumb="up"),
    Gesture.PINCH: dict(index=True, pinch_with="index"),
    Gesture.MIDDLE_PINCH: dict(index=True, middle=True, pinch_with="middle"),
}


def classify(hand):
    return RuleClassifier(CFG).classify(hand)


def test_straightness_and_reach_of_straight_and_curled_fingers():
    hand = make_hand(index=True)
    assert finger_straightness(hand, "index") == pytest.approx(1.0)
    assert finger_straightness(hand, "middle") < 0.4
    assert finger_reach(hand, "index") > 1.5
    assert finger_reach(hand, "middle") < 1.0


def test_features_report_extended_fingers():
    f = extract_features(make_hand(index=True, middle=True, thumb="out"), CFG)
    assert f.extended == {"thumb": True, "index": True, "middle": True, "ring": False, "pinky": False}
    assert f.finger_pattern == (True, True, False, False)


@pytest.mark.parametrize("expected", list(CASES))
def test_each_gesture(expected):
    assert classify(make_hand(**CASES[expected])) is expected


def test_thumbs_down_is_thumbs_up_upside_down():
    assert classify(transform(make_hand(thumb="up"), angle_deg=180)) is Gesture.THUMBS_DOWN


@pytest.mark.parametrize("expected", [g for g in CASES if g not in (Gesture.THUMBS_UP,)])
@pytest.mark.parametrize("angle", [-40, -15, 20, 45])
def test_rotation_invariance(expected, angle):
    assert classify(transform(make_hand(**CASES[expected]), angle_deg=angle)) is expected


@pytest.mark.parametrize("expected", list(CASES))
@pytest.mark.parametrize("scale", [0.4, 0.7, 1.5])
def test_scale_invariance(expected, scale):
    assert classify(transform(make_hand(**CASES[expected]), scale=scale)) is expected


@pytest.mark.parametrize("expected", list(CASES))
def test_left_hand(expected):
    assert classify(mirror(make_hand(**CASES[expected]))) is expected


def test_fist_is_not_mistaken_for_pinch_even_with_large_threshold():
    cfg = ClassifierConfig(pinch_threshold=0.6)
    assert RuleClassifier(cfg).classify(make_hand()) is Gesture.FIST


def test_thumb_out_to_the_side_with_closed_fingers_is_a_fist():
    assert classify(make_hand(thumb="out")) is Gesture.FIST


def test_unlisted_pattern_is_none():
    assert classify(make_hand(middle=True, ring=True)) is Gesture.NONE


def test_no_hand_is_none():
    assert classify(None) is Gesture.NONE


def test_degenerate_hand_does_not_crash():
    hand = Hand(tuple(Point(0.5, 0.5, 0.0) for _ in range(21)))
    assert classify(hand) in set(Gesture)


def test_hand_requires_21_landmarks():
    with pytest.raises(ValueError):
        Hand((Point(0, 0),) * 5)


def test_recognizer_label_mapping():
    assert recognizer_to_gesture("Closed_Fist", 0.9, 0.5) is Gesture.FIST
    assert recognizer_to_gesture("Victory", 0.4, 0.5) is Gesture.NONE
    assert recognizer_to_gesture("Something_New", 0.9, 0.5) is Gesture.NONE


def test_recognizer_backend_prefers_geometry_for_pinch_and_falls_back_for_three():
    clf = RecognizerClassifier(CFG)
    assert clf.classify(make_hand(index=True, pinch_with="index"), ("Pointing_Up", 0.9)) is Gesture.PINCH
    assert clf.classify(make_hand(index=True, middle=True, ring=True), ("None", 0.8)) is Gesture.THREE
    assert clf.classify(make_hand(index=True), ("Victory", 0.9)) is Gesture.VICTORY
    assert clf.classify(make_hand(index=True), None) is Gesture.NONE
    assert clf.classify(None, ("Victory", 0.9)) is Gesture.NONE


def test_make_classifier_backend():
    assert make_classifier(ClassifierConfig(backend="rules")).name == "rules"
    assert make_classifier(ClassifierConfig(backend="mediapipe")).name == "mediapipe"
