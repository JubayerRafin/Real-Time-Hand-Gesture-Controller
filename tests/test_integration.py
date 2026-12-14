"""Tests that need MediaPipe, OpenCV and the model files (run with ``-m integration``).

They download the pinned models once (about 16 MB, SHA-256 checked) but need no
camera or display.
"""

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def np():
    return pytest.importorskip("numpy")


def test_models_download_and_verify():
    pytest.importorskip("mediapipe")
    from gesture_controller.models import MODELS, ensure_model, sha256_of

    for name, spec in MODELS.items():
        path = ensure_model(name)
        assert sha256_of(path) == spec.sha256


@pytest.mark.parametrize("mode", ["video", "image"])
def test_landmarker_finds_no_hand_on_blank_frame(np, mode):
    pytest.importorskip("mediapipe")
    from gesture_controller.tracker import HandTracker

    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    with HandTracker(mode=mode) as tracker:
        for i in range(3):
            result = tracker.process(frame, i * 33)
            assert result.hand is None


def test_recognizer_finds_no_hand_on_blank_frame(np):
    pytest.importorskip("mediapipe")
    from gesture_controller.tracker import RecognizerTracker

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with RecognizerTracker(mode="video") as tracker:
        result = tracker.process(frame, 0)
    assert result.hand is None
    assert result.recognizer_label is None


def test_overlay_draws_without_a_hand(np):
    pytest.importorskip("cv2")
    from gesture_controller.cursor import Region
    from gesture_controller.gestures import Gesture
    from gesture_controller.overlay import draw_overlay

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_overlay(frame, None, Gesture.NONE, "none", "", 30.0, Region(0.15, 0.15, 0.85, 0.85))
    assert frame.any()
