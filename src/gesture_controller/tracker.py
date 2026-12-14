"""MediaPipe Tasks wrappers (CPU). MediaPipe is imported lazily.

MediaPipe 1.x removed the legacy ``mp.solutions.hands`` Python API, so this module
uses the Tasks API: ``HandLandmarker`` for the ``rules`` backend and
``GestureRecognizer`` (which also returns landmarks) for the ``mediapipe`` backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gesture_controller.config import TrackingConfig
from gesture_controller.landmarks import Hand, Point
from gesture_controller.models import ensure_model


@dataclass
class TrackerResult:
    hands: list[Hand] = field(default_factory=list)
    #: Top (label, score) per hand; only filled by the recognizer tracker.
    recognizer_labels: list[tuple[str, float]] | None = None

    @property
    def hand(self) -> Hand | None:
        return self.hands[0] if self.hands else None

    @property
    def recognizer_label(self) -> tuple[str, float] | None:
        return self.recognizer_labels[0] if self.recognizer_labels else None


def _to_hands(result: Any) -> list[Hand]:
    hands = []
    for i, landmarks in enumerate(result.hand_landmarks):
        handedness, score = "Unknown", 1.0
        if result.handedness and i < len(result.handedness) and result.handedness[i]:
            top = result.handedness[i][0]
            handedness, score = top.category_name or "Unknown", float(top.score)
        points = tuple(Point(float(p.x), float(p.y), float(p.z)) for p in landmarks)
        hands.append(Hand(points, handedness, score))
    return hands


class HandTracker:
    """Hand landmarks for each frame, on CPU.

    ``mode`` is ``"video"`` for a live stream (uses tracking between frames, needs
    increasing timestamps) or ``"image"`` for independent images (evaluation).
    """

    model_name = "hand_landmarker"

    def __init__(self, cfg: TrackingConfig | None = None, mode: str = "video") -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        cfg = cfg or TrackingConfig()
        if mode not in ("video", "image"):
            raise ValueError("mode must be 'video' or 'image'")
        self._mp = mp
        self.mode = mode
        model_path = ensure_model(self.model_name, cfg.model_dir or None)
        base = mp_tasks.BaseOptions(
            model_asset_path=str(model_path),
            delegate=mp_tasks.BaseOptions.Delegate.CPU,
        )
        running_mode = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        self._task = self._create(vision, base, running_mode, cfg)
        self._last_ts = -1

    def _create(self, vision: Any, base: Any, running_mode: Any, cfg: TrackingConfig) -> Any:
        options = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=running_mode,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_detection_confidence,
            min_hand_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        return vision.HandLandmarker.create_from_options(options)

    def _run(self, image: Any, timestamp_ms: int) -> Any:
        if self.mode == "video":
            return self._task.detect_for_video(image, timestamp_ms)
        return self._task.detect(image)

    def _convert(self, result: Any) -> TrackerResult:
        return TrackerResult(_to_hands(result))

    def process(self, rgb_frame: Any, timestamp_ms: int = 0) -> TrackerResult:
        """Run on one RGB uint8 frame (H x W x 3)."""
        if self.mode == "video":
            # MediaPipe requires strictly increasing timestamps in VIDEO mode.
            timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = timestamp_ms
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        return self._convert(self._run(image, timestamp_ms))

    def close(self) -> None:
        if self._task is not None:
            self._task.close()
            self._task = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RecognizerTracker(HandTracker):
    """MediaPipe Gesture Recognizer: landmarks plus canned gesture labels."""

    model_name = "gesture_recognizer"

    def _create(self, vision: Any, base: Any, running_mode: Any, cfg: TrackingConfig) -> Any:
        options = vision.GestureRecognizerOptions(
            base_options=base,
            running_mode=running_mode,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_detection_confidence,
            min_hand_presence_confidence=cfg.min_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        return vision.GestureRecognizer.create_from_options(options)

    def _run(self, image: Any, timestamp_ms: int) -> Any:
        if self.mode == "video":
            return self._task.recognize_for_video(image, timestamp_ms)
        return self._task.recognize(image)

    def _convert(self, result: Any) -> TrackerResult:
        labels = []
        for categories in result.gestures:
            if categories:
                labels.append((categories[0].category_name or "None", float(categories[0].score)))
            else:
                labels.append(("None", 0.0))
        return TrackerResult(_to_hands(result), labels)


def make_tracker(backend: str, cfg: TrackingConfig | None = None, mode: str = "video") -> HandTracker:
    if backend == "mediapipe":
        return RecognizerTracker(cfg, mode)
    return HandTracker(cfg, mode)
