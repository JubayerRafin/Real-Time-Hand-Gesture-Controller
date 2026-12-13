"""Main loop: camera -> tracker -> classifier -> stabiliser -> engine -> OS."""

from __future__ import annotations

import logging
import time
from typing import Any

from gesture_controller.actions import ActionBackend, DryRunBackend, PyAutoGUIBackend
from gesture_controller.calibration import compute_region, load_region, save_region
from gesture_controller.config import AppConfig, calibration_path
from gesture_controller.cursor import CursorMapper, Region
from gesture_controller.engine import ControlEngine
from gesture_controller.gestures import Gesture, make_classifier
from gesture_controller.landmarks import HandLandmark
from gesture_controller.smoothing import make_point_filter
from gesture_controller.stabilizer import GestureStabilizer
from gesture_controller.timing import FpsMeter, StageTimer

log = logging.getLogger(__name__)
WINDOW = "Gesture Controller"


def active_region(config: AppConfig) -> Region:
    saved = load_region(calibration_path(config))
    if saved is not None:
        log.info("using calibrated region %s", saved)
        return saved
    c = config.cursor
    return Region(c.x_min, c.y_min, c.x_max, c.y_max)


def make_backend(dry_run: bool) -> ActionBackend:
    if dry_run:
        return DryRunBackend()
    try:
        return PyAutoGUIBackend()
    except Exception as exc:  # pyautogui raises different errors per OS without a display
        raise SystemExit(f"cannot control the mouse/keyboard here ({exc}). Try --dry-run.") from exc


def _prepare(frame: Any, mirror: bool) -> tuple[Any, Any]:
    import cv2

    if mirror:
        frame = cv2.flip(frame, 1)
    return frame, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def run(config: AppConfig, dry_run: bool = False, max_frames: int | None = None) -> int:
    import cv2

    from gesture_controller.camera import ThreadedCamera
    from gesture_controller.tracker import make_tracker

    backend = make_backend(dry_run)
    region = active_region(config)
    mapper = CursorMapper(region, backend.screen_size(), config.cursor.sensitivity, config.cursor.edge_margin_px)
    engine = ControlEngine(
        backend,
        mapper,
        make_point_filter(config.cursor),
        config.bindings,
        config.actions,
        config.scroll,
    )
    classifier = make_classifier(config.classifier)
    stabilizer = GestureStabilizer(config.stabilizer.stable_frames)
    fps, timer = FpsMeter(), StageTimer()
    show = config.overlay.enabled

    camera = ThreadedCamera(config.camera)
    tracker = make_tracker(config.classifier.backend, config.tracking, mode="video")
    t0 = time.perf_counter()
    frame_id, frames = 0, 0
    try:
        while max_frames is None or frames < max_frames:
            timer.start()
            frame_id, raw = camera.read(frame_id)
            frame, rgb = _prepare(raw, config.camera.mirror)
            timer.lap("capture")
            now = time.perf_counter()
            result = tracker.process(rgb, int((now - t0) * 1000))
            timer.lap("tracking")
            hand = result.hand
            gesture = stabilizer.update(classifier.classify(hand, result.recognizer_label), hand is not None)
            timer.lap("classify")
            events = engine.update(gesture, hand, now)
            for event in events:
                log.info("%s -> %s", gesture.value, event)
            timer.lap("actions")
            fps.tick()
            frames += 1
            if show:
                action, _ = engine.action_for(gesture)
                draw_region = mapper.region
                from gesture_controller.overlay import draw_overlay

                draw_overlay(
                    frame,
                    hand,
                    gesture,
                    action,
                    engine.last_event,
                    fps.fps,
                    draw_region,
                    engine.paused,
                    dict(timer.ms) if config.overlay.show_timings else None,
                )
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    engine.set_paused(not engine.paused)
                    log.info("paused" if engine.paused else "resumed")
                timer.lap("draw")
    except KeyboardInterrupt:
        pass
    finally:
        engine.release()
        tracker.close()
        camera.close()
        if show:
            cv2.destroyAllWindows()
    return 0


def calibrate(config: AppConfig, seconds: float = 8.0) -> int:
    """Record the index fingertip while the user sweeps the area they want to use."""
    import cv2

    from gesture_controller.camera import ThreadedCamera
    from gesture_controller.tracker import HandTracker

    camera = ThreadedCamera(config.camera)
    tracker = HandTracker(config.tracking, mode="video")
    points: list[tuple[float, float]] = []
    t0 = time.perf_counter()
    frame_id = 0
    print(f"Calibration: point with your index finger and sweep it over the area you want to use ({seconds:.0f} s).")
    try:
        while (elapsed := time.perf_counter() - t0) < seconds:
            frame_id, raw = camera.read(frame_id)
            frame, rgb = _prepare(raw, config.camera.mirror)
            result = tracker.process(rgb, int(elapsed * 1000))
            if result.hand is not None:
                tip = result.hand[HandLandmark.INDEX_TIP]
                points.append((tip.x, tip.y))
                h, w = frame.shape[:2]
                for x, y in points[-200:]:
                    cv2.circle(frame, (int(x * w), int(y * h)), 2, (230, 200, 40), -1)
            cv2.putText(
                frame,
                f"Sweep your fingertip: {seconds - elapsed:4.1f} s",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                print("Calibration cancelled.")
                return 1
    finally:
        tracker.close()
        camera.close()
        cv2.destroyAllWindows()
    try:
        region = compute_region(points)
    except ValueError as exc:
        print(f"Calibration failed: {exc}")
        return 1
    path = calibration_path(config)
    save_region(region, path)
    print(f"Saved active region {region} to {path}")
    return 0


__all__ = ["Gesture", "active_region", "calibrate", "run"]
