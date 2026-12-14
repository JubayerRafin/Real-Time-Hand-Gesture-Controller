"""Webcam reader that always hands over the newest frame.

Reading on a background thread means a slow processing step never builds up a
queue of stale frames, which keeps input latency low on CPU.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from gesture_controller.config import CameraConfig


class CameraError(RuntimeError):
    pass


class ThreadedCamera:
    def __init__(self, cfg: CameraConfig) -> None:
        import cv2

        self._cv2 = cv2
        self.cap = cv2.VideoCapture(cfg.index)
        if not self.cap.isOpened():
            raise CameraError(f"could not open camera {cfg.index}; try another index with --camera 1, 2, ...")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self.cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame: Any = None
        self._frame_id = 0
        self._cond = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                failures += 1
                if failures > 50:
                    self._running = False
                time.sleep(0.01)
                continue
            failures = 0
            with self._cond:
                self._frame = frame
                self._frame_id += 1
                self._cond.notify_all()
        with self._cond:
            self._cond.notify_all()

    def read(self, last_id: int, timeout: float = 1.0) -> tuple[int, Any]:
        """Wait for a frame newer than ``last_id``; returns (frame_id, BGR frame)."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id > last_id or not self._running, timeout)
            if not self._running and self._frame_id <= last_id:
                raise CameraError("camera stopped delivering frames")
            return self._frame_id, self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
