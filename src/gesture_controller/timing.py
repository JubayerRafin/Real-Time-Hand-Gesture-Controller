"""Small timing helpers for FPS and per-stage latency."""

from __future__ import annotations

import time
from collections import deque


class FpsMeter:
    """Frames per second over a sliding window of frame timestamps."""

    def __init__(self, window: int = 30) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        self._times: deque[float] = deque(maxlen=window)

    def tick(self, t: float | None = None) -> float:
        self._times.append(time.perf_counter() if t is None else t)
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


class StageTimer:
    """Exponentially averaged duration of named pipeline stages, in milliseconds."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.ms: dict[str, float] = {}
        self._start = 0.0

    def start(self) -> None:
        self._start = time.perf_counter()

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        value = (now - self._start) * 1000.0
        old = self.ms.get(stage)
        self.ms[stage] = value if old is None else old + self.alpha * (value - old)
        self._start = now
