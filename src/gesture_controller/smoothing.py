"""Cursor smoothing filters.

The One Euro filter is from Casiez, Roussel and Vogel, "1€ Filter: A Simple
Speed-based Low-pass Filter for Noisy Input in Interactive Systems", CHI 2012.
"""

from __future__ import annotations

import math
from typing import Protocol

from gesture_controller.config import CursorConfig


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """One-dimensional One Euro filter."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoffs must be > 0")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t = x, t
            return x
        dt = t - self._t
        if dt <= 0:
            return self._x
        dx = (x - self._x) / dt
        self._dx += _alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += _alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x


class ExponentialFilter:
    """Simple exponential moving average (time independent)."""

    def __init__(self, alpha: float = 0.35) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None

    def __call__(self, x: float, t: float) -> float:
        self._x = x if self._x is None else self._x + self.alpha * (x - self._x)
        return self._x


class PassThroughFilter:
    def reset(self) -> None:
        pass

    def __call__(self, x: float, t: float) -> float:
        return x


class ScalarFilter(Protocol):
    def reset(self) -> None: ...

    def __call__(self, x: float, t: float) -> float: ...


class PointFilter:
    """Applies one scalar filter per axis."""

    def __init__(self, fx: ScalarFilter, fy: ScalarFilter) -> None:
        self.fx, self.fy = fx, fy

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        return self.fx(x, t), self.fy(y, t)


def make_point_filter(cfg: CursorConfig) -> PointFilter:
    if cfg.filter == "one_euro":
        return PointFilter(
            OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff),
            OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff),
        )
    if cfg.filter == "ema":
        return PointFilter(ExponentialFilter(cfg.ema_alpha), ExponentialFilter(cfg.ema_alpha))
    return PointFilter(PassThroughFilter(), PassThroughFilter())
