"""Maps a normalised fingertip position to screen pixels."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    """Active region of the camera frame, in normalised coordinates."""

    x_min: float = 0.0
    y_min: float = 0.0
    x_max: float = 1.0
    y_max: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.x_min < self.x_max <= 1.0 and 0.0 <= self.y_min < self.y_max <= 1.0):
            raise ValueError(f"invalid region {self}")

    def scaled(self, sensitivity: float) -> Region:
        """Shrink (sensitivity > 1) or grow (< 1) the region around its centre."""
        if sensitivity <= 0:
            raise ValueError("sensitivity must be > 0")
        cx, cy = (self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2
        hw = (self.x_max - self.x_min) / 2 / sensitivity
        hh = (self.y_max - self.y_min) / 2 / sensitivity
        return Region(
            max(0.0, cx - hw),
            max(0.0, cy - hh),
            min(1.0, cx + hw),
            min(1.0, cy + hh),
        )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class CursorMapper:
    def __init__(
        self,
        region: Region,
        screen_size: tuple[int, int],
        sensitivity: float = 1.0,
        edge_margin_px: int = 2,
    ) -> None:
        width, height = screen_size
        if width <= 0 or height <= 0:
            raise ValueError("screen size must be positive")
        self.base_region = region
        self.region = region.scaled(sensitivity)
        self.width, self.height = width, height
        self.margin = max(0, min(edge_margin_px, (min(width, height) - 1) // 2))

    def normalise(self, x: float, y: float) -> tuple[float, float]:
        """Position inside the active region, clamped to [0, 1]."""
        r = self.region
        u = (x - r.x_min) / (r.x_max - r.x_min)
        v = (y - r.y_min) / (r.y_max - r.y_min)
        return _clamp(u, 0.0, 1.0), _clamp(v, 0.0, 1.0)

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        """Screen position in (float) pixels, kept off the exact edges."""
        u, v = self.normalise(x, y)
        m = self.margin
        px = m + u * (self.width - 1 - 2 * m)
        py = m + v * (self.height - 1 - 2 * m)
        return px, py
