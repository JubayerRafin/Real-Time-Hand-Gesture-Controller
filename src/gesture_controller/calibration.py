"""Active-region calibration: learn where your hand comfortably moves.

During calibration the user points and sweeps the index fingertip over the
area they want to use. The region is the bounding box of those points, with
outliers trimmed and a little padding, saved as JSON and loaded on start.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from gesture_controller.cursor import Region

MIN_SPAN = 0.10  # a region smaller than this is almost certainly a failed calibration


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("no values")
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def compute_region(
    points: Sequence[tuple[float, float]],
    padding: float = 0.03,
    trim: float = 0.02,
) -> Region:
    """Bounding box of ``points`` with ``trim`` quantile outlier removal and padding."""
    if len(points) < 10:
        raise ValueError("need at least 10 fingertip samples to calibrate")
    xs = sorted(p[0] for p in points)
    ys = sorted(p[1] for p in points)
    x0, x1 = _percentile(xs, trim), _percentile(xs, 1 - trim)
    y0, y1 = _percentile(ys, trim), _percentile(ys, 1 - trim)
    if x1 - x0 < MIN_SPAN or y1 - y0 < MIN_SPAN:
        raise ValueError("hand moved over too small an area; sweep across the whole area you want to use")
    return Region(
        max(0.0, x0 - padding),
        max(0.0, y0 - padding),
        min(1.0, x1 + padding),
        min(1.0, y1 + padding),
    )


def save_region(region: Region, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"x_min": region.x_min, "y_min": region.y_min, "x_max": region.x_max, "y_max": region.y_max}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_region(path: Path) -> Region | None:
    """Load a saved region; returns None when no calibration exists."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return Region(float(data["x_min"]), float(data["y_min"]), float(data["x_max"]), float(data["y_max"]))
