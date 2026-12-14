"""Image degradations used to test robustness (OpenCV + NumPy)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _rotate(angle: float) -> Callable[[Any], Any]:
    def fn(img: Any) -> Any:
        import cv2

        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    return fn


def _mirror(img: Any) -> Any:
    import cv2

    return cv2.flip(img, 1)


def _darken(img: Any) -> Any:
    import numpy as np

    return (img.astype(np.float32) * 0.4).clip(0, 255).astype(np.uint8)


def _blur(img: Any) -> Any:
    import cv2

    return cv2.GaussianBlur(img, (9, 9), 0)


def _low_res(img: Any) -> Any:
    import cv2

    h, w = img.shape[:2]
    scale = 96 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _noise(img: Any) -> Any:
    import numpy as np

    rng = np.random.default_rng(0)
    return (img.astype(np.float32) + rng.normal(0, 20, img.shape)).clip(0, 255).astype(np.uint8)


CONDITIONS: dict[str, Callable[[Any], Any] | None] = {
    "original": None,
    "mirrored": _mirror,
    "rotated_+30": _rotate(30),
    "rotated_-30": _rotate(-30),
    "dark_40pct": _darken,
    "blur_9px": _blur,
    "low_res_96px": _low_res,
    "noise_sigma20": _noise,
}
