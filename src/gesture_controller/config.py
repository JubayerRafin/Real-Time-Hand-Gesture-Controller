"""Typed configuration with TOML loading and strict validation.

Every option has a default here, so the controller runs without any file.
A user TOML file only needs the keys it changes; unknown keys are errors so a
typo is never silently ignored.
"""

from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on Python 3.10 only
    import tomli as tomllib


class ConfigError(ValueError):
    """Raised when a configuration file or value is invalid."""


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True


@dataclass(frozen=True)
class TrackingConfig:
    num_hands: int = 1
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_dir: str = ""


@dataclass(frozen=True)
class ClassifierConfig:
    backend: str = "rules"
    extend_threshold: float = 0.80
    reach_threshold: float = 1.40
    pinch_min_reach: float = 1.25
    thumb_extend_threshold: float = 0.85
    thumb_out_ratio: float = 0.70
    pinch_threshold: float = 0.30
    thumb_vertical_ratio: float = 1.0
    min_recognizer_score: float = 0.5


@dataclass(frozen=True)
class StabilizerConfig:
    stable_frames: int = 3


@dataclass(frozen=True)
class CursorConfig:
    x_min: float = 0.15
    y_min: float = 0.15
    x_max: float = 0.85
    y_max: float = 0.85
    sensitivity: float = 1.0
    edge_margin_px: int = 2
    filter: str = "one_euro"
    min_cutoff: float = 1.0
    beta: float = 0.007
    d_cutoff: float = 1.0
    ema_alpha: float = 0.35


@dataclass(frozen=True)
class ScrollConfig:
    speed: float = 60.0
    deadzone: float = 0.015
    invert: bool = False


@dataclass(frozen=True)
class ActionsConfig:
    drag_hold_s: float = 0.35
    cooldown_s: float = 0.8
    repeat_interval_s: float = 0.25


@dataclass(frozen=True)
class OverlayConfig:
    enabled: bool = True
    show_timings: bool = False


DEFAULT_BINDINGS: dict[str, str] = {
    "point": "move_cursor",
    "pinch": "left_click",
    "middle_pinch": "right_click",
    "victory": "scroll",
    "thumbs_up": "volume_up",
    "thumbs_down": "volume_down",
    "fist": "play_pause",
    "three": "next_track",
    "rock": "previous_track",
    "open_palm": "none",
}


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    stabilizer: StabilizerConfig = field(default_factory=StabilizerConfig)
    cursor: CursorConfig = field(default_factory=CursorConfig)
    scroll: ScrollConfig = field(default_factory=ScrollConfig)
    actions: ActionsConfig = field(default_factory=ActionsConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    bindings: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BINDINGS))
    calibration_file: str = ""


_SECTIONS = (
    "camera",
    "tracking",
    "classifier",
    "stabilizer",
    "cursor",
    "scroll",
    "actions",
    "overlay",
)

CLASSIFIER_BACKENDS = ("rules", "mediapipe")
FILTERS = ("one_euro", "ema", "none")


def _coerce(path: str, value: Any, expected: Any) -> Any:
    """Check a TOML value against the type of the default value."""
    if isinstance(expected, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected true/false, got {value!r}")
        return value
    if isinstance(expected, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return value
    if isinstance(expected, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if isinstance(expected, str):
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported option type")  # pragma: no cover


def _merge_section(name: str, current: Any, overrides: Any) -> Any:
    if not isinstance(overrides, dict):
        raise ConfigError(f"[{name}] must be a table")
    known = {f.name: getattr(current, f.name) for f in dataclasses.fields(current)}
    changes = {}
    for key, value in overrides.items():
        if key not in known:
            allowed = ", ".join(sorted(known))
            raise ConfigError(f"unknown option {name}.{key} (allowed: {allowed})")
        changes[key] = _coerce(f"{name}.{key}", value, known[key])
    return dataclasses.replace(current, **changes)


def config_from_dict(data: dict[str, Any], base: AppConfig | None = None) -> AppConfig:
    """Merge a parsed TOML document over ``base`` (defaults when omitted)."""
    config = base or AppConfig()
    changes: dict[str, Any] = {}
    for key, value in data.items():
        if key in _SECTIONS:
            changes[key] = _merge_section(key, getattr(config, key), value)
        elif key == "bindings":
            if not isinstance(value, dict):
                raise ConfigError("[bindings] must be a table of gesture = action")
            bindings = dict(config.bindings)
            for gesture, action in value.items():
                if not isinstance(action, str):
                    raise ConfigError(f"bindings.{gesture}: expected an action name")
                bindings[gesture] = action
            changes["bindings"] = bindings
        elif key == "calibration_file":
            changes[key] = _coerce(key, value, "")
        else:
            allowed = ", ".join((*_SECTIONS, "bindings", "calibration_file"))
            raise ConfigError(f"unknown section or option {key!r} (allowed: {allowed})")
    result = dataclasses.replace(config, **changes)
    validate(result)
    return result


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load a TOML file over the defaults. ``None`` returns the defaults."""
    if path is None:
        config = AppConfig()
        validate(config)
        return config
    file = Path(path)
    if not file.is_file():
        raise ConfigError(f"config file not found: {file}")
    try:
        data = tomllib.loads(file.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{file}: invalid TOML: {exc}") from exc
    return config_from_dict(data)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def validate(config: AppConfig) -> None:
    """Check value ranges and cross-field rules."""
    # Imported here to avoid an import cycle (these modules read the config types).
    from gesture_controller.actions import ACTIONS
    from gesture_controller.gestures import Gesture

    cam, trk, cls, cur = config.camera, config.tracking, config.classifier, config.cursor
    _require(cam.index >= 0, "camera.index must be >= 0")
    _require(cam.width > 0 and cam.height > 0, "camera.width/height must be > 0")
    _require(cam.fps > 0, "camera.fps must be > 0")
    _require(trk.num_hands >= 1, "tracking.num_hands must be >= 1")
    for name in ("min_detection_confidence", "min_presence_confidence", "min_tracking_confidence"):
        value = getattr(trk, name)
        _require(0.0 <= value <= 1.0, f"tracking.{name} must be between 0 and 1")
    _require(
        cls.backend in CLASSIFIER_BACKENDS,
        f"classifier.backend must be one of {', '.join(CLASSIFIER_BACKENDS)}",
    )
    for name in ("extend_threshold", "thumb_extend_threshold"):
        _require(0.0 < getattr(cls, name) <= 1.0, f"classifier.{name} must be in (0, 1]")
    _require(cls.pinch_threshold > 0, "classifier.pinch_threshold must be > 0")
    _require(cls.reach_threshold > 0, "classifier.reach_threshold must be > 0")
    _require(cls.pinch_min_reach > 0, "classifier.pinch_min_reach must be > 0")
    _require(cls.thumb_out_ratio > 0, "classifier.thumb_out_ratio must be > 0")
    _require(cls.thumb_vertical_ratio > 0, "classifier.thumb_vertical_ratio must be > 0")
    _require(config.stabilizer.stable_frames >= 1, "stabilizer.stable_frames must be >= 1")
    _require(0.0 <= cur.x_min < cur.x_max <= 1.0, "cursor.x_min must be < x_max, both in [0, 1]")
    _require(0.0 <= cur.y_min < cur.y_max <= 1.0, "cursor.y_min must be < y_max, both in [0, 1]")
    _require(cur.sensitivity > 0, "cursor.sensitivity must be > 0")
    _require(cur.edge_margin_px >= 0, "cursor.edge_margin_px must be >= 0")
    _require(cur.filter in FILTERS, f"cursor.filter must be one of {', '.join(FILTERS)}")
    _require(cur.min_cutoff > 0 and cur.d_cutoff > 0, "cursor cutoffs must be > 0")
    _require(cur.beta >= 0, "cursor.beta must be >= 0")
    _require(0.0 < cur.ema_alpha <= 1.0, "cursor.ema_alpha must be in (0, 1]")
    _require(config.scroll.speed > 0, "scroll.speed must be > 0")
    _require(config.scroll.deadzone >= 0, "scroll.deadzone must be >= 0")
    act = config.actions
    _require(act.drag_hold_s >= 0, "actions.drag_hold_s must be >= 0")
    _require(act.cooldown_s >= 0, "actions.cooldown_s must be >= 0")
    _require(act.repeat_interval_s > 0, "actions.repeat_interval_s must be > 0")

    gesture_names = {g.value for g in Gesture if g is not Gesture.NONE}
    for gesture, action in config.bindings.items():
        _require(
            gesture in gesture_names,
            f"bindings: unknown gesture {gesture!r} (known: {', '.join(sorted(gesture_names))})",
        )
        _require(
            action in ACTIONS,
            f"bindings.{gesture}: unknown action {action!r} (known: {', '.join(sorted(ACTIONS))})",
        )
    cursor_bound = [g for g, a in config.bindings.items() if ACTIONS[a].kind == "cursor"]
    _require(len(cursor_bound) <= 1, "only one gesture can be bound to move_cursor")


def default_calibration_path() -> Path:
    return Path.home() / ".config" / "gesture-controller" / "calibration.json"


def calibration_path(config: AppConfig) -> Path:
    return Path(config.calibration_file).expanduser() if config.calibration_file else default_calibration_path()
