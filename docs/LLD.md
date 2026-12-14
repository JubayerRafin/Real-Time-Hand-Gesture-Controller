# Low-Level Design (LLD)

This document describes each module, its public interface, the data passed
between modules and the algorithms used. Read [HLD.md](HLD.md) first.

## 1. Package layout

```
src/gesture_controller/
├── __init__.py          version
├── __main__.py          `python -m gesture_controller`
├── cli.py               argument parsing, entry point
├── config.py            typed configuration, TOML loading and validation
├── landmarks.py         landmark indices, Point/Hand types, skeleton edges
├── features.py          geometric features from 21 landmarks
├── gestures.py          Gesture enum, rule classifier, MediaPipe label mapping
├── stabilizer.py        temporal debouncing of gesture labels
├── smoothing.py         One Euro and exponential filters
├── cursor.py            fingertip → screen mapping (active region, sensitivity)
├── actions.py           action registry and OS backends (pyautogui, dry-run)
├── engine.py            control state machine (click, drag, scroll, repeat, cooldown)
├── calibration.py       active-region calibration (pure maths + JSON file)
├── models.py            model download with SHA-256 verification
├── tracker.py           MediaPipe Tasks wrappers (lazy imports)
├── camera.py            threaded "latest frame" webcam reader
├── overlay.py           OpenCV drawing of landmarks and status
├── timing.py            FPS meter and stage timers
├── app.py               main loop wiring everything together
└── evaluation/
    ├── metrics.py       confusion matrix, precision/recall/F1 (pure)
    ├── datasets.py      labelled image-folder datasets, download, splits
    ├── augment.py       robustness transforms
    ├── accuracy.py      accuracy + robustness evaluation CLI
    └── benchmark.py     CPU latency/FPS benchmark CLI
```

Modules above `tracker.py` in this list import only the standard library, so the
core is testable without MediaPipe, OpenCV, NumPy or a display.

## 2. Data types

```python
class Point(NamedTuple):  # normalised image coordinates
    x: float  # 0..1, left → right of the (mirrored) frame
    y: float  # 0..1, top → bottom
    z: float = 0.0  # relative depth, same scale as x (MediaPipe)


@dataclass(frozen=True)
class Hand:
    landmarks: tuple[Point, ...]  # exactly 21, MediaPipe order
    handedness: str = "Unknown"  # "Left" / "Right" as reported by MediaPipe
    score: float = 1.0


@dataclass(frozen=True)
class HandFeatures:
    straightness: dict[str, float]  # per finger, 1.0 = straight, ~0.3 = curled
    reach: dict[str, float]  # per finger, |wrist→tip| / |wrist→MCP|, ~2 open, ~1 curled
    extended: dict[str, bool]  # per finger
    palm_size: float  # |wrist → middle MCP|
    pinch_index: float  # |thumb tip → index tip| / palm_size
    pinch_middle: float  # |thumb tip → middle tip| / palm_size
    thumb_direction: str  # "up" | "down" | "side"


class Gesture(str, Enum):
    (
        NONE,
        OPEN_PALM,
        FIST,
        POINT,
        VICTORY,
        THREE,
        ROCK,
    )
    THUMBS_UP, THUMBS_DOWN, PINCH, MIDDLE_PINCH


@dataclass
class TrackerResult:
    hands: list[Hand]
    recognizer_labels: list[tuple[str, float]] | None  # only for the MediaPipe backend
```

## 3. Algorithms

### 3.1 Finger straightness (rotation and scale invariant)

For a finger with joints `MCP, PIP, DIP, TIP` (thumb: `MCP, IP, TIP`):

```
straightness = |MCP → TIP| / (|MCP → PIP| + |PIP → DIP| + |DIP → TIP|)
```

It is 1.0 for a straight finger and drops towards ~0.3 when the finger curls,
whatever the hand's rotation, distance or size, because it is a ratio of 3D
lengths.

Straightness alone is not enough. On real photos the curled fingers of a fist
measure 0.5–0.8, which overlaps a slightly bent open finger (see
[EVALUATION.md](EVALUATION.md)). A second ratio, **reach**, fixes that:

```
reach = |wrist → TIP| / |wrist → MCP|
```

An open finger has reach ≈ 1.7–2.1 and a curled one ≈ 1.0–1.2, because the tip
folds back towards the palm. A finger is **extended** when
`straightness ≥ extend_threshold` (default 0.80) **and**
`reach ≥ reach_threshold` (default 1.40).

The thumb is extended when its straightness ≥ `thumb_extend_threshold` (0.85) and
its tip is at least `thumb_out_ratio × palm_size` (0.70) away from the index PIP
joint, so a straight thumb lying across a fist does not count.

### 3.2 Pinch

`pinch_index = |thumb_tip − index_tip| / palm_size`. A pinch needs
`pinch_index < pinch_threshold` (default 0.30) and the index finger must still
reach out from the palm (`reach ≥ pinch_min_reach`, default 1.25), which separates
a pinch from a fist where the thumb also rests near the fingertips. Middle pinch is the
same with the middle finger. When the thumb is close to both fingertips, the
closer one wins.

### 3.3 Rule table

Checked in this order; the first match wins:

| Order | Condition | Gesture |
|---|---|---|
| 1 | pinch (index) | PINCH |
| 2 | pinch (middle) | MIDDLE_PINCH |
| 3 | I M R P = 1 1 1 1 | OPEN_PALM |
| 4 | I M R P = 0 0 0 0, thumb extended and pointing up | THUMBS_UP |
| 5 | I M R P = 0 0 0 0, thumb extended and pointing down | THUMBS_DOWN |
| 6 | I M R P = 0 0 0 0 | FIST |
| 7 | I M R P = 1 0 0 0 | POINT |
| 8 | I M R P = 1 1 0 0 | VICTORY |
| 9 | I M R P = 1 1 1 0 | THREE |
| 10 | I M R P = 1 0 0 1 | ROCK |
| 11 | anything else | NONE |

Thumb direction uses the vector thumb MCP → thumb tip in image space: "up" when
`-dy > |dx| × thumb_vertical_ratio`, "down" when `dy > |dx| × ratio`, otherwise "side".

### 3.4 MediaPipe recognizer backend

`Closed_Fist→FIST, Open_Palm→OPEN_PALM, Pointing_Up→POINT, Thumb_Up→THUMBS_UP,
Thumb_Down→THUMBS_DOWN, Victory→VICTORY, ILoveYou→NONE, None→NONE`.
Labels below `min_recognizer_score` become NONE. Pinch and middle pinch are
always decided by geometry first (the recognizer has no such class), and when
the recognizer says NONE the rule result is used for THREE and ROCK.

### 3.5 Stabiliser

Keeps a candidate label and a counter. The output changes to a new label only
after it has been seen in `stable_frames` consecutive frames (default 3, about
100 ms at 30 FPS). When no hand is visible the output becomes NONE at once, so
actions stop immediately.

### 3.6 Cursor mapping

The active region `(x_min, y_min, x_max, y_max)` in normalised coordinates is
shrunk around its centre by `sensitivity` (2.0 = half the hand movement for the
same cursor travel). A point is mapped linearly into the region, clamped to
[0, 1], then scaled to the screen and kept `edge_margin_px` away from the edges
so the PyAutoGUI fail-safe corner is never hit by accident.

### 3.7 One Euro filter

Per axis: `alpha(cutoff) = 1 / (1 + tau / dt)`, `tau = 1 / (2π · cutoff)`,
`cutoff = min_cutoff + beta · |dx_hat|`. Slow movement gets heavy smoothing,
fast movement gets little lag. The filter resets when the hand is lost so the
cursor does not glide from an old position.

### 3.8 Control engine (state machine)

Each bound action has a kind:

| Kind | Behaviour |
|---|---|
| `cursor` | Move the cursor to the filtered fingertip every frame |
| `click` | On gesture start: freeze the cursor, remember the time. Held ≥ `drag_hold_s`: mouse down, follow the fingertip (drag). On gesture end: mouse up if dragging, else one left click |
| `scroll` | On start: remember the anchor height. Each frame: scroll by `(anchor − y) × scroll_speed`, with a dead zone; the anchor follows after each emitted step |
| `trigger` | Fire once on gesture start, then not again until `cooldown_s` has passed **and** the gesture was released |
| `repeat` | Fire on start, then every `repeat_interval_s` while held |
| `none` | Do nothing; also ends any drag |

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Pinching: PINCH starts (freeze cursor)
    Pinching --> Idle: released before drag_hold_s → click
    Pinching --> Dragging: held ≥ drag_hold_s → mouse down
    Dragging --> Dragging: move with fingertip
    Dragging --> Idle: released / hand lost → mouse up
```

The engine also exposes `paused`; while paused nothing is sent, and pausing
during a drag releases the mouse button first.

### 3.9 Action backends

```python
class ActionBackend(Protocol):
    def screen_size(self) -> tuple[int, int]: ...
    def move_to(self, x: int, y: int) -> None: ...
    def mouse_down(self) -> None: ...
    def mouse_up(self) -> None: ...
    def click(self, button: str = "left") -> None: ...
    def scroll(self, clicks: int) -> None: ...
    def press(self, key: str) -> None: ...
```

`PyAutoGUIBackend` sets `pyautogui.PAUSE = 0` (no artificial delay) and keeps the
fail-safe on. `DryRunBackend` logs actions instead of performing them. Tests use
a recording backend.

## 4. Main loop (app.py)

```
load config → ensure model files → open camera thread → create tracker
loop:
    frame = camera.latest()                    # newest frame, never a backlog
    if flip: frame = mirror(frame)
    result = tracker.process(frame, t_ms)      # VIDEO mode, monotonic timestamps
    hand = result.hands[0] if any
    raw = classifier(hand, result.recognizer_labels)
    gesture = stabilizer.update(raw)
    events = engine.update(gesture, hand, t)
    overlay.draw(frame, hand, gesture, events, fps, region)   # unless --no-overlay
    handle keys: q/Esc quit, p pause
```

Stage times (capture wait, tracking, classify, engine, draw) are measured with
`timing.StageTimer` and shown in the overlay with `--show-timings`.

## 5. Configuration

TOML file merged over built-in defaults; unknown keys raise a clear error so a
typo is never silently ignored. See [CONFIGURATION.md](CONFIGURATION.md).

## 6. Error handling

| Situation | Behaviour |
|---|---|
| Camera cannot open | Exit with a message naming the index and how to list cameras |
| Model download fails or hash differs | Exit with the URL and the manual download path |
| No hand in view | Gesture NONE, filters reset, drag released |
| Display unavailable (`pyautogui` import error) | Suggest `--dry-run` |
| Invalid config | Exit with the key path and the allowed values |

## 7. Testing strategy

- **Unit tests** (CI, no camera): features, rule classifier (synthetic hands rotated,
  scaled, mirrored), stabiliser, filters, cursor mapping, engine with a recording
  backend and a fake clock, config validation, calibration maths, evaluation metrics.
- **Integration test** (CI job with full dependencies): model download and
  verification, tracker on a blank frame returns no hand.
- **Evaluation** (manual, documented): accuracy, robustness and CPU benchmarks.
