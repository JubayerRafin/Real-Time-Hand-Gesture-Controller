# High-Level Design (HLD)

## 1. Purpose

Control a computer with one hand in front of an ordinary webcam, on CPU only:
move the cursor, click, drag, right-click, scroll, change volume and control
media playback. The design follows the method chosen in [RESEARCH.md](RESEARCH.md):
MediaPipe Hand Landmarker for tracking, a geometry-based classifier for gestures,
and a small state machine that turns stable gestures into operating-system input.

## 2. Context

```mermaid
flowchart LR
    User((User's hand)) --> Cam[Webcam]
    Cam --> App[Gesture Controller<br/>Python process, CPU only]
    App --> OS[Operating system input<br/>mouse, scroll, media keys]
    App --> Win[Preview window<br/>overlay + status]
    Cfg[(config TOML)] --> App
    Cal[(calibration JSON)] <--> App
    Models[(MediaPipe .task models<br/>downloaded once, SHA-256 checked)] --> App
```

No network access is needed after the first model download. Nothing is sent
anywhere; frames stay in memory and are never written to disk.

## 3. Pipeline

```mermaid
flowchart LR
    A[Camera thread<br/>latest frame only] --> B[Hand tracker<br/>MediaPipe Hand Landmarker<br/>VIDEO mode]
    B -->|21 landmarks| C[Feature extraction<br/>finger straightness, pinch ratios,<br/>thumb direction]
    C --> D[Gesture classifier<br/>rules or MediaPipe recognizer]
    D --> E[Stabiliser<br/>N consecutive frames]
    E --> F[Control engine<br/>state machine, cooldowns, drag]
    B -->|index fingertip| G[Cursor mapper<br/>active region + sensitivity]
    G --> H[One Euro filter]
    H --> F
    F --> I[Action backend<br/>pyautogui or dry-run]
    B & D & F --> J[Overlay renderer]
```

| Stage | Responsibility | Typical cost on CPU |
|---|---|---|
| Camera | Grab frames on a background thread, always hand over the newest one | I/O bound |
| Hand tracker | Detect the hand and return 21 landmarks per frame | Dominant cost (measured in EVALUATION.md) |
| Features + classifier | Turn landmarks into one gesture label | Microseconds |
| Stabiliser | Only accept a gesture after it holds for N frames | Microseconds |
| Cursor mapper + filter | Map the fingertip into screen pixels, remove jitter | Microseconds |
| Control engine | Decide which action fires and when | Microseconds |
| Action backend | Send mouse/keyboard events to the OS | ~1 ms |
| Overlay | Draw landmarks, gesture, action, FPS | ~1 ms |

## 4. Gestures and default actions

| Gesture | Hand shape | Default action | Action kind |
|---|---|---|---|
| Point | Index finger up | Move cursor | continuous |
| Pinch | Thumb tip touches index tip | Click on release, drag if held | click |
| Middle pinch | Thumb tip touches middle tip | Right click | trigger |
| Victory | Index + middle up | Scroll (move hand up/down) | continuous |
| Thumbs up | Fist, thumb pointing up | Volume up (repeats while held) | repeat |
| Thumbs down | Fist, thumb pointing down | Volume down (repeats while held) | repeat |
| Fist | All fingers folded | Play / pause | trigger |
| Three | Index + middle + ring up | Next track | trigger |
| Rock | Index + pinky up | Previous track | trigger |
| Open palm | All fingers up | Neutral (rest, releases a drag) | none |

The mapping is configuration, not code: any gesture can be bound to any action.

## 5. Key design decisions

| Decision | Alternatives | Reason |
|---|---|---|
| Skeleton-based pipeline | Image classifier / detector | Needs a fingertip point for the cursor; much cheaper on CPU |
| Rules on landmarks as default classifier | Canned MediaPipe recognizer, trained MLP | Covers pinch and custom gestures without training data; thresholds are tunable. Backend is switchable and both are evaluated |
| Temporal stabiliser + hold times | Act on every frame | Low false-positive rate matters more than a few frames of latency |
| Click on pinch **release** | Click on pinch start | Lets a held pinch become a drag without a stray click |
| Cursor frozen while pinching | Keep moving | Closing the pinch moves the fingertip; freezing avoids missed targets |
| One Euro filter | Moving average, Kalman | Low lag at speed, strong smoothing at rest, two intuitive parameters |
| Active region + sensitivity | Map whole frame | Reaching the frame edges is tiring and the tracker is weaker there |
| Pure-Python core with no camera or GUI imports | Monolithic script | The logic can be unit-tested in CI without a webcam, MediaPipe or a display |
| Action backend interface | Call pyautogui directly | Dry-run mode, tests with a recording backend, OS-specific backends later |

## 6. Quality attributes

| Attribute | Target | How it is achieved |
|---|---|---|
| Performance | ≥30 FPS end to end at 640×480 on a 4-core laptop CPU | Tracking mode skips palm detection; newest-frame camera thread; no per-frame allocation-heavy work in the core |
| Reliability | Few accidental actions | Stabiliser, cooldowns, click-on-release, pause hotkey |
| Safety | User can always stop it | `p` pauses, `q`/`Esc` quits, PyAutoGUI fail-safe left on, cursor kept off the exact screen corner |
| Privacy | No frames leave the machine | No network after model download; nothing saved |
| Portability | Windows, macOS, Linux (X11) | OpenCV + MediaPipe + PyAutoGUI wheels; OS notes in README |
| Testability | Core logic covered by unit tests | Pure modules, synthetic hand factory, recording backend |
| Maintainability | Small single-purpose modules | See [LLD.md](LLD.md) |

## 7. Evaluation plan (summary)

Accuracy of the classifier (rules vs. MediaPipe recognizer) on labelled photos,
robustness under rotation, mirroring, darkening, blur and low resolution, and
per-stage CPU latency and FPS with 1, 2 and all cores. Details and results are in
[EVALUATION.md](EVALUATION.md).

Headline results: 86.8% accuracy and macro F1 0.909 for the default rules on 258
held-out test photos (Google's Gesture Recognizer: 31.8% on the same photos), and
about 10.5 ms per frame (~95 FPS) for the whole pipeline on one CPU core.
