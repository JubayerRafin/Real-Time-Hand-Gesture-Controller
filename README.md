# Real-Time Hand Gesture Controller

[![CI](https://github.com/JubayerRafin/Real-Time-Hand-Gesture-Controller/actions/workflows/ci.yml/badge.svg)](https://github.com/JubayerRafin/Real-Time-Hand-Gesture-Controller/actions/workflows/ci.yml)
![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue)
![CPU only](https://img.shields.io/badge/runs%20on-CPU%20only-informational)

Control your computer with hand gestures in front of an ordinary webcam: move the
cursor, click, drag, scroll, change the volume and control media playback. It runs
entirely on the **CPU** (no GPU, no CUDA) at well above webcam frame rate, and every
part of it is measured: accuracy on held-out real photos and per-stage CPU latency.

| | |
|---|---|
| **Accuracy** | 86.8% accuracy, macro F1 0.909 on 258 held-out real photos ([details](docs/EVALUATION.md)) |
| **Speed** | ~10.5 ms per 640×480 frame on **one** CPU core, about 95 FPS ([details](docs/EVALUATION.md#5-cpu-speed)) |
| **Tests** | 164 unit tests that need no camera, plus integration tests with the real models |
| **Platforms** | Windows, macOS, Linux (X11); Python 3.10–3.12 |

<!-- Demo: record a 10-second GIF of moving the cursor, clicking and scrolling, save it as docs/demo.gif:
![Gesture controller demo](docs/demo.gif) -->

## How it works (one paragraph)

Each camera frame goes to Google's **MediaPipe Hand Landmarker**, which finds the
hand and returns 21 3D points (wrist, knuckles, joints, fingertips). From those
points the controller computes a few **rotation- and scale-invariant measures**: how
straight each finger is, how far each fingertip reaches from the wrist, and how
close the thumb is to the index and middle fingertips. Simple **rules** turn those
measures into a gesture (point, pinch, fist, ...). A **stabiliser** only accepts a
gesture after it holds for a few frames, a **One Euro filter** smooths the cursor,
and a small **state machine** turns gestures into mouse and keyboard actions
through PyAutoGUI. The method was chosen after comparing the alternatives in
[docs/RESEARCH.md](docs/RESEARCH.md); the design is in [docs/HLD.md](docs/HLD.md) and
[docs/LLD.md](docs/LLD.md). To understand every part in depth, start with
[docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md).

```
webcam → mirror + RGB → MediaPipe Hand Landmarker (CPU) → 21 landmarks
       → features → rule classifier → stabiliser → control engine → mouse / keyboard
                                                 ↘ overlay window
```

## Gestures

| Gesture | Hand shape | Default action |
|---|---|---|
| ☝️ Point | Index finger up, others folded | Move the cursor (follows your index fingertip) |
| 🤏 Pinch | Thumb tip touches index tip | Left click on release; hold for 0.35 s to drag |
| Middle pinch | Thumb tip touches middle tip | Right click |
| ✌️ Victory | Index and middle up | Scroll: move your hand up or down |
| 👍 Thumbs up | Fist with the thumb pointing up | Volume up (repeats while held) |
| 👎 Thumbs down | Fist with the thumb pointing down | Volume down (repeats while held) |
| ✊ Fist | All fingers folded | Play / pause |
| Three | Index, middle and ring up | Next track |
| 🤘 Rock | Index and pinky up | Previous track |
| 🖐️ Open palm | All fingers up | Nothing: a resting pose, ends a drag |

Every binding can be changed in a config file (see [Configuration](#configuration)).

## Install

Python 3.10, 3.11 or 3.12 and a webcam.

```bash
git clone https://github.com/JubayerRafin/Real-Time-Hand-Gesture-Controller.git
cd Real-Time-Hand-Gesture-Controller
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS / Linux: source .venv/bin/activate
pip install -e .
```

On first start the two MediaPipe model files (about 16 MB together) are downloaded
to `~/.cache/gesture-controller/models` and checked against their SHA-256. After
that the controller needs no network, and no camera frame ever leaves your machine.

## Usage

```bash
gesture-controller --dry-run      # try it safely: actions are printed, not performed
gesture-controller                # control the real mouse and keyboard
gesture-controller --calibrate    # record the area your hand comfortably covers
```

While it runs, a preview window shows your hand skeleton, the active region, the
recognised gesture and the FPS.

| Key (in the preview window) | Effect |
|---|---|
| `p` | Pause / resume all actions |
| `q` or `Esc` | Quit |

Moving the real mouse into a screen corner also stops the program (PyAutoGUI's
fail-safe). The controller keeps its own cursor a couple of pixels away from the
corners so it never triggers this by itself.

### Command-line options

| Option | Meaning |
|---|---|
| `--config FILE` | Load settings from a TOML file |
| `--camera N` | Use webcam number N (default 0) |
| `--backend rules\|mediapipe` | Gesture classifier (default `rules`) |
| `--sensitivity X` | Cursor sensitivity; above 1 means less hand movement for the same cursor travel |
| `--dry-run` | Print actions instead of performing them |
| `--no-overlay` | Run without the preview window |
| `--show-timings` | Show per-stage latency in the preview window |
| `--calibrate` | Record your comfortable hand area and exit |
| `--print-config` | Print the effective configuration and exit |
| `--list-actions` | List the actions a gesture can be bound to |
| `-v`, `--verbose` | Log every action |

### Calibration

By default the middle 70% of the camera frame maps to the whole screen, so you
never have to reach the edge of the camera's view. To fit it to you, run
`gesture-controller --calibrate`, point with your index finger and sweep it over
the area you want to use for about eight seconds. The region is saved to
`~/.config/gesture-controller/calibration.json` and used from then on.

### Tips for good tracking

- Light your hand from the front. Dark rooms are the main cause of lost tracking
  (see the robustness results in [EVALUATION.md](docs/EVALUATION.md#43-robustness-the-same-test-photos-under-eight-conditions)).
- Keep your hand 40–80 cm from the camera, palm facing the camera.
- Use **open palm** as your resting pose between gestures; it does nothing.

## Configuration

All settings live in [config/default.toml](config/default.toml), which documents
every value. Copy it, keep only what you change, and pass it with `--config`.
Unknown keys or out-of-range values are rejected with a clear message. For
example, to scroll with a fist and make the cursor faster:

```toml
[bindings]
victory = "none"
fist = "scroll"

[cursor]
sensitivity = 1.4
```

Every option is explained in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Demo

A short screen recording belongs here: `docs/demo.gif` (cursor moving, a pinch
click, a drag, scrolling, volume). It was not recorded yet because the project was
built and evaluated without a webcam.

A one-minute manual check with a webcam:

1. `gesture-controller --dry-run -v`. Point: the overlay says `point` and the log
   shows nothing (cursor moves are not logged).
2. Pinch and release quickly: `left_click`. Pinch and hold: `drag_start`, then
   `drag_end` on release.
3. Victory, then move your hand up and down: `scroll +N` / `scroll -N`.
4. Thumbs up for two seconds: `volume_up` about four times a second.
5. Fist: one `play_pause`, not repeated while you hold it.
6. Run without `--dry-run` and repeat on a real window.

## Evaluation

The evaluation is part of the project, not an afterthought. Read
[docs/EVALUATION.md](docs/EVALUATION.md) for the method, all the numbers and their
limits. In short:

- **Accuracy:** on 258 held-out real photos (MediaPipe Model Maker sample, never
  used for tuning), the default rules reach 86.8% accuracy and macro F1 0.909
  (fist 0.85, open palm 0.91, victory 0.96). Google's Gesture Recognizer, used as
  is, reaches 31.8% on the same photos.
- **Robustness:** mirrored, rotated ±30°, blurred and low-resolution images cost
  at most 2.3 points; very dark images cost 8 points.
- **Speed:** the whole pipeline takes about 10.5 ms per frame on one core of a
  2.1 GHz Xeon, three times faster than a 30 FPS webcam needs.
- **Not measured:** end-to-end camera latency and how the smoothing feels in live
  use (no webcam was available), and 7 of the 10 gestures have only synthetic
  tests so far.

Reproduce:

```bash
pip install -e ".[dev]"
python -m gesture_controller.evaluation.accuracy --download --split test --conditions all
python -m gesture_controller.evaluation.benchmark --cores 1 2 4
```

## Project layout

```
src/gesture_controller/
  landmarks.py     21-point hand model                 features.py   finger measures
  gestures.py      gestures and classifiers            stabilizer.py temporal filtering
  smoothing.py     One Euro and EMA filters            cursor.py     camera → screen mapping
  engine.py        gesture → action state machine      actions.py    PyAutoGUI and dry-run backends
  tracker.py       MediaPipe wrappers                  camera.py     threaded webcam reader
  overlay.py       preview drawing                     app.py, cli.py main loop and command line
  config.py, calibration.py, models.py, timing.py
  evaluation/      accuracy, benchmark, metrics, datasets, image conditions
tests/             unit tests (no camera) and integration tests (-m integration)
docs/              RESEARCH, HLD, LLD, EVALUATION, CONFIGURATION, LEARNING_GUIDE
evaluation/results the numbers quoted in the docs
```

## Development

```bash
pip install -e ".[dev]"
pytest                    # unit tests, no camera or models needed
pytest -m integration     # downloads the models and runs MediaPipe on CPU
ruff check . && ruff format --check .
```

GitHub Actions runs the lint and unit tests on Python 3.10–3.12 and the integration
tests on every push and pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for
the development guide, including how to add a gesture or an action.

## Operating system notes

- **Windows:** works out of the box. Media keys and volume use the standard
  virtual key codes.
- **macOS:** allow your terminal (or Python) under System Settings → Privacy &
  Security → **Camera** and **Accessibility**, or the cursor will not move.
- **Linux:** needs an X11 session for PyAutoGUI (on Wayland, log in with "GNOME on
  Xorg" or run with `--dry-run`). Install `python3-tk` and `python3-dev` if
  PyAutoGUI asks for them, and `libegl1` if MediaPipe cannot load `libEGL`. Volume
  and media gestures send the standard media keys, which most desktops handle.

## Troubleshooting

| Problem | Fix |
|---|---|
| `could not open camera 0` | Try `--camera 1`; close other apps using the webcam |
| Cursor does not move | macOS: grant Accessibility; Linux: use an X11 session |
| Gestures flicker | Raise `[stabilizer] stable_frames` to 4 or 5 |
| Cursor is jittery | Lower `[cursor] min_cutoff` (e.g. 0.5) |
| Cursor lags behind fast moves | Raise `[cursor] beta` (e.g. 0.02) |
| A fist is read as thumbs up | Raise `[classifier] thumb_out_ratio` (e.g. 0.8) |
| Low FPS | Use `--show-timings`; the tracker should be ~10 ms. Close other heavy apps |

## Roadmap

- Train a small landmark MLP on HaGRIDv2's MediaPipe landmarks and compare it with
  the rules on real photos of all ten gestures.
- Record the demo and measure camera-to-cursor latency with a webcam.
- Two-hand gestures (for example zoom) and per-application profiles.
- Native volume and media control backends for macOS and Linux.

## Acknowledgements

MediaPipe (Google, Apache-2.0) for hand tracking; the One Euro filter by Casiez,
Roussel and Vogel (CHI 2012); the MediaPipe Model Maker sample data for evaluation.
This repository has no licence file yet; choose one before others reuse the code.
