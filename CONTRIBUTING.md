# Development guide

## Set up

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Everyday commands

| Command | What it does |
|---|---|
| `pytest` | Unit tests. No camera, MediaPipe, OpenCV or display needed; under a second |
| `pytest --cov=gesture_controller` | Unit tests with a coverage report |
| `pytest -m integration` | Downloads the models (once) and runs MediaPipe on CPU |
| `ruff check .` | Lint (pyflakes, pycodestyle, import order, bugbear, pyupgrade) |
| `ruff format .` | Format the code (run before committing) |
| `gesture-controller --dry-run -v` | Run with a webcam without touching the mouse |
| `python -m gesture_controller.evaluation.accuracy --download` | Accuracy on the labelled photos |
| `python -m gesture_controller.evaluation.benchmark` | CPU latency per stage |

CI (`.github/workflows/ci.yml`) runs the lint, format check and unit tests on Python
3.10, 3.11 and 3.12, then the integration tests. A pull request should keep all of
them green.

## How the code is organised

The rule that shapes everything: **the core is pure Python**. `landmarks`,
`features`, `gestures`, `stabilizer`, `smoothing`, `cursor`, `engine`, `config` and
`calibration` import nothing that needs a camera, a GPU or a screen. MediaPipe,
OpenCV and PyAutoGUI are only imported inside `tracker`, `camera`, `overlay`,
`actions.PyAutoGUIBackend` and `app`, and only when they are used. That is why the
whole control logic can be tested in CI. Keep it that way: if a new module needs
OpenCV, import it inside the function.

The design is in [docs/HLD.md](docs/HLD.md) (what and why) and
[docs/LLD.md](docs/LLD.md) (how). [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)
walks through every module.

## Writing tests

- `tests/handfactory.py` builds synthetic 21-point hands: `make_hand(index=True,
  middle=True, thumb="out")` gives a victory sign with the thumb out,
  `make_hand(index=True, pinch_with="index")` puts the thumb tip on the index
  tip, `at_tip()` moves a hand so its index tip lands on a point, `transform()`
  rotates, scales and moves a hand, `mirror()` makes it a left hand. Use these to
  test classification rules, including that they survive rotation and scale.
- `tests/test_engine.py` has a `RecordingBackend` that records every mouse and
  key event. Drive the `ControlEngine` with explicit times (`t=0.0, 0.1, …`)
  instead of sleeping, so timing rules (drag hold, cooldown, repeat) are exact.
- Anything that needs MediaPipe or a model file gets `pytestmark =
  pytest.mark.integration` so the default `pytest` run stays fast and offline.

## Adding a gesture

1. Add it to `Gesture` in `gestures.py`.
2. Teach the classifier: a finger pattern in `_PATTERNS`, or a new rule in
   `classify_features` (order matters: pinches are checked first, then fully
   folded hands, then patterns).
3. Add tests in `tests/test_features_and_gestures.py`, including rotated and
   mirrored versions, and check it does not steal an existing gesture.
4. Give it a default binding in `DEFAULT_BINDINGS` and `config/default.toml`
   (`none` is fine), and add it to the gesture tables in the README, HLD and
   CONFIGURATION docs.
5. If you have labelled photos of it, add a dataset to
   `evaluation/datasets.py` and report the numbers in `docs/EVALUATION.md`.

## Adding an action

1. Add an `ActionSpec` to `ACTIONS` in `actions.py`. Pick the kind:
   `trigger` (once per gesture, with cooldown), `repeat` (repeats while held),
   `cursor`, `click` or `scroll`. Give it a `key` (a PyAutoGUI key name) or a
   `button`.
2. If it needs new behaviour, handle the kind in `engine.py` (`_start`, `_hold`,
   `_end`) and add engine tests with the `RecordingBackend`.
3. It appears in `--list-actions` and can be bound in the config automatically.

## Changing a threshold

Thresholds were tuned on the **dev** half of the evaluation photos and reported on
the **test** half. If you change one, measure on dev
(`--split dev --conditions original`), and only then run test once. Update
`config/default.toml` (a test checks it matches the code) and the tables in
`docs/EVALUATION.md`.

## Commit style

Small commits with a short imperative subject (`Add middle pinch for right click`).
Run `ruff format .`, `ruff check .` and `pytest` before each commit.
