# Configuration reference

Settings come from three places, later ones winning:

1. Built-in defaults (`src/gesture_controller/config.py`).
2. A TOML file passed with `--config my.toml`. It may contain only the values you
   want to change.
3. Command-line options (`--camera`, `--backend`, `--sensitivity`, `--no-overlay`,
   `--show-timings`).

`gesture-controller --print-config` shows the result. Unknown sections or keys, wrong
types and out-of-range values stop the program with a message naming the key, so a
typo never silently does nothing. [config/default.toml](../config/default.toml)
lists every value with a short comment; a test keeps it identical to the built-in
defaults.

## `[camera]`

| Key | Default | Meaning |
|---|---|---|
| `index` | 0 | Webcam number. Try 1, 2, … if you have several cameras |
| `width`, `height` | 640, 480 | Requested capture size. Larger frames cost more CPU in MediaPipe and give little gain |
| `fps` | 30 | Requested camera frame rate |
| `mirror` | true | Flip the image left-right so the preview behaves like a mirror and moving your hand right moves the cursor right |

## `[tracking]`

| Key | Default | Meaning |
|---|---|---|
| `num_hands` | 1 | Hands to track. The controller acts on the first hand only; more hands cost more time |
| `min_detection_confidence` | 0.6 | Palm-detector score needed to start tracking a new hand. Raise it if the background is mistaken for a hand |
| `min_presence_confidence` | 0.5 | Below this the hand counts as lost and the detector runs again |
| `min_tracking_confidence` | 0.5 | Below this tracking from the previous frame is not trusted |
| `model_dir` | "" | Where the model files live. Empty: `$GESTURE_CONTROLLER_MODEL_DIR`, else `~/.cache/gesture-controller/models` |

## `[classifier]`

How landmarks become gestures. See [LLD.md §3](LLD.md#3-algorithms) and the
tuning results in [EVALUATION.md §4.4](EVALUATION.md#44-how-the-thresholds-were-chosen-dev-split-only).
"Palm size" is the distance from the wrist to the middle-finger knuckle, so all
distances below adapt to how far your hand is from the camera.

| Key | Default | Meaning | Raise it if… |
|---|---|---|---|
| `backend` | "rules" | `rules` (geometry) or `mediapipe` (Google's Gesture Recognizer, with geometry for pinch, three and rock) | — |
| `extend_threshold` | 0.80 | Straightness a finger needs to count as extended (1.0 = perfectly straight) | bent fingers count as extended |
| `reach_threshold` | 1.40 | Wrist-to-tip ÷ wrist-to-knuckle needed to count as extended (≈2 open, ≈1 curled) | a fist is read as point or victory |
| `pinch_min_reach` | 1.25 | Reach the pinching finger must keep, so a fist is not read as a pinch | fists trigger clicks |
| `thumb_extend_threshold` | 0.85 | Straightness the thumb needs to count as extended | — |
| `thumb_out_ratio` | 0.70 | Thumb tip distance from the index middle joint, in palm sizes, for the thumb to count as out | fists are read as thumbs up/down |
| `pinch_threshold` | 0.30 | Thumb-to-fingertip distance, in palm sizes, that counts as touching | pinches are missed (lower it if they trigger too easily) |
| `thumb_vertical_ratio` | 1.0 | How vertical the thumb must be for thumbs up/down (1.0 = more vertical than horizontal) | sideways thumbs change the volume |
| `min_recognizer_score` | 0.5 | `mediapipe` backend only: minimum label score | — |

## `[stabilizer]`

| Key | Default | Meaning |
|---|---|---|
| `stable_frames` | 3 | A new gesture must be seen this many frames in a row before it counts (3 frames ≈ 0.1 s at 30 FPS). Higher = fewer accidental actions, more delay |

## `[cursor]`

| Key | Default | Meaning |
|---|---|---|
| `x_min`, `y_min`, `x_max`, `y_max` | 0.15, 0.15, 0.85, 0.85 | Active region of the camera frame (0–1) that maps to the whole screen. Replaced by your calibration if you ran `--calibrate` |
| `sensitivity` | 1.0 | Shrinks the region around its centre: 1.5 means two-thirds of the hand movement for the same cursor travel |
| `edge_margin_px` | 2 | Keeps the cursor this far from the screen edges so the PyAutoGUI corner fail-safe is never hit by accident |
| `filter` | "one_euro" | `one_euro`, `ema` or `none` |
| `min_cutoff` | 1.0 | One Euro: lower = smoother (less jitter) when the hand is still, but more lag |
| `beta` | 0.007 | One Euro: higher = less lag during fast moves, but more jitter |
| `d_cutoff` | 1.0 | One Euro: smoothing of the speed estimate; rarely needs changing |
| `ema_alpha` | 0.35 | `ema` filter only: weight of the newest point (higher = less smoothing) |

Tuning the One Euro filter: set `beta = 0`, lower `min_cutoff` until the cursor is
steady when your hand is still, then raise `beta` until fast moves no longer lag.

## `[scroll]`

| Key | Default | Meaning |
|---|---|---|
| `speed` | 60 | Scroll clicks for a hand movement of the full frame height |
| `deadzone` | 0.015 | Hand movement (fraction of frame height) ignored before scrolling starts |
| `invert` | false | Reverse the scroll direction |

## `[actions]`

| Key | Default | Meaning |
|---|---|---|
| `drag_hold_s` | 0.35 | Hold a pinch this long (seconds) to start a drag instead of a click |
| `cooldown_s` | 0.8 | Minimum time between two triggers of the same one-shot action (play/pause, tracks) |
| `repeat_interval_s` | 0.25 | Time between repeats of a held repeating action (volume) |

## `[overlay]`

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | Show the preview window (also needed for the `p` and `q` keys) |
| `show_timings` | false | Show per-stage milliseconds in the preview |

## `[bindings]`

`gesture = "action"`. Gestures: `point`, `pinch`, `middle_pinch`, `victory`,
`thumbs_up`, `thumbs_down`, `fist`, `three`, `rock`, `open_palm`. Actions (also shown
by `--list-actions`):

| Action | Kind | Effect |
|---|---|---|
| `none` | — | Nothing |
| `move_cursor` | cursor | Cursor follows the index fingertip (only one gesture may have it) |
| `left_click`, `right_click`, `double_click` | click / trigger | Mouse clicks. `left_click` is a click on release that becomes a drag when held |
| `scroll` | scroll | Scroll by moving the hand up and down |
| `volume_up`, `volume_down` | repeat | Volume keys, repeated while held |
| `mute`, `play_pause`, `next_track`, `previous_track` | trigger | Media keys, once per gesture |
| `browser_back`, `browser_forward` | trigger | Browser navigation keys |

## Top-level keys

| Key | Default | Meaning |
|---|---|---|
| `calibration_file` | "" | Where `--calibrate` saves the region. Empty: `~/.config/gesture-controller/calibration.json` |
