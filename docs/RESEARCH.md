# Research: choosing a CPU-only method

This document records how the method for the controller was chosen, before any
code was written. It compares the realistic options for real-time hand gesture
control on an ordinary laptop CPU, using primary sources, and ends with the
decision and the reasons for it.

## 1. Requirements

| # | Requirement | Why it matters for the method |
|---|-------------|-------------------------------|
| R1 | Runs on CPU only, no GPU or CUDA dependency | Rules out heavy detectors and full-frame CNNs that need a GPU to reach real time |
| R2 | Real time on a normal laptop (target 30 FPS, under ~33 ms per frame end to end) | Leaves a small per-frame budget for tracking plus classification |
| R3 | Controls the computer: cursor, click, drag, scroll, volume, media keys | Needs a precise fingertip position, not only a gesture label |
| R4 | Few accidental actions | A false click is worse than a missed one, so false positives must stay low |
| R5 | Works without collecting a personal training set first | The tool should work out of the box |
| R6 | Measurable: accuracy and CPU speed must be evaluated | The method must expose outputs that can be scored against labels |
| R7 | Permissive licences, simple `pip install` | Portfolio/open-source friendly |

## 2. The two families of approaches

1. **Image-based (end to end).** A CNN or detector looks at the pixels and outputs
   a gesture label or a box per gesture (for example the HaGRID baselines).
2. **Skeleton-based (two stage).** A hand-pose model finds 21 hand keypoints, then
   a small classifier (rules, kNN, SVM or MLP) maps the keypoints to a gesture.

The controller needs a fingertip position for the cursor (R3) in every frame.
A skeleton-based pipeline gives that for free; an image-based classifier does not,
so it would need a second model anyway.

## 3. Candidates

### 3.1 MediaPipe Hand Landmarker (Google, Apache-2.0)

- Two models in one bundle: a palm detector and a hand-landmark model that outputs
  21 keypoints per hand (x, y and relative depth).
- **Tracking saves CPU:** the box for the current frame comes from the previous
  frame's landmarks, so the palm detector only runs on the first frame or when the
  hand is lost (MediaPipe Hands paper, section 2).
- Published numbers:
  - Palm detector average precision **95.7%** (paper, table 1).
  - Landmark model "full": **1.98 M parameters**, **16.1 ms** on a Pixel 3 CPU;
    "light": 1 M params, 6.6 ms (paper, table 3).
  - Current task guide: Hand Landmarker (float16) **17.12 ms CPU** on a Pixel 6.
- Runs on CPU through TensorFlow Lite with the XNNPACK delegate; installed with
  `pip install mediapipe`. Note: MediaPipe 1.x removed the old
  `mp.solutions.hands` API in Python (verified: `mediapipe==1.4.0` has no
  `solutions` attribute), so new code must use the **Tasks API** (`HandLandmarker`).

### 3.2 MediaPipe Gesture Recognizer (Google)

- Hand Landmarker plus a gesture-embedding model and a small classifier head.
- Eight canned classes: `None`, `Closed_Fist`, `Open_Palm`, `Pointing_Up`,
  `Thumb_Down`, `Thumb_Up`, `Victory`, `ILoveYou`.
- Task guide: **16.76 ms CPU** on a Pixel 6 (float16 bundle).
- The underlying paper (Sung et al., 2021, arXiv:2111.00038) reports, on Google's
  in-house data: the learned classifier reaches **87.9% average recall at 1% false
  positive rate**, while their angle-based heuristic reached **44.4% recall at
  0.86% false positive rate**.
- Limitation for this project: no pinch, no "three fingers", no "rock" sign, so it
  cannot cover click, right-click or track skipping on its own.

### 3.3 Custom landmark classifier (kNN / SVM / MLP on keypoints)

- The common open-source pattern (e.g. `Kazuhito00/hand-gesture-recognition-using-mediapipe`
  and its English fork `kinivi/hand-gesture-recognition-mediapipe`, Apache-2.0):
  normalise the 21 keypoints relative to the wrist, then train a tiny MLP.
- Inference cost is negligible (microseconds), but it **needs labelled data** for
  every gesture, ideally from many people (R5). Accuracy depends entirely on that
  data, so it is only as good as the dataset behind it.

### 3.4 Image-based classifiers and detectors (HaGRID baselines)

HaGRIDv2 (ai-forever, 1,086,158 images, 33 gestures + `no_gesture`, a variant of
CC BY-SA 4.0) publishes these baselines:

| Model | Task | Score |
|---|---|---|
| ResNet18 | full-frame classifier | F1 98.3 |
| MobileNetV3-small | full-frame classifier | F1 86.7 |
| MobileNetV3-large | full-frame classifier | F1 93.4 |
| YOLOv10n | gesture detector | mAP 88.2 |
| SSDLite MobileNetV3-large | gesture detector | mAP 72.7 |

These are strong on accuracy, but they run a full-frame network every frame with no
tracking shortcut, they still do not give a fingertip point for the cursor (R3),
and the share-alike licence of the data carries over to trained weights in many
interpretations. Reaching 30 FPS with ResNet18-class models on a laptop CPU is
possible but leaves no headroom, and the small models lose a lot of accuracy.

### 3.5 Other hand-pose models (RTMPose-hand, OpenPose hand, ONNX/OpenVINO ports)

- RTMPose and OpenPose-style hand models give keypoints too, but need a separate
  hand detector, and their CPU deployments go through MMDeploy/ONNX Runtime/OpenVINO,
  which adds setup complexity for an end user.
- OpenCV's model zoo ships ONNX ports of the MediaPipe palm detector and hand-pose
  model that run through `cv2.dnn`. This is a good fallback if MediaPipe wheels are
  missing for a platform, but the original MediaPipe runtime already uses XNNPACK and
  includes the tracking logic.

## 4. Side-by-side comparison

| Criterion | MP Hand Landmarker + rules | MP Gesture Recognizer | Landmarks + trained MLP | Image classifier / detector |
|---|---|---|---|---|
| CPU cost per frame | Low (tracking skips detector) | Low (landmarker + small head) | Low (landmarker + µs MLP) | Medium to high |
| Fingertip point for cursor | Yes | Yes (landmarks included) | Yes | No (needs extra model) |
| Pinch / custom gestures | Yes (geometry) | No | Yes, with data | Yes, with data |
| Training data needed | No | No (8 fixed classes) | Yes | Yes (large) |
| False-positive control | Explicit thresholds + hold times | Score threshold only | Score threshold | Score threshold |
| Explainable / tunable by a user | Yes | No | Partly | No |
| Licence | Apache-2.0 | Apache-2.0 | Depends on data | Data CC BY-SA variant |

## 5. Decision

**Tracker:** MediaPipe Hand Landmarker (Tasks API, `VIDEO` running mode, CPU,
float16 "full" model, one hand).

**Classifier:** a geometry-based finger-state classifier on the 21 landmarks
(rotation- and scale-invariant joint angles and distance ratios), followed by a
temporal stabiliser (a gesture must hold for N frames) and per-action hold times
and cooldowns.

**Baseline / optional backend:** the MediaPipe Gesture Recognizer is wired in as
a second, switchable classifier and is used as the comparison baseline in the
evaluation, so the choice is checked against data rather than assumed.

Reasons:

1. **CPU budget (R1, R2):** the landmark model is ~2 M parameters and the tracker
   skips palm detection while the hand stays in view, which is what makes 30 FPS
   realistic on a laptop CPU. The classifier adds microseconds.
2. **Cursor precision (R3):** the index fingertip landmark drives the cursor
   directly; image-only methods cannot do that.
3. **Coverage:** pinch (click/drag) and middle-finger pinch (right click) are
   distance relations between fingertips, which rules express exactly and the
   canned recognizer does not support.
4. **Low false positives (R4):** Google's own results show heuristics can run at a
   very low false-positive rate. Recall is lower per frame, but the controller sees
   ~30 frames per second, so a gesture only needs to be recognised for a few
   consecutive frames; the stabiliser trades a few frames of delay for stability.
5. **No training data (R5):** works immediately, and every threshold is a named,
   documented configuration value.
6. **Upgrade path:** features are computed in one module, so a trained MLP/kNN can
   replace the rules once a large labelled landmark set (HaGRID's MediaPipe
   landmark annotations) is available. This is listed as future work because the
   HaGRID download hosts were not reachable from the build environment.

The known weakness is the per-frame recall of heuristics reported by Google. The
evaluation (see [EVALUATION.md](EVALUATION.md)) therefore scores both the rule
classifier and the Gesture Recognizer on the same labelled images, and the
default backend is set from those results.

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Lighting / motion blur reduce detection | Detection-confidence thresholds are configurable; robustness tests on degraded images in the evaluation |
| Jittery cursor | One Euro filter (Casiez et al., CHI 2012), tuned by `min_cutoff` and `beta` |
| Accidental clicks | Click on pinch release, drag only after a hold, cooldowns, pause hotkey |
| Media keys differ by OS | Keys sent via `pyautogui` key names; documented per OS |
| MediaPipe API changes | Tasks API only; model files pinned by version and SHA-256 |

## 7. Sources

- MediaPipe Hand Landmarker guide: <https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker>
- MediaPipe Gesture Recognizer guide: <https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer>
- Zhang et al., *MediaPipe Hands: On-device Real-time Hand Tracking*, arXiv:2006.10214: <https://arxiv.org/abs/2006.10214v1>
- Sung et al., *On-device Real-time Hand Gesture Recognition*, arXiv:2111.00038: <https://ar5iv.labs.arxiv.org/html/2111.00038>
- HaGRID / HaGRIDv2 dataset and baselines: <https://github.com/ai-forever/hagrid>, paper <https://arxiv.org/abs/2412.01508v1>
- kinivi/hand-gesture-recognition-mediapipe (keypoint MLP pattern): <https://github.com/kinivi/hand-gesture-recognition-mediapipe>
- OpenCV model zoo, MediaPipe palm detector port: <https://huggingface.co/opencv/opencv_zoo/blob/70423c2047b10a38a07f4549b245aa362febaf06/models/palm_detection_mediapipe/README.md>
- RTMPose: <https://arxiv.org/pdf/2303.07399>
- Casiez, Roussel, Vogel, *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems*, CHI 2012.
