# Learning guide: how the Real-Time Hand Gesture Controller works

This guide explains the whole project from the ground up: what it does, the ideas it
is built on, how every module works, why each design choice was made, how it was
evaluated and what the numbers mean, and how to change and extend it. It ends with
questions you are likely to be asked about it in a viva or an interview, with
answers.

It is written to be read in order the first time. Each part builds on the one
before. Code references look like `features.py` and point into
`src/gesture_controller/`. The shorter design documents are
[RESEARCH.md](RESEARCH.md) (why this method), [HLD.md](HLD.md) (the high-level
design), [LLD.md](LLD.md) (the detailed design) and [EVALUATION.md](EVALUATION.md)
(the results). This guide connects them and explains the reasoning behind them.

---

## Contents

1. [What the project does](#1-what-the-project-does)
2. [The problem, and why it is harder than it looks](#2-the-problem-and-why-it-is-harder-than-it-looks)
3. [Background ideas you need first](#3-background-ideas-you-need-first)
4. [Choosing the method: the research step](#4-choosing-the-method-the-research-step)
5. [The pipeline: one frame from camera to cursor](#5-the-pipeline-one-frame-from-camera-to-cursor)
6. [Hand tracking with MediaPipe](#6-hand-tracking-with-mediapipe)
7. [From 21 points to measures: features](#7-from-21-points-to-measures-features)
8. [From measures to a gesture: the classifier](#8-from-measures-to-a-gesture-the-classifier)
9. [Removing flicker: the stabiliser](#9-removing-flicker-the-stabiliser)
10. [Where the cursor goes: mapping camera to screen](#10-where-the-cursor-goes-mapping-camera-to-screen)
11. [Removing jitter: the One Euro filter](#11-removing-jitter-the-one-euro-filter)
12. [From gestures to actions: the control engine](#12-from-gestures-to-actions-the-control-engine)
13. [Touching the operating system: action backends](#13-touching-the-operating-system-action-backends)
14. [The camera thread and the main loop](#14-the-camera-thread-and-the-main-loop)
15. [Configuration and calibration](#15-configuration-and-calibration)
16. [Software engineering: structure, tests and CI](#16-software-engineering-structure-tests-and-ci)
17. [Evaluation: how the project was measured](#17-evaluation-how-the-project-was-measured)
18. [Reading the results](#18-reading-the-results)
19. [Limitations and honest caveats](#19-limitations-and-honest-caveats)
20. [How to run, change and extend it](#20-how-to-run-change-and-extend-it)
21. [Exercises to check your understanding](#21-exercises-to-check-your-understanding)
22. [Viva and interview questions, with answers](#22-viva-and-interview-questions-with-answers)
23. [Glossary](#23-glossary)
24. [Sources and further reading](#24-sources-and-further-reading)

---

## 1. What the project does

The controller watches your hand through an ordinary webcam and turns hand shapes
and movements into computer input. When you point with your index finger, the mouse
cursor follows your fingertip. When you touch your thumb to your index finger (a
pinch) and let go, it clicks; if you hold the pinch, it starts a drag. A victory
sign (two fingers) lets you scroll by moving your hand up and down. Thumbs up and
thumbs down change the volume, a fist plays or pauses media, three fingers skips to
the next track and the "rock" sign goes back a track. An open palm is a resting
pose that does nothing, so you always have a safe shape to return to.

Three requirements shaped every decision:

- **It must run on a CPU.** No graphics card, no CUDA. It has to work on an
  ordinary laptop.
- **It must be real-time.** A webcam delivers 30 frames per second, so each frame
  must be processed in well under 33 milliseconds, or the cursor lags behind your
  hand and the experience falls apart.
- **It must be evaluated, not just built.** The project measures how accurately
  gestures are recognised on real photos it never saw during development, and how
  long each part of the pipeline takes on a CPU.

The result recognises gestures with 86.8% accuracy on held-out real photos and
processes a 640×480 frame in about 10.5 ms on a single CPU core, roughly three
times faster than a webcam needs.

## 2. The problem, and why it is harder than it looks

It is easy to describe a gesture to a person: "a fist is when all your fingers are
folded". It is much harder to make a computer decide that reliably from pixels,
because:

- **Hands look different.** Skin tones, sizes, rings, sleeves and backgrounds vary
  from person to person and room to room.
- **The view changes constantly.** A hand can be close or far, tilted, rotated, seen
  from the front or the side, left or right.
- **Fingers hide each other.** In a fist most of the fingers are hidden behind the
  others (this is called self-occlusion).
- **The measurements are noisy.** Even when your hand is perfectly still, the
  estimated fingertip position wobbles by a pixel or two from frame to frame,
  because of camera noise and the model's uncertainty. If you map that straight to
  the cursor, the cursor shakes.
- **Gestures are moments in time, not single frames.** While your hand changes
  from "point" to "pinch", it passes through shapes in between. A system that acts
  on every frame will fire actions you did not intend.
- **Mistakes have a cost.** A wrongly recognised gesture is not just a wrong label:
  it is a click on the wrong button or a song that suddenly pauses. Avoiding false
  actions matters more than reacting a fraction of a second faster.

The design answers each of these: a strong pre-trained hand tracker for the visual
variety, scale- and rotation-invariant measures for the changing view, a stabiliser
for the in-between shapes, a smoothing filter for the noise and a state machine with
cooldowns for the cost of mistakes.

## 3. Background ideas you need first

### 3.1 Images, frames and colour order

A webcam produces a stream of **frames**. Each frame is an image: a grid of pixels,
640 wide and 480 high by default. In Python, OpenCV gives each frame as a NumPy
array of shape `(480, 640, 3)`: 480 rows, 640 columns, and 3 colour values per
pixel, each from 0 to 255.

OpenCV stores colours in **BGR** order (blue, green, red), for historical reasons.
MediaPipe expects **RGB**. Forgetting to convert is a classic bug: the model still
runs, but it sees a hand with blue skin and performs worse. The main loop converts
every frame with `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`.

### 3.2 Normalised coordinates

MediaPipe reports positions as **normalised coordinates**: `x` goes from 0 at the
left edge of the image to 1 at the right edge, and `y` from 0 at the top to 1 at
the bottom (note: y grows downwards, as it does for screens). This means the same
numbers work whatever the image size. To get pixels, multiply: `x × 640`, `y × 480`.
There is also a `z` value: depth relative to the wrist, on roughly the same scale as
`x`, where smaller (more negative) means closer to the camera.

### 3.3 Frames per second, latency and the time budget

**FPS (frames per second)** is how many frames the program can process each
second. **Latency** is how long one frame takes from capture to action. They are
related: if every frame takes 10 ms of processing, the program can handle at most
1000 / 10 = 100 FPS.

A 30 FPS webcam produces a new frame every 33.3 ms. That is the **time budget**:
if processing takes longer, frames pile up or get dropped and the cursor lags. This
project uses about 10.5 ms per frame, a third of the budget, which leaves room for
slower laptops and for the operating system's own work.

### 3.4 CPU vs. GPU, and why model size matters

Neural networks are mostly large numbers of multiplications. A GPU does thousands of
them in parallel; a CPU does far fewer at once. So on a CPU you must use **small**
models designed for phones and laptops, and avoid running a large network on every
full frame. MediaPipe's hand models were designed for exactly this situation (mobile
phones), which is a large part of why they were chosen. They run on the CPU through
**XNNPACK**, a library of highly optimised CPU routines for neural network layers.

### 3.5 Classification and the two big families of gesture recognisers

Gesture recognition is a **classification** problem: given an input, pick one label
from a fixed set (fist, point, pinch, …). There are two families of approaches:

- **Image-based:** feed the image (or a crop of the hand) directly into a
  convolutional neural network (CNN) that outputs a label. Accurate, but expensive
  on a CPU, needs a lot of labelled training images, and gives you a label but not
  the position of the fingertip, which a cursor needs.
- **Skeleton-based (landmark-based):** first estimate the positions of the hand's
  joints (the "skeleton"), then classify the skeleton. The second step works on 21
  points instead of 300,000 pixels, so it is almost free, and the fingertip position
  comes for free too.

This project is skeleton-based. Section 4 explains why.

## 4. Choosing the method: the research step

Before writing code, the main options were compared using their primary sources
(papers and official documentation). The full write-up is in
[RESEARCH.md](RESEARCH.md); here is the reasoning in prose.

**MediaPipe Hand Landmarker** (Google) finds a hand and returns 21 3D landmarks. Its
paper reports an average precision of 95.7% for palm detection, and the official guide lists
about 17 ms per frame on a phone CPU (Pixel 6). It is free (Apache-2.0), installs
with `pip install mediapipe`, and runs on Windows, macOS and Linux. Crucially, it
**tracks**: once a hand is found, it reuses the previous frame's position instead of
searching the whole image again, which makes most frames much cheaper.

**MediaPipe Gesture Recognizer** adds a small classifier on top of the landmarks
that outputs 8 fixed ("canned") labels: None, Closed_Fist, Open_Palm, Pointing_Up,
Thumb_Up, Thumb_Down, Victory and ILoveYou. It has no pinch, which a mouse
controller needs, and you cannot change its labels without retraining. A Google
paper (Sung et al., 2021) compared their learned classifier with an angle-based
heuristic on their own data and found the learned one much better (87.9% vs. 44.4%
recall at about 1% false positives), which is a fair warning that naive rules can be
weak.

**Trained classifiers on landmarks**, like the popular open-source "keypoint MLP"
projects, train a small neural network on landmark coordinates. They work well, but
need a labelled dataset of every gesture you want. The best public source is
**HaGRIDv2**, a dataset of about a million hand-gesture images that even ships the
MediaPipe landmarks; it could not be downloaded from the build environment.

**Image classifiers and detectors** (ResNet, MobileNet, YOLO trained on HaGRID)
reach high accuracy on that dataset, but are much heavier on a CPU and do not
directly give a fingertip for the cursor.

The decision combines the strengths: **MediaPipe Hand Landmarker for tracking, plus
geometric rules on the landmarks for classification, plus a stabiliser.** The rules
need no training data, cover pinch and any custom gesture, are easy to explain and
tune, and cost microseconds. The weakness flagged by Sung et al. (rules can be
fragile) was handled in two ways: the rules use carefully chosen measures that do
not change with rotation or scale, and the thresholds were tuned and then tested on
real photos. The Gesture Recognizer was kept as a switchable backend so it could be
compared fairly; the evaluation showed the rules were far more accurate on the test
photos (section 18).

The habit to learn here: **decide from evidence, write the decision down with its
reasons and its risks, and then check the decision with data.**

## 5. The pipeline: one frame from camera to cursor

Everything the program does happens in a loop, once per camera frame. Here is one
trip through it, with the module that does each step:

```
 camera.py      ThreadedCamera.read()      newest BGR frame from the webcam
 app.py         _prepare()                 mirror the image, convert BGR → RGB
 tracker.py     HandTracker.process()      MediaPipe: 21 landmarks for the hand (or none)
 features.py    extract_features()         straightness, reach, pinch distances, thumb direction
 gestures.py    RuleClassifier.classify()  rules → a raw gesture label for this frame
 stabilizer.py  GestureStabilizer.update() accept the label only after it holds 3 frames
 engine.py      ControlEngine.update()     decide what to do: move, click, scroll, press a key
 cursor.py      CursorMapper.to_screen()   (for the cursor) camera position → screen pixel
 smoothing.py   OneEuroFilter              (for the cursor) remove jitter
 actions.py     PyAutoGUIBackend           actually move the mouse / press the key
 overlay.py     draw_overlay()             draw the skeleton and status in the preview window
```

Imagine you hold up your index finger. The camera thread has the newest frame
waiting. The frame is mirrored, so it behaves like a mirror, and converted to RGB.
MediaPipe returns 21 points. The features show the index finger straight and
reaching far from the wrist, and the other three fingers curled, so the classifier
says `point`. This is the third `point` frame in a row, so the stabiliser accepts it.
`point` is bound to `move_cursor`, so the engine takes the index fingertip's
position, maps it from the camera's active region onto the screen, smooths it and
moves the mouse there. The overlay draws your skeleton with "Gesture: point". Then
the loop starts again with the next frame. All of that takes about 10 ms.

## 6. Hand tracking with MediaPipe

### 6.1 Two models working together

MediaPipe's hand tracking uses **two neural networks**:

1. A **palm detector** looks at the whole image and draws a box around each palm.
   It detects palms rather than whole hands because a palm is a fairly rigid,
   roughly square object, while a whole hand changes shape enormously as fingers
   move. Rigid objects are much easier to detect reliably.
2. A **hand landmark model** looks only inside that box (a small crop) and
   predicts the 21 landmark positions directly, plus a score for "is there really a
   hand here" and whether it is a left or right hand. It was trained on around
   30,000 real images with hand-annotated landmarks, plus rendered synthetic hands.

The detector is the expensive part, because it looks at the whole image. The trick
is that **you do not need it on every frame**. Once a hand is found, its landmarks in
this frame tell you where to crop in the next frame, because a hand does not jump
far in 33 ms. MediaPipe only runs the detector again when the landmark model's
confidence drops (the hand was lost). This is what the **VIDEO running mode** does.
The **IMAGE mode** treats every image as unrelated and runs both models every time;
the evaluation uses IMAGE mode for single photos, and the app uses VIDEO mode. The
benchmark shows the difference: about 20 ms per frame in IMAGE mode against about 9–11
ms in VIDEO mode.

### 6.2 The 21 landmarks

```
                 8   12  16  20        tips
                 |   |   |   |
                 7   11  15  19        DIP joints (thumb: 3 = IP)
         4       |   |   |   |
         |       6   10  14  18        PIP joints
         3       |   |   |   |
          \      5---9---13--17        MCP joints (knuckles)
           2      \         /
            \      \       /
             1      \     /
              \      \   /
               `------ 0               wrist
```

| Index | Point | | Index | Point |
|---|---|---|---|---|
| 0 | wrist | | 9–12 | middle: MCP, PIP, DIP, tip |
| 1–4 | thumb: CMC, MCP, IP, tip | | 13–16 | ring: MCP, PIP, DIP, tip |
| 5–8 | index: MCP, PIP, DIP, tip | | 17–20 | pinky: MCP, PIP, DIP, tip |

The names are anatomy: **MCP** (metacarpophalangeal) is the knuckle where the finger
joins the hand, **PIP** and **DIP** are the middle and end joints of the finger, and
the thumb has **CMC**, **MCP** and **IP** joints. In code these are the
`HandLandmark` constants in `landmarks.py`, so the code says
`hand[HandLandmark.INDEX_TIP]` instead of the magic number `hand[8]`.

`landmarks.py` also defines the `Hand` type: a frozen (unchangeable) object holding
exactly 21 `Point`s, the handedness and a score. Making it frozen and checking the
count in the constructor means a malformed hand can never travel through the rest of
the program.

### 6.3 The Tasks API wrapper (`tracker.py`)

MediaPipe 1.x removed the old `mp.solutions.hands` Python interface that most
online tutorials use, so this project uses the newer **Tasks API**:
`HandLandmarker` for the default backend and `GestureRecognizer` for the optional
one. `HandTracker` hides the details: you create it with a mode (`"video"` or
`"image"`), call `process(rgb_frame, timestamp_ms)` and get back a
`TrackerResult` with a list of `Hand`s.

Three practical details in the wrapper are worth knowing:

- **The CPU is chosen explicitly** with `Delegate.CPU`, so the program never tries
  to use a GPU.
- **VIDEO mode needs strictly increasing timestamps**, because MediaPipe uses them
  to decide how to track. If two frames arrived with the same millisecond, MediaPipe
  would raise an error, so the wrapper bumps the timestamp by 1 ms when needed.
- **The task must be closed.** The wrapper is a context manager (`with HandTracker()
  as tracker:`), which releases MediaPipe's native resources at the end.

The four confidence settings in `[tracking]` control when the detector runs and
when a hand counts as present; see [CONFIGURATION.md](CONFIGURATION.md).

### 6.4 Model files (`models.py`)

The models are `.task` files (about 7.8 MB for the landmarker, 8.4 MB for the
recogniser) downloaded from Google's storage on first run. Two safety habits are
built in. The URLs are **pinned to a version**, so Google publishing a new model
cannot silently change your results. And each file is checked against a **SHA-256
hash** before use: if a download is corrupted or tampered with, the hash will not
match and the program refuses to use it. The download goes to a temporary file
first and is only moved into place once verified, so a half-finished download is
never mistaken for a good file.

## 7. From 21 points to measures: features

The classifier does not look at raw coordinates. Raw coordinates change completely
when you move your hand closer, further, to the side, or tilt it, even though the
gesture is the same. Instead, `features.py` computes a few **measures that stay the
same when the hand moves, rotates or changes size**. This property is called
**invariance**, and it is the most important idea in the classifier.

The trick to get invariance is to use **ratios of distances between points of the
same hand**. If the whole hand gets twice as big on screen, every distance doubles,
and the ratio stays the same. If the hand rotates, distances do not change at all.

### 7.1 Straightness

For each finger, compare the straight-line distance from its knuckle (MCP) to its
tip with the length measured along the finger, joint by joint:

```
straightness = |MCP → TIP| / ( |MCP → PIP| + |PIP → DIP| + |DIP → TIP| )
```

A perfectly straight finger is a straight line, so the two lengths are equal and
straightness is 1.0. When a finger curls, the path along the joints stays the same
length (bones do not shrink) but the tip comes back towards the knuckle, so the
straight-line distance shrinks and straightness falls towards about 0.3.

### 7.2 Reach, and why it was added

Straightness alone turned out not to be enough. On real photos the curled fingers of
a fist often measured 0.5–0.8, overlapping with slightly bent open fingers. The
reason is that in many fist photos the fingers are folded mostly at the knuckle
while each finger segment stays fairly straight, and the landmark model's estimates
of hidden joints are less exact.

The fix came from measuring, not guessing. A second measure, **reach**, compares how
far the fingertip is from the wrist with how far the knuckle is from the wrist:

```
reach = |wrist → TIP| / |wrist → MCP|
```

An open finger sticks out far past its knuckle, so reach is about 1.7–2.1. A curled
finger folds its tip back near or inside the palm, so reach drops to about 1.0–1.2.
On the development photos these ranges barely overlap. A finger now counts as
**extended** only when both are true: `straightness ≥ 0.80` **and**
`reach ≥ 1.40`. Adding reach raised accuracy on the development photos from 78.1% to
88.0%.

### 7.3 Palm size and the pinch distances

To judge whether two fingertips are "touching", you cannot use a fixed number of
pixels: a pinch far from the camera has a smaller gap in pixels than an open hand
close to the camera. So distances are divided by the **palm size**, the distance from
the wrist to the middle-finger knuckle, which scales with the hand:

```
pinch_index  = |thumb tip → index tip|  / palm_size
pinch_middle = |thumb tip → middle tip| / palm_size
```

A pinch is when this is below 0.30, meaning the thumb and finger tips are closer than
30% of the palm length, whatever the distance to the camera.

### 7.4 The thumb

The thumb moves differently from the fingers, so it has its own rules. It counts as
**extended** when it is straight (`≥ 0.85`) and its tip is far enough from the index
finger's middle joint (`≥ 0.70` palm sizes). The second condition matters for fists:
a fist's thumb is often straight but lies across the folded fingers, close to the
index middle joint. Measuring from that joint (rather than from the index knuckle,
as the first version did) was another change driven by the development data.

The **thumb direction** is "up" if the thumb (from its MCP joint to its tip) points
more vertically upwards than sideways, "down" if more vertically downwards, and
"side" otherwise. Remember y grows downwards in images, so "up" means the tip's y is
smaller than the base's.

### 7.5 A worked example

Suppose in some frame the wrist is at (0.50, 0.80), the index knuckle at
(0.46, 0.60), the index tip at (0.44, 0.47), and the index joints are nearly in a
line. Then:

- wrist→MCP distance ≈ √(0.04² + 0.20²) ≈ 0.204
- wrist→tip distance ≈ √(0.06² + 0.33²) ≈ 0.335
- reach ≈ 0.335 / 0.204 ≈ 1.64, above 1.40, so this finger reaches out
- straightness ≈ 1.0 because the joints are in line, above 0.80

So the index finger is extended. If the hand were twice as far from the camera, all
these distances would halve and both ratios would be the same. That is the point of
using ratios.

The output of `extract_features()` is a `HandFeatures` object: straightness and reach
per finger, whether each finger is extended, the palm size, the two pinch
distances and the thumb direction.

## 8. From measures to a gesture: the classifier

### 8.1 The rules, in order

`classify_features()` in `gestures.py` applies the rules in a fixed order. Order
matters, because some shapes would match more than one rule.

1. **Pinch first.** If the thumb tip is within 0.30 palm sizes of the index tip *and*
   the index finger still reaches out from the palm (`reach ≥ 1.25`), it is a
   `pinch`. The same with the middle finger gives `middle_pinch`. If the thumb is
   close to both tips, the closer one wins. The reach condition is what stops a fist
   from being read as a pinch: in a fist the thumb also rests near the curled
   fingertips, but those fingers do not reach out.
2. **All four fingers folded.** If index, middle, ring and pinky are all not
   extended, it is `thumbs_up` if the thumb is extended and pointing up, `thumbs_down`
   if extended and pointing down, and otherwise `fist`.
3. **Finger pattern.** Otherwise, look up which of the four fingers are extended
   (the thumb is ignored here, because people hold it in different ways for the same
   gesture):

| index | middle | ring | pinky | gesture |
|:-:|:-:|:-:|:-:|---|
| ✓ | ✓ | ✓ | ✓ | open_palm |
| ✓ | | | | point |
| ✓ | ✓ | | | victory |
| ✓ | ✓ | ✓ | | three |
| ✓ | | | ✓ | rock |
| any other combination | | | | none |

`none` is a deliberate outcome: when the shape is unclear, it is safer to do nothing
than to guess.

### 8.2 Why rules and not a trained model

This is a question you will be asked. Rules were chosen because:

- **No training data was needed** for the custom gestures (pinch, middle pinch,
  three, rock), and the best dataset was not reachable.
- **They are explainable.** When something goes wrong you can print the measures and
  see exactly which threshold decided it. A neural network gives you a probability
  but not a reason.
- **They are tunable by the user.** Someone with a stiff finger can lower a threshold
  in a config file. Retraining a network is not something an end user can do.
- **They are nearly free.** About 0.02 ms per frame.

The cost is that rules need careful design and tuning, and they cannot learn subtle
patterns. The evaluation measured whether they are good enough rather than assuming
it, and the roadmap includes training a small network on HaGRID landmarks as a
comparison.

### 8.3 The alternative backend

`RecognizerClassifier` uses Google's Gesture Recognizer labels (mapping
`Closed_Fist` → `fist`, `Thumb_Up` → `thumbs_up` and so on) and fills the gaps with
geometry: pinches are always decided by the rules, and if the recogniser says `None`,
the rules can still return `three` or `rock`, which the recogniser does not know.
Choose it with `--backend mediapipe`. Both backends have the same interface,
`classify(hand, recognizer_label)`, so the rest of the program does not care which
one is used. This is the **strategy pattern**: interchangeable algorithms behind one
interface.

## 9. Removing flicker: the stabiliser

Even with good rules, the raw label flickers. While you move from point to pinch the
classifier might output `point, point, none, pinch, point, pinch, pinch, pinch`.
Acting on every one of those would fire stray actions.

`GestureStabilizer` (`stabilizer.py`) is a **debouncer**, the same idea used for
physical push buttons whose contacts bounce. It keeps a *candidate* label and a
counter. Each frame, if the raw label equals the candidate, the counter goes up;
otherwise the new label becomes the candidate and the counter restarts at 1. Only
when the counter reaches `stable_frames` (default 3) does the candidate become the
reported, stable gesture. If the hand disappears, everything resets to `none` at
once, so actions stop immediately when you take your hand away.

The trade-off is **latency vs. reliability**. With 3 frames at 30 FPS, a gesture
needs to hold for about 0.1 s before it counts. That delay is hardly noticeable, and
it removes most accidental actions. A user who finds it twitchy can raise it to 4 or 5.

## 10. Where the cursor goes: mapping camera to screen

Reaching the very edges of the camera's view is tiring, and the tracker is weaker
there because the hand gets cut off. So only an **active region** of the frame, by
default the middle 70% (from 0.15 to 0.85 in both directions), maps onto the whole
screen. `CursorMapper` in `cursor.py` does the arithmetic:

```
u = (x − x_min) / (x_max − x_min)        position inside the region, 0..1 (clamped)
v = (y − y_min) / (y_max − y_min)
px = margin + u × (screen_width  − 1 − 2 × margin)
py = margin + v × (screen_height − 1 − 2 × margin)
```

Example: with the default region and a 1920×1080 screen, a fingertip at x = 0.5 gives
u = (0.5 − 0.15) / 0.7 = 0.5, so the cursor goes to the middle of the screen.

**Sensitivity** shrinks the region around its centre: at 1.4 the half-width
0.35 becomes 0.35 / 1.4 = 0.25, so the region is 0.25–0.75 and a smaller hand
movement covers the whole screen. **Calibration** replaces the default region with
one recorded from your own hand movements (section 15).

The **edge margin** keeps the cursor 2 pixels away from the screen edges. This is a
safety detail: PyAutoGUI stops the program if the mouse reaches a screen corner (its
"fail-safe", so a user can always regain control). Without the margin, pointing at a
corner would stop the program by accident.

## 11. Removing jitter: the One Euro filter

### 11.1 The problem

The fingertip estimate wobbles a little every frame. Mapped to a big screen, a
wobble of 0.002 in normalised units becomes several pixels, and the cursor shakes,
which makes it impossible to hit small buttons. You need a **low-pass filter**: a
filter that lets slow, deliberate movement through and removes fast, small noise.

### 11.2 The simple approach and its flaw

The simplest filter is an **exponential moving average (EMA)**:
`smoothed = smoothed + α × (new − smoothed)`. With a small α (say 0.2) it is very
smooth, but the cursor lags behind fast moves. With a large α (say 0.8) it follows
quickly but keeps most of the jitter. A fixed α forces you to choose between jitter
and lag. This project includes the EMA as an option (`filter = "ema"`) for
comparison.

### 11.3 The One Euro idea

The **One Euro filter** (Casiez, Roussel and Vogel, CHI 2012) observes that you only
care about jitter when the hand is nearly still (you are aiming), and you only care
about lag when the hand is moving fast (you are travelling across the screen). So it
**changes its smoothing depending on speed**:

```
speed      = smoothed rate of change of the position
cutoff     = min_cutoff + beta × |speed|           (in Hz)
tau        = 1 / (2π × cutoff)
alpha      = 1 / (1 + tau / dt)                    (dt = time since the last frame)
smoothed   = smoothed + alpha × (new − smoothed)
```

When the hand is still, speed is near zero, the cutoff is `min_cutoff` (1 Hz), and at
30 FPS alpha is about 0.17: heavy smoothing. When the hand moves at 1000 pixels per
second, the cutoff becomes 1 + 0.007 × 1000 = 8 Hz and alpha rises to about 0.63:
light smoothing, little lag. The speed itself is smoothed with its own fixed cutoff
(`d_cutoff`) so that noise does not make the filter jumpy.

Two parameters, each with a clear meaning: lower `min_cutoff` for less jitter at
rest, higher `beta` for less lag in fast moves. The recommended tuning order is in
[CONFIGURATION.md](CONFIGURATION.md). The filter works in **screen pixels** and
uses real timestamps (`dt`), so it behaves the same if the frame rate changes.

The engine **resets** the filter whenever the hand disappears or the gesture changes
away from the cursor, so the cursor does not slide slowly from an old position to a
new one when you start pointing again.

## 12. From gestures to actions: the control engine

### 12.1 Action kinds

`ControlEngine` in `engine.py` turns the stream of stable gestures into actions.
Every action has a **kind** that decides how it behaves over time:

| Kind | Behaviour | Examples |
|---|---|---|
| `cursor` | Every frame while held: move the cursor to the fingertip | move_cursor |
| `click` | Click when the gesture is **released**; if held past 0.35 s, become a drag | left_click |
| `scroll` | While held: scroll in proportion to vertical hand movement | scroll |
| `trigger` | Once when the gesture starts, with a cooldown | play_pause, next_track, right_click |
| `repeat` | When it starts, then again every 0.25 s while held | volume_up, volume_down |

The engine only cares about three moments for each gesture: when it **starts**
(`_start`), each frame while it is **held** (`_hold`) and when it **ends** (`_end`).
This is a small **state machine**: the state is the active gesture plus a few
values (when it started, whether a drag is in progress, the scroll anchor), and each
frame moves it from one state to the next.

### 12.2 Click on release, and dragging

The left click is the most carefully designed part. Two problems needed solving:

- **The cursor moves while you pinch.** Closing your thumb onto your finger moves
  the fingertip a little. If the cursor followed it, you would miss small targets.
  So when a pinch starts, the cursor **freezes** where it was.
- **The same gesture must give both click and drag.** If the engine clicked as soon
  as the pinch started, there would be no way to start a drag without also clicking.

So the click happens on **release**: pinch and let go quickly, and you get a click
at the frozen cursor position. Hold the pinch for 0.35 s, and instead the engine
presses the mouse button down (`drag_start`), then moves the cursor by however much
your pinch point moves from where the drag began (relative motion, so the cursor
does not jump), and releases the button when you open the pinch (`drag_end`). If
the hand disappears during a quick pinch, no click is sent, because losing the hand
is not a deliberate release.

### 12.3 Scrolling

When the victory gesture starts, the engine remembers the vertical position of the
midpoint between your index and middle fingertips: the **anchor**. Each frame it
measures how far the hand has moved from the anchor. Moving less than the dead zone
(1.5% of the frame height) does nothing, which ignores small tremors. Beyond that,
the number of scroll clicks is the movement times the speed (60 clicks per full
frame height). For example, moving up by 5% of the frame gives 0.05 × 60 = 3 clicks.
The anchor then moves by the distance those clicks used up, so scrolling continues
smoothly as you keep moving and stops when you stop.

A small but real bug was fixed here: `int(0.05 * 60)` can give 2 instead of 3,
because `0.05 × 60` is `2.9999999…` in floating-point arithmetic. The code rounds to
6 decimal places first. Floating-point surprises like this are common in real-time
code that works with fractions.

### 12.4 Cooldowns and repeats

Media keys use the `trigger` kind with a **cooldown** of 0.8 s: holding a fist sends
one play/pause, and making a fist again within 0.8 s does nothing. Without it, a
flickering fist could pause and unpause the music several times. Volume uses the
`repeat` kind: one step at once, then one step every 0.25 s while held, which is
how a volume key behaves when you hold it down.

### 12.5 Pausing and releasing

`set_paused(True)` (the `p` key) ends whatever is active and ignores gestures until
resumed. `release()` is called when the program exits; it lets go of the mouse button
if a drag was in progress, so the program never leaves your mouse button stuck down.

## 13. Touching the operating system: action backends

The engine never calls PyAutoGUI directly. It talks to an **ActionBackend**, an
interface (a Python `Protocol`) with methods like `move_to`, `click`, `scroll`,
`press`, `mouse_down` and `mouse_up`. Three classes implement it:

- `PyAutoGUIBackend` moves the real mouse and presses real keys. PyAutoGUI's built-in
  pause between calls is turned off (it would add delay to every frame), and its
  fail-safe is left on.
- `DryRunBackend` only logs what it would do. `--dry-run` uses it, so you can test
  gestures without anything happening on your computer.
- `RecordingBackend` (in the tests) records every call in a list, so tests can check
  exactly which actions happened and when.

This is **dependency injection**: the engine receives its backend from outside
instead of creating it. It is the reason the engine can be tested thoroughly without
a mouse, a screen or an operating system, and it means a native macOS or Linux
backend could be added later without touching the engine.

## 14. The camera thread and the main loop

### 14.1 Why a separate camera thread

If the program read the camera in the same loop that processes frames, and
processing ever took longer than a frame, OpenCV's internal buffer would fill with
old frames. The program would then be processing frames that are already out of
date, and the cursor would lag further and further behind your hand.

`ThreadedCamera` in `camera.py` reads frames continuously on a background thread
and keeps **only the newest one**. The main loop asks for "a frame newer than the
last one I processed" and waits on a condition variable until one is available. If
processing is slow, old frames are simply skipped, so the program always works on
what your hand is doing **now**. This is a standard pattern for low-latency video.

### 14.2 The main loop (`app.py`)

`run()` builds everything from the configuration (backend, region, mapper, engine,
classifier, stabiliser, camera, tracker) and then loops: read the newest frame,
mirror and convert it, track, classify, stabilise, update the engine, draw the
overlay and check the keys. A `StageTimer` records how long each stage takes, which
`--show-timings` displays. A `try … finally` block guarantees that the mouse button
is released and the camera and MediaPipe are closed, even if the program crashes or
you press Ctrl+C.

## 15. Configuration and calibration

### 15.1 Configuration (`config.py`)

All tunable values live in frozen dataclasses (`CameraConfig`, `ClassifierConfig`,
…) grouped into one `AppConfig`. A TOML file overrides only the keys it contains, and
command-line options override the file. `config_from_dict()` is strict on purpose:
an unknown key such as `stable_frame = 5` (a typo) raises an error naming the key,
instead of being silently ignored. `validate()` checks ranges (for example that the
region minimum is below the maximum) and that every binding names a real gesture and
a real action, and that only one gesture moves the cursor. A unit test checks that
`config/default.toml` contains exactly the built-in defaults, so the documentation
can never drift from the code.

### 15.2 Calibration (`calibration.py`)

`--calibrate` asks you to point and sweep your index finger over the area you want
to use for about eight seconds. It collects the fingertip positions and computes a
box around them. To ignore a few wild points (for example a frame where the tracker
glitched), it uses the 2nd and 98th **percentiles** instead of the minimum and
maximum, then adds a little padding. If the box is tiny, calibration is rejected,
because that almost always means the hand was not moved. The region is saved as JSON
and loaded on every start.

## 16. Software engineering: structure, tests and CI

### 16.1 Structure

The project uses the standard **src layout** (`src/gesture_controller/`) with a
`pyproject.toml`, so it installs with `pip install -e .` and gets a
`gesture-controller` command. Each module has one job. The most important rule is
that **the core is pure Python**: features, gestures, stabiliser, smoothing, cursor,
engine, config and calibration import nothing that needs a camera, MediaPipe,
OpenCV or a display. The heavy libraries are imported only inside the modules that
need them, and only when used. That single decision is what makes the project
testable in CI.

### 16.2 Unit tests without a camera

There are 164 unit tests that run in under a second, with no camera and no models.
Two tools make that possible:

- **Synthetic hands** (`tests/handfactory.py`). A function builds a plausible
  21-point hand with any combination of extended fingers and thumb positions, and
  helpers rotate, scale, move and mirror it. Tests check, for example, that every
  gesture is still recognised after rotating the hand by up to 45° either way,
  scaling it from 0.4× to 1.5×, or mirroring it to a left hand, which directly tests the invariance designed in
  section 7.
- **Simulated time.** The engine and filters take the time as an argument instead
  of reading the clock. Tests pass `t = 0.0, 0.1, 0.2, …`, so a test of "hold a
  pinch for 0.35 s to drag" runs instantly and exactly, with no `sleep` and no
  flakiness.

Integration tests (marked `integration`) download the real models and check that
MediaPipe runs on the CPU and finds no hand in a blank frame. They run with
`pytest -m integration`.

### 16.3 Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request. The first job
installs only the test tools and runs `ruff check` (linting: unused imports, likely
bugs, outdated syntax), `ruff format --check` (consistent formatting) and the unit
tests with coverage, on Python 3.10, 3.11 and 3.12. The second job installs the full
package with MediaPipe and runs the integration tests. A green CI badge tells a
reviewer or client that the code installs and works on a clean machine, not just on
yours.

## 17. Evaluation: how the project was measured

### 17.1 Accuracy on real photos

**Dataset.** Google's MediaPipe Model Maker rock-paper-scissors sample: 500 real
photos, 125 each of rock, paper, scissors and none. Rock, paper and scissors are the
same hand shapes as fist, open palm and victory, so they map onto three of this
project's gestures. "None" holds other hand poses and counts as `other`. The
archive states no licence, so it is downloaded at evaluation time and never stored
in the repository.

**Split.** The photos are divided into a **development (dev)** half and a **test**
half using a hash of each file name, so the split is the same on every computer.
All tuning (choosing thresholds, adding the reach measure) used only dev. Test was
run once at the end. This is the single most important rule in evaluation: **if you
tune on the data you report, your numbers are optimistic**, because you have
partly fitted the noise of those particular photos. Keeping test untouched gives an
honest estimate of performance on photos the system has never seen. The dev and test
results were close (88.0% and 86.8%), which suggests the thresholds did not over-fit.

**Three backends on the same photos.** The default rules, the Gesture Recognizer
with geometry, and the Gesture Recognizer alone. Comparing on identical images makes
the comparison fair.

**Robustness.** The test photos were also run under seven changes: mirrored (the
other hand), rotated by +30° and −30°, darkened to 40% brightness, blurred, shrunk to
96 pixels wide and back, and with strong pixel noise. This shows how the system
behaves outside ideal conditions.

### 17.2 The metrics

Take the fist row and column of the test confusion matrix:

| true \ predicted | fist | open_palm | other | victory |
|---|---:|---:|---:|---:|
| **fist** | 46 | 0 | 12 | 0 |
| **open_palm** | 0 | 74 | 0 | 0 |
| **other** | 4 | 13 | 41 | 2 |
| **victory** | 0 | 1 | 2 | 63 |

- **Precision (fist)**: of everything predicted as fist, how much was really a fist?
  The fist *column* has 46 + 4 = 50 predictions, 46 correct: 46 / 50 = **0.920**.
  For a controller, low precision means actions you did not ask for.
- **Recall (fist)**: of all real fists, how many were found? The fist *row* has
  46 + 12 = 58 fists, 46 found: 46 / 58 = **0.793**. Low recall means you have to
  repeat the gesture.
- **F1**: the harmonic mean, 2 × 0.920 × 0.793 / (0.920 + 0.793) = **0.852**. It is
  only high when both precision and recall are high, so a model cannot cheat by
  predicting "fist" for everything (high recall, terrible precision).
- **Macro F1**: the average F1 over the three real gestures, each counting equally:
  (0.852 + 0.914 + 0.962) / 3 = **0.909**. "Other" is left out because it is a
  catch-all, not a gesture.
- **Accuracy**: the diagonal over everything: (46 + 74 + 41 + 63) / 258 = **0.868**.

Why not report accuracy alone? Because with unbalanced classes it can hide a bad
class. Per-class precision and recall show exactly which gesture is weak and in
which direction.

### 17.3 CPU speed

`evaluation/benchmark.py` measures every stage separately at 640×480. The frames are
built from real test photos placed on a 640×480 canvas, each held for 30 frames with
a few pixels of random jitter, which imitates a hand held in front of a webcam and
lets MediaPipe use its tracking path. Frames with only noise and no hand measure the
idle case, where the detector runs every frame. The first 10 frames are dropped
because the first calls are slower (memory allocation, caches warming up). Each
stage reports the **mean**, the **median (p50)** and the **95th percentile (p95)**:
the time that 95% of frames beat. p95 matters for interactive software, because
users notice the occasional slow frame even when the average is good.

To show what happens on smaller computers, the whole benchmark runs three times in
separate processes restricted to 1, 2 and 4 CPU cores (Linux `sched_setaffinity`).

## 18. Reading the results

**Accuracy.** The default rules reach **86.8% accuracy and macro F1 0.909** on 258
test photos. Victory is the strongest (F1 0.962), open palm is never missed (recall
1.0), and fist is the weakest (recall 0.793).

Looking at the mistakes is more informative than the totals. **Eleven of the twelve
missed fists were photos where MediaPipe found no hand at all.** A fist seen from the
side has no visible fingers and the palm detector misses it. When a hand was found,
46 of 47 fists were right. So the classifier is strong, and the main weakness is
detection of side-on fists in single photos. On a live webcam this is less of a
problem, because the hand is usually found while still open and then tracked as it
closes. Most of the remaining errors are "other" photos called open palm; several of
those photos really do show a spread hand, and open palm is bound to no action, so
these mistakes do nothing in practice.

**The comparison.** Google's Gesture Recognizer, on the same photos and with the
same hands found, reached only **31.8%**. It answered "None" for most fists, palms
and victory signs in these mostly side-on close-ups. It was trained on front-facing
hands. This does not mean it is a bad model; it means it does not generalise to this
kind of view, and it is the evidence behind making the rules the default.

**Robustness.** Mirroring, ±30° rotation, blur and low resolution change accuracy by
at most 2.3 points, which confirms the invariance designed into the features.
Darkness costs 8 points, mainly because fewer hands are found. Strong noise breaks
detection almost entirely. The practical advice follows directly: light your hand
from the front.

**Speed.** The whole pipeline takes about **10.5 ms per frame on one core**, about
95 FPS, three times what a 30 FPS webcam needs. MediaPipe is 85–90% of that time;
everything written in Python for this project (features, rules, stabiliser, engine)
takes about 0.02 ms together. So optimising the Python code would change nothing,
and a faster tracker would. **More cores did not make it faster** on this machine:
for one hand at 640×480 the models are too small to benefit from extra threads.
That is good news for ordinary laptops: one core is enough, and the others stay free.

## 19. Limitations and honest caveats

Knowing the limits of your own work, and saying them before someone else does, is a
sign of a strong engineer. These are the real ones:

1. **No live webcam was available during development and evaluation.** The
   end-to-end delay from camera to cursor, how the smoothing feels, and real gesture
   sequences (pinch-hold-release, drag, scroll) were not measured live. Their logic
   is tested with simulated time, but that tests correctness, not feel. A manual
   test plan is in the README.
2. **Only 3 of the 10 gestures have labelled real photos.** Pinch, middle pinch,
   point, three, rock and thumbs up/down are tested only with synthetic hands.
   HaGRIDv2 has real photos of most of them and is the next step.
3. **The "other" class in the dataset is noisy**, which slightly understates
   accuracy for open palm and other.
4. **Photos are not video.** Single photos are the harder case for detection.
5. **Speed was measured on one cloud CPU.** Run the benchmark on your own laptop.
6. **Rules have limits.** Very unusual hand shapes, gloves or partially visible
   hands may confuse them. A learned classifier trained on a large dataset is the
   natural next step for comparison.

## 20. How to run, change and extend it

**Run it.**

```bash
pip install -e ".[dev]"
gesture-controller --dry-run -v        # safe test: actions are logged, not performed
gesture-controller --show-timings      # real control, with per-stage timings
gesture-controller --calibrate         # fit the active region to your hand
```

**Change a binding** without touching code: create `my.toml` with
`[bindings]` and `fist = "mute"`, and run `gesture-controller --config my.toml`.

**Tune the feel:** the One Euro parameters in `[cursor]`, `stable_frames` in
`[stabilizer]`, and `drag_hold_s` in `[actions]`. See
[CONFIGURATION.md](CONFIGURATION.md).

**Add a gesture** (for example "pinky up" for mute): add it to the `Gesture` enum,
add the pattern `(False, False, False, True)` to `_PATTERNS`, add tests with the
hand factory including rotated and mirrored versions, and give it a binding.
[CONTRIBUTING.md](../CONTRIBUTING.md) lists the steps.

**Add an action:** add an `ActionSpec` with a PyAutoGUI key name to `ACTIONS` in
`actions.py`. It is then available in `--list-actions` and in bindings.

**Re-run the evaluation:**

```bash
python -m gesture_controller.evaluation.accuracy --download --split test --conditions all
python -m gesture_controller.evaluation.benchmark --cores 1 2 4
```

## 21. Exercises to check your understanding

Try these yourself; each one exercises a different part of the system.

1. Print the features for your own hand: in a Python shell, run the tracker on one
   webcam frame and print `extract_features(hand, ClassifierConfig())`. Compare the
   reach of an open and a curled finger.
2. Set `stable_frames = 1` and use `--dry-run -v`. Watch how many more stray actions
   appear when you change gestures. Then try 6 and notice the delay.
3. Set `filter = "none"`, then `"ema"`, then `"one_euro"` and compare how steady
   the cursor is when your hand is still, and how much it lags when you move fast.
4. Change `reach_threshold` to 1.2 and re-run the accuracy evaluation on the dev
   split. Which confusion-matrix cells change, and why?
5. Write a unit test that a quick pinch (held 0.2 s) gives exactly one left click
   and no `mouse_down`. (Hint: look at the existing engine tests.)
6. Add a "pinky up" gesture bound to `mute`, with tests.
7. Run the benchmark with `--cores 1` on your laptop and compare with the numbers in
   [EVALUATION.md](EVALUATION.md).

## 22. Viva and interview questions, with answers

**Q1. Explain your system in one minute.**
A webcam frame goes to MediaPipe's Hand Landmarker on the CPU, which returns 21 3D
hand landmarks. I compute rotation- and scale-invariant measures from them: how
straight each finger is, how far each tip reaches from the wrist, and thumb-to-tip
distances divided by palm size. Rules turn those into one of ten gestures. A
stabiliser accepts a gesture only after three consistent frames, a One Euro filter
smooths the cursor, and a state machine turns gestures into mouse and keyboard
actions through PyAutoGUI. On held-out real photos it reaches 86.8% accuracy, and the
whole pipeline takes about 10.5 ms per frame on one CPU core.

**Q2. Why a landmark-based approach instead of a CNN on the image?**
Three reasons. A cursor needs the fingertip position, which landmarks give directly.
Classifying 21 points is almost free, while a CNN on every frame is expensive on a
CPU. And landmarks are much less affected by background, lighting and skin tone,
because the tracker has already dealt with those.

**Q3. Why MediaPipe?**
It was designed for real-time use on mobile CPUs, it is free and well maintained,
it installs with pip on all three desktop systems, and it tracks between frames so
most frames skip the expensive palm detector. The paper and official guide give its
accuracy and CPU speed, so the choice rested on published evidence.

**Q4. How does MediaPipe stay fast?**
It splits the problem into a palm detector over the whole image and a landmark model
on a small crop. In video mode it only runs the detector when it loses the hand;
otherwise the previous frame's landmarks give the next crop. My benchmark shows the
effect: about 20 ms per frame when the detector runs every time, 9–11 ms with tracking.

**Q5. What does "scale and rotation invariant" mean, and how did you achieve it?**
The measure gives the same value whether the hand is near or far, tilted or upright.
I used ratios of distances within the same hand: distances all scale together, so
ratios do not change with size, and distances do not change with rotation. The unit
tests check every gesture after rotating, scaling and mirroring synthetic hands, and
the robustness evaluation shows at most a 2.3-point change for rotated and mirrored
photos.

**Q6. Why did you add "reach"? Wasn't straightness enough?**
I measured it. On the development photos, the curled fingers of real fists had
straightness 0.5–0.8, overlapping open fingers, and fists were being read as pinches
or thumbs up. Reach (wrist-to-tip over wrist-to-knuckle) separated them clearly:
above about 1.7 for open fingers and below about 1.2 for curled ones. Requiring both
raised development accuracy from 78.1% to 88.0%.

**Q7. Rules are known to be weaker than learned classifiers. Why use them?**
No dataset was available for my custom gestures, rules are explainable and tunable
by the user, and they cost microseconds. I did not assume they were good enough: I
measured them on held-out photos and against Google's learned recogniser, and on
this data the rules were far more accurate (86.8% vs. 31.8%). I would still compare
against a small learned model trained on HaGRID landmarks as future work.

**Q8. Why is the Gesture Recognizer so poor on your test set? Is that fair?**
It answered "None" for most hands in these side-on close-ups, so its precision was
perfect but its recall was very low. It was trained on front-facing hands and this
dataset is mostly not front-facing. It is a fair comparison in the sense that both
backends saw identical images and found hands in exactly the same photos; it is not
a claim that the recogniser is bad in general. On a front-facing webcam it may do
better, which is why it remains selectable.

**Q9. Why split into dev and test? What would go wrong otherwise?**
If I tuned thresholds and reported results on the same photos, the numbers would be
optimistic, because the thresholds partly fit the quirks of those photos. Tuning
only on dev and running test once gives an honest estimate. The split is made from a
hash of the file name so it is reproducible.

**Q10. What is the difference between precision and recall, and which matters more
here?**
Precision is "when it says fist, is it a fist"; recall is "of the real fists, how
many did it catch". For a controller, precision matters slightly more, because a
false positive performs an action you did not want, while a missed gesture just
means you repeat it. That is also why the system outputs `none` when unsure and uses
a stabiliser.

**Q11. Why macro F1 and not just accuracy?**
Accuracy can hide a weak class. Macro F1 averages F1 over the gestures, each counting
equally, so a poor gesture pulls it down. Reporting per-class precision, recall and
the confusion matrix shows exactly which gesture fails and how.

**Q12. What were the main errors?**
Eleven of twelve missed fists were photos where no hand was detected: side-on fists
have no visible fingers. When a hand was found, 46 of 47 fists were correct. So the
weak point is detection, not classification. The other common error was "other"
photos called open palm, several of which really show an open hand.

**Q13. What does the stabiliser do and what does it cost?**
It is a debouncer: a gesture must appear in three consecutive frames before it
counts. It removes the transitional shapes between gestures that would otherwise
fire stray actions. The cost is about 0.1 s of extra delay at 30 FPS.

**Q14. Explain the One Euro filter.**
It is a low-pass filter whose cutoff frequency rises with speed: cutoff =
min_cutoff + beta × speed. When the hand is still, the cutoff is low and it smooths
heavily, removing jitter. When the hand moves fast, the cutoff rises, so it follows
closely with little lag. A fixed moving average must choose between jitter and lag;
the One Euro filter adapts.

**Q15. Why click on release instead of on pinch?**
So that one gesture can give both a click and a drag. If you release quickly it
clicks; if you hold for 0.35 s it becomes a drag. Clicking on pinch start would make
every drag begin with an unwanted click. The cursor also freezes during the pinch,
because closing the fingers moves the fingertip and would make you miss small
targets.

**Q16. Why a separate camera thread?**
So the program always processes the newest frame. If processing ever falls behind,
a single-threaded loop would work through stale buffered frames and the lag would
grow. The thread keeps only the latest frame, and older ones are dropped.

**Q17. How did you make the code testable without a camera?**
The core modules are pure Python with no camera or GUI imports. Hands are built
synthetically, the engine receives its action backend by dependency injection (so
tests use a recording backend), and time is passed in as an argument so timing tests
run instantly and exactly. 164 unit tests run in under a second in CI.

**Q18. How fast is it, and where does the time go?**
About 10.5 ms per 640×480 frame on one core, around 95 FPS. MediaPipe takes 85–90%.
My own Python code (features, rules, stabiliser, engine) takes about 0.02 ms. So the
bottleneck is the neural network, not the Python.

**Q19. Why didn't more CPU cores help?**
For one hand at 640×480 the models are small, so splitting work across threads
gives little benefit and adds coordination overhead. The pipeline was as fast on one
core as on four. That means it does not need a powerful machine.

**Q20. What would you do with more time?**
Evaluate all ten gestures on real photos with HaGRIDv2; train a small MLP on its
landmarks and compare it with the rules; measure end-to-end latency with a webcam
(for example by filming a screen and the hand together with a high-speed camera);
add native volume and media backends for macOS and Linux; and add two-hand gestures.

**Q21. What are the privacy and safety considerations?**
No frame leaves the machine: after the one-time model download there is no network
use, and nothing is saved except the calibration box. For safety, `p` pauses all
actions, `q` quits, PyAutoGUI's corner fail-safe stays on and the cursor is kept off
the exact corners, and the mouse button is always released when the program exits.

**Q22. How do you know the model files are the right ones?**
The URLs are pinned to a model version and each file is checked against a SHA-256
hash before use; a mismatch stops the program. Downloads are written to a temporary
file and moved into place only after the check.

**Q23. How do you handle a wrong configuration?**
The config loader is strict: unknown keys, wrong types and out-of-range values stop
the program with a message naming the key, and bindings are checked against the
known gestures and actions. A test keeps the documented default config identical to
the code.

**Q24. What are the threats to validity of your evaluation?**
The dataset is small (258 test photos) and covers only three of the ten gestures;
the "other" class contains some real open palms; photos differ from video; speed was
measured on one CPU; and there was no live webcam test. I state these in the
evaluation document.

**Q25. If a user says "the cursor shakes", what do you change?**
Lower `min_cutoff` in the One Euro filter (more smoothing at rest). If they then say
it lags on fast moves, raise `beta`. If gestures flicker rather than the cursor,
raise `stable_frames`. If it is dark, add front lighting, since the robustness tests
show darkness reduces detection.

## 23. Glossary

| Term | Meaning |
|---|---|
| Landmark | One of the 21 estimated hand points (wrist, joints, tips) |
| MCP, PIP, DIP | Knuckle, middle joint and end joint of a finger |
| Normalised coordinates | Positions from 0 to 1 across the image, independent of its size |
| Invariance | A measure that does not change when the input is moved, rotated or scaled |
| Palm size | Wrist-to-middle-knuckle distance, used to make distances scale-free |
| Straightness | Knuckle-to-tip distance divided by the length along the finger |
| Reach | Wrist-to-tip distance divided by wrist-to-knuckle distance |
| Palm detector | MediaPipe's first model; finds palms in the whole image |
| VIDEO / IMAGE mode | Track between frames / treat every image independently |
| XNNPACK | Google's optimised CPU library for neural network layers |
| Debouncing | Ignoring a change until it has been stable for some time |
| Low-pass filter | Keeps slow changes, removes fast ones (noise) |
| One Euro filter | A low-pass filter whose smoothing adapts to speed |
| State machine | A system whose behaviour depends on its current state and the next input |
| Cooldown | Minimum time before the same action can fire again |
| Dependency injection | Passing a component (like the action backend) in from outside |
| Precision / recall / F1 | Correctness of predictions / coverage of true cases / their harmonic mean |
| Macro F1 | F1 averaged over classes, each counting equally |
| Confusion matrix | Table of true class against predicted class |
| Dev / test split | Data for tuning / data kept untouched for the final measurement |
| p50 / p95 | The time half / 95% of frames are faster than |
| CI | Continuous integration: automatic lint and tests on every change |

## 24. Sources and further reading

- Zhang et al., "MediaPipe Hands: On-device Real-time Hand Tracking", 2020.
  arXiv:2006.10214. The design of the palm detector and landmark model.
- MediaPipe Hand Landmarker guide:
  <https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker>
- MediaPipe Gesture Recognizer guide:
  <https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer>
- Sung et al., "On-device Real-time Hand Gesture Recognition", 2021.
  arXiv:2111.00038. Learned vs. heuristic gesture classification.
- Casiez, Roussel and Vogel, "1€ Filter: A Simple Speed-based Low-pass Filter for
  Noisy Input in Interactive Systems", CHI 2012. The cursor filter.
- HaGRIDv2 dataset and paper, arXiv:2412.01508 and
  <https://github.com/ai-forever/hagrid>. The dataset for the next evaluation step.
- This repository: [RESEARCH.md](RESEARCH.md), [HLD.md](HLD.md), [LLD.md](LLD.md),
  [EVALUATION.md](EVALUATION.md), [CONFIGURATION.md](CONFIGURATION.md).
