# Evaluation

This document reports how well the controller recognises gestures and how fast it
runs on a CPU, how those numbers were produced, and what they do and do not show.
Every number here comes from the scripts in `src/gesture_controller/evaluation/`
and the result files in [`evaluation/results/`](../evaluation/results/). Run them
again on your own machine with the commands in [Reproducing](#7-reproducing).

## 1. Questions the evaluation answers

| Question | Measured by | Result in short |
|---|---|---|
| Does the default classifier recognise real hands in real photos? | Precision, recall, F1 and a confusion matrix per gesture on a held-out test split | 86.8% accuracy, macro F1 0.909 on 258 test photos |
| Is the chosen method better than the obvious alternative (Google's Gesture Recognizer used as-is)? | The same metrics for both backends on the same images | Rules 86.8% vs. recognizer 31.8% on this data |
| Does it cope with mirrored, rotated, dark, blurred, small and noisy images? | The same test split with eight image conditions | Robust to all but very dark images and heavy sensor noise |
| Is it fast enough on a CPU? | Per-stage latency at 640×480 on 1, 2 and 4 CPU cores | About 10–11 ms per frame, ~90–96 FPS, even on one core |
| Do the control rules (clicks, drags, scrolling, cooldowns) behave correctly? | 157 unit tests with synthetic hands and simulated time | All pass, no camera needed |

## 2. Dataset

**MediaPipe Model Maker rock-paper-scissors sample**, published by Google for
training custom gesture recognisers:
`https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/rps_data_sample.zip`
(SHA-256 `869156b6…7a3afd6`, checked on download).

- 500 real photos of hands, 125 per class: `rock`, `paper`, `scissors`, `none`.
  The photos differ in background, lighting, skin tone, hand size, distance and
  angle. Many are close-ups with the hand seen from the side.
- **Label mapping:** `rock` → `fist`, `paper` → `open_palm`, `scissors` →
  `victory`, `none` → `other`. The `none` folder holds a mix of other hand poses
  (some pointing, some three fingers, some half-closed), so any prediction outside
  {fist, open_palm, victory} counts as correct for those photos.
- **Licence:** the archive states no licence. It is downloaded at run time for
  evaluation only and is **not** committed to this repository (`evaluation_data/`
  is in `.gitignore`).

**Why this dataset.** The first choice was HaGRIDv2 (1 million images, 33
gestures, CC BY-SA 4.0), because it covers far more of this project's gestures.
Its download hosts (Hugging Face and the authors' own storage) were blocked from
the environment the evaluation ran in, so it could not be used. Section 6 explains
what that leaves untested, and [RESEARCH.md](RESEARCH.md) explains how HaGRID
would be used.

### 2.1 Dev/test split

The images are split deterministically by file name: the first byte of
`sha1("<class folder>/<file name>")` decides, even → **dev**, odd → **test**.
That gives 242 dev images and 258 test images, roughly half of each class, and
the same split on every machine.

All threshold tuning used the **dev** split only. The **test** split was run once,
at the end, with the final defaults. This matters: thresholds tuned on the same
images they are scored on would overstate the accuracy.

## 3. Metrics, and how to read them

For each gesture *g*:

- **Precision** = of the photos the classifier called *g*, the share that really
  were *g*. Low precision means false alarms: for a controller, an action you
  did not ask for.
- **Recall** = of the photos that really were *g*, the share the classifier
  called *g*. Low recall means the gesture is missed and you have to repeat it.
- **F1** = the harmonic mean of the two, 2·P·R / (P + R). It is high only when
  both are high.
- **Macro F1** = the plain average of F1 over the three real gestures (fist,
  open palm, victory). Each gesture counts equally whatever its number of photos.
  `other` is left out of the average because it is a catch-all, not a gesture.
- **Accuracy** = correct photos / all photos, over all four classes.
- **Confusion matrix**: rows are the true class, columns the prediction. The
  diagonal is correct; every other cell shows which mistake happened and how often.
- **Hand found** = the share of photos where MediaPipe found a hand at all. When no
  hand is found the classifier outputs `none`, which counts as `other`.

## 4. Accuracy results

Full tables, including both alternative backends and every image condition, are in
[`evaluation/results/accuracy_rps_sample_test.md`](../evaluation/results/accuracy_rps_sample_test.md).

### 4.1 Default `rules` backend, test split (258 photos)

| Class | Precision | Recall | F1 | Photos |
|---|---:|---:|---:|---:|
| fist | 0.920 | 0.793 | 0.852 | 58 |
| open_palm | 0.841 | 1.000 | 0.914 | 74 |
| victory | 0.969 | 0.955 | 0.962 | 66 |
| other | 0.745 | 0.683 | 0.713 | 60 |
| **accuracy** | | | **0.868** | 258 |
| **macro F1** (3 gestures) | | | **0.909** | |

| true \ predicted | fist | open_palm | other | victory |
|---|---:|---:|---:|---:|
| **fist** | 46 | 0 | 12 | 0 |
| **open_palm** | 0 | 74 | 0 | 0 |
| **other** | 4 | 13 | 41 | 2 |
| **victory** | 0 | 1 | 2 | 63 |

**What the errors are.**

- **11 of the 12 missed fists are photos where MediaPipe found no hand.** A closed
  fist seen side-on has no visible fingers, and the palm detector misses it. When
  a hand *is* found, 46 of 47 fists are classified correctly. On a webcam this is
  less of a problem than in single photos, because the hand is usually found while
  it is still open and then tracked as it closes.
- **13 `other` photos were called `open_palm`.** Looking at them, many show a hand
  with all fingers spread at an angle, which really is an open palm; the `none`
  folder is not a clean "no gesture" class. Open palm is bound to *no action* by
  default, so these mistakes do nothing in practice.
- Counting only photos where a hand was found (246), the rules classify **90.7%**
  correctly. Hand detection, not classification, is the main source of error.
- Dev split, same defaults: 88.0% accuracy, macro F1 0.918, so the test result
  (86.8%) is close to the tuning result. The thresholds did not over-fit.

### 4.2 Comparison with Google's Gesture Recognizer

| Backend | What it is | Accuracy | Macro F1 |
|---|---|---:|---:|
| **rules** (default) | Hand Landmarker + this project's geometry rules | **0.868** | **0.909** |
| mediapipe | Gesture Recognizer labels, with geometry for pinch, three and rock | 0.318 | 0.190 |
| canned | Gesture Recognizer labels only | 0.318 | 0.190 |

The recognizer found a hand in exactly the same photos as the landmarker (95.3%),
so the difference is in classification. On these mostly side-on close-ups it
answers `None` for most fists, palms and victory signs (for example "paper" photos
with `None` at score 0.75), so recall is 3–18% while precision is 100%. Google's
model was trained on front-facing hands; this dataset is not that. It is still
offered as a backend (`--backend mediapipe`) because on a front-facing webcam it
may do much better, and it needs no thresholds. This result is the evidence
behind making the rules the default.

### 4.3 Robustness: the same test photos under eight conditions

| Condition | What was done | Hand found | Rules accuracy | Rules macro F1 |
|---|---|---:|---:|---:|
| original | none | 0.953 | 0.868 | 0.909 |
| mirrored | flipped left-right (the other hand) | 0.953 | 0.853 | 0.899 |
| rotated +30° | rotated 30° clockwise | 0.961 | 0.864 | 0.910 |
| rotated −30° | rotated 30° anticlockwise | 0.926 | 0.845 | 0.889 |
| dark 40% | brightness × 0.4 | 0.822 | 0.787 | 0.820 |
| blur 9 px | Gaussian blur, 9×9 kernel | 0.942 | 0.864 | 0.904 |
| low resolution | shrunk to 96 px wide, then scaled back | 0.938 | 0.853 | 0.897 |
| noise σ=20 | strong Gaussian noise per pixel | 0.043 | 0.256 | 0.059 |

- Left vs. right hand, tilt, blur and low resolution change accuracy by at most
  2.3 points. That is expected: the rules use ratios of distances, which do not
  change with rotation, scale or which hand it is.
- **Dark rooms hurt detection.** At 40% brightness, 13% fewer hands are found and
  accuracy drops 8 points. Light the hand from the front.
- **Heavy noise breaks detection almost completely** (4% of hands found). σ=20 is
  far noisier than a normal webcam in normal light, but a cheap webcam in a very
  dark room can get close, which is the same advice: add light.

### 4.4 How the thresholds were chosen (dev split only)

The first version decided "finger extended" from straightness alone. On the dev
photos that gave 78.1% accuracy, with fists often called pinches or thumbs up.
Measuring the features on dev showed why: the curled fingers of a real fist have
straightness 0.5–0.8, overlapping open fingers. Reach (wrist-to-tip ÷
wrist-to-knuckle) separates them cleanly: open fingers 1.69–1.86 at the 10th
percentile, curled fingers 1.0–1.22 at the 90th. Adding reach, and measuring the
thumb from the index middle joint, raised dev accuracy to 88.0%.

A one-at-a-time sweep around the defaults shows the result is not sensitive to the
exact values (dev accuracy):

| Parameter (default) | lower value → acc | default | higher value → acc |
|---|---|---:|---|
| reach_threshold (1.40) | 1.30 → 0.868 | 0.880 | 1.50 → 0.880 |
| thumb_out_ratio (0.70) | 0.60 → 0.876 | 0.880 | 0.80 → 0.880 |
| pinch_min_reach (1.25) | 1.15 → 0.872 | 0.880 | 1.35 → 0.884 |
| extend_threshold (0.80) | 0.70 → 0.860 | 0.880 | 0.90 → 0.872 |
| pinch_threshold (0.30) | 0.25 → 0.876 | 0.880 | — |

The defaults sit on a flat plateau, which is what you want: small differences
between people's hands should not tip the result.

## 5. CPU speed

Measured with `python -m gesture_controller.evaluation.benchmark`. Full numbers:
[`evaluation/results/benchmark.md`](../evaluation/results/benchmark.md).

**Setup.** Intel Xeon @ 2.10 GHz cloud VM (4 logical CPUs, no GPU), Python 3.13,
MediaPipe 1.4.0, OpenCV 5.1. Frames are 640×480, built from 12 test photos placed
on a 640×480 canvas and each held for 30 frames with ±4 px jitter, as a hand
stays in front of a webcam. Each core count runs in a separate process pinned to
that many cores. The first 10 frames are dropped as warm-up.

| Stage | 1 core, mean / p95 ms | 2 cores | 4 cores |
|---|---:|---:|---:|
| Mirror + BGR→RGB | 0.19 / 0.23 | 0.18 / 0.21 | 0.17 / 0.20 |
| Hand Landmarker, VIDEO mode, hand in view | 8.71 / 9.40 | 10.46 / 13.18 | 11.77 / 15.41 |
| Hand Landmarker, VIDEO mode, no hand (detector every frame) | 10.16 / 11.15 | 11.16 / 12.76 | 13.38 / 16.99 |
| Hand Landmarker, IMAGE mode (detector + landmarks every call) | 20.16 / 23.00 | 23.27 / 29.45 | 23.39 / 27.81 |
| Gesture Recognizer, VIDEO mode, hand in view | 8.88 / 10.70 | 10.77 / 13.60 | 10.89 / 13.85 |
| Geometry classifier | 0.022 / 0.030 | 0.024 / 0.036 | 0.023 / 0.032 |
| Stabiliser + control engine | 0.001 / 0.004 | 0.001 / 0.004 | 0.001 / 0.004 |
| Overlay drawing | 0.42 / 0.60 | 0.35 / 0.50 | 0.36 / 0.51 |
| **Whole pipeline per frame** | **10.44 / 13.54** | **11.39 / 13.74** | **10.60 / 12.23** |
| Pipeline throughput | 96 FPS | 88 FPS | 94 FPS |

**What this means.**

- The whole pipeline needs about 10–11 ms per frame, so it can process ~90 frames
  per second. A webcam delivers 30 FPS (33 ms per frame), so the processing uses
  about a third of each frame's time budget, **even on a single core**. The
  requirement was ≥30 FPS; there is about 3× headroom for slower laptop CPUs.
- **MediaPipe is 85–90% of the cost.** Everything this project wrote (classifier,
  stabiliser, engine) takes about 0.02 ms together. Optimising the Python code
  would change nothing; a faster tracker model would.
- **VIDEO mode matters.** Running the full detector on every frame (IMAGE mode)
  costs about twice as much (20 ms) as tracking (9–11 ms). The app uses VIDEO mode.
- **More cores did not make it faster.** For one hand at 640×480 the models are too
  small to gain from extra threads on this VM; the 1-core run was as fast as the
  4-core run. This is good news for ordinary laptops: the controller does not need
  many cores and leaves the rest free for other programs.
- p95 (the slowest 5% of frames) stays under 17 ms in every case, so there are no
  long stalls.

These are numbers from one cloud CPU. A 2020-or-newer laptop CPU is usually as fast
or faster per core; an old dual-core laptop may be 1.5–2× slower and would still be
above 30 FPS. Run the benchmark on your own machine to know for sure.

## 6. What this evaluation cannot show

Be clear about these limits, for example in a viva or a client conversation.

1. **No live webcam was available** in the environment where the evaluation ran.
   So these were **not** measured:
   - camera capture latency and the full camera-to-cursor delay;
   - how the stabiliser and the One Euro filter feel in real use (jitter, lag);
   - real gesture sequences over time: a pinch held then released, a drag, a
     scroll, false triggers while moving between gestures;
   - performance with real motion blur, real backgrounds and real lighting
     changes over time.
   The control logic for all of these is covered by unit tests with simulated time
   (section 1), but those tests check the rules, not how it feels. A short manual
   test plan for a webcam is in the README ("Demo").
2. **Only 3 of the 10 gestures have labelled real photos** (fist, open palm,
   victory). Pinch, middle pinch, point, three, rock, thumbs up and thumbs down are
   tested only with synthetic hands in the unit tests. HaGRIDv2 has real photos for
   most of them (`like`, `dislike`, `one`, `three`, `rock`, `ok`) and is the next
   step when its download is reachable.
3. **The `other` class is noisy.** Some of its photos are open palms, which lowers
   precision for open palm and accuracy for other in ways that are not real
   mistakes.
4. **Photos are not video frames.** Single photos are a worse case for detection
   (no tracking from the previous frame). Webcam detection rates should be higher.
5. **One CPU model.** Speed was measured on one cloud VM.

## 7. Reproducing

```bash
pip install -e ".[dev]"

# Accuracy: downloads the dataset (about 12 MB) into evaluation_data/ on first run
python -m gesture_controller.evaluation.accuracy --download --split test --conditions all
python -m gesture_controller.evaluation.accuracy --split dev --conditions original

# Speed on 1, 2 and 4 cores (Linux; on other systems use --cores with one value)
python -m gesture_controller.evaluation.benchmark --cores 1 2 4
```

Results are written to `evaluation/results/` as Markdown (for reading) and JSON
(for comparing runs). The MediaPipe model files are downloaded once to
`~/.cache/gesture-controller/models` and checked against their SHA-256.
