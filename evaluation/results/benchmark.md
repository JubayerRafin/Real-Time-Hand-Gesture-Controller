CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs), Python 3.13.18, MediaPipe 1.4.0, OpenCV 5.1.0. Frames 640x480, 12 photos x 30 frames, first 10 frames dropped.

| Stage | 1 core mean / p95 ms | 2 cores mean / p95 ms | 4 cores mean / p95 ms |
|---|---:|---:|---:|
| Mirror + BGR→RGB | 0.19 / 0.23 | 0.18 / 0.21 | 0.17 / 0.20 |
| Hand Landmarker, VIDEO, hand in view (tracking) | 8.71 / 9.40 | 10.46 / 13.18 | 11.77 / 15.41 |
| Hand Landmarker, VIDEO, no hand (detector every frame) | 10.16 / 11.15 | 11.16 / 12.76 | 13.38 / 16.99 |
| Hand Landmarker, IMAGE (detector + landmarks) | 20.16 / 23.00 | 23.27 / 29.45 | 23.39 / 27.81 |
| Gesture Recognizer, VIDEO, hand in view | 8.88 / 10.70 | 10.77 / 13.60 | 10.89 / 13.85 |
| Geometry classifier | 0.022 / 0.030 | 0.024 / 0.036 | 0.023 / 0.032 |
| Stabiliser + control engine (dry run) | 0.001 / 0.004 | 0.001 / 0.004 | 0.001 / 0.004 |
| Overlay drawing | 0.42 / 0.60 | 0.35 / 0.50 | 0.36 / 0.51 |
| **Whole pipeline per frame** | 10.44 / 13.54 | 11.39 / 13.74 | 10.60 / 12.23 |
| Pipeline throughput (FPS, mean) | 96 | 88 | 94 |
| Frames with a hand found (VIDEO) | 100% | 100% | 100% |
