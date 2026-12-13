"""CPU latency and throughput benchmark for every stage of the pipeline.

Frames are 640 x 480 (the default camera size). Hand frames are built from the
labelled photos used by the accuracy evaluation: each photo is scaled to the frame
height and placed on a grey 640 x 480 canvas, then repeated for ``--hold`` frames
with a few pixels of jitter, the way a hand stays in view of a webcam. This
exercises MediaPipe's tracking path (palm detector skipped while the hand is
tracked). Frames without a hand use camera-like noise, which forces the palm
detector to run on every frame (the idle case).

Each core count runs in its own child process pinned with ``os.sched_setaffinity``
(Linux), so ``--cores 1 2 4`` shows how the pipeline behaves on smaller CPUs.

Usage::

    python -m gesture_controller.evaluation.benchmark --data-dir evaluation_data --cores 1 2 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

from gesture_controller.evaluation.metrics import percentile

FRAME_W, FRAME_H = 640, 480
WARMUP = 10


def _summary(samples_ms: list[float]) -> dict[str, float]:
    mean = statistics.fmean(samples_ms)
    return {
        "frames": len(samples_ms),
        "mean_ms": round(mean, 4),
        "p50_ms": round(percentile(samples_ms, 50), 4),
        "p95_ms": round(percentile(samples_ms, 95), 4),
        "max_ms": round(max(samples_ms), 3),
        "fps_mean": round(1000.0 / mean, 1) if mean > 0 else float("inf"),
    }


def _letterbox(bgr: Any) -> Any:
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    scale = min(FRAME_W / w, FRAME_H / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.full((FRAME_H, FRAME_W, 3), 114, dtype=np.uint8)
    x0, y0 = (FRAME_W - nw) // 2, (FRAME_H - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def hand_stream(paths: list[Path], hold: int, seed: int = 0) -> list[Any]:
    """BGR frames: each photo held for ``hold`` frames with small random shifts."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    frames = []
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise RuntimeError(f"cannot read {path}")
        base = _letterbox(bgr)
        for _ in range(hold):
            dx, dy = (int(v) for v in rng.integers(-4, 5, size=2))
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            frames.append(cv2.warpAffine(base, m, (FRAME_W, FRAME_H), borderValue=(114, 114, 114)))
    return frames


def empty_stream(n: int, seed: int = 1) -> list[Any]:
    """BGR frames with no hand: smooth background plus sensor-like noise."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    background = cv2.GaussianBlur(rng.integers(0, 255, (FRAME_H, FRAME_W, 3), dtype=np.uint8), (0, 0), 25)
    frames = []
    for _ in range(n):
        noise = rng.normal(0, 6, background.shape)
        frames.append(np.clip(background.astype(np.float32) + noise, 0, 255).astype(np.uint8))
    return frames


def _time_tracker(tracker: Any, rgb_frames: list[Any]) -> tuple[list[float], list[Any]]:
    times, results = [], []
    for i, rgb in enumerate(rgb_frames):
        t0 = time.perf_counter()
        result = tracker.process(rgb, i * 33)
        times.append((time.perf_counter() - t0) * 1000)
        results.append(result)
    return times[WARMUP:], results


def _child(cores: list[int], paths: list[str], hold: int, model_dir: str, queue: Any) -> None:
    try:
        if cores and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(cores))
        queue.put(run_benchmarks([Path(p) for p in paths], hold, model_dir))
    except Exception as exc:  # report the failure to the parent instead of hanging
        queue.put({"error": repr(exc)})


def run_benchmarks(paths: list[Path], hold: int, model_dir: str = "") -> dict[str, Any]:
    import cv2

    from gesture_controller.actions import DryRunBackend
    from gesture_controller.config import AppConfig, ClassifierConfig, TrackingConfig
    from gesture_controller.cursor import CursorMapper, Region
    from gesture_controller.engine import ControlEngine
    from gesture_controller.features import extract_features
    from gesture_controller.gestures import RuleClassifier, classify_features
    from gesture_controller.overlay import draw_overlay
    from gesture_controller.smoothing import make_point_filter
    from gesture_controller.stabilizer import GestureStabilizer
    from gesture_controller.tracker import HandTracker, RecognizerTracker

    tracking = TrackingConfig(model_dir=model_dir)
    hands_bgr = hand_stream(paths, hold)
    empty_bgr = empty_stream(max(60, len(paths) * 4))
    hands_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in hands_bgr]
    empty_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in empty_bgr]
    out: dict[str, Any] = {"cpus_visible": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}

    # 1. Pre-processing: mirror + BGR->RGB, as in the main loop.
    times = []
    for frame in hands_bgr:
        t0 = time.perf_counter()
        cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        times.append((time.perf_counter() - t0) * 1000)
    out["preprocess"] = _summary(times[WARMUP:])

    # 2. Trackers.
    with HandTracker(tracking, mode="video") as tracker:
        times, results = _time_tracker(tracker, hands_rgb)
        out["landmarker_video_hand"] = _summary(times)
        out["landmarker_video_hand"]["hand_found_rate"] = round(
            sum(r.hand is not None for r in results) / len(results), 3
        )
    with HandTracker(tracking, mode="video") as tracker:
        times, _ = _time_tracker(tracker, empty_rgb)
        out["landmarker_video_no_hand"] = _summary(times)
    with HandTracker(tracking, mode="image") as tracker:
        # Every photo 5 times: in IMAGE mode each call runs the palm detector.
        times, _ = _time_tracker(tracker, hands_rgb[::hold] * 5)
        out["landmarker_image_hand"] = _summary(times) if times else None
    with RecognizerTracker(tracking, mode="video") as tracker:
        times, _ = _time_tracker(tracker, hands_rgb)
        out["recognizer_video_hand"] = _summary(times)

    hands = [r.hand for r in results if r.hand is not None]
    if not hands:
        raise RuntimeError("no hand found in the benchmark frames")

    # 3. Classifier (pure Python), repeated for a stable estimate.
    cfg = ClassifierConfig()
    times = []
    for _ in range(20):
        for hand in hands:
            t0 = time.perf_counter()
            classify_features(extract_features(hand, cfg), cfg)
            times.append((time.perf_counter() - t0) * 1000)
    out["classifier_rules"] = _summary(times)

    # 4. Stabiliser + control engine with a dry-run backend (no OS calls).
    app = AppConfig()
    engine = ControlEngine(
        DryRunBackend(),
        CursorMapper(Region(0.15, 0.15, 0.85, 0.85), (1920, 1080)),
        make_point_filter(app.cursor),
        app.bindings,
        app.actions,
        app.scroll,
    )
    stabilizer = GestureStabilizer(app.stabilizer.stable_frames)
    rules = RuleClassifier(cfg)
    gestures = [rules.classify(h) for h in hands]
    times = []
    t = 0.0
    for _ in range(20):
        for hand, gesture in zip(hands, gestures, strict=True):
            t += 1 / 30
            t0 = time.perf_counter()
            engine.update(stabilizer.update(gesture, True), hand, t)
            times.append((time.perf_counter() - t0) * 1000)
    out["stabiliser_engine"] = _summary(times)

    # 5. Overlay drawing.
    times = []
    region = Region(0.15, 0.15, 0.85, 0.85)
    for frame, result in zip(hands_bgr, results, strict=True):
        canvas = frame.copy()
        t0 = time.perf_counter()
        draw_overlay(canvas, result.hand, gestures[0], "move_cursor", "", 30.0, region)
        times.append((time.perf_counter() - t0) * 1000)
    out["overlay"] = _summary(times[WARMUP:])

    # 6. Whole pipeline per frame (everything except camera capture and imshow).
    with HandTracker(tracking, mode="video") as tracker:
        classifier = RuleClassifier(cfg)
        stabilizer = GestureStabilizer(app.stabilizer.stable_frames)
        times = []
        for i, frame in enumerate(hands_bgr):
            t0 = time.perf_counter()
            mirrored = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
            result = tracker.process(rgb, i * 33)
            gesture = stabilizer.update(classifier.classify(result.hand), result.hand is not None)
            engine.update(gesture, result.hand, i / 30)
            draw_overlay(mirrored, result.hand, gesture, "", "", 30.0, region)
            times.append((time.perf_counter() - t0) * 1000)
        out["pipeline_hand"] = _summary(times[WARMUP:])
    return out


def _ms(value: float) -> str:
    return f"{value:.3f}" if value < 0.1 else f"{value:.2f}"


def markdown(report: dict[str, Any]) -> str:
    rows = [
        ("preprocess", "Mirror + BGR→RGB"),
        ("landmarker_video_hand", "Hand Landmarker, VIDEO, hand in view (tracking)"),
        ("landmarker_video_no_hand", "Hand Landmarker, VIDEO, no hand (detector every frame)"),
        ("landmarker_image_hand", "Hand Landmarker, IMAGE (detector + landmarks)"),
        ("recognizer_video_hand", "Gesture Recognizer, VIDEO, hand in view"),
        ("classifier_rules", "Geometry classifier"),
        ("stabiliser_engine", "Stabiliser + control engine (dry run)"),
        ("overlay", "Overlay drawing"),
        ("pipeline_hand", "**Whole pipeline per frame**"),
    ]
    cores = sorted(report["runs"], key=int)
    lines = [
        "| Stage | " + " | ".join(f"{c} core{'s' if c != '1' else ''} mean / p95 ms" for c in cores) + " |",
        "|---|" + "---:|" * len(cores),
    ]
    for key, title in rows:
        cells = []
        for c in cores:
            s = report["runs"][c].get(key)
            cells.append(f"{_ms(s['mean_ms'])} / {_ms(s['p95_ms'])}" if s else "n/a")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    fps = [f"{report['runs'][c]['pipeline_hand']['fps_mean']:.0f}" for c in cores]
    lines.append("| Pipeline throughput (FPS, mean) | " + " | ".join(fps) + " |")
    found = [f"{report['runs'][c]['landmarker_video_hand']['hand_found_rate']:.0%}" for c in cores]
    lines.append("| Frames with a hand found (VIDEO) | " + " | ".join(found) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from gesture_controller.evaluation.datasets import DATASETS, load_samples

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="rps_sample", choices=sorted(DATASETS))
    parser.add_argument("--data-dir", default="evaluation_data", type=Path)
    parser.add_argument("--images", type=int, default=12, help="photos used (3 per class)")
    parser.add_argument("--hold", type=int, default=30, help="frames each photo stays in view")
    parser.add_argument("--cores", type=int, nargs="+", default=[os.cpu_count() or 1])
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--out", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args(argv)

    spec = DATASETS[args.dataset]
    data_root = args.data_dir / args.dataset / spec.subdir
    if not data_root.is_dir():
        parser.error(f"{data_root} not found; run the accuracy evaluation with --download first")
    samples = load_samples(data_root, spec.classes, "test")
    per_class = max(1, args.images // len(set(spec.classes.values())))
    picked: list[str] = []
    for label in sorted(set(spec.classes.values())):
        picked += [str(s.path) for s in samples if s.label == label][:per_class]

    available = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    ctx = mp.get_context("spawn")
    report: dict[str, Any] = {
        "frame_size": [FRAME_W, FRAME_H],
        "photos": len(picked),
        "hold_frames": args.hold,
        "warmup_frames_dropped": WARMUP,
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "mediapipe": _version("mediapipe"),
        "opencv": _version("cv2"),
        "runs": {},
    }
    for n in args.cores:
        cores = available[:n] if available else []
        queue = ctx.Queue()
        proc = ctx.Process(target=_child, args=(cores, picked, args.hold, args.model_dir, queue))
        proc.start()
        result = queue.get()
        proc.join()
        if "error" in result:
            raise SystemExit(f"benchmark failed on {n} core(s): {result['error']}")
        report["runs"][str(n)] = result
        pipe = result["pipeline_hand"]
        print(f"{n} core(s): pipeline {pipe['mean_ms']:.1f} ms mean, {pipe['fps_mean']:.0f} FPS")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    header = (
        f"CPU: {report['cpu']} ({report['logical_cpus']} logical CPUs), Python {report['python']}, "
        f"MediaPipe {report['mediapipe']}, OpenCV {report['opencv']}. Frames {FRAME_W}x{FRAME_H}, "
        f"{len(picked)} photos x {args.hold} frames, first {WARMUP} frames dropped.\n\n"
    )
    (args.out / "benchmark.md").write_text(header + markdown(report))
    print(f"wrote {args.out / 'benchmark.md'}")
    return 0


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _version(module: str) -> str:
    try:
        return str(__import__(module).__version__)
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
