"""Accuracy and robustness evaluation on a labelled image dataset.

Runs every image (and optional degraded copies) through:

* ``rules``      Hand Landmarker + geometry rules (the default backend)
* ``mediapipe``  Gesture Recognizer + geometric pinch/three/rock (the optional backend)
* ``canned``     Gesture Recognizer labels only, no geometry (Google's model as-is)

Usage::

    python -m gesture_controller.evaluation.accuracy --download --split test
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from gesture_controller.config import ClassifierConfig, TrackingConfig, config_from_dict
from gesture_controller.evaluation.augment import CONDITIONS
from gesture_controller.evaluation.datasets import DATASETS, download_dataset, load_samples
from gesture_controller.evaluation.metrics import (
    classification_report,
    markdown_confusion,
    markdown_scores,
)
from gesture_controller.gestures import RecognizerClassifier, RuleClassifier, recognizer_to_gesture

BACKENDS = ("rules", "mediapipe", "canned")


def to_eval_label(gesture: str, positives: set[str]) -> str:
    return gesture if gesture in positives else "other"


def evaluate(
    data_root: Path,
    dataset: str,
    split: str,
    conditions: list[str],
    classifier_cfg: ClassifierConfig,
    tracking_cfg: TrackingConfig,
) -> dict:
    import cv2

    from gesture_controller.tracker import HandTracker, RecognizerTracker

    spec = DATASETS[dataset]
    samples = load_samples(data_root, spec.classes, split)
    labels = sorted(set(spec.classes.values()))
    positives = {lab for lab in labels if lab != "other"}
    rules, hybrid = RuleClassifier(classifier_cfg), RecognizerClassifier(classifier_cfg)

    results: dict = {
        "dataset": dataset,
        "split": split,
        "images": len(samples),
        "class_counts": dict(Counter(s.label for s in samples)),
        "classifier_config": asdict(classifier_cfg),
        "tracking_config": asdict(tracking_cfg),
        "conditions": {},
    }
    with HandTracker(tracking_cfg, mode="image") as landmarker, RecognizerTracker(tracking_cfg, mode="image") as recog:
        for condition in conditions:
            transform = CONDITIONS[condition]
            y_true: list[str] = []
            preds: dict[str, list[str]] = defaultdict(list)
            raw_other: dict[str, Counter] = defaultdict(Counter)
            detected = {"landmarker": 0, "recognizer": 0}
            errors: list[dict] = []
            ms: dict[str, float] = defaultdict(float)
            for sample in samples:
                bgr = cv2.imread(str(sample.path))
                if bgr is None:
                    raise RuntimeError(f"cannot read {sample.path}")
                if transform is not None:
                    bgr = transform(bgr)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                t0 = time.perf_counter()
                lm = landmarker.process(rgb)
                t1 = time.perf_counter()
                rg = recog.process(rgb)
                t2 = time.perf_counter()
                ms["landmarker"] += (t1 - t0) * 1000
                ms["recognizer"] += (t2 - t1) * 1000
                detected["landmarker"] += lm.hand is not None
                detected["recognizer"] += rg.hand is not None

                raw = {
                    "rules": rules.classify(lm.hand).value,
                    "mediapipe": hybrid.classify(rg.hand, rg.recognizer_label).value,
                    "canned": (
                        recognizer_to_gesture(*rg.recognizer_label, classifier_cfg.min_recognizer_score).value
                        if rg.recognizer_label
                        else "none"
                    ),
                }
                y_true.append(sample.label)
                for backend in BACKENDS:
                    pred = to_eval_label(raw[backend], positives)
                    preds[backend].append(pred)
                    if sample.label == "other":
                        raw_other[backend][raw[backend]] += 1
                    if pred != sample.label:
                        errors.append(
                            {
                                "backend": backend,
                                "file": f"{sample.path.parent.name}/{sample.path.name}",
                                "true": sample.label,
                                "predicted": raw[backend],
                                "hand_found": (lm if backend == "rules" else rg).hand is not None,
                            }
                        )

            n = len(samples)
            cond: dict = {
                "hand_detection_rate": {k: v / n for k, v in detected.items()},
                "mean_ms_per_image": {k: v / n for k, v in ms.items()},
                "backends": {},
                "errors": errors,
            }
            for backend in BACKENDS:
                report = classification_report(y_true, preds[backend], labels, macro_labels=sorted(positives))
                cond["backends"][backend] = {
                    "accuracy": report.accuracy,
                    "macro_f1_gestures": report.macro_f1,
                    "per_class": {k: asdict(v) for k, v in report.per_class.items()},
                    "confusion": {
                        "rows": report.labels,
                        "cols": report.predicted_labels,
                        "matrix": report.matrix,
                    },
                    "markdown_scores": markdown_scores(report),
                    "markdown_confusion": markdown_confusion(report),
                    "other_class_raw_predictions": dict(raw_other[backend]),
                }
            results["conditions"][condition] = cond
            summary = ", ".join(
                f"{b} acc {cond['backends'][b]['accuracy']:.3f} / F1 {cond['backends'][b]['macro_f1_gestures']:.3f}"
                for b in BACKENDS
            )
            print(f"[{condition}] n={n} detect={cond['hand_detection_rate']} {summary}", flush=True)
    return results


def write_markdown(results: dict, path: Path) -> None:
    lines = [
        f"# Accuracy results: {results['dataset']} ({results['split']} split, {results['images']} images)",
        "",
        "Generated by `python -m gesture_controller.evaluation.accuracy`.",
        "",
        "## Summary by condition",
        "",
        "| Condition | Hand found (landmarker) | rules acc | rules F1 | mediapipe acc | mediapipe F1 "
        "| canned acc | canned F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cond in results["conditions"].items():
        b = cond["backends"]
        lines.append(
            f"| {name} | {cond['hand_detection_rate']['landmarker']:.3f} "
            + " ".join(
                f"| {b[k]['accuracy']:.3f} | {b[k]['macro_f1_gestures']:.3f}" for k in ("rules", "mediapipe", "canned")
            )
            + " |"
        )
    original = results["conditions"].get("original")
    if original:
        for backend, data in original["backends"].items():
            lines += [
                "",
                f"## `{backend}` on original images",
                "",
                data["markdown_scores"],
                "",
                data["markdown_confusion"],
                "",
                f"Raw predictions on `other` images: {data['other_class_raw_predictions']}",
            ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="rps_sample", choices=sorted(DATASETS))
    p.add_argument("--data-dir", default="evaluation_data", help="where datasets are stored")
    p.add_argument("--download", action="store_true", help="download the dataset if missing")
    p.add_argument("--split", default="test", choices=("dev", "test", "all"))
    p.add_argument("--conditions", default="all", help="comma list or 'all' (" + ", ".join(CONDITIONS) + ")")
    p.add_argument("--config", help="TOML config whose [classifier]/[tracking] values to evaluate")
    p.add_argument("--out", default="evaluation/results", help="output folder for JSON and Markdown")
    args = p.parse_args(argv)

    spec = DATASETS[args.dataset]
    root = Path(args.data_dir)
    data_root = download_dataset(args.dataset, root) if args.download else root / args.dataset / spec.subdir
    if not data_root.is_dir():
        p.error(f"{data_root} not found; add --download")
    conditions = list(CONDITIONS) if args.conditions == "all" else args.conditions.split(",")
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        p.error(f"unknown conditions: {', '.join(sorted(unknown))}")

    cfg = config_from_dict({})
    if args.config:
        from gesture_controller.config import load_config

        cfg = load_config(args.config)
    results = evaluate(data_root, args.dataset, args.split, conditions, cfg.classifier, cfg.tracking)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"accuracy_{args.dataset}_{args.split}"
    (out / f"{stem}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_markdown(results, out / f"{stem}.md")
    print(f"wrote {out / stem}.json and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
