"""Classification metrics without third-party dependencies."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassScores:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class Report:
    labels: tuple[str, ...]  # true-label order (rows)
    predicted_labels: tuple[str, ...]  # column order (may contain extra labels)
    matrix: tuple[tuple[int, ...], ...]  # rows = true, cols = predicted
    per_class: dict[str, ClassScores]
    accuracy: float
    macro_f1: float
    total: int


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def classification_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
    macro_labels: Sequence[str] | None = None,
) -> Report:
    """Confusion matrix and per-class precision, recall and F1.

    ``labels`` fixes the row order; predicted labels that never occur as a true
    label are added as extra columns (they count as errors). ``macro_labels``
    selects which classes the macro F1 averages over (default: all rows).
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    rows = tuple(labels) if labels else tuple(sorted(set(y_true)))
    extra = sorted(set(y_pred) - set(rows))
    cols = rows + tuple(extra)
    counts = Counter(zip(y_true, y_pred, strict=True))
    matrix = tuple(tuple(counts[(t, p)] for p in cols) for t in rows)
    pred_totals = Counter(y_pred)
    true_totals = Counter(y_true)

    per_class: dict[str, ClassScores] = {}
    for label in rows:
        tp = counts[(label, label)]
        precision = _safe_div(tp, pred_totals[label])
        recall = _safe_div(tp, true_totals[label])
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class[label] = ClassScores(precision, recall, f1, true_totals[label])

    correct = sum(counts[(label, label)] for label in rows)
    macro = list(macro_labels) if macro_labels else list(rows)
    macro_f1 = _safe_div(sum(per_class[label].f1 for label in macro), len(macro))
    return Report(rows, cols, matrix, per_class, _safe_div(correct, len(y_true)), macro_f1, len(y_true))


def markdown_scores(report: Report) -> str:
    lines = ["| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for label in report.labels:
        s = report.per_class[label]
        lines.append(f"| {label} | {s.precision:.3f} | {s.recall:.3f} | {s.f1:.3f} | {s.support} |")
    lines.append(f"| **accuracy** | | | {report.accuracy:.3f} | {report.total} |")
    lines.append(f"| **macro F1** | | | {report.macro_f1:.3f} | |")
    return "\n".join(lines)


def markdown_confusion(report: Report) -> str:
    header = "| true \\ predicted | " + " | ".join(report.predicted_labels) + " |"
    sep = "|---|" + "---:|" * len(report.predicted_labels)
    rows = [
        f"| **{t}** | " + " | ".join(str(v) for v in row) + " |"
        for t, row in zip(report.labels, report.matrix, strict=True)
    ]
    return "\n".join([header, sep, *rows])


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
