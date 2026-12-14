import pytest

from gesture_controller.evaluation.metrics import (
    classification_report,
    markdown_confusion,
    markdown_scores,
    percentile,
)


def test_report_matches_hand_computed_values():
    y_true = ["a", "a", "a", "b", "b", "c"]
    y_pred = ["a", "a", "b", "b", "x", "c"]
    r = classification_report(y_true, y_pred, labels=["a", "b", "c"])
    assert r.predicted_labels == ("a", "b", "c", "x")
    assert r.matrix == ((2, 1, 0, 0), (0, 1, 0, 1), (0, 0, 1, 0))
    assert r.per_class["a"].precision == 1.0
    assert r.per_class["a"].recall == pytest.approx(2 / 3)
    assert r.per_class["b"].precision == pytest.approx(0.5)
    assert r.per_class["b"].f1 == pytest.approx(0.5)
    assert r.accuracy == pytest.approx(4 / 6)
    assert r.macro_f1 == pytest.approx((0.8 + 0.5 + 1.0) / 3)


def test_macro_subset_and_zero_division():
    r = classification_report(["a", "b"], ["b", "b"], macro_labels=["a"])
    assert r.per_class["a"].f1 == 0.0
    assert r.macro_f1 == 0.0


def test_length_mismatch():
    with pytest.raises(ValueError):
        classification_report(["a"], [])


def test_markdown_tables():
    r = classification_report(["a", "b"], ["a", "c"])
    assert "| a | 1.000 |" in markdown_scores(r)
    assert "| **b** | 0 | 0 | 1 |" in markdown_confusion(r)


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    with pytest.raises(ValueError):
        percentile([], 50)
