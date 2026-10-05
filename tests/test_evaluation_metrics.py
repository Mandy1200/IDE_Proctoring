from __future__ import annotations

import pytest

from proctor.evaluation.metrics import (
    BinaryConfusion,
    multiclass_confusion_matrix,
    overall_accuracy,
    per_class_accuracy,
)


def test_binary_confusion_basic_counts() -> None:
    confusion = BinaryConfusion()
    confusion.add(predicted_positive=True, actual_positive=True)  # TP
    confusion.add(predicted_positive=True, actual_positive=False)  # FP
    confusion.add(predicted_positive=False, actual_positive=True)  # FN
    confusion.add(predicted_positive=False, actual_positive=False)  # TN

    assert confusion.true_positive == 1
    assert confusion.false_positive == 1
    assert confusion.false_negative == 1
    assert confusion.true_negative == 1
    assert confusion.precision == pytest.approx(0.5)
    assert confusion.recall == pytest.approx(0.5)
    assert confusion.accuracy == pytest.approx(0.5)
    assert confusion.total == 4


def test_binary_confusion_empty_returns_none_rates() -> None:
    confusion = BinaryConfusion()
    assert confusion.precision is None
    assert confusion.recall is None
    assert confusion.accuracy is None


def test_binary_confusion_no_positives_predicted() -> None:
    confusion = BinaryConfusion()
    confusion.add(predicted_positive=False, actual_positive=True)
    confusion.add(predicted_positive=False, actual_positive=False)
    assert confusion.precision is None  # no predicted positives at all
    assert confusion.recall == pytest.approx(0.0)


def test_multiclass_confusion_matrix_and_accuracy() -> None:
    pairs = [
        ("UP", "UP"),
        ("UP", "SCREEN"),
        ("DOWN", "DOWN"),
        ("DOWN", "DOWN"),
        ("LEFT", "RIGHT"),
    ]
    matrix = multiclass_confusion_matrix(pairs)

    assert matrix["UP"]["UP"] == 1
    assert matrix["UP"]["SCREEN"] == 1
    assert matrix["DOWN"]["DOWN"] == 2
    assert matrix["LEFT"]["RIGHT"] == 1

    per_class = per_class_accuracy(matrix)
    assert per_class["UP"] == pytest.approx(0.5)
    assert per_class["DOWN"] == pytest.approx(1.0)
    assert per_class["LEFT"] == pytest.approx(0.0)

    assert overall_accuracy(matrix) == pytest.approx(3 / 5)


def test_overall_accuracy_empty_matrix() -> None:
    assert overall_accuracy({}) == 0.0
