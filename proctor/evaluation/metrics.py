"""Pure precision/recall/confusion-matrix helpers for the evaluation
harnesses (evaluate_gaze.py, evaluate_identity.py, evaluate_temporal_engine.py).

These compute metrics FROM ground-truth labels a human actually
provided — they never invent, assume, or interpolate a ground truth.
See each harness's own docstring for what supplies the label in that
case (a known screen target, a human confirming "that's me"/"that's
someone else", a human marking which time windows were the deliberate
test pattern).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


# ==============================================================================
# BINARY CONFUSION MATRIX CONTAINER
# ==============================================================================
# Explanation:
#   Tracks true positive (TP), false positive (FP), true negative (TN),
#   and false negative (FN) counts for binary classification tasks (e.g. impostor detection).
#   Computes standard evaluation properties:
#   - precision: TP / (TP + FP)
#   - recall: TP / (TP + FN)
#   - accuracy: (TP + TN) / Total
@dataclass
class BinaryConfusion:
    """Accumulates a binary predicted-vs-actual confusion count."""

    true_positive: int = 0
    false_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0

    # Explanation:
    #   Updates confusion counters for a single trial pair.
    def add(self, predicted_positive: bool, actual_positive: bool) -> None:
        if predicted_positive and actual_positive:
            self.true_positive += 1
        elif predicted_positive and not actual_positive:
            self.false_positive += 1
        elif not predicted_positive and actual_positive:
            self.false_negative += 1
        else:
            self.true_negative += 1

    @property
    def precision(self) -> float | None:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else None

    @property
    def recall(self) -> float | None:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else None

    @property
    def accuracy(self) -> float | None:
        total = self.true_positive + self.false_positive + self.true_negative + self.false_negative
        return (self.true_positive + self.true_negative) / total if total else None

    @property
    def total(self) -> int:
        return self.true_positive + self.false_positive + self.true_negative + self.false_negative


# ==============================================================================
# MULTICLASS CONFUSION MATRIX BUILDER
# ==============================================================================
# Explanation:
#   Aggregates expected vs predicted label pairs into a 2D contingency mapping.
#   Used for evaluating multi-bucket gaze directions (SCREEN, UP, DOWN, LEFT, RIGHT).
# Inputs:
#   - pairs: list of (expected_label, predicted_label) tuples
# Returns:
#   - dict mapping expected labels to Counter of predicted labels
def multiclass_confusion_matrix(pairs: list[tuple[str, str]]) -> dict[str, Counter]:
    """pairs: list of (expected_label, predicted_label).

    Returns {expected_label: Counter({predicted_label: count})}.
    """
    matrix: dict[str, Counter] = {}
    for expected, predicted in pairs:
        matrix.setdefault(expected, Counter())[predicted] += 1
    return matrix


# ==============================================================================
# PER-CLASS ACCURACY METRIC
# ==============================================================================
# Explanation:
#   Computes accuracy for each class individually from a multiclass confusion matrix.
def per_class_accuracy(matrix: dict[str, Counter]) -> dict[str, float]:
    result = {}
    for expected, predictions in matrix.items():
        total = sum(predictions.values())
        correct = predictions.get(expected, 0)
        result[expected] = correct / total if total else 0.0
    return result


# ==============================================================================
# OVERALL ACCURACY METRIC
# ==============================================================================
# Explanation:
#   Computes the global accuracy across all classes: total correct / total trials.
def overall_accuracy(matrix: dict[str, Counter]) -> float:
    total = 0
    correct = 0
    for expected, predictions in matrix.items():
        total += sum(predictions.values())
        correct += predictions.get(expected, 0)
    return correct / total if total else 0.0
