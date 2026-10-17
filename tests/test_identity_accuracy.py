from __future__ import annotations

from pathlib import Path

import pytest

from proctor.evaluation.identity_accuracy import compute_confusion, load_dataset, save_dataset


def test_compute_confusion_all_correct() -> None:
    trials = [
        {"predicted_mismatch": True, "ground_truth_is_impostor": True},
        {"predicted_mismatch": False, "ground_truth_is_impostor": False},
    ]
    confusion = compute_confusion(trials)
    assert confusion.true_positive == 1
    assert confusion.true_negative == 1
    assert confusion.accuracy == pytest.approx(1.0)


def test_compute_confusion_false_positive_and_negative() -> None:
    trials = [
        {"predicted_mismatch": True, "ground_truth_is_impostor": False},  # false alarm on genuine user
        {"predicted_mismatch": False, "ground_truth_is_impostor": True},  # missed impostor
    ]
    confusion = compute_confusion(trials)
    assert confusion.false_positive == 1
    assert confusion.false_negative == 1
    assert confusion.precision == pytest.approx(0.0)
    assert confusion.recall == pytest.approx(0.0)


def test_dataset_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "identity_trials.json"
    assert load_dataset(path) == []

    trials = [{"predicted_mismatch": True, "ground_truth_is_impostor": True, "timestamp": 1.0}]
    save_dataset(path, trials)
    assert load_dataset(path) == trials


def test_dataset_accumulates_across_sessions(tmp_path: Path) -> None:
    path = tmp_path / "identity_trials.json"
    first_session = [{"predicted_mismatch": False, "ground_truth_is_impostor": False, "timestamp": 1.0}]
    save_dataset(path, first_session)

    existing = load_dataset(path)
    second_session = [{"predicted_mismatch": True, "ground_truth_is_impostor": True, "timestamp": 2.0}]
    combined = existing + second_session
    save_dataset(path, combined)

    assert load_dataset(path) == first_session + second_session
