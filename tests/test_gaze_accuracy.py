from __future__ import annotations

import pytest

from proctor.core.models import GazeDirection
from proctor.evaluation.gaze_accuracy import TARGETS, Trial, build_trial_plan, repeatability_report


def test_build_trial_plan_repeats_all_targets() -> None:
    plan = build_trial_plan(repetitions=3, seed=42)
    assert len(plan) == len(TARGETS) * 3
    # Every repetition-block contains each target exactly once.
    for block_start in range(0, len(plan), len(TARGETS)):
        block_labels = {t[0] for t in plan[block_start : block_start + len(TARGETS)]}
        assert block_labels == {t[0] for t in TARGETS}


def test_build_trial_plan_is_shuffled_not_identical_order() -> None:
    plan_a = build_trial_plan(repetitions=2, seed=1)
    plan_b = build_trial_plan(repetitions=2, seed=2)
    assert [t[0] for t in plan_a] != [t[0] for t in plan_b]


def test_build_trial_plan_is_reproducible_with_same_seed() -> None:
    plan_a = build_trial_plan(repetitions=2, seed=7)
    plan_b = build_trial_plan(repetitions=2, seed=7)
    assert plan_a == plan_b


def _trial(label: str, yaw_values: list[float]) -> Trial:
    return Trial(
        label=label,
        expected_direction=GazeDirection.SCREEN,
        screen_x=0.5,
        screen_y=0.5,
        predicted_direction=GazeDirection.SCREEN,
        direction_votes={"SCREEN": 1},
        yaw_values=yaw_values,
        pitch_values=[0.0],
        roll_values=[0.0],
    )


def test_repeatability_report_zero_std_for_identical_repeats() -> None:
    trials = [_trial("CENTER", [1.0, 1.0]), _trial("CENTER", [1.0, 1.0])]
    report = repeatability_report(trials)
    assert report["CENTER"]["yaw_std"] == pytest.approx(0.0)


def test_repeatability_report_nonzero_std_for_varying_repeats() -> None:
    trials = [_trial("CENTER", [0.0]), _trial("CENTER", [10.0])]
    report = repeatability_report(trials)
    assert report["CENTER"]["yaw_std"] > 0.0


def test_repeatability_report_separates_labels() -> None:
    trials = [_trial("CENTER", [0.0]), _trial("TOP", [5.0])]
    report = repeatability_report(trials)
    assert "CENTER" in report and "TOP" in report
