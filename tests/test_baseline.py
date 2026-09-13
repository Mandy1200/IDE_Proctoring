from __future__ import annotations

import pytest

from proctor.core.models import CalibrationSample, CalibrationTarget
from proctor.perception.baseline import BaselineError, MINIMUM_MARGINS, build_candidate_baseline


def _sample(target: CalibrationTarget, **overrides) -> CalibrationSample:
    defaults = dict(
        target=target,
        screen_x=0.5,
        screen_y=0.5,
        timestamp=1.0,
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        face_center_x=0.5,
        face_center_y=0.5,
        face_width=0.3,
        face_height=0.3,
        gaze_horizontal_ratio=0.5,
        gaze_vertical_ratio=0.5,
    )
    defaults.update(overrides)
    return CalibrationSample(**defaults)


def test_requires_at_least_two_samples() -> None:
    with pytest.raises(BaselineError):
        build_candidate_baseline([_sample(CalibrationTarget.CENTER)])


def test_range_spans_observed_values_plus_margin() -> None:
    samples = [
        _sample(CalibrationTarget.TOP_LEFT, yaw=-20.0),
        _sample(CalibrationTarget.TOP_RIGHT, yaw=20.0),
    ]
    baseline = build_candidate_baseline(samples, margin_ratio=0.1)

    span = 40.0
    expected_margin = max(span * 0.1, MINIMUM_MARGINS["yaw"])
    assert baseline.yaw.min == pytest.approx(-20.0 - expected_margin)
    assert baseline.yaw.max == pytest.approx(20.0 + expected_margin)


def test_minimum_margin_applies_when_span_is_near_zero() -> None:
    samples = [
        _sample(CalibrationTarget.TOP_LEFT, roll=1.0),
        _sample(CalibrationTarget.TOP_RIGHT, roll=1.01),
    ]
    baseline = build_candidate_baseline(samples, margin_ratio=0.1)

    assert baseline.roll.min == pytest.approx(1.0 - MINIMUM_MARGINS["roll"])
    assert baseline.roll.max == pytest.approx(1.01 + MINIMUM_MARGINS["roll"])


def test_gaze_range_absent_when_no_sample_has_gaze() -> None:
    samples = [
        _sample(CalibrationTarget.TOP_LEFT, gaze_horizontal_ratio=None, gaze_vertical_ratio=None),
        _sample(CalibrationTarget.TOP_RIGHT, gaze_horizontal_ratio=None, gaze_vertical_ratio=None),
    ]
    baseline = build_candidate_baseline(samples)
    assert baseline.gaze_horizontal_ratio is None
    assert baseline.gaze_vertical_ratio is None


def test_sample_count_recorded() -> None:
    samples = [_sample(CalibrationTarget.TOP_LEFT), _sample(CalibrationTarget.CENTER), _sample(CalibrationTarget.BOTTOM_LEFT)]
    baseline = build_candidate_baseline(samples)
    assert baseline.sample_count == 3


def test_feature_range_contains() -> None:
    samples = [
        _sample(CalibrationTarget.TOP_LEFT, yaw=-10.0),
        _sample(CalibrationTarget.TOP_RIGHT, yaw=10.0),
    ]
    baseline = build_candidate_baseline(samples, margin_ratio=0.0)
    # Margin floor still applies (MINIMUM_MARGINS["yaw"] = 5.0)
    assert baseline.yaw.contains(0.0)
    assert not baseline.yaw.contains(1000.0)
