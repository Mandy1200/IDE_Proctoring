from __future__ import annotations

import pytest

from proctor.core.models import CalibrationTarget, Landmark3D
from proctor.perception.calibration import CalibrationError, FrameSignals, aggregate_frame_signals


def _signal(**overrides) -> FrameSignals:
    defaults = dict(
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
        landmarks=[Landmark3D(x=0.5, y=0.5, z=0.0)],
    )
    defaults.update(overrides)
    return FrameSignals(**defaults)


def test_empty_buffer_raises() -> None:
    with pytest.raises(CalibrationError):
        aggregate_frame_signals(CalibrationTarget.CENTER, 0.5, 0.5, [])


def test_averages_numeric_fields() -> None:
    signals = [
        _signal(yaw=-2.0, pitch=1.0, roll=0.0, timestamp=1.0),
        _signal(yaw=2.0, pitch=3.0, roll=2.0, timestamp=2.0),
    ]
    sample = aggregate_frame_signals(CalibrationTarget.TOP_LEFT, 0.06, 0.08, signals)

    assert sample.target == CalibrationTarget.TOP_LEFT
    assert sample.screen_x == 0.06
    assert sample.screen_y == 0.08
    assert sample.timestamp == 2.0  # last frame's timestamp
    assert sample.yaw == pytest.approx(0.0)
    assert sample.pitch == pytest.approx(2.0)
    assert sample.roll == pytest.approx(1.0)


def test_averages_landmarks_elementwise() -> None:
    signals = [
        _signal(landmarks=[Landmark3D(x=0.2, y=0.2, z=0.0), Landmark3D(x=0.8, y=0.8, z=0.0)]),
        _signal(landmarks=[Landmark3D(x=0.4, y=0.4, z=0.0), Landmark3D(x=1.0, y=1.0, z=0.0)]),
    ]
    sample = aggregate_frame_signals(CalibrationTarget.CENTER, 0.5, 0.5, signals)

    assert len(sample.landmarks) == 2
    assert sample.landmarks[0].x == pytest.approx(0.3)
    assert sample.landmarks[1].y == pytest.approx(0.9)


def test_gaze_ratio_none_when_no_signal_has_gaze() -> None:
    signals = [_signal(gaze_horizontal_ratio=None, gaze_vertical_ratio=None)]
    sample = aggregate_frame_signals(CalibrationTarget.CENTER, 0.5, 0.5, signals)
    assert sample.gaze_horizontal_ratio is None
    assert sample.gaze_vertical_ratio is None


def test_gaze_ratio_ignores_missing_values_in_partial_buffer() -> None:
    signals = [
        _signal(gaze_horizontal_ratio=0.4),
        _signal(gaze_horizontal_ratio=None),
        _signal(gaze_horizontal_ratio=0.6),
    ]
    sample = aggregate_frame_signals(CalibrationTarget.CENTER, 0.5, 0.5, signals)
    assert sample.gaze_horizontal_ratio == pytest.approx(0.5)
