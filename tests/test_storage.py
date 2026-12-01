from __future__ import annotations

from pathlib import Path

import json

import pytest

from proctor.core.models import CalibrationSample, CalibrationTarget, CandidateBaseline, FeatureRange, Landmark3D
from proctor.core.storage import (
    CalibrationFormatError,
    EnrollmentFormatError,
    load_calibration_samples,
    load_candidate_baseline,
    load_identity_enrollment,
    save_calibration_samples,
    save_candidate_baseline,
)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    samples = [
        CalibrationSample(
            target=CalibrationTarget.TOP_LEFT,
            screen_x=0.06,
            screen_y=0.08,
            timestamp=123.0,
            yaw=-3.2,
            pitch=1.1,
            roll=0.4,
            face_center_x=0.51,
            face_center_y=0.49,
            face_width=0.3,
            face_height=0.35,
            gaze_horizontal_ratio=0.45,
            gaze_vertical_ratio=0.52,
            landmarks=[Landmark3D(x=0.1, y=0.2, z=0.0)],
        )
    ]
    path = tmp_path / "calibration.json"

    save_calibration_samples(path, samples)
    loaded = load_calibration_samples(path)

    assert loaded == samples


def test_baseline_save_and_load_round_trip(tmp_path: Path) -> None:
    baseline = CandidateBaseline(
        created_at=1000.0,
        sample_count=5,
        yaw=FeatureRange(min=-20.0, max=20.0),
        pitch=FeatureRange(min=-15.0, max=15.0),
        roll=FeatureRange(min=-10.0, max=10.0),
        face_center_x=FeatureRange(min=0.4, max=0.6),
        face_center_y=FeatureRange(min=0.4, max=0.6),
        face_width=FeatureRange(min=0.2, max=0.4),
        face_height=FeatureRange(min=0.2, max=0.4),
        gaze_horizontal_ratio=FeatureRange(min=0.3, max=0.7),
        gaze_vertical_ratio=FeatureRange(min=0.3, max=0.7),
    )
    path = tmp_path / "baseline.json"

    save_candidate_baseline(path, baseline)
    loaded = load_candidate_baseline(path)

    assert loaded == baseline



def test_old_format_enrollment_gives_actionable_error(tmp_path: Path) -> None:
    path = tmp_path / "enrollment.json"
    path.write_text(
        '{"created_at": 1.0, "samples": {"CENTER": '
        '{"interocular_ratio": 0.5, "nose_to_chin_ratio": 0.4, "face_aspect_ratio": 0.8}}}'
    )
    with pytest.raises(EnrollmentFormatError, match="enroll_identity"):
        load_identity_enrollment(path)


@pytest.mark.parametrize(("load", "payload"), [(load_candidate_baseline, {"created_at": 1.0}), (load_calibration_samples, [{"yaw": 1.0}])])
def test_calibration_with_outdated_angles_is_rejected(tmp_path: Path, load, payload) -> None:
    path = tmp_path / "old.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(CalibrationFormatError, match="Recalibrate"):
        load(path)
