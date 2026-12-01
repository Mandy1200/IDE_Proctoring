from __future__ import annotations

import pytest

from proctor.core.models import (
    CandidateBaseline,
    FaceLandmarkResult,
    FeatureRange,
    GazeDirection,
    HeadPose,
    Landmark3D,
)
from proctor.perception.gaze import EYE_LANDMARK_INDICES, FALLBACK_PITCH_THRESHOLD, compute_gaze

WIDTH, HEIGHT = 640, 480

# Baseline normalized eye geometry: outer/inner corners define eye width,
# top/bottom lids define eye height. Iris position is what we vary per test.
_RIGHT_EYE = {"inner_corner": (0.42, 0.45), "outer_corner": (0.30, 0.45), "top_lid": (0.36, 0.42), "bottom_lid": (0.36, 0.48)}
_LEFT_EYE = {"inner_corner": (0.58, 0.45), "outer_corner": (0.70, 0.45), "top_lid": (0.64, 0.42), "bottom_lid": (0.64, 0.48)}


def _build_face_result(left_iris: tuple[float, float], right_iris: tuple[float, float]) -> FaceLandmarkResult:
    max_index = max(idx for eye in EYE_LANDMARK_INDICES.values() for idx in eye.values())
    landmarks = [Landmark3D(x=0.5, y=0.5, z=0.0) for _ in range(max_index + 1)]

    for name, (x, y) in _LEFT_EYE.items():
        landmarks[EYE_LANDMARK_INDICES["left"][name]] = Landmark3D(x=x, y=y, z=0.0)
    for name, (x, y) in _RIGHT_EYE.items():
        landmarks[EYE_LANDMARK_INDICES["right"][name]] = Landmark3D(x=x, y=y, z=0.0)

    landmarks[EYE_LANDMARK_INDICES["left"]["iris_center"]] = Landmark3D(x=left_iris[0], y=left_iris[1], z=0.0)
    landmarks[EYE_LANDMARK_INDICES["right"]["iris_center"]] = Landmark3D(x=right_iris[0], y=right_iris[1], z=0.0)

    return FaceLandmarkResult(
        detected=True, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT, landmarks=landmarks
    )


def _eye_center(eye: dict) -> tuple[float, float]:
    x = (eye["inner_corner"][0] + eye["outer_corner"][0]) / 2
    y = (eye["top_lid"][1] + eye["bottom_lid"][1]) / 2
    return x, y


def test_no_face_is_unknown() -> None:
    result = FaceLandmarkResult(detected=False, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT)
    gaze = compute_gaze(result, head_pose=None)
    assert gaze.direction == GazeDirection.UNKNOWN


def test_centered_iris_is_screen() -> None:
    result = _build_face_result(_eye_center(_LEFT_EYE), _eye_center(_RIGHT_EYE))
    gaze = compute_gaze(result, head_pose=None)
    assert gaze.direction == GazeDirection.SCREEN


def test_iris_shifted_down_is_down() -> None:
    left = (_LEFT_EYE["inner_corner"][0] + _LEFT_EYE["outer_corner"][0]) / 2, _LEFT_EYE["bottom_lid"][1] - 0.002
    right = (_RIGHT_EYE["inner_corner"][0] + _RIGHT_EYE["outer_corner"][0]) / 2, _RIGHT_EYE["bottom_lid"][1] - 0.002
    result = _build_face_result(left, right)
    gaze = compute_gaze(result, head_pose=None)
    assert gaze.direction == GazeDirection.DOWN


def test_iris_shifted_up_is_up() -> None:
    left = (_LEFT_EYE["inner_corner"][0] + _LEFT_EYE["outer_corner"][0]) / 2, _LEFT_EYE["top_lid"][1] + 0.002
    right = (_RIGHT_EYE["inner_corner"][0] + _RIGHT_EYE["outer_corner"][0]) / 2, _RIGHT_EYE["top_lid"][1] + 0.002
    result = _build_face_result(left, right)
    gaze = compute_gaze(result, head_pose=None)
    assert gaze.direction == GazeDirection.UP


def test_extreme_pitch_overrides_misleadingly_centered_iris() -> None:
    # Iris ratios look perfectly centered (as they might when the eyes
    # are barely visible to the camera at a steep downward angle), but
    # head pose says the candidate is clearly looking far down — head
    # pose should win rather than reporting SCREEN.
    result = _build_face_result(_eye_center(_LEFT_EYE), _eye_center(_RIGHT_EYE))
    extreme_pitch = HeadPose(timestamp=0.0, yaw=0.0, pitch=FALLBACK_PITCH_THRESHOLD + 5.0, roll=0.0)
    gaze = compute_gaze(result, head_pose=extreme_pitch)
    assert gaze.direction == GazeDirection.DOWN


def test_missing_iris_landmarks_falls_back_to_unknown_without_head_pose() -> None:
    max_index = max(idx for eye in EYE_LANDMARK_INDICES.values() for idx in eye.values())
    # Truncate landmarks so iris indices (468/473) don't exist.
    landmarks = [Landmark3D(x=0.5, y=0.5, z=0.0) for _ in range(min(EYE_LANDMARK_INDICES["left"]["iris_center"], max_index))]
    result = FaceLandmarkResult(
        detected=True, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT, landmarks=landmarks
    )
    gaze = compute_gaze(result, head_pose=None)
    assert gaze.direction == GazeDirection.UNKNOWN



def _baseline() -> CandidateBaseline:
    wide = FeatureRange(min=0.0, max=1.0)
    return CandidateBaseline(
        created_at=0.0,
        sample_count=5,
        yaw=FeatureRange(min=-10.0, max=10.0),
        pitch=FeatureRange(min=10.0, max=30.0),
        roll=FeatureRange(min=-10.0, max=10.0),
        face_center_x=wide,
        face_center_y=wide,
        face_width=wide,
        face_height=wide,
        gaze_horizontal_ratio=FeatureRange(min=0.3, max=0.7),
        gaze_vertical_ratio=FeatureRange(min=0.3, max=0.7),
    )


def _centered() -> FaceLandmarkResult:
    return _build_face_result(_eye_center(_LEFT_EYE), _eye_center(_RIGHT_EYE))


def test_baseline_treats_candidates_normal_camera_angle_as_screen() -> None:
    pose = HeadPose(timestamp=0.0, yaw=0.0, pitch=21.0, roll=0.0)
    assert compute_gaze(_centered(), pose).direction == GazeDirection.DOWN
    assert compute_gaze(_centered(), pose, _baseline()).direction == GazeDirection.SCREEN


@pytest.mark.parametrize(
    ("yaw", "pitch", "expected"),
    [
        (0.0, 40.0, GazeDirection.DOWN),
        (0.0, 0.0, GazeDirection.UP),
        (25.0, 20.0, GazeDirection.LEFT),
        (-25.0, 20.0, GazeDirection.RIGHT),
    ],
)
def test_baseline_reports_direction_outside_range(yaw: float, pitch: float, expected: GazeDirection) -> None:
    pose = HeadPose(timestamp=0.0, yaw=yaw, pitch=pitch, roll=0.0)
    assert compute_gaze(_centered(), pose, _baseline()).direction == expected


def test_baseline_uses_iris_when_head_is_in_range() -> None:
    x = (_LEFT_EYE["inner_corner"][0] + _LEFT_EYE["outer_corner"][0]) / 2
    rx = (_RIGHT_EYE["inner_corner"][0] + _RIGHT_EYE["outer_corner"][0]) / 2
    result = _build_face_result((x, _LEFT_EYE["bottom_lid"][1]), (rx, _RIGHT_EYE["bottom_lid"][1]))
    pose = HeadPose(timestamp=0.0, yaw=0.0, pitch=20.0, roll=0.0)
    assert compute_gaze(result, pose, _baseline()).direction == GazeDirection.DOWN


def test_baseline_without_any_signal_is_unknown() -> None:
    truncated = FaceLandmarkResult(detected=True, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT)
    assert compute_gaze(truncated, None, _baseline()).direction == GazeDirection.UNKNOWN


@pytest.mark.parametrize(("shift", "expected"), [(0.04, GazeDirection.LEFT), (-0.04, GazeDirection.RIGHT)])
def test_iris_left_right_is_the_subjects_own_side(shift: float, expected: GazeDirection) -> None:
    # Unmirrored frame: the subject's left is toward larger image x.
    lx, ly = _eye_center(_LEFT_EYE)
    rx, ry = _eye_center(_RIGHT_EYE)
    result = _build_face_result((lx + shift, ly), (rx + shift, ry))
    assert compute_gaze(result, None).direction == expected
    assert compute_gaze(result, None, _baseline()).direction == expected


def test_eye_indices_match_mediapipes_own_left_and_right() -> None:
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as fc

    for eye, connections, iris in (
        ("left", fc.FACE_LANDMARKS_LEFT_EYE, fc.FACE_LANDMARKS_LEFT_IRIS),
        ("right", fc.FACE_LANDMARKS_RIGHT_EYE, fc.FACE_LANDMARKS_RIGHT_IRIS),
    ):
        contour = {i for c in connections for i in (c.start, c.end)}
        assert EYE_LANDMARK_INDICES[eye]["iris_center"] == min(c.start for c in iris) - 1
        assert {v for k, v in EYE_LANDMARK_INDICES[eye].items() if k != "iris_center"} <= contour
