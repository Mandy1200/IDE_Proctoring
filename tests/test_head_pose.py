from __future__ import annotations

import cv2
import numpy as np
import pytest

from proctor.core.models import FaceLandmarkResult, Landmark3D
from proctor.perception.head_pose import _MODEL_POINTS_3D, _camera_matrix, POSE_LANDMARK_INDICES, compute_head_pose

WIDTH, HEIGHT = 640, 480


def _frontal_face_result() -> FaceLandmarkResult:
    """Build a minimal FaceLandmarkResult with a straight-on frontal face.

    Only the indices used by compute_head_pose are populated; the rest
    are filled with a harmless placeholder since compute_head_pose only
    reads the six pose landmarks.
    """
    # Normalized (0-1) image-plane positions approximating a person
    # looking directly at the camera, centered in frame.
    normalized_positions = {
        "nose_tip": (0.50, 0.55),
        "chin": (0.50, 0.80),
        "right_eye_outer": (0.38, 0.45),
        "left_eye_outer": (0.62, 0.45),
        "right_mouth_corner": (0.44, 0.68),
        "left_mouth_corner": (0.56, 0.68),
    }

    max_index = max(POSE_LANDMARK_INDICES.values())
    landmarks = [Landmark3D(x=0.5, y=0.5, z=0.0) for _ in range(max_index + 1)]
    for name, idx in POSE_LANDMARK_INDICES.items():
        x, y = normalized_positions[name]
        landmarks[idx] = Landmark3D(x=x, y=y, z=0.0)

    return FaceLandmarkResult(
        detected=True,
        timestamp=0.0,
        image_width=WIDTH,
        image_height=HEIGHT,
        landmarks=landmarks,
    )


def test_returns_none_when_no_face_detected() -> None:
    result = FaceLandmarkResult(detected=False, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT)
    assert compute_head_pose(result) is None


def test_frontal_face_yields_small_angles() -> None:
    pose = compute_head_pose(_frontal_face_result())
    assert pose is not None
    assert abs(pose.yaw) < 20
    assert abs(pose.pitch) < 20
    assert abs(pose.roll) < 20


def test_head_pose_is_timestamped_from_face_result() -> None:
    result = _frontal_face_result()
    result.timestamp = 12345.678
    pose = compute_head_pose(result)
    assert pose is not None
    assert pose.timestamp == 12345.678


def _project(yaw: float, pitch: float, roll: float) -> FaceLandmarkResult:
    """Virtual head seen by the camera, rotated by known angles."""
    y, p, r = np.radians([-yaw, pitch, roll])
    rx, ry, rz = (cv2.Rodrigues(np.array(v))[0] for v in ([p, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, r]))
    rvec, _ = cv2.Rodrigues(rz @ ry @ rx)
    points, _ = cv2.projectPoints(
        _MODEL_POINTS_3D, rvec, np.array([0.0, 0.0, 2000.0]), _camera_matrix(WIDTH, HEIGHT), np.zeros(4)
    )
    result = _frontal_face_result()
    for index, (x, py) in zip(POSE_LANDMARK_INDICES.values(), points.reshape(-1, 2)):
        result.landmarks[index] = Landmark3D(x=x / WIDTH, y=py / HEIGHT, z=0.0)
    return result


@pytest.mark.parametrize(
    "angles",
    [(20, 0, 0), (-20, 0, 0), (0, 20, 0), (0, -20, 0), (0, 0, 20), (0, 0, -20), (25, 15, -10), (-30, -10, 5)],
)
def test_known_rotations_are_recovered(angles: tuple[float, float, float]) -> None:
    pose = compute_head_pose(_project(*angles))
    assert pose is not None
    assert (pose.yaw, pose.pitch, pose.roll) == pytest.approx(angles, abs=0.5)


def _nose_relative_to_eyes(result: FaceLandmarkResult) -> tuple[float, float]:
    nose, left, right = (result.landmarks[POSE_LANDMARK_INDICES[n]] for n in ("nose_tip", "left_eye_outer", "right_eye_outer"))
    return nose.x - (left.x + right.x) / 2, nose.y - (left.y + right.y) / 2


def test_signs_match_what_the_camera_sees() -> None:
    # Independent of the Euler code: turning to your left moves the nose to
    # image right, and looking down moves it lower relative to the eyes.
    neutral = _nose_relative_to_eyes(_project(0, 0, 0))
    assert _nose_relative_to_eyes(_project(20, 0, 0))[0] > neutral[0]
    assert _nose_relative_to_eyes(_project(0, 20, 0))[1] > neutral[1]
