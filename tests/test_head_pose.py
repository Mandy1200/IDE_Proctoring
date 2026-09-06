from __future__ import annotations

from proctor.core.models import FaceLandmarkResult, Landmark3D
from proctor.perception.head_pose import POSE_LANDMARK_INDICES, compute_head_pose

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
        "left_eye_outer": (0.38, 0.45),
        "right_eye_outer": (0.62, 0.45),
        "left_mouth_corner": (0.44, 0.68),
        "right_mouth_corner": (0.56, 0.68),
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
