"""Head pose (yaw/pitch/roll) estimation from face landmarks.

Uses a classic solvePnP approach: a small set of stable landmark points
mapped against a generic 3D face model. This is a raw perception signal
only — it makes no judgment about whether the pose is "normal" or not.
That comes later, once we have a per-candidate calibration baseline.

All landmark indices used for pose estimation live in this one module
(POSE_LANDMARK_INDICES) so they are never scattered/hard-coded elsewhere.
"""

from __future__ import annotations

import numpy as np
import cv2

from proctor.core.models import FaceLandmarkResult, HeadPose

# MediaPipe Face Landmarker (468-point mesh) indices for a stable 6-point
# solvePnP correspondence. Left/right are the subject's own sides, so in an
# unmirrored frame the subject's right side is on the left of the image.
POSE_LANDMARK_INDICES: dict[str, int] = {
    "nose_tip": 1,
    "chin": 152,
    "right_eye_outer": 33,
    "left_eye_outer": 263,
    "right_mouth_corner": 61,
    "left_mouth_corner": 291,
}

# Generic 3D face model (arbitrary units, roughly millimeters) matched to
# the landmark order above. Not candidate-specific — that comes later via
# calibration. Y and Z are both flipped versus a "natural" up-is-positive,
# toward-viewer-is-positive model so the axes match OpenCV's camera
# convention (X right, Y down, Z into the scene) and preserve a
# right-handed system — flipping only one axis mirrors the point set and
# throws off yaw/roll recovery.
_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),  # nose tip
        (0.0, 330.0, 65.0),  # chin
        (-225.0, -170.0, 135.0),  # right eye outer corner
        (225.0, -170.0, 135.0),  # left eye outer corner
        (-150.0, 150.0, 125.0),  # right mouth corner
        (150.0, 150.0, 125.0),  # left mouth corner
    ],
    dtype=np.float64,
)


class HeadPoseError(RuntimeError):
    pass


# ==============================================================================
# INTRINSIC CAMERA MATRIX BUILDER
# ==============================================================================
# Explanation:
#   Constructs a pinhole camera intrinsic matrix using image dimensions.
#   Assumes focal length approximately equals image width and the optical
#   center is at the image midpoint (W/2, H/2).
# Inputs:
#   - image_width: width in pixels
#   - image_height: height in pixels
# Returns:
#   - 3x3 float64 camera matrix
def _camera_matrix(image_width: int, image_height: int) -> np.ndarray:
    focal_length = image_width
    center = (image_width / 2, image_height / 2)
    return np.array(
        [
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )


# ==============================================================================
# ROTATION MATRIX TO EULER ANGLES DECOMPOSITION
# ==============================================================================
# Explanation:
#   Decomposes a 3x3 rotation matrix into Tait-Bryan Euler angles in degrees:
#   - Yaw (turning head left / right)
#   - Pitch (tilting head up / down)
#   - Roll (tilting head sideways shoulder-to-shoulder)
# Inputs:
#   - rotation_matrix: 3x3 rotation matrix from cv2.Rodrigues
# Returns:
#   - Tuple of floats: (yaw, pitch, roll) in degrees
def _rotation_matrix_to_euler_angles(rotation_matrix: np.ndarray) -> tuple[float, float, float]:
    """Return (yaw, pitch, roll) in degrees for R = Rz(roll) Ry(-yaw) Rx(pitch).

    Camera axes are x right, y down, z into the scene. Positive yaw is the
    subject's left (image right), positive pitch is down, positive roll is
    clockwise in the image.
    """
    sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        roll = 0.0
    yaw = np.arctan2(rotation_matrix[2, 0], sy)

    return np.degrees(yaw), np.degrees(pitch), np.degrees(roll)


# ==============================================================================
# 3D HEAD POSE COMPUTATION FUNCTION
# ==============================================================================
# Explanation:
#   Takes 3D facial landmarks from MediaPipe, extracts the 6 key facial points
#   (nose tip, chin, eye corners, mouth corners), and solves the Perspective-n-Point
#   problem (cv2.solvePnP) against the generic 3D face model.
#   Returns the 3D rotation angles (yaw, pitch, roll) in degrees.
# Inputs:
#   - face_result: FaceLandmarkResult from FaceLandmarker
# Returns:
#   - HeadPose model with timestamp, yaw, pitch, roll (or None if no face)
def compute_head_pose(face_result: FaceLandmarkResult) -> HeadPose | None:
    """Compute yaw/pitch/roll from a FaceLandmarkResult.

    Returns None if no face was detected or landmarks are unusable.
    """
    if not face_result.detected or not face_result.landmarks:
        return None

    width, height = face_result.image_width, face_result.image_height
    # Extract 2D pixel coordinates for the 6 canonical pose points
    try:
        image_points = np.array(
            [
                (
                    face_result.landmarks[idx].x * width,
                    face_result.landmarks[idx].y * height,
                )
                for idx in POSE_LANDMARK_INDICES.values()
            ],
            dtype=np.float64,
        )
    except IndexError as exc:
        raise HeadPoseError("Face landmark result is missing expected points.") from exc

    camera_matrix = _camera_matrix(width, height)
    dist_coeffs = np.zeros((4, 1))

    # Solve PnP iteratively to find rotation and translation vectors
    success, rotation_vector, _translation_vector = cv2.solvePnP(
        _MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    # Convert rotation vector to 3x3 matrix and compute Euler angles
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    yaw, pitch, roll = _rotation_matrix_to_euler_angles(rotation_matrix)

    return HeadPose(timestamp=face_result.timestamp, yaw=yaw, pitch=pitch, roll=roll)
