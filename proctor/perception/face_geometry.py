"""Face position/size features derived from the landmark bounding box.

Pure geometry — no orientation math (see head_pose.py) and no judgment
about whether a position/size is "normal" (that's the calibration
baseline's job later).
"""

from __future__ import annotations

from proctor.core.models import FaceLandmarkResult, FacePosition


# ==============================================================================
# FACE BOUNDING GEOMETRY FUNCTION
# ==============================================================================
# Explanation:
#   Computes the normalized bounding box (center_x, center_y, width, height)
#   enclosing all detected 3D facial landmarks.
#   - Center coordinates indicate where in the camera frame the face is located.
#   - Width and height indicate how close or far the candidate is from the webcam.
# Inputs:
#   - face_result: FaceLandmarkResult containing detected 3D landmarks
# Returns:
#   - FacePosition object with normalized 0.0-1.0 coordinates, or None if no face detected
def compute_face_position(face_result: FaceLandmarkResult) -> FacePosition | None:
    """Return the normalized (0-1) bounding-box center and size of the face."""
    # Ensure a face was detected and landmark array is populated
    if not face_result.detected or not face_result.landmarks:
        return None

    # Collect normalized horizontal and vertical coordinates
    xs = [lm.x for lm in face_result.landmarks]
    ys = [lm.y for lm in face_result.landmarks]

    # Calculate bounding extents
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    # Compute center midpoint and bounding box dimensions
    return FacePosition(
        center_x=(min_x + max_x) / 2.0,
        center_y=(min_y + max_y) / 2.0,
        width=max_x - min_x,
        height=max_y - min_y,
    )
