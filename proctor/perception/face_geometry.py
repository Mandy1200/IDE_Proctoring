"""Face position/size features derived from the landmark bounding box.

Pure geometry — no orientation math (see head_pose.py) and no judgment
about whether a position/size is "normal" (that's the calibration
baseline's job later).
"""

from __future__ import annotations

from proctor.core.models import FaceLandmarkResult, FacePosition


def compute_face_position(face_result: FaceLandmarkResult) -> FacePosition | None:
    """Return the normalized (0-1) bounding-box center and size of the face."""
    if not face_result.detected or not face_result.landmarks:
        return None

    xs = [lm.x for lm in face_result.landmarks]
    ys = [lm.y for lm in face_result.landmarks]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    return FacePosition(
        center_x=(min_x + max_x) / 2.0,
        center_y=(min_y + max_y) / 2.0,
        width=max_x - min_x,
        height=max_y - min_y,
    )
