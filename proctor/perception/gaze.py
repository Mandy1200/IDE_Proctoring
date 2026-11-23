"""Approximate gaze classification from iris + head pose.

This is explicitly NOT precise eye tracking. It buckets gaze into
SCREEN / UP / DOWN / LEFT / RIGHT / UNKNOWN using iris position within
the eye (when the model's iris landmarks are available) with a head-pose
fallback for when iris landmarks are missing or unreliable. The
algorithm is intentionally isolated behind compute_gaze() so it can be
swapped for something more accurate later without touching callers.

All landmark indices used here live in one place (EYE_LANDMARK_INDICES)
so nothing is hard-coded elsewhere.
"""

from __future__ import annotations

from proctor.core.models import (
    CandidateBaseline,
    FaceLandmarkResult,
    FeatureRange,
    GazeDirection,
    GazeEstimate,
    HeadPose,
)

# MediaPipe Face Landmarker (468/478-point mesh) indices. Iris points
# (468/473) are only present when the model outputs refined landmarks
# (478 total) — the bundled face_landmarker.task model does this by
# default, but we guard for it being absent anyway.
EYE_LANDMARK_INDICES: dict[str, dict[str, int]] = {
    "left": {  # subject's left eye
        "inner_corner": 133,
        "outer_corner": 33,
        "top_lid": 159,
        "bottom_lid": 145,
        "iris_center": 468,
    },
    "right": {  # subject's right eye
        "inner_corner": 362,
        "outer_corner": 263,
        "top_lid": 386,
        "bottom_lid": 374,
        "iris_center": 473,
    },
}

# Ratios are centered on 0.5 (iris centered in the eye). Deviation past
# these thresholds is classified as a deviation in that axis. These are
# rough, hand-picked prototype values, not validated cheating thresholds
# — they only decide the gaze *label*, and Step 9's "no arbitrary
# cheating thresholds" rule is about behavior scoring, not this.
HORIZONTAL_DEVIATION_THRESHOLD = 0.18
VERTICAL_DEVIATION_THRESHOLD = 0.20
CENTER_RATIO = 0.5

# Head-pose-only fallback thresholds (degrees), used when iris landmarks
# are unavailable/degenerate.
FALLBACK_YAW_THRESHOLD = 20.0
FALLBACK_PITCH_THRESHOLD = 15.0

_MIN_EYE_SPAN = 1e-4  # guards against division by a near-zero eye width/height


# ==============================================================================
# LANDMARK 2D COORDINATE HELPER
# ==============================================================================
# Explanation:
#   Safely extracts normalized (x, y) coordinates for a given landmark index.
#   Returns None if the landmark index is out of bounds.
def _landmark_xy(face_result: FaceLandmarkResult, index: int) -> tuple[float, float] | None:
    if index >= len(face_result.landmarks):
        return None
    lm = face_result.landmarks[index]
    return lm.x, lm.y


# ==============================================================================
# EYE IRIS RATIOS COMPUTATION
# ==============================================================================
# Explanation:
#   Calculates where the iris is positioned relative to the eye's physical boundaries:
#   - horizontal_ratio: iris position between inner corner and outer corner (0.5 = centered)
#   - vertical_ratio: iris position between top eyelid and bottom eyelid (0.5 = centered)
# Inputs:
#   - face_result: landmark output from MediaPipe
#   - eye: "left" or "right" string selector
# Returns:
#   - (horizontal_ratio, vertical_ratio) tuple or None if eye is occluded/unusable
def _eye_ratios(face_result: FaceLandmarkResult, eye: str) -> tuple[float, float] | None:
    """Return (horizontal_ratio, vertical_ratio) for one eye, or None if unusable."""
    idx = EYE_LANDMARK_INDICES[eye]
    points = {name: _landmark_xy(face_result, i) for name, i in idx.items()}
    if any(p is None for p in points.values()):
        return None

    inner_x, _ = points["inner_corner"]
    outer_x, _ = points["outer_corner"]
    _, top_y = points["top_lid"]
    _, bottom_y = points["bottom_lid"]
    iris_x, iris_y = points["iris_center"]

    h_span = outer_x - inner_x
    v_span = bottom_y - top_y
    if abs(h_span) < _MIN_EYE_SPAN or abs(v_span) < _MIN_EYE_SPAN:
        return None

    horizontal = (iris_x - inner_x) / h_span
    vertical = (iris_y - top_y) / v_span
    return horizontal, vertical


# ==============================================================================
# IRIS RATIO CLASSIFIER
# ==============================================================================
# Explanation:
#   Classifies iris center ratios into approximate gaze directions:
#   SCREEN, UP, DOWN, LEFT, or RIGHT based on deviation thresholds.
def _classify_from_ratios(horizontal_ratio: float, vertical_ratio: float) -> GazeDirection:
    dx = horizontal_ratio - CENTER_RATIO
    dy = vertical_ratio - CENTER_RATIO

    # Check if iris is within central screen zone
    if abs(dx) < HORIZONTAL_DEVIATION_THRESHOLD and abs(dy) < VERTICAL_DEVIATION_THRESHOLD:
        return GazeDirection.SCREEN

    # Check vertical deviations (UP or DOWN)
    if abs(dy) >= VERTICAL_DEVIATION_THRESHOLD and abs(dy) >= abs(dx):
        return GazeDirection.DOWN if dy > 0 else GazeDirection.UP

    # Check horizontal deviations (LEFT or RIGHT)
    if abs(dx) >= HORIZONTAL_DEVIATION_THRESHOLD:
        # dx > 0 means the combined iris position has shifted toward the
        # subject's left (see the vergence-corrected average below).
        return GazeDirection.LEFT if dx > 0 else GazeDirection.RIGHT

    return GazeDirection.SCREEN


# ==============================================================================
# HEAD-POSE GAZE FALLBACK
# ==============================================================================
# Explanation:
#   Fallback estimator when iris landmarks are occluded, degenerate, or head
#   rotation is severe (e.g. head turned sideways or looking down at desk).
#   Uses head yaw and pitch angles to deduce probable gaze direction.
def _classify_from_head_pose(head_pose: HeadPose | None) -> GazeDirection:
    if head_pose is None:
        return GazeDirection.UNKNOWN
    if abs(head_pose.yaw) >= FALLBACK_YAW_THRESHOLD:
        return GazeDirection.LEFT if head_pose.yaw > 0 else GazeDirection.RIGHT
    if abs(head_pose.pitch) >= FALLBACK_PITCH_THRESHOLD:
        return GazeDirection.DOWN if head_pose.pitch > 0 else GazeDirection.UP
    return GazeDirection.SCREEN


def _range_excess(value: float, feature_range: FeatureRange) -> float:
    """Signed distance outside the range, in units of the range's width."""
    width = feature_range.max - feature_range.min
    if width <= 0:
        return 0.0
    if value > feature_range.max:
        return (value - feature_range.max) / width
    if value < feature_range.min:
        return (value - feature_range.min) / width
    return 0.0


def _classify_against_baseline(
    horizontal_ratio: float | None,
    vertical_ratio: float | None,
    head_pose: HeadPose | None,
    baseline: CandidateBaseline,
) -> GazeDirection:
    """SCREEN while every signal is inside this candidate's calibrated range."""
    if head_pose is None and (horizontal_ratio is None or vertical_ratio is None):
        return GazeDirection.UNKNOWN

    excesses: list[tuple[float, GazeDirection, GazeDirection]] = []
    if head_pose is not None:
        excesses.append((_range_excess(head_pose.yaw, baseline.yaw), GazeDirection.LEFT, GazeDirection.RIGHT))
        excesses.append((_range_excess(head_pose.pitch, baseline.pitch), GazeDirection.DOWN, GazeDirection.UP))
    if horizontal_ratio is not None and baseline.gaze_horizontal_ratio is not None:
        excesses.append(
            (_range_excess(horizontal_ratio, baseline.gaze_horizontal_ratio), GazeDirection.LEFT, GazeDirection.RIGHT)
        )
    if vertical_ratio is not None and baseline.gaze_vertical_ratio is not None:
        excesses.append(
            (_range_excess(vertical_ratio, baseline.gaze_vertical_ratio), GazeDirection.DOWN, GazeDirection.UP)
        )

    if not excesses:
        return GazeDirection.UNKNOWN
    excess, positive, negative = max(excesses, key=lambda item: abs(item[0]))
    if excess == 0.0:
        return GazeDirection.SCREEN
    return positive if excess > 0 else negative


# ==============================================================================
# PRIMARY GAZE ESTIMATION FUNCTION
# ==============================================================================
# Explanation:
#   Combines iris landmark tracking and head pose to produce a GazeEstimate.
#   - If head angle is extreme, prioritizes head pose to prevent false "SCREEN" labels.
#   - If iris points are clear, computes conjugate eye ratios (cancels head vergence).
#   - Falls back to head pose if iris points are unavailable.
# Inputs:
#   - face_result: detected landmarks
#   - head_pose: estimated 3D head pose (yaw/pitch/roll)
# Returns:
#   - GazeEstimate object containing direction (SCREEN/UP/DOWN/LEFT/RIGHT/UNKNOWN)
def compute_gaze(
    face_result: FaceLandmarkResult,
    head_pose: HeadPose | None,
    baseline: CandidateBaseline | None = None,
) -> GazeEstimate:
    """Estimate approximate gaze direction for one frame.

    Prefers iris-based estimation; falls back to head pose alone when
    iris landmarks are unavailable or degenerate (e.g. eyes not fully
    visible). Returns UNKNOWN only when neither signal is usable. With a
    baseline, "SCREEN" means inside this candidate's calibrated ranges and
    the universal thresholds are not used.
    """
    timestamp = face_result.timestamp

    if not face_result.detected:
        return GazeEstimate(timestamp=timestamp, direction=GazeDirection.UNKNOWN)

    if baseline is not None:
        left = _eye_ratios(face_result, "left")
        right = _eye_ratios(face_result, "right")
        horizontal_ratio = vertical_ratio = None
        if left is not None and right is not None:
            horizontal_ratio = (left[0] + (1.0 - right[0])) / 2.0
            vertical_ratio = (left[1] + right[1]) / 2.0
        return GazeEstimate(
            timestamp=timestamp,
            direction=_classify_against_baseline(horizontal_ratio, vertical_ratio, head_pose, baseline),
            horizontal_ratio=horizontal_ratio,
            vertical_ratio=vertical_ratio,
        )

    if head_pose is not None and (
        abs(head_pose.yaw) >= FALLBACK_YAW_THRESHOLD or abs(head_pose.pitch) >= FALLBACK_PITCH_THRESHOLD
    ):
        # At extreme head angles the eyes are barely presented to the
        # camera, so MediaPipe's iris landmarks can still be *present*
        # but no longer meaningful (e.g. looking far down at a desk).
        # Trust head pose over iris ratios in that regime rather than
        # risk reporting SCREEN while the candidate is clearly not
        # facing it.
        return GazeEstimate(timestamp=timestamp, direction=_classify_from_head_pose(head_pose))

    left = _eye_ratios(face_result, "left")
    right = _eye_ratios(face_result, "right")

    if left is not None and right is not None:
        left_h, left_v = left
        right_h, right_v = right
        # Eyes move conjugately: looking toward the subject's left moves
        # the left eye's iris toward its outer (temporal) corner while
        # moving the right eye's iris toward its inner (nasal) corner.
        # Averaging left_h with (1 - right_h) cancels head-pose-driven
        # bias common to both eyes and keeps only the vergence signal.
        horizontal_ratio = (left_h + (1.0 - right_h)) / 2.0
        vertical_ratio = (left_v + right_v) / 2.0
        direction = _classify_from_ratios(horizontal_ratio, vertical_ratio)
        return GazeEstimate(
            timestamp=timestamp,
            direction=direction,
            horizontal_ratio=horizontal_ratio,
            vertical_ratio=vertical_ratio,
        )

    return GazeEstimate(timestamp=timestamp, direction=_classify_from_head_pose(head_pose))
