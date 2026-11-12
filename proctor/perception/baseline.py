"""Builds a personalized head-pose/gaze/face-position envelope from
five-point calibration data.

This does NOT decide whether behavior is normal or anomalous. It only
describes the range of values this specific candidate produced while
legitimately looking at different parts of their own screen during
calibration — camera placement, monitor height, seating position, and
facial geometry all bake into that range automatically, which is the
whole point (no universal "yaw > 15 = cheating" rule).

Turning "outside this range" into a reviewable event is the temporal
behavior engine's job (a later step), and only after combining it with
duration/frequency/question context — never from this baseline alone.
"""

from __future__ import annotations

import time

from proctor.core.models import CalibrationSample, CandidateBaseline, FeatureRange

# Calibration only samples 5 fixed points, so the observed min/max is a
# coarse estimate of the true screen-facing range. Pad outward so
# natural micro-movements near the calibrated extremes aren't
# immediately treated as outside "normal".
DEFAULT_MARGIN_RATIO = 0.20

# Some signals can have almost no spread across 5 calibration points
# (e.g. roll, for someone who barely tilts their head; or face size,
# for someone who doesn't lean at all) — a ratio-only margin would be
# unrealistically tight in that case, so each feature has an absolute
# floor too.
MINIMUM_MARGINS: dict[str, float] = {
    "yaw": 5.0,
    "pitch": 5.0,
    "roll": 5.0,
    "face_center_x": 0.02,
    "face_center_y": 0.02,
    "face_width": 0.02,
    "face_height": 0.02,
    "gaze_horizontal_ratio": 0.05,
    "gaze_vertical_ratio": 0.05,
}


class BaselineError(ValueError):
    pass


# ==============================================================================
# FEATURE RANGE BUILDER WITH SAFETY MARGINS
# ==============================================================================
# Explanation:
#   Computes the [min, max] envelope for a single signal feature across calibration samples.
#   Applies an outward padding margin (percentage of span, plus an absolute floor)
#   so natural minor posture shifts during the exam aren't flagged as out-of-range.
# Inputs:
#   - values: list of float values observed across calibration targets
#   - feature_name: signal key string (e.g. "yaw", "pitch") to fetch absolute floor
#   - margin_ratio: proportional expansion padding (default 0.20 / 20%)
# Returns:
#   - FeatureRange object with padded min and max boundaries
def _feature_range(values: list[float], feature_name: str, margin_ratio: float) -> FeatureRange:
    lo, hi = min(values), max(values)
    span = hi - lo
    margin = max(span * margin_ratio, MINIMUM_MARGINS.get(feature_name, 0.0))
    return FeatureRange(min=lo - margin, max=hi + margin)


# ==============================================================================
# CANDIDATE BASELINE ENVELOPE BUILDER
# ==============================================================================
# Explanation:
#   Synthesizes all 5 calibration target samples into a personalized CandidateBaseline.
#   Creates individual FeatureRange envelopes for:
#   - Head pose: yaw, pitch, roll
#   - Face position: center_x, center_y, width, height
#   - Gaze ratios: horizontal and vertical iris ratios
#   This custom envelope adapts to the candidate's specific desk, camera height, and posture.
# Inputs:
#   - samples: list of 5 CalibrationSample objects
#   - margin_ratio: fractional margin buffer (default 0.20)
# Returns:
#   - CandidateBaseline instance ready for real-time comparison
def build_candidate_baseline(
    samples: list[CalibrationSample], margin_ratio: float = DEFAULT_MARGIN_RATIO
) -> CandidateBaseline:
    """Build a personalized baseline envelope from calibration samples."""
    if len(samples) < 2:
        raise BaselineError("Need at least 2 calibration samples to build a baseline.")

    gaze_h_values = [s.gaze_horizontal_ratio for s in samples if s.gaze_horizontal_ratio is not None]
    gaze_v_values = [s.gaze_vertical_ratio for s in samples if s.gaze_vertical_ratio is not None]

    return CandidateBaseline(
        created_at=time.time(),
        sample_count=len(samples),
        yaw=_feature_range([s.yaw for s in samples], "yaw", margin_ratio),
        pitch=_feature_range([s.pitch for s in samples], "pitch", margin_ratio),
        roll=_feature_range([s.roll for s in samples], "roll", margin_ratio),
        face_center_x=_feature_range([s.face_center_x for s in samples], "face_center_x", margin_ratio),
        face_center_y=_feature_range([s.face_center_y for s in samples], "face_center_y", margin_ratio),
        face_width=_feature_range([s.face_width for s in samples], "face_width", margin_ratio),
        face_height=_feature_range([s.face_height for s in samples], "face_height", margin_ratio),
        gaze_horizontal_ratio=(
            _feature_range(gaze_h_values, "gaze_horizontal_ratio", margin_ratio) if gaze_h_values else None
        ),
        gaze_vertical_ratio=(
            _feature_range(gaze_v_values, "gaze_vertical_ratio", margin_ratio) if gaze_v_values else None
        ),
    )
