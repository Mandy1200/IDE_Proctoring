"""Step 16 — face enrollment / identity verification.

Kept architecturally separate from behavioral anomaly detection (see
behavior/temporal_engine.py) per the spec: identity checks answer "is
this the same person in frame," never "is this person cheating."

Face signatures are real pretrained FaceNet embeddings (see
face_embedding.py) — the one deliberate exception to "no ML model" in
this codebase, since identity matching genuinely needs a trained
embedding to be meaningfully accurate. The mismatch *threshold* below
is still an unvalidated prototype default (Development Rule #9)
pending real genuine/impostor trial data — see evaluate_identity.py,
which exists specifically to produce that data.
"""

from __future__ import annotations

import time

from proctor.core.models import (
    EnrollmentPose,
    FaceSignature,
    IdentityCheckResult,
    IdentityEnrollment,
)

# L2 distance between two L2-normalized 512-d FaceNet embeddings ranges
# roughly [0, 2]. This starting value is a commonly-cited rule of thumb
# for FaceNet/VGGFace2 embeddings, NOT tuned against this project's own
# data — see evaluate_identity.py to replace it with a real number.
DEFAULT_MISMATCH_THRESHOLD = 0.8


class IdentityError(ValueError):
    pass


# ==============================================================================
# L2 EMBEDDING DISTANCE CALCULATION
# ==============================================================================
# Explanation:
#   Computes the Euclidean (L2) distance between two 512-dimensional face vectors.
#   For unit-normalized vectors, Euclidean distance directly corresponds to cosine distance.
#   - 0.0: Identical face.
#   - < 0.8: Same person under different lighting or angles.
#   - >= 0.8: Suspected different person (impostor).
# Inputs:
#   - a, b: FaceSignature instances
# Returns:
#   - Float Euclidean distance
def _signature_distance(a: FaceSignature, b: FaceSignature) -> float:
    if len(a.embedding) != len(b.embedding):
        raise IdentityError("Embeddings have mismatched dimensionality; re-enroll.")
    return sum((x - y) ** 2 for x, y in zip(a.embedding, b.embedding)) ** 0.5


# ==============================================================================
# IDENTITY ENROLLMENT CONTAINER BUILDER
# ==============================================================================
# Explanation:
#   Validates that the mandatory CENTER reference pose is present and packages
#   all pose embeddings into a timestamped IdentityEnrollment object.
def build_enrollment(samples: dict[EnrollmentPose, FaceSignature]) -> IdentityEnrollment:
    """Package captured per-pose signatures into an IdentityEnrollment."""
    if EnrollmentPose.CENTER not in samples:
        raise IdentityError("Enrollment must include at least the CENTER pose.")
    return IdentityEnrollment(
        created_at=time.time(),
        samples={pose.value: signature for pose, signature in samples.items()},
    )


# ==============================================================================
# REAL-TIME IDENTITY VERIFICATION CHECK
# ==============================================================================
# Explanation:
#   Compares live frame face embedding against the enrolled reference signature:
#   - If 0 faces detected -> reports "no face detected".
#   - If > 1 faces detected -> flags identity_mismatch_suspected=True ("multiple faces").
#   - If 1 face detected -> computes Euclidean distance against enrolled CENTER pose.
#   - If distance >= threshold -> flags identity_mismatch_suspected=True.
# Inputs:
#   - enrollment: IdentityEnrollment ground-truth profile
#   - faces_detected: number of faces found in frame
#   - live_signature: 512-D embedding of the face in the current frame
#   - mismatch_threshold: distance cut-off (default 0.8)
# Returns:
#   - IdentityCheckResult object with mismatch flag, distance, and explanation
def check_identity(
    enrollment: IdentityEnrollment,
    faces_detected: int,
    live_signature: FaceSignature | None,
    timestamp: float | None = None,
    mismatch_threshold: float = DEFAULT_MISMATCH_THRESHOLD,
) -> IdentityCheckResult:
    """Compare one live face embedding against the enrolled CENTER reference.

    faces_detected comes from FaceLandmarkResult.face_count (populated
    by FaceLandmarker when configured with num_faces > 1) — with the
    default num_faces=1, this always reports at most 1 regardless of
    how many people are visible.
    """
    timestamp = timestamp if timestamp is not None else time.time()

    if faces_detected == 0:
        return IdentityCheckResult(timestamp=timestamp, faces_detected=0, reason="no face detected")

    if faces_detected > 1:
        return IdentityCheckResult(
            timestamp=timestamp,
            faces_detected=faces_detected,
            identity_mismatch_suspected=True,
            reason=f"{faces_detected} faces detected in frame",
        )

    if live_signature is None:
        return IdentityCheckResult(timestamp=timestamp, faces_detected=1, reason="face embedding unusable")

    reference = enrollment.samples.get(EnrollmentPose.CENTER.value)
    if reference is None:
        return IdentityCheckResult(timestamp=timestamp, faces_detected=1, reason="no CENTER reference enrolled")

    distance = _signature_distance(live_signature, reference)
    mismatch = distance >= mismatch_threshold
    return IdentityCheckResult(
        timestamp=timestamp,
        faces_detected=1,
        signature_distance=round(distance, 4),
        identity_mismatch_suspected=mismatch,
        reason=(
            f"embedding distance {distance:.3f} >= threshold {mismatch_threshold:.3f}"
            if mismatch
            else f"embedding distance {distance:.3f} within threshold {mismatch_threshold:.3f}"
        ),
    )
