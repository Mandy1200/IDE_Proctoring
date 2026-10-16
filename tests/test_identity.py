from __future__ import annotations

import pytest

from proctor.core.models import EnrollmentPose, FaceSignature
from proctor.perception.identity import IdentityError, build_enrollment, check_identity


def _signature(values: list[float]) -> FaceSignature:
    return FaceSignature(embedding=values)


def test_build_enrollment_requires_center() -> None:
    with pytest.raises(IdentityError):
        build_enrollment({EnrollmentPose.LEFT: _signature([1.0, 0.0])})


def test_build_enrollment_succeeds_with_center() -> None:
    signature = _signature([1.0, 0.0, 0.0])
    enrollment = build_enrollment({EnrollmentPose.CENTER: signature})
    assert enrollment.samples["CENTER"] == signature


def test_check_identity_no_face_detected() -> None:
    enrollment = build_enrollment({EnrollmentPose.CENTER: _signature([1.0, 0.0])})
    check = check_identity(enrollment, faces_detected=0, live_signature=None, timestamp=1.0)
    assert check.faces_detected == 0
    assert not check.identity_mismatch_suspected


def test_check_identity_multiple_faces_flagged() -> None:
    enrollment = build_enrollment({EnrollmentPose.CENTER: _signature([1.0, 0.0])})
    check = check_identity(enrollment, faces_detected=2, live_signature=_signature([1.0, 0.0]), timestamp=1.0)
    assert check.faces_detected == 2
    assert check.identity_mismatch_suspected


def test_check_identity_unusable_signature() -> None:
    enrollment = build_enrollment({EnrollmentPose.CENTER: _signature([1.0, 0.0])})
    check = check_identity(enrollment, faces_detected=1, live_signature=None, timestamp=1.0)
    assert not check.identity_mismatch_suspected
    assert "unusable" in check.reason


def test_check_identity_missing_center_reference() -> None:
    # Built directly (bypassing build_enrollment's CENTER requirement) to
    # exercise check_identity's own defensive check.
    from proctor.core.models import IdentityEnrollment

    enrollment = IdentityEnrollment(created_at=0.0, samples={"LEFT": _signature([1.0, 0.0])})
    check = check_identity(enrollment, faces_detected=1, live_signature=_signature([1.0, 0.0]), timestamp=1.0)
    assert "no CENTER reference" in check.reason


def test_check_identity_identical_embeddings_within_threshold() -> None:
    reference = _signature([1.0, 0.0, 0.0])
    enrollment = build_enrollment({EnrollmentPose.CENTER: reference})

    check = check_identity(enrollment, faces_detected=1, live_signature=reference, timestamp=1.0)
    assert not check.identity_mismatch_suspected
    assert check.signature_distance == pytest.approx(0.0)


def test_check_identity_distant_embedding_flagged() -> None:
    reference = _signature([1.0, 0.0, 0.0])
    enrollment = build_enrollment({EnrollmentPose.CENTER: reference})
    different = _signature([0.0, 1.0, 0.0])  # orthogonal unit vector -> L2 distance sqrt(2)

    check = check_identity(
        enrollment, faces_detected=1, live_signature=different, timestamp=1.0, mismatch_threshold=0.5
    )
    assert check.identity_mismatch_suspected
    # signature_distance is rounded to 4 decimals by check_identity for
    # display, so compare with a tolerance matching that rounding.
    assert check.signature_distance == pytest.approx(2**0.5, abs=1e-4)


def test_check_identity_mismatched_embedding_dimensionality_raises() -> None:
    enrollment = build_enrollment({EnrollmentPose.CENTER: _signature([1.0, 0.0, 0.0])})
    with pytest.raises(IdentityError):
        check_identity(enrollment, faces_detected=1, live_signature=_signature([1.0, 0.0]), timestamp=1.0)
