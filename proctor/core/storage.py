"""Plain JSON persistence for calibration data, baselines, and events.

Kept intentionally simple for the local prototype — one JSON file per
session/baseline. No database yet, per the Phase 1 scope.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from proctor.core.models import POSE_VERSION, CalibrationSample, CandidateBaseline, Event, IdentityEnrollment

# TypeAdapter singletons for performant Pydantic JSON validation/serialization
_CALIBRATION_SAMPLE_LIST = TypeAdapter(list[CalibrationSample])
_CANDIDATE_BASELINE = TypeAdapter(CandidateBaseline)
_EVENT_LIST = TypeAdapter(list[Event])
_IDENTITY_ENROLLMENT = TypeAdapter(IdentityEnrollment)


class EnrollmentFormatError(ValueError):
    pass


class CalibrationFormatError(ValueError):
    pass


def _require_pose_version(path: Path, records: list) -> None:
    # Checked on the raw JSON: the model default would hide a missing field.
    if any(not isinstance(r, dict) or r.get("pose_version") != POSE_VERSION for r in records):
        raise CalibrationFormatError(
            f"{path} was recorded with outdated head angles. Recalibrate with: "
            "python -m proctor.calibrate, then python -m proctor.build_baseline"
        )


# ==============================================================================
# CALIBRATION SAMPLE PERSISTENCE
# ==============================================================================
# Explanation:
#   Serializes a list of CalibrationSample objects into a pretty-printed JSON file.
# Inputs:
#   - path: target file path
#   - samples: list of recorded CalibrationSample objects
def save_calibration_samples(path: Path | str, samples: list[CalibrationSample]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _CALIBRATION_SAMPLE_LIST.dump_json(samples, indent=2)
    path.write_bytes(payload)


# Explanation:
#   Loads and validates a list of CalibrationSample objects from a JSON file.
# Inputs:
#   - path: path to JSON file
# Returns:
#   - list of validated CalibrationSample instances
def load_calibration_samples(path: Path | str) -> list[CalibrationSample]:
    path = Path(path)
    data = json.loads(path.read_text())
    _require_pose_version(path, data if isinstance(data, list) else [data])
    return _CALIBRATION_SAMPLE_LIST.validate_python(data)


# ==============================================================================
# CANDIDATE BASELINE PERSISTENCE
# ==============================================================================
# Explanation:
#   Serializes a CandidateBaseline object (signal envelopes) into a JSON file.
# Inputs:
#   - path: target file path
#   - baseline: CandidateBaseline instance
def save_candidate_baseline(path: Path | str, baseline: CandidateBaseline) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _CANDIDATE_BASELINE.dump_json(baseline, indent=2)
    path.write_bytes(payload)


# Explanation:
#   Loads and validates a CandidateBaseline object from a JSON file.
# Inputs:
#   - path: path to JSON file
# Returns:
#   - validated CandidateBaseline instance
def load_candidate_baseline(path: Path | str) -> CandidateBaseline:
    path = Path(path)
    data = json.loads(path.read_text())
    _require_pose_version(path, [data])
    return _CANDIDATE_BASELINE.validate_python(data)


# ==============================================================================
# EVENT STREAM PERSISTENCE
# ==============================================================================
# Explanation:
#   Serializes an ordered list of session Event objects into a JSON file.
# Inputs:
#   - path: target file path
#   - events: list of Event objects
def save_events(path: Path | str, events: list[Event]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _EVENT_LIST.dump_json(events, indent=2)
    path.write_bytes(payload)


# Explanation:
#   Loads and validates a list of Event objects from a JSON file.
# Inputs:
#   - path: path to JSON file
# Returns:
#   - list of validated Event instances
def load_events(path: Path | str) -> list[Event]:
    path = Path(path)
    data = json.loads(path.read_text())
    return _EVENT_LIST.validate_python(data)


# ==============================================================================
# IDENTITY ENROLLMENT PERSISTENCE
# ==============================================================================
# Explanation:
#   Serializes an IdentityEnrollment object containing multi-pose face embeddings.
# Inputs:
#   - path: target file path
#   - enrollment: IdentityEnrollment instance
def save_identity_enrollment(path: Path | str, enrollment: IdentityEnrollment) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _IDENTITY_ENROLLMENT.dump_json(enrollment, indent=2)
    path.write_bytes(payload)


# Explanation:
#   Loads and validates an IdentityEnrollment object from a JSON file.
# Inputs:
#   - path: path to JSON file
# Returns:
#   - validated IdentityEnrollment instance
def load_identity_enrollment(path: Path | str) -> IdentityEnrollment:
    path = Path(path)
    data = json.loads(path.read_text())
    try:
        return _IDENTITY_ENROLLMENT.validate_python(data)
    except ValidationError as exc:
        raise EnrollmentFormatError(
            f"{path} is not a valid face enrollment (it may use the old format). "
            "Re-enroll with: python -m proctor.enroll_identity"
        ) from exc
