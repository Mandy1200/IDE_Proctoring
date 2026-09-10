"""Plain JSON persistence for calibration data, baselines, and events.

Kept intentionally simple for the local prototype — one JSON file per
session/baseline. No database yet, per the Phase 1 scope.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from proctor.core.models import CalibrationSample, CandidateBaseline, Event, IdentityEnrollment

_CALIBRATION_SAMPLE_LIST = TypeAdapter(list[CalibrationSample])
_CANDIDATE_BASELINE = TypeAdapter(CandidateBaseline)
_EVENT_LIST = TypeAdapter(list[Event])
_IDENTITY_ENROLLMENT = TypeAdapter(IdentityEnrollment)


def save_calibration_samples(path: Path | str, samples: list[CalibrationSample]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _CALIBRATION_SAMPLE_LIST.dump_json(samples, indent=2)
    path.write_bytes(payload)


def load_calibration_samples(path: Path | str) -> list[CalibrationSample]:
    path = Path(path)
    data = json.loads(path.read_text())
    return _CALIBRATION_SAMPLE_LIST.validate_python(data)


def save_candidate_baseline(path: Path | str, baseline: CandidateBaseline) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _CANDIDATE_BASELINE.dump_json(baseline, indent=2)
    path.write_bytes(payload)


def load_candidate_baseline(path: Path | str) -> CandidateBaseline:
    path = Path(path)
    data = json.loads(path.read_text())
    return _CANDIDATE_BASELINE.validate_python(data)


def save_events(path: Path | str, events: list[Event]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _EVENT_LIST.dump_json(events, indent=2)
    path.write_bytes(payload)


def load_events(path: Path | str) -> list[Event]:
    path = Path(path)
    data = json.loads(path.read_text())
    return _EVENT_LIST.validate_python(data)


def save_identity_enrollment(path: Path | str, enrollment: IdentityEnrollment) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _IDENTITY_ENROLLMENT.dump_json(enrollment, indent=2)
    path.write_bytes(payload)


def load_identity_enrollment(path: Path | str) -> IdentityEnrollment:
    path = Path(path)
    data = json.loads(path.read_text())
    return _IDENTITY_ENROLLMENT.validate_python(data)
