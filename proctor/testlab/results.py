"""Aggregates saved real sessions into per-scenario results."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from proctor.testlab.scenarios import SCENARIOS
from proctor.testlab.session import SCHEMA_VERSION

TARGET_PARTICIPANTS = 10


def wilson_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    if total == 0:
        return None
    p = passed / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def load_records(data_dir: Path) -> list[dict]:
    records = []
    for path in sorted(data_dir.glob("*.json")):
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return records


def _eligible(record: dict) -> bool:
    return record.get("schema_version") == SCHEMA_VERSION and record.get("data_source") == "live_camera" and record.get("status") == "completed" and record.get("metadata", {}).get("consent") is True


def aggregate(records: list[dict]) -> dict:
    eligible = [r for r in records if _eligible(r)]
    trials = [(r, t) for r in eligible for t in r.get("trials", []) if t.get("valid") and t.get("passed") is not None]
    rows = []
    for scenario in SCENARIOS:
        matching = [t for _, t in trials if t["scenario"] == scenario.id]
        passed = sum(1 for t in matching if t["passed"])
        interval = wilson_interval(passed, len(matching))
        rows.append({"id": scenario.id, "group": scenario.group, "title": scenario.title, "passed": passed, "total": len(matching),
                     "rate": passed / len(matching) if matching else None, "low": interval[0] if interval else None, "high": interval[1] if interval else None,
                     "participants": len({r["metadata"]["participant_id"] for r, t in trials if t["scenario"] == scenario.id})})

    def distances(scenario_id: str) -> list[float]:
        output = []
        for record in eligible:
            for trial in record.get("trials", []):
                if trial["scenario"] == scenario_id and trial.get("valid"):
                    output += [s["distance"] for s in record.get("samples", []) if "distance" in s and trial["start"] <= s["t"] <= trial["end"]]
        return output

    def spread(values: list[float]) -> dict | None:
        return {"n": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)} if values else None

    exams = [r["exam"] for r in eligible if r.get("exam") and r["exam"].get("counted")]
    exam_seconds = sum(e["end"] - e["start"] for e in exams)
    exam_reviews = sum(e.get("reviews", 0) for e in exams)
    participants = {}
    for record, trial in trials:
        row = participants.setdefault(record["metadata"]["participant_id"], {"participant_id": record["metadata"]["participant_id"], "passed": 0, "total": 0})
        row["total"] += 1
        row["passed"] += 1 if trial["passed"] else 0
    return {
        "sessions": len(eligible), "excluded_sessions": len(records) - len(eligible),
        "participants": len({r["metadata"]["participant_id"] for r in eligible}), "target_participants": TARGET_PARTICIPANTS,
        "valid_trials": len(trials), "scenarios": rows, "per_participant": sorted(participants.values(), key=lambda p: p["participant_id"]),
        "identity": {"genuine": spread(distances("same_person")), "different": spread(distances("swap_person"))},
        "natural_exam": {"counted_exams": len(exams), "minutes": exam_seconds / 60, "reviews": exam_reviews,
                         "reviews_per_30_min": exam_reviews / (exam_seconds / 1800) if exam_seconds else None},
    }
