"""Temporal-behavior-engine precision/recall harness — real ground
truth, no guessing.

The ground truth here is a human deliberately acting out a labeled
pattern during a recorded session (e.g. "from 00:14 to 00:22 I did the
look-away-then-paste pattern on purpose"), then writing down which time
windows were the deliberate test pattern. This module never invents
that label — it only compares the engine's ReviewEvents against
windows a human wrote down.

Expects:
  - an events file, as saved by run_baseline_activity.py or
    live_session.py --save-events
  - a labels file: a JSON list of
      {"start_seconds": 14.0, "end_seconds": 22.0, "note": "..."}
    where start_seconds/end_seconds are offsets from the first event's
    timestamp (i.e. "14 seconds into the recording"), not raw epoch
    time — much easier for a human to write down while watching a
    clock than epoch timestamps.

Anything not covered by a labeled window is implicitly "should not have
been flagged".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from proctor.behavior.temporal_engine import TemporalBehaviorEngine
from proctor.core.models import Event, ReviewEvent
from proctor.evaluation.metrics import BinaryConfusion


# ==============================================================================
# GROUND TRUTH ANOMALY WINDOW CONTAINER
# ==============================================================================
# Explanation:
#   Represents a human-verified time interval (start and end in seconds from
#   recording start) during which a deliberate test pattern occurred.
@dataclass
class LabeledWindow:
    start_seconds: float
    end_seconds: float
    note: str = ""


# ==============================================================================
# LABELED WINDOWS LOADER
# ==============================================================================
# Explanation:
#   Parses ground-truth JSON files specifying deliberate anomaly time windows.
def load_labels(path: Path) -> list[LabeledWindow]:
    data = json.loads(path.read_text())
    return [
        LabeledWindow(start_seconds=item["start_seconds"], end_seconds=item["end_seconds"], note=item.get("note", ""))
        for item in data
    ]


def _window_contains(window: LabeledWindow, offset_seconds: float) -> bool:
    return window.start_seconds <= offset_seconds <= window.end_seconds


# ==============================================================================
# TEMPORAL ENGINE EVALUATION FUNCTION
# ==============================================================================
# Explanation:
#   Replays an event stream through the TemporalBehaviorEngine and matches
#   its ReviewEvents against human-labeled ground-truth windows:
#   - True Positive (TP): A labeled anomaly window where a ReviewEvent fired.
#   - False Negative (FN): A labeled window that the engine missed.
#   - False Positive (FP): A ReviewEvent that fired outside any labeled window.
# Returns:
#   - (BinaryConfusion, review_events, missed_windows) tuple
def evaluate(
    events: list[Event], labels: list[LabeledWindow]
) -> tuple[BinaryConfusion, list[ReviewEvent], list[LabeledWindow]]:
    """Run the engine over `events` and score its ReviewEvents against
    `labels`.

    Returns (confusion, review_events, missed_windows). Confusion is at
    the granularity of "one labeled window" (recall side) combined with
    "one ReviewEvent" (precision side) — a window counts as a true
    positive if ANY ReviewEvent lands inside it; a ReviewEvent counts as
    a false positive if it lands inside NO labeled window.
    """
    if not events:
        return BinaryConfusion(), [], list(labels)

    start_time = min(e.timestamp for e in events)
    engine = TemporalBehaviorEngine()
    engine.process_events(events)
    review_events = engine.pop_review_events()

    confusion = BinaryConfusion()
    matched_windows: set[int] = set()

    for review in review_events:
        offset = review.timestamp - start_time
        hit_any = False
        for index, window in enumerate(labels):
            if _window_contains(window, offset):
                hit_any = True
                matched_windows.add(index)
        confusion.add(predicted_positive=True, actual_positive=hit_any)

    missed_windows: list[LabeledWindow] = []
    for index, window in enumerate(labels):
        if index not in matched_windows:
            confusion.add(predicted_positive=False, actual_positive=True)
            missed_windows.append(window)

    return confusion, review_events, missed_windows
