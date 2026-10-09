from __future__ import annotations

from pathlib import Path

import pytest

from proctor.core.models import Event, EventType
from proctor.evaluation.temporal_engine_accuracy import LabeledWindow, evaluate, load_labels


def _gaze_event(t: float, direction: str) -> Event:
    return Event(timestamp=t, event_type=EventType.GAZE_CHANGE, data={"state": direction})


def _repeated_cycle_events(base: float = 1_000_000.0) -> list[Event]:
    """The exact spec pattern, three times, guaranteed to raise one ReviewEvent."""
    events: list[Event] = []
    for away_t, return_t, answer_t in [(0.0, 1.0, 1.2), (5.0, 6.0, 6.3), (10.0, 11.0, 11.1)]:
        events.append(_gaze_event(base + away_t, "DOWN"))
        events.append(_gaze_event(base + return_t, "SCREEN"))
        events.append(Event(timestamp=base + answer_t, event_type=EventType.MOUSE_CLICK, data={}))
    return events


def test_load_labels_parses_json(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text('[{"start_seconds": 5.0, "end_seconds": 12.0, "note": "cheat pattern"}]')
    labels = load_labels(path)
    assert labels == [LabeledWindow(start_seconds=5.0, end_seconds=12.0, note="cheat pattern")]


def test_load_labels_note_defaults_to_empty(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text('[{"start_seconds": 0.0, "end_seconds": 1.0}]')
    labels = load_labels(path)
    assert labels[0].note == ""


def test_evaluate_true_positive_when_window_covers_the_review_event() -> None:
    base = 1_000_000.0
    events = _repeated_cycle_events(base)
    # The review event fires at the 3rd cycle's answer, offset 11.1s.
    labels = [LabeledWindow(start_seconds=10.0, end_seconds=12.0, note="cheat pattern")]

    confusion, reviews, missed = evaluate(events, labels)

    assert len(reviews) == 1
    assert confusion.true_positive == 1
    assert confusion.false_negative == 0
    assert missed == []


def test_evaluate_false_negative_when_no_review_event_in_window() -> None:
    base = 1_000_000.0
    events = [
        _gaze_event(base + 0.0, "DOWN"),
        _gaze_event(base + 1.0, "SCREEN"),
    ]  # a single benign look-away, never triggers a review event
    labels = [LabeledWindow(start_seconds=0.0, end_seconds=2.0, note="supposedly suspicious")]

    confusion, reviews, missed = evaluate(events, labels)

    assert reviews == []
    assert confusion.false_negative == 1
    assert len(missed) == 1


def test_evaluate_false_positive_when_review_event_outside_all_windows() -> None:
    base = 1_000_000.0
    events = _repeated_cycle_events(base)
    # Label a window far from where the review event actually happened.
    labels = [LabeledWindow(start_seconds=50.0, end_seconds=60.0, note="wrong window")]

    confusion, reviews, missed = evaluate(events, labels)

    assert len(reviews) == 1
    assert confusion.false_positive == 1
    assert confusion.true_positive == 0
    assert len(missed) == 1


def test_evaluate_no_events_returns_empty_results() -> None:
    labels = [LabeledWindow(start_seconds=0.0, end_seconds=1.0)]
    confusion, reviews, missed = evaluate([], labels)
    assert reviews == []
    assert missed == labels
    assert confusion.total == 0
