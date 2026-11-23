from __future__ import annotations

import pytest

from proctor.behavior.temporal_engine import TemporalBehaviorEngine
from proctor.core.models import BehaviorState, Event, EventType, QuestionCategory, QuestionDifficulty, QuestionMetadata


def _gaze_event(t: float, direction: str) -> Event:
    return Event(timestamp=t, event_type=EventType.GAZE_CHANGE, data={"state": direction})


def _activity_event(t: float, kind: EventType = EventType.KEYBOARD_ACTIVE) -> Event:
    return Event(timestamp=t, event_type=kind)


def test_initial_state_is_normal() -> None:
    engine = TemporalBehaviorEngine()
    assert engine.current_state == BehaviorState.NORMAL


def test_activity_transitions_normal_to_interacting() -> None:
    engine = TemporalBehaviorEngine()
    change = engine.process_event(_activity_event(1.0))
    assert change is not None
    assert change.state == BehaviorState.INTERACTING


def test_single_long_look_away_becomes_thinking_not_anomaly() -> None:
    """A DSA candidate looking down for 30s to think must stay
    descriptive (LOOKING_AWAY -> THINKING) and never raise a review
    event just from duration alone."""
    engine = TemporalBehaviorEngine(thinking_threshold_seconds=5.0, returning_window_seconds=1.5)

    change = engine.process_event(_gaze_event(0.0, "DOWN"))
    assert change is not None and change.state == BehaviorState.LOOKING_AWAY

    assert engine.tick(3.0) is None  # not long enough yet

    promoted = engine.tick(6.0)
    assert promoted is not None and promoted.state == BehaviorState.THINKING

    returned = engine.process_event(_gaze_event(35.0, "SCREEN"))
    assert returned is not None
    assert returned.state == BehaviorState.RETURNING_TO_SCREEN
    assert "35.0s" in returned.reason

    settled = engine.tick(35.0 + 1.5)
    assert settled is not None and settled.state == BehaviorState.NORMAL

    assert engine.pop_review_events() == []


def test_repeated_look_away_answer_cycle_triggers_review() -> None:
    """The exact pattern from the spec: LOOK DOWN -> RETURN -> CLICK
    ANSWER, repeated. Third occurrence within the window should raise
    exactly one ReviewEvent and move to POTENTIAL_ANOMALY."""
    engine = TemporalBehaviorEngine(
        answer_after_return_window_seconds=2.0,
        cycle_repeat_window_seconds=45.0,
        cycle_repeat_count_threshold=3,
    )

    cycles = [(0.0, 1.0, 1.2), (5.0, 6.0, 6.3), (10.0, 11.0, 11.1)]
    last_change = None
    for away_t, return_t, answer_t in cycles:
        engine.process_event(_gaze_event(away_t, "DOWN"))
        engine.process_event(_gaze_event(return_t, "SCREEN"))
        last_change = engine.process_event(_activity_event(answer_t, EventType.MOUSE_CLICK))

    assert last_change is not None
    assert last_change.state == BehaviorState.POTENTIAL_ANOMALY

    reviews = engine.pop_review_events()
    assert len(reviews) == 1
    assert reviews[0].category == "REPEATED_LOOK_AWAY_ANSWER_CYCLE"
    assert reviews[0].occurrence_count == 3


def test_cycles_outside_repeat_window_do_not_accumulate() -> None:
    engine = TemporalBehaviorEngine(
        answer_after_return_window_seconds=2.0,
        cycle_repeat_window_seconds=10.0,  # short window
        cycle_repeat_count_threshold=3,
    )

    # Cycles spaced 20s apart -> never more than one inside a 10s window.
    cycles = [(0.0, 1.0, 1.2), (20.0, 21.0, 21.2), (40.0, 41.0, 41.2)]
    for away_t, return_t, answer_t in cycles:
        engine.process_event(_gaze_event(away_t, "DOWN"))
        engine.process_event(_gaze_event(return_t, "SCREEN"))
        engine.process_event(_activity_event(answer_t, EventType.MOUSE_CLICK))

    assert engine.pop_review_events() == []


def test_no_answer_after_return_never_counts_as_cycle() -> None:
    engine = TemporalBehaviorEngine(
        returning_window_seconds=1.5,
        answer_after_return_window_seconds=2.0,
        cycle_repeat_count_threshold=3,
    )

    for away_t, return_t in [(0.0, 1.0), (10.0, 11.0), (20.0, 21.0)]:
        engine.process_event(_gaze_event(away_t, "DOWN"))
        engine.process_event(_gaze_event(return_t, "SCREEN"))
        engine.tick(return_t + 1.5)  # settle with no activity

    assert engine.pop_review_events() == []
    assert engine.current_state == BehaviorState.NORMAL


def test_process_events_batch_matches_sequential_calls() -> None:
    engine_batch = TemporalBehaviorEngine()
    events = [
        _gaze_event(1.0, "SCREEN"),  # deliberately out of order
        _gaze_event(0.0, "DOWN"),
    ]
    changes = engine_batch.process_events(events)
    assert [c.state for c in changes] == [BehaviorState.LOOKING_AWAY, BehaviorState.RETURNING_TO_SCREEN]


def test_gaze_deviation_timing_metric_emitted_on_return() -> None:
    engine = TemporalBehaviorEngine()
    engine.process_event(_gaze_event(0.0, "DOWN"))
    engine.process_event(_gaze_event(4.5, "SCREEN"))

    metrics = engine.pop_timing_metrics()
    deviation_metrics = [m for m in metrics if m.kind == "GAZE_DEVIATION"]
    assert len(deviation_metrics) == 1
    assert deviation_metrics[0].gaze_deviation_duration_seconds == 4.5


def test_cycle_timing_metric_has_duration_and_gap_to_activity() -> None:
    engine = TemporalBehaviorEngine(answer_after_return_window_seconds=2.0)
    engine.process_event(_gaze_event(0.0, "DOWN"))
    engine.process_event(_gaze_event(1.0, "SCREEN"))
    engine.process_event(_activity_event(1.4, EventType.MOUSE_CLICK))

    metrics = engine.pop_timing_metrics()
    cycle_metrics = [m for m in metrics if m.kind == "LOOK_AWAY_ANSWER_CYCLE"]
    assert len(cycle_metrics) == 1
    metric = cycle_metrics[0]
    assert metric.gaze_deviation_duration_seconds == 1.0
    assert metric.time_between_return_and_activity_seconds == pytest.approx(0.4)
    assert metric.time_since_previous_cycle_seconds is None  # first cycle, nothing before it
    assert metric.cycle_count_in_window == 1


def test_cycle_timing_metric_tracks_gap_to_previous_and_rolling_count() -> None:
    engine = TemporalBehaviorEngine(answer_after_return_window_seconds=2.0, cycle_repeat_window_seconds=45.0)
    for away_t, return_t, answer_t in [(0.0, 1.0, 1.2), (5.0, 6.0, 6.3)]:
        engine.process_event(_gaze_event(away_t, "DOWN"))
        engine.process_event(_gaze_event(return_t, "SCREEN"))
        engine.process_event(_activity_event(answer_t, EventType.MOUSE_CLICK))

    metrics = [m for m in engine.pop_timing_metrics() if m.kind == "LOOK_AWAY_ANSWER_CYCLE"]
    assert len(metrics) == 2
    assert metrics[0].time_since_previous_cycle_seconds is None
    assert metrics[0].cycle_count_in_window == 1
    assert metrics[1].time_since_previous_cycle_seconds == pytest.approx(6.3 - 1.2)
    assert metrics[1].cycle_count_in_window == 2


def test_timing_metrics_keep_accumulating_after_review_event_fires() -> None:
    """Unlike the ReviewEvent-count reset, continuous timing metrics
    should keep reporting rolling counts even after an anomaly fires."""
    engine = TemporalBehaviorEngine(
        answer_after_return_window_seconds=2.0, cycle_repeat_window_seconds=45.0, cycle_repeat_count_threshold=3
    )
    cycles = [(0.0, 1.0, 1.2), (5.0, 6.0, 6.3), (10.0, 11.0, 11.1), (15.0, 16.0, 16.2)]
    for away_t, return_t, answer_t in cycles:
        engine.process_event(_gaze_event(away_t, "DOWN"))
        engine.process_event(_gaze_event(return_t, "SCREEN"))
        engine.process_event(_activity_event(answer_t, EventType.MOUSE_CLICK))

    metrics = [m for m in engine.pop_timing_metrics() if m.kind == "LOOK_AWAY_ANSWER_CYCLE"]
    assert [m.cycle_count_in_window for m in metrics] == [1, 2, 3, 4]
    assert len(engine.pop_review_events()) == 1  # only fired once, at the 3rd cycle


def test_keyboard_idle_event_produces_timing_metric() -> None:
    engine = TemporalBehaviorEngine()
    engine.process_event(Event(timestamp=10.0, event_type=EventType.KEYBOARD_IDLE, data={"idle_seconds": 4.2}))

    metrics = engine.pop_timing_metrics()
    assert len(metrics) == 1
    assert metrics[0].kind == "KEYBOARD_IDLE"
    assert metrics[0].keyboard_idle_duration_seconds == 4.2


def test_set_current_question_tags_timing_metrics() -> None:
    engine = TemporalBehaviorEngine()
    engine.set_current_question(
        QuestionMetadata(question_id=42, type="CODING", category=QuestionCategory.CODING, difficulty=QuestionDifficulty.HARD)
    )
    engine.process_event(_gaze_event(0.0, "DOWN"))
    engine.process_event(_gaze_event(1.0, "SCREEN"))

    metrics = engine.pop_timing_metrics()
    assert all(m.question_id == 42 for m in metrics)


def test_question_started_event_sets_context() -> None:
    engine = TemporalBehaviorEngine()
    question_event = Event(
        timestamp=0.0,
        event_type=EventType.QUESTION_STARTED,
        data={"question_id": 7, "type": "MCQ", "category": "ENGLISH", "difficulty": "EASY"},
    )
    engine.process_event(question_event)
    engine.process_event(_gaze_event(1.0, "DOWN"))
    engine.process_event(_gaze_event(2.0, "SCREEN"))

    metrics = engine.pop_timing_metrics()
    assert all(m.question_id == 7 for m in metrics)


def test_review_event_includes_question_context_and_note() -> None:
    engine = TemporalBehaviorEngine(cycle_repeat_count_threshold=3)
    engine.set_current_question(
        QuestionMetadata(question_id=5, type="MCQ", category=QuestionCategory.MCQ, difficulty=QuestionDifficulty.EASY)
    )
    for away_t, return_t, answer_t in [(0.0, 1.0, 1.2), (5.0, 6.0, 6.3), (10.0, 11.0, 11.1)]:
        engine.process_event(_gaze_event(away_t, "DOWN"))
        engine.process_event(_gaze_event(return_t, "SCREEN"))
        engine.process_event(_activity_event(answer_t, EventType.MOUSE_CLICK))

    reviews = engine.pop_review_events()
    assert len(reviews) == 1
    assert reviews[0].details["question"]["question_id"] == 5
    assert "noteworthy" in reviews[0].details["context_note"].lower()


def test_no_question_context_when_none_set() -> None:
    engine = TemporalBehaviorEngine(cycle_repeat_count_threshold=3)
    for away_t, return_t, answer_t in [(0.0, 1.0, 1.2), (5.0, 6.0, 6.3), (10.0, 11.0, 11.1)]:
        engine.process_event(_gaze_event(away_t, "DOWN"))
        engine.process_event(_gaze_event(return_t, "SCREEN"))
        engine.process_event(_activity_event(answer_t, EventType.MOUSE_CLICK))

    reviews = engine.pop_review_events()
    assert "question" not in reviews[0].details
    metrics = [m for m in engine.pop_timing_metrics() if m.kind == "LOOK_AWAY_ANSWER_CYCLE"]
    assert all(m.question_id is None for m in metrics)


def test_unattended_paste_after_lookaway_triggers_review() -> None:
    """The Step 14 pattern: LOOK DOWN -> no keyboard activity -> RETURN
    -> large code insertion. A single occurrence should be flagged."""
    engine = TemporalBehaviorEngine()
    engine.process_event(_gaze_event(0.0, "DOWN"))
    engine.process_event(_gaze_event(3.0, "SCREEN"))
    change = engine.process_event(Event(timestamp=3.5, event_type=EventType.PASTE, data={"chars_added": 120}))

    assert change is not None
    assert change.state == BehaviorState.POTENTIAL_ANOMALY

    reviews = engine.pop_review_events()
    assert len(reviews) == 1
    assert reviews[0].category == "LOOK_AWAY_THEN_CODE_INSERTION"
    assert reviews[0].occurrence_count == 1
    assert reviews[0].details["editor_event"] == "PASTE"
    assert reviews[0].details["chars_added"] == 120


def test_paste_with_keyboard_activity_during_lookaway_does_not_trigger() -> None:
    """If the candidate typed/clicked while away (e.g. still on the
    editor, just glancing at notes briefly), a later paste shouldn't be
    flagged as 'unattended'."""
    engine = TemporalBehaviorEngine()
    engine.process_event(_gaze_event(0.0, "DOWN"))
    engine.process_event(_activity_event(1.0, EventType.KEYBOARD_ACTIVE))  # activity while away
    engine.process_event(_gaze_event(3.0, "SCREEN"))
    change = engine.process_event(Event(timestamp=3.5, event_type=EventType.PASTE, data={"chars_added": 120}))

    assert change is not None
    assert change.state == BehaviorState.INTERACTING
    assert engine.pop_review_events() == []


def test_paste_long_after_return_does_not_trigger() -> None:
    engine = TemporalBehaviorEngine()
    engine.process_event(_gaze_event(0.0, "DOWN"))
    engine.process_event(_gaze_event(3.0, "SCREEN"))
    engine.tick(3.0 + 5.0)  # settle, well past the unattended-insertion window
    engine.process_event(Event(timestamp=10.0, event_type=EventType.PASTE, data={"chars_added": 120}))

    assert engine.pop_review_events() == []


def test_ordinary_typing_transitions_to_interacting() -> None:
    engine = TemporalBehaviorEngine()
    change = engine.process_event(Event(timestamp=1.0, event_type=EventType.KEYBOARD_TYPING, data={"chars_added": 1}))
    assert change is not None
    assert change.state == BehaviorState.INTERACTING



def _look_away_and_return(engine: TemporalBehaviorEngine) -> None:
    engine.process_event(_gaze_event(0.0, "DOWN"))
    engine.process_event(_gaze_event(3.0, "SCREEN"))


def test_paste_shortcut_keypress_does_not_hide_unattended_paste() -> None:
    engine = TemporalBehaviorEngine()
    _look_away_and_return(engine)
    engine.process_event(_activity_event(3.3, EventType.KEYBOARD_ACTIVE))
    change = engine.process_event(Event(timestamp=3.4, event_type=EventType.PASTE, data={"chars_added": 200}))

    assert change is not None and change.state == BehaviorState.POTENTIAL_ANOMALY
    assert [r.category for r in engine.pop_review_events()] == ["LOOK_AWAY_THEN_CODE_INSERTION"]


def test_paste_after_settling_inside_window_is_still_flagged() -> None:
    engine = TemporalBehaviorEngine(returning_window_seconds=1.5)
    _look_away_and_return(engine)
    engine.tick(4.6)
    engine.process_event(Event(timestamp=4.8, event_type=EventType.PASTE, data={"chars_added": 200}))
    assert len(engine.pop_review_events()) == 1


def test_real_typing_after_return_clears_paste_correlation() -> None:
    engine = TemporalBehaviorEngine()
    _look_away_and_return(engine)
    engine.process_event(Event(timestamp=3.2, event_type=EventType.KEYBOARD_TYPING, data={"chars_added": 3}))
    engine.process_event(Event(timestamp=3.5, event_type=EventType.PASTE, data={"chars_added": 200}))
    assert engine.pop_review_events() == []


def test_one_look_away_flags_only_one_paste() -> None:
    engine = TemporalBehaviorEngine()
    _look_away_and_return(engine)
    engine.process_event(Event(timestamp=3.4, event_type=EventType.PASTE, data={"chars_added": 200}))
    engine.process_event(Event(timestamp=3.6, event_type=EventType.PASTE, data={"chars_added": 200}))
    assert len(engine.pop_review_events()) == 1
