from __future__ import annotations

import pytest

from proctor.behavior.timing_analysis import keyboard_idle_durations, mouse_interaction_intervals
from proctor.core.models import Event, EventType


def test_mouse_interaction_intervals_computes_gaps_in_order() -> None:
    events = [
        Event(timestamp=5.0, event_type=EventType.MOUSE_CLICK, data={}),
        Event(timestamp=1.0, event_type=EventType.MOUSE_MOVE, data={}),
        Event(timestamp=3.0, event_type=EventType.MOUSE_MOVE, data={}),
    ]
    intervals = mouse_interaction_intervals(events)
    assert intervals == pytest.approx([2.0, 2.0])


def test_mouse_interaction_intervals_ignores_other_event_types() -> None:
    events = [
        Event(timestamp=1.0, event_type=EventType.KEYBOARD_ACTIVE, data={}),
        Event(timestamp=2.0, event_type=EventType.MOUSE_MOVE, data={}),
    ]
    assert mouse_interaction_intervals(events) == []


def test_mouse_interaction_intervals_empty_for_fewer_than_two_events() -> None:
    events = [Event(timestamp=1.0, event_type=EventType.MOUSE_MOVE, data={})]
    assert mouse_interaction_intervals(events) == []


def test_keyboard_idle_durations_extracted_in_order() -> None:
    events = [
        Event(timestamp=10.0, event_type=EventType.KEYBOARD_IDLE, data={"idle_seconds": 3.5}),
        Event(timestamp=5.0, event_type=EventType.KEYBOARD_IDLE, data={"idle_seconds": 4.1}),
    ]
    assert keyboard_idle_durations(events) == [4.1, 3.5]


def test_keyboard_idle_durations_ignores_events_without_the_field() -> None:
    events = [Event(timestamp=1.0, event_type=EventType.KEYBOARD_IDLE, data={})]
    assert keyboard_idle_durations(events) == []
