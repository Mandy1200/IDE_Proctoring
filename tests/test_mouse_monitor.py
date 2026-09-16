from __future__ import annotations

from proctor.core.models import EventType
from proctor.perception.mouse_monitor import MouseMonitor


def test_on_click_press_emits_event() -> None:
    monitor = MouseMonitor()
    monitor._on_click(10, 20, "Button.left", pressed=True)

    events = monitor.drain_events()
    assert len(events) == 1
    assert events[0].event_type == EventType.MOUSE_CLICK
    assert events[0].data == {"x": 10, "y": 20, "button": "Button.left"}


def test_on_click_release_emits_nothing() -> None:
    monitor = MouseMonitor()
    monitor._on_click(10, 20, "Button.left", pressed=False)
    assert monitor.drain_events() == []


def test_on_move_throttles_rapid_events() -> None:
    monitor = MouseMonitor(move_event_min_interval_seconds=1000.0)  # effectively never re-fires in this test
    monitor._on_move(1, 1)
    monitor._on_move(2, 2)
    monitor._on_move(3, 3)

    events = monitor.drain_events()
    assert len(events) == 1
    assert events[0].event_type == EventType.MOUSE_MOVE
    assert events[0].data == {"x": 1, "y": 1}


def test_on_move_allows_event_after_interval_elapses() -> None:
    monitor = MouseMonitor(move_event_min_interval_seconds=0.0)
    monitor._on_move(1, 1)
    monitor._on_move(2, 2)

    events = monitor.drain_events()
    assert len(events) == 2
