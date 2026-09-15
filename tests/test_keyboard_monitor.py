from __future__ import annotations

from proctor.core.models import EventType
from proctor.perception.keyboard_monitor import KeyboardMonitor


def test_on_press_emits_keyboard_active_without_key_value() -> None:
    monitor = KeyboardMonitor()
    monitor._on_press(key="a")  # simulate a raw pynput callback directly, no real listener

    events = monitor.drain_events()
    assert len(events) == 1
    assert events[0].event_type == EventType.KEYBOARD_ACTIVE
    assert "key" not in events[0].data
    assert events[0].data == {}


def test_drain_events_clears_buffer() -> None:
    monitor = KeyboardMonitor()
    monitor._on_press(key="a")
    monitor.drain_events()
    assert monitor.drain_events() == []


def test_poll_idle_emits_once_after_threshold() -> None:
    monitor = KeyboardMonitor(idle_threshold_seconds=3.0)
    monitor._on_press(key="a")
    monitor.drain_events()

    monitor.poll_idle(now=1000.0 + 1.0)  # not idle yet relative to press "now" internally tracked via time.time()
    # Since _on_press used real time.time(), simulate idle by directly
    # manipulating internal state instead of relying on wall clock.
    monitor._last_press_time = 100.0

    monitor.poll_idle(now=100.0 + 1.0)
    assert monitor.drain_events() == []  # not idle yet

    monitor.poll_idle(now=100.0 + 3.5)
    events = monitor.drain_events()
    assert len(events) == 1
    assert events[0].event_type == EventType.KEYBOARD_IDLE

    # Should not emit a second idle event until another keypress resets it.
    monitor.poll_idle(now=100.0 + 10.0)
    assert monitor.drain_events() == []


def test_poll_idle_resets_after_new_press() -> None:
    monitor = KeyboardMonitor(idle_threshold_seconds=3.0)
    monitor._last_press_time = 100.0
    monitor.poll_idle(now=104.0)
    assert len(monitor.drain_events()) == 1

    monitor._on_press(key="b")  # new press should reset idle_event_emitted
    monitor.drain_events()
    monitor._last_press_time = 200.0
    monitor.poll_idle(now=204.0)
    assert len(monitor.drain_events()) == 1
