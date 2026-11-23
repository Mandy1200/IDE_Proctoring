from __future__ import annotations

from proctor.core.models import EventType
from proctor.perception.editor_monitor import EditorMonitor


def test_small_typed_change_is_keyboard_typing() -> None:
    monitor = EditorMonitor()
    event = monitor.on_text_change(chars_added=1, chars_removed=0, timestamp=1.0)
    assert event.event_type == EventType.KEYBOARD_TYPING
    assert event.data == {"chars_added": 1}


def test_deletion_is_delete_event() -> None:
    monitor = EditorMonitor()
    event = monitor.on_text_change(chars_added=0, chars_removed=5, timestamp=1.0)
    assert event.event_type == EventType.DELETE
    assert event.data == {"chars_removed": 5}


def test_explicit_paste_flag_wins_regardless_of_size() -> None:
    monitor = EditorMonitor()
    event = monitor.on_text_change(chars_added=2, chars_removed=0, explicit_paste=True, timestamp=1.0)
    assert event.event_type == EventType.PASTE


def test_large_unflagged_insertion_is_paste_by_size_heuristic() -> None:
    monitor = EditorMonitor(paste_min_chars=8)
    event = monitor.on_text_change(chars_added=10, chars_removed=0, timestamp=1.0)
    assert event.event_type == EventType.PASTE


def test_very_large_insertion_is_large_code_insertion_below_paste_threshold() -> None:
    # Only reachable if paste_min_chars is raised above large_insertion_min_chars.
    monitor = EditorMonitor(paste_min_chars=1000, large_insertion_min_chars=40)
    event = monitor.on_text_change(chars_added=100, chars_removed=0, timestamp=1.0)
    assert event.event_type == EventType.LARGE_CODE_INSERTION
    assert event.data == {"chars_added": 100}


def test_run_compile_submit_events() -> None:
    monitor = EditorMonitor()
    assert monitor.on_run(timestamp=1.0).event_type == EventType.RUN
    assert monitor.on_compile(timestamp=1.0).event_type == EventType.COMPILE
    assert monitor.on_submit(timestamp=1.0).event_type == EventType.SUBMIT


def test_default_thresholds_label_big_unflagged_insertion_as_large() -> None:
    event = EditorMonitor().on_text_change(chars_added=200, chars_removed=0, timestamp=1.0)
    assert event.event_type == EventType.LARGE_CODE_INSERTION


def test_explicit_paste_stays_paste_when_large() -> None:
    event = EditorMonitor().on_text_change(chars_added=200, chars_removed=0, explicit_paste=True, timestamp=1.0)
    assert event.event_type == EventType.PASTE
