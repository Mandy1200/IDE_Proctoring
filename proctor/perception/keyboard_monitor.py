"""Keyboard activity monitoring.

Tracks *timing* of key presses only — never which keys were pressed.
For the proctoring engine we need activity/idle timing, not keystroke
content, so no key values are ever stored (no passwords, no typed
answers). Runs independently of any decision logic; it just produces
timestamped KEYBOARD_ACTIVE / KEYBOARD_IDLE events for the unified
event stream (see core.models.Event).
"""

from __future__ import annotations

import threading
import time
from collections import deque

from pynput import keyboard

from proctor.core.models import Event, EventType

IDLE_THRESHOLD_SECONDS = 3.0


class KeyboardMonitor:
    """Starts a background OS key listener and buffers structured events.

    Call poll_idle() periodically (e.g. once per camera frame) so a
    KEYBOARD_IDLE event gets emitted once idle_threshold_seconds has
    elapsed since the last keypress. Call drain_events() to retrieve
    and clear whatever has been buffered since the last call.
    """

    def __init__(self, idle_threshold_seconds: float = IDLE_THRESHOLD_SECONDS) -> None:
        self._idle_threshold = idle_threshold_seconds
        self._events: deque[Event] = deque()
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None
        self._last_press_time: float | None = None
        self._idle_event_emitted = False

    def start(self) -> None:
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def _on_press(self, key: object) -> None:
        now = time.time()
        with self._lock:
            self._last_press_time = now
            self._idle_event_emitted = False
            self._events.append(Event(timestamp=now, event_type=EventType.KEYBOARD_ACTIVE))

    def poll_idle(self, now: float | None = None) -> None:
        now = now if now is not None else time.time()
        with self._lock:
            if self._last_press_time is None or self._idle_event_emitted:
                return
            idle_for = now - self._last_press_time
            if idle_for >= self._idle_threshold:
                self._idle_event_emitted = True
                self._events.append(
                    Event(timestamp=now, event_type=EventType.KEYBOARD_IDLE, data={"idle_seconds": idle_for})
                )

    def drain_events(self) -> list[Event]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return events

    def __enter__(self) -> "KeyboardMonitor":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
