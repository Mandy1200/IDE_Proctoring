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

# Default seconds of inactivity before emitting KEYBOARD_IDLE
IDLE_THRESHOLD_SECONDS = 3.0


# ==============================================================================
# KEYBOARD MONITOR CLASS
# ==============================================================================
# Explanation:
#   Listens to OS-level keystroke events in a background thread via pynput.
#   - Privacy-preserving: Records only the timestamp of activity, NEVER the actual key pressed.
#   - Emits KEYBOARD_ACTIVE when typing occurs.
#   - Emits KEYBOARD_IDLE with the idle duration when typing pauses for >= 3.0 seconds.
#   - Thread-safe event buffer with drain_events() for polling.
class KeyboardMonitor:
    """Starts a background OS key listener and buffers structured events.

    Call poll_idle() periodically (e.g. once per camera frame) so a
    KEYBOARD_IDLE event gets emitted once idle_threshold_seconds has
    elapsed since the last keypress. Call drain_events() to retrieve
    and clear whatever has been buffered since the last call.
    """

    # Explanation:
    #   Configures idle threshold and thread synchronization primitives.
    def __init__(self, idle_threshold_seconds: float = IDLE_THRESHOLD_SECONDS) -> None:
        self._idle_threshold = idle_threshold_seconds
        self._events: deque[Event] = deque()
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None
        self._last_press_time: float | None = None
        self._idle_event_emitted = False

    # Explanation:
    #   Starts the background OS keystroke listener thread.
    def start(self) -> None:
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.start()

    # Explanation:
    #   Stops the background listener thread safely.
    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    # Explanation:
    #   Internal callback triggered on physical key press. Records timestamp only.
    def _on_press(self, key: object) -> None:
        now = time.time()
        with self._lock:
            self._last_press_time = now
            self._idle_event_emitted = False
            self._events.append(Event(timestamp=now, event_type=EventType.KEYBOARD_ACTIVE))

    # Explanation:
    #   Checks if the candidate has ceased typing for longer than the idle threshold.
    #   Emits a KEYBOARD_IDLE event once per idle period.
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

    # Explanation:
    #   Empties and returns all buffered Event objects accumulated since last call.
    def drain_events(self) -> list[Event]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return events

    # Context manager entry
    def __enter__(self) -> "KeyboardMonitor":
        self.start()
        return self

    # Context manager exit
    def __exit__(self, *exc_info: object) -> None:
        self.stop()
