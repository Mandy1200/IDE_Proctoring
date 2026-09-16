"""Mouse activity monitoring: movement and click timing.

Independent of the decision logic, same as keyboard_monitor.py —
produces timestamped MOUSE_MOVE / MOUSE_CLICK events for the unified
event stream (see core.models.Event).
"""

from __future__ import annotations

import threading
import time
from collections import deque

from pynput import mouse

from proctor.core.models import Event, EventType

# Raw OS mouse-move callbacks fire far more often than is useful for a
# behavioral timeline, so movement events are throttled to at most one
# per this many seconds.
MOVE_EVENT_MIN_INTERVAL_SECONDS = 0.2


class MouseMonitor:
    def __init__(self, move_event_min_interval_seconds: float = MOVE_EVENT_MIN_INTERVAL_SECONDS) -> None:
        self._move_min_interval = move_event_min_interval_seconds
        self._events: deque[Event] = deque()
        self._lock = threading.Lock()
        self._listener: mouse.Listener | None = None
        self._last_move_event_time: float = 0.0

    def start(self) -> None:
        self._listener = mouse.Listener(on_move=self._on_move, on_click=self._on_click)
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def _on_move(self, x: int, y: int) -> None:
        now = time.time()
        with self._lock:
            if now - self._last_move_event_time < self._move_min_interval:
                return
            self._last_move_event_time = now
            self._events.append(Event(timestamp=now, event_type=EventType.MOUSE_MOVE, data={"x": x, "y": y}))

    def _on_click(self, x: int, y: int, button: object, pressed: bool) -> None:
        if not pressed:
            return
        now = time.time()
        with self._lock:
            self._events.append(
                Event(timestamp=now, event_type=EventType.MOUSE_CLICK, data={"x": x, "y": y, "button": str(button)})
            )

    def drain_events(self) -> list[Event]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return events

    def __enter__(self) -> "MouseMonitor":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
