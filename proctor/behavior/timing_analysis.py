"""Step 12 — batch timing analysis over a raw Event stream.

Pure functions, no engine state: given an already-recorded list of
Events (e.g. loaded from a saved session file), compute simple,
explainable timing statistics. These complement the
TemporalBehaviorEngine's live per-cycle TimingMetrics — useful for
inspecting a whole session's mouse/keyboard rhythm at once rather than
one event at a time. None of these numbers are judgments by themselves.
"""

from __future__ import annotations

from proctor.core.models import Event, EventType


def mouse_interaction_intervals(events: list[Event]) -> list[float]:
    """Gaps (seconds) between consecutive mouse move/click events, in order."""
    mouse_events = sorted(
        (e for e in events if e.event_type in (EventType.MOUSE_MOVE, EventType.MOUSE_CLICK)),
        key=lambda e: e.timestamp,
    )
    return [b.timestamp - a.timestamp for a, b in zip(mouse_events, mouse_events[1:])]


def keyboard_idle_durations(events: list[Event]) -> list[float]:
    """The idle_seconds values KeyboardMonitor already computed, in order."""
    idle_events = sorted((e for e in events if e.event_type == EventType.KEYBOARD_IDLE), key=lambda e: e.timestamp)
    return [e.data["idle_seconds"] for e in idle_events if "idle_seconds" in e.data]
