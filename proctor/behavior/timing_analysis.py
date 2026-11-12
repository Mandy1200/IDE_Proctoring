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


# ==============================================================================
# MOUSE INTERACTION INTERVALS
# ==============================================================================
# Explanation:
#   Computes the duration of time (in seconds) between successive mouse actions
#   (movements or clicks). Helps analyze whether the user is interacting
#   steadily with the exam interface or leaving the mouse untouched for long periods.
# Inputs:
#   - events: list of Event objects from the session
# Returns:
#   - list of float intervals between sequential mouse interactions
def mouse_interaction_intervals(events: list[Event]) -> list[float]:
    """Gaps (seconds) between consecutive mouse move/click events, in order."""
    # Filter only mouse movement and click events, sorted chronologically
    mouse_events = sorted(
        (e for e in events if e.event_type in (EventType.MOUSE_MOVE, EventType.MOUSE_CLICK)),
        key=lambda e: e.timestamp,
    )
    # Calculate time deltas between each event and the one following it
    return [b.timestamp - a.timestamp for a, b in zip(mouse_events, mouse_events[1:])]


# ==============================================================================
# KEYBOARD IDLE DURATIONS
# ==============================================================================
# Explanation:
#   Extracts all recorded keyboard idle durations from the event stream.
#   Identifies periods when the candidate stopped typing completely, which is
#   critical context for assessing thinking pauses versus active coding bursts.
# Inputs:
#   - events: list of Event objects from the session
# Returns:
#   - list of float idle durations (in seconds)
def keyboard_idle_durations(events: list[Event]) -> list[float]:
    """The idle_seconds values KeyboardMonitor already computed, in order."""
    # Filter idle events and sort by timestamp
    idle_events = sorted((e for e in events if e.event_type == EventType.KEYBOARD_IDLE), key=lambda e: e.timestamp)
    # Extract the precomputed idle duration from the event data payload
    return [e.data["idle_seconds"] for e in idle_events if "idle_seconds" in e.data]
