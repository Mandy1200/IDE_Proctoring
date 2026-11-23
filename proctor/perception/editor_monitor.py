"""Step 14 — code editor telemetry.

There's no real assessment editor yet (the web platform is explicitly
out of scope for this prototype), so this module defines the
abstraction a future code-editor widget would call into: feed it text
changes and lifecycle actions, get back structured Events. It classifies
content changes (typing vs. paste vs. a large sudden insertion vs.
deletion) from plain size/adjacency heuristics — no keystroke content is
ever inspected or stored, consistent with the keyboard monitor's
privacy stance.

Correlating these events with camera behavior (e.g. "looked away with
no typing, then pasted a large block right after returning") is the
temporal behavior engine's job, not this module's — see
behavior/temporal_engine.py's handling of PASTE/LARGE_CODE_INSERTION.
"""

from __future__ import annotations

import time

from proctor.core.models import Event, EventType

# A change of at least this many characters, arriving with no
# intervening keystroke event, is treated as a paste rather than typing.
PASTE_MIN_CHARS = 8

# A change at or above this size is flagged as a large insertion even if
# it wasn't explicitly marked as a paste (e.g. an IDE auto-fill/snippet).
LARGE_INSERTION_MIN_CHARS = 40


# ==============================================================================
# EDITOR MONITOR CLASS
# ==============================================================================
# Explanation:
#   Classifies code editor interactions into structured Event objects:
#   - KEYBOARD_TYPING: Normal incremental typing.
#   - DELETE: Character removals or deletions.
#   - PASTE: Explicit clipboard paste or character additions >= PASTE_MIN_CHARS.
#   - LARGE_CODE_INSERTION: Large blocks of text inserted suddenly.
#   - RUN / COMPILE / SUBMIT: Assessment lifecycle actions.
#   Maintains candidate privacy: Only counts characters added/removed, never code content.
class EditorMonitor:
    """Stateless-per-call classifier: pass the editor's old/new content
    (or just the character counts) and get back one structured Event.
    Held as an object only so future stateful heuristics (e.g. typing
    cadence) have somewhere to live; today it holds no state.
    """

    # Explanation:
    #   Initializes character thresholds for paste and large insertion classification.
    def __init__(
        self,
        paste_min_chars: int = PASTE_MIN_CHARS,
        large_insertion_min_chars: int = LARGE_INSERTION_MIN_CHARS,
    ) -> None:
        self._paste_min_chars = paste_min_chars
        self._large_insertion_min_chars = large_insertion_min_chars

    # Explanation:
    #   Translates character count deltas into a categorized Event:
    #   - If only characters removed -> DELETE event.
    #   - If explicit paste -> PASTE event.
    #   - If characters >= 40 -> LARGE_CODE_INSERTION event.
    #   - If characters >= 8 -> PASTE event.
    #   - Otherwise -> KEYBOARD_TYPING event.
    def on_text_change(
        self,
        chars_added: int,
        chars_removed: int,
        explicit_paste: bool = False,
        timestamp: float | None = None,
    ) -> Event:
        """Classify one content change into a structured Event.

        chars_added/chars_removed describe the diff between the editor's
        previous and new content (never the actual characters). Pass
        explicit_paste=True when the caller can detect a real clipboard
        paste (e.g. a Cmd+V/Ctrl+V shortcut or a paste DOM event) — that
        always wins over the size heuristic.
        """
        timestamp = timestamp if timestamp is not None else time.time()

        if chars_added <= 0 and chars_removed > 0:
            return Event(timestamp=timestamp, event_type=EventType.DELETE, data={"chars_removed": chars_removed})

        if explicit_paste:
            return Event(timestamp=timestamp, event_type=EventType.PASTE, data={"chars_added": chars_added})

        if chars_added >= self._large_insertion_min_chars:
            return Event(
                timestamp=timestamp, event_type=EventType.LARGE_CODE_INSERTION, data={"chars_added": chars_added}
            )

        if chars_added >= self._paste_min_chars:
            return Event(timestamp=timestamp, event_type=EventType.PASTE, data={"chars_added": chars_added})

        return Event(timestamp=timestamp, event_type=EventType.KEYBOARD_TYPING, data={"chars_added": chars_added})

    # Explanation:
    #   Emits a RUN event when the user executes their code.
    def on_run(self, timestamp: float | None = None) -> Event:
        return Event(timestamp=timestamp if timestamp is not None else time.time(), event_type=EventType.RUN)

    # Explanation:
    #   Emits a COMPILE event when the user initiates compilation.
    def on_compile(self, timestamp: float | None = None) -> Event:
        return Event(timestamp=timestamp if timestamp is not None else time.time(), event_type=EventType.COMPILE)

    # Explanation:
    #   Emits a SUBMIT event when the candidate submits their final answer.
    def on_submit(self, timestamp: float | None = None) -> Event:
        return Event(timestamp=timestamp if timestamp is not None else time.time(), event_type=EventType.SUBMIT)
