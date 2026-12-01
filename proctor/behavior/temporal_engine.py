"""Step 11 — the temporal behavior engine.

This is the core of the product: it consumes the unified Event stream
(see core.models.Event) and turns *sequences* of events into a
BehaviorState over time, never a verdict from any single frame or
event. It also detects one named repeated pattern — a look-away,
return-to-screen, then immediate answer, repeated several times in a
short window — and raises that as a ReviewEvent for a human to look at.

Concretely, from the spec:
  - "Look down for 30s while thinking" -> LOOKING_AWAY, then THINKING.
    Duration alone never produces a ReviewEvent. This can go on
    indefinitely and stay purely descriptive.
  - "LOOK DOWN -> RETURN -> CLICK ANSWER" repeated 3+ times within
    CYCLE_REPEAT_WINDOW_SECONDS -> one ReviewEvent, and the state
    becomes POTENTIAL_ANOMALY. Still not a cheating verdict — just
    "this pattern is worth a person looking at".

All thresholds below are prototype defaults, not validated cheating
thresholds (see Development Rule #9) — they only shape when a *state
label* changes or a pattern gets surfaced for review, and are meant to
be tuned later against real data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from proctor.behavior.context_notes import describe_question_context
from proctor.behavior.evidence import History, cycle_evidence, insertion_evidence
from proctor.core.models import (
    BehaviorState,
    BehaviorStateChange,
    Event,
    EventType,
    GazeDirection,
    QuestionMetadata,
    ReviewEvent,
    TimingMetrics,
)

# How long gaze must stay off-screen before LOOKING_AWAY (a fresh
# deviation) is relabeled THINKING (an extended, plausibly-legitimate
# one). This relabeling never triggers a review event by itself.
THINKING_THRESHOLD_SECONDS = 5.0

# How long the RETURNING_TO_SCREEN state lingers after gaze comes back,
# before settling into NORMAL/INTERACTING.
RETURNING_WINDOW_SECONDS = 1.5

# A keyboard/mouse event within this many seconds of returning to screen
# counts as "answered right after looking away" for pattern purposes.
ANSWER_AFTER_RETURN_WINDOW_SECONDS = 2.0

# Rolling window used to count how many look-away/return/answer cycles
# happened "recently" for the repeated-pattern check.
CYCLE_REPEAT_WINDOW_SECONDS = 45.0

# How many such cycles inside that window before it's worth a review.
CYCLE_REPEAT_COUNT_THRESHOLD = 3


# A PASTE/LARGE_CODE_INSERTION arriving within this many seconds of
# returning to screen, with no keyboard activity during the preceding
# look-away, is the Step 14 correlation pattern worth a review event.
UNATTENDED_CODE_INSERTION_WINDOW_SECONDS = 2.0


# ==============================================================================
# INTERNAL CYCLE DATA CONTAINER
# ==============================================================================
# Explanation:
#   Tracks a candidate looking away from the screen, returning to the screen,
#   and subsequently interacting with keyboard/mouse (answering).
#   Stores timestamps and checks whether keyboard activity occurred during look-away.
@dataclass
class _Cycle:
    away_start: float
    away_end: float  # == the timestamp gaze returned to SCREEN
    answered_at: float | None = None
    had_activity_during_away: bool = False
    directions: set[str] = field(default_factory=set)

    @property
    def away_duration(self) -> float:
        return self.away_end - self.away_start


# ==============================================================================
# TEMPORAL BEHAVIOR ENGINE CLASS
# ==============================================================================
# Explanation:
#   The stateful core behavior engine that turns streams of raw perception/editor
#   events into meaningful behavioral states and reviewer alerts over time.
#   - Tracks candidate state transitions: NORMAL, LOOKING_AWAY, THINKING,
#     RETURNING_TO_SCREEN, INTERACTING, POTENTIAL_ANOMALY.
#   - Distinguishes legitimate thinking pauses (away for >5s) from suspicious
#     repeated cycles (look away -> return -> immediate answer x3 within 45s).
#   - Correlates unattended look-aways with sudden code insertions (PASTE / LARGE_CODE_INSERTION).
#   - Never auto-fails a candidate: Emits explainable ReviewEvent objects for human examiners.
class TemporalBehaviorEngine:
    """Stateful consumer of the unified Event stream.

    Feed events with process_event()/process_events(); call tick()
    periodically (once per frame, or once per event when replaying a
    saved stream) so purely time-based transitions — like LOOKING_AWAY
    becoming THINKING — still happen even without a new event arriving.
    """

    # Explanation:
    #   Initializes temporal timing thresholds, state variables, and event buffers.
    def __init__(
        self,
        thinking_threshold_seconds: float = THINKING_THRESHOLD_SECONDS,
        returning_window_seconds: float = RETURNING_WINDOW_SECONDS,
        answer_after_return_window_seconds: float = ANSWER_AFTER_RETURN_WINDOW_SECONDS,
        cycle_repeat_window_seconds: float = CYCLE_REPEAT_WINDOW_SECONDS,
        cycle_repeat_count_threshold: int = CYCLE_REPEAT_COUNT_THRESHOLD,
    ) -> None:
        self._thinking_threshold = thinking_threshold_seconds
        self._returning_window = returning_window_seconds
        self._answer_window = answer_after_return_window_seconds
        self._cycle_window = cycle_repeat_window_seconds
        self._cycle_count_threshold = cycle_repeat_count_threshold

        self.current_state = BehaviorState.NORMAL
        self._away_since: float | None = None
        self._returned_at: float | None = None
        self._pending_cycle: _Cycle | None = None
        # Outlives _pending_cycle: the Cmd+V keypress answers the cycle just before the paste lands.
        self._insertion_candidate: _Cycle | None = None
        self._completed_cycles: list[_Cycle] = []
        self._last_activity_time: float | None = None

        # Continuous time-based analysis (Step 12) state. Kept separate
        # from _completed_cycles, which resets once a ReviewEvent fires —
        # these keep tracking regardless, so timing metrics never stop.
        self._cycle_history: list[float] = []
        self._last_cycle_answered_at: float | None = None

        self._review_events: list[ReviewEvent] = []
        self._timing_metrics: list[TimingMetrics] = []

        # Step 14 — tracks whether any keyboard/mouse activity happened
        # during the away period currently in progress (or, once gaze
        # returns, the one that just ended).
        self._activity_during_current_away = False
        self._away_directions: set[str] = set()
        self._history = History()

        # Step 13 — question-aware context. Purely a correlation tag
        # attached to output below; it changes none of the thresholds
        # or logic above (see behavior/context_notes.py docstring).
        self._current_question: QuestionMetadata | None = None

    # Explanation:
    #   Processes a chronological sequence of Event objects, applying periodic
    #   clock ticks and state transitions. Returns list of BehaviorStateChange.
    def process_events(self, events: list[Event]) -> list[BehaviorStateChange]:
        """Replay a batch of (possibly out-of-order) events in timestamp order."""
        changes: list[BehaviorStateChange] = []
        for event in sorted(events, key=lambda e: e.timestamp):
            tick_change = self.tick(event.timestamp)
            if tick_change is not None:
                changes.append(tick_change)
            event_change = self.process_event(event)
            if event_change is not None:
                changes.append(event_change)
        return changes

    # Explanation:
    #   Dispatches a single event to the appropriate handler (gaze, activity, editor).
    def process_event(self, event: Event) -> BehaviorStateChange | None:
        if event.event_type == EventType.GAZE_CHANGE:
            return self._handle_gaze_change(event)
        if event.event_type in (EventType.KEYBOARD_ACTIVE, EventType.MOUSE_CLICK, EventType.KEYBOARD_TYPING):
            return self._handle_activity(event)
        if event.event_type in (EventType.PASTE, EventType.LARGE_CODE_INSERTION):
            return self._handle_code_insertion(event)
        if event.event_type == EventType.DELETE:
            self._history.largest_delete = max(self._history.largest_delete, event.data.get("chars_removed", 0))
        if event.event_type == EventType.TAB_HIDDEN:
            self._history.tab_hidden_at.append(event.timestamp)
        if event.event_type == EventType.KEYBOARD_IDLE:
            self._timing_metrics.append(
                TimingMetrics(
                    timestamp=event.timestamp,
                    kind="KEYBOARD_IDLE",
                    keyboard_idle_duration_seconds=event.data.get("idle_seconds"),
                    question_id=self._current_question.question_id if self._current_question else None,
                )
            )
        if event.event_type == EventType.QUESTION_STARTED:
            self.set_current_question(QuestionMetadata(**event.data))
        return None

    # Explanation:
    #   Attaches current assessment question metadata to newly raised review events.
    def set_current_question(self, question: QuestionMetadata | None) -> None:
        """Tell the engine which question is currently active, so
        ReviewEvents/TimingMetrics produced from here on carry that
        context. Pass None when no question is active (e.g. between
        questions). This never changes any threshold or decision — see
        behavior/context_notes.py.
        """
        self._current_question = question

    # Explanation:
    #   Advances the internal time state. Handles time-based transitions:
    #   - Relabels LOOKING_AWAY as THINKING once gaze has been away >= 5.0 seconds.
    #   - Settles RETURNING_TO_SCREEN into NORMAL or INTERACTING after 1.5 seconds.
    def tick(self, now: float) -> BehaviorStateChange | None:
        """Apply purely time-based transitions. Call this before
        processing a new event's timestamp (or once per frame live)."""
        if self.current_state == BehaviorState.LOOKING_AWAY and self._away_since is not None:
            if now - self._away_since >= self._thinking_threshold:
                return self._transition(
                    BehaviorState.THINKING,
                    now,
                    f"gaze has been away for over {self._thinking_threshold:.0f}s "
                    "(extended look-away, plausibly legitimate thinking time)",
                )

        if self.current_state == BehaviorState.RETURNING_TO_SCREEN and self._returned_at is not None:
            if now - self._returned_at >= self._returning_window:
                self._pending_cycle = None  # window expired with no answer; doesn't count as a cycle
                recently_active = (
                    self._last_activity_time is not None and now - self._last_activity_time <= self._answer_window
                )
                next_state = BehaviorState.INTERACTING if recently_active else BehaviorState.NORMAL
                return self._transition(next_state, now, "settled after returning to screen")

        return None

    # Explanation:
    #   Returns and clears all accumulated ReviewEvent objects.
    def pop_review_events(self) -> list[ReviewEvent]:
        """Return and clear whatever ReviewEvents have accumulated."""
        events, self._review_events = self._review_events, []
        return events

    # Explanation:
    #   Returns and clears all accumulated TimingMetrics records.
    def pop_timing_metrics(self) -> list[TimingMetrics]:
        """Return and clear whatever TimingMetrics have accumulated."""
        metrics, self._timing_metrics = self._timing_metrics, []
        return metrics

    # Explanation:
    #   Helper to update the current state and return a BehaviorStateChange object.
    def _transition(self, state: BehaviorState, timestamp: float, reason: str) -> BehaviorStateChange:
        self.current_state = state
        return BehaviorStateChange(timestamp=timestamp, state=state, reason=reason)

    # Explanation:
    #   Handles gaze direction shift:
    #   - When returning to SCREEN from LOOKING_AWAY/THINKING -> initializes pending cycle.
    #   - When leaving SCREEN -> transitions to LOOKING_AWAY.
    def _handle_gaze_change(self, event: Event) -> BehaviorStateChange | None:
        direction = event.data.get("state")

        if direction == GazeDirection.SCREEN.value:
            if self.current_state in (BehaviorState.LOOKING_AWAY, BehaviorState.THINKING):
                away_since = self._away_since
                away_duration = (event.timestamp - away_since) if away_since is not None else None
                self._pending_cycle = _Cycle(
                    away_start=away_since if away_since is not None else event.timestamp,
                    away_end=event.timestamp,
                    had_activity_during_away=self._activity_during_current_away,
                    directions=self._away_directions,
                )
                self._insertion_candidate = self._pending_cycle
                self._away_since = None
                self._returned_at = event.timestamp
                self._activity_during_current_away = False  # reset for the next away period
                if away_duration is not None:
                    self._timing_metrics.append(
                        TimingMetrics(
                            timestamp=event.timestamp,
                            kind="GAZE_DEVIATION",
                            gaze_deviation_duration_seconds=round(away_duration, 3),
                            question_id=self._current_question.question_id if self._current_question else None,
                        )
                    )
                reason = (
                    f"gaze returned to screen after {away_duration:.1f}s away"
                    if away_duration is not None
                    else "gaze returned to screen"
                )
                return self._transition(BehaviorState.RETURNING_TO_SCREEN, event.timestamp, reason)
            return None

        # Gaze left the screen (UP/DOWN/LEFT/RIGHT/UNKNOWN).
        was_already_away = self._away_since is not None
        if not was_already_away:
            self._away_since = event.timestamp
            self._away_directions = set()
            self._history.look_aways += 1
        self._away_directions.add(str(direction))
        self._pending_cycle = None  # left again before any pending cycle was answered
        self._insertion_candidate = None
        if not was_already_away:
            self._activity_during_current_away = False  # fresh away period starting
        return self._transition(BehaviorState.LOOKING_AWAY, event.timestamp, f"gaze moved {direction}")

    # Explanation:
    #   Handles keyboard and mouse activity:
    #   - Checks if an answer occurred immediately following a return to screen.
    #   - Completes the look-away/return/answer cycle and checks repetition threshold.
    def _handle_activity(self, event: Event) -> BehaviorStateChange | None:
        self._last_activity_time = event.timestamp

        if self.current_state in (BehaviorState.LOOKING_AWAY, BehaviorState.THINKING):
            self._activity_during_current_away = True

        if event.event_type == EventType.KEYBOARD_TYPING:
            self._insertion_candidate = None

        if self._pending_cycle is not None and self._pending_cycle.answered_at is None:
            if event.timestamp - self._pending_cycle.away_end <= self._answer_window:
                self._pending_cycle.answered_at = event.timestamp
                self._history.answered_returns += 1
                self._record_cycle_timing(self._pending_cycle)
                anomaly_change = self._complete_cycle(self._pending_cycle)
                self._pending_cycle = None
                if anomaly_change is not None:
                    return anomaly_change

        if self.current_state in (BehaviorState.NORMAL, BehaviorState.RETURNING_TO_SCREEN, BehaviorState.POTENTIAL_ANOMALY):
            return self._transition(BehaviorState.INTERACTING, event.timestamp, "keyboard/mouse activity")
        return None

    # Explanation:
    #   Correlates code editor paste/insertion with preceding look-away:
    #   - If candidate looked away with NO typing, then returned and pasted code within 2s,
    #     flags LOOK_AWAY_THEN_CODE_INSERTION ReviewEvent and POTENTIAL_ANOMALY state.
    def _handle_code_insertion(self, event: Event) -> BehaviorStateChange | None:
        """Step 14's named correlation: a paste or large code insertion
        landing right after a look-away that had NO keyboard activity
        during it. Unlike the repeated-cycle pattern, this fires on a
        single occurrence — per spec, "this becomes a potentially
        important review signal" even once. Still not a verdict.
        """
        cycle = self._insertion_candidate
        is_unattended_return = (
            cycle is not None
            and not cycle.had_activity_during_away
            and event.timestamp - cycle.away_end <= UNATTENDED_CODE_INSERTION_WINDOW_SECONDS
        )

        evidence = None
        if is_unattended_return:
            evidence = insertion_evidence(
                history=self._history,
                away_start=cycle.away_start,
                away_end=cycle.away_end,
                inserted_at=event.timestamp,
                chars_added=event.data.get("chars_added"),
                directions=cycle.directions,
                question=self._current_question,
                window_seconds=UNATTENDED_CODE_INSERTION_WINDOW_SECONDS,
            )
            self._history.flagged_insertions += 1
        self._history.insertions += 1

        if evidence is not None:
            details: dict = {
                "gaze_deviation_duration_seconds": round(cycle.away_duration, 2),
                "editor_event": event.event_type.value,
                **event.data,
            }
            if self._current_question is not None:
                details["question"] = self._current_question.model_dump()
                context_note = describe_question_context(self._current_question)
                if context_note is not None:
                    details["context_note"] = context_note

            self._review_events.append(
                ReviewEvent(
                    timestamp=event.timestamp,
                    category="LOOK_AWAY_THEN_CODE_INSERTION",
                    description=(
                        f"{event.event_type.value} occurred {event.timestamp - cycle.away_end:.1f}s after "
                        f"returning from a {cycle.away_duration:.1f}s look-away with no keyboard activity during it"
                    ),
                    window_seconds=UNATTENDED_CODE_INSERTION_WINDOW_SECONDS,
                    occurrence_count=1,
                    evidence=evidence,
                    details=details,
                )
            )
            self._pending_cycle = None
            self._insertion_candidate = None
            return self._transition(
                BehaviorState.POTENTIAL_ANOMALY, event.timestamp, "code inserted right after an unattended look-away"
            )

        if self.current_state in (BehaviorState.NORMAL, BehaviorState.RETURNING_TO_SCREEN, BehaviorState.POTENTIAL_ANOMALY):
            return self._transition(BehaviorState.INTERACTING, event.timestamp, "code editor activity")
        return None

    # Explanation:
    #   Records continuous timing metrics for every completed look-away/return/answer cycle.
    def _record_cycle_timing(self, cycle: _Cycle) -> None:
        """Emit a TimingMetrics entry for every completed look-away/return/
        answer cycle — regardless of whether it happens to be the one
        that crosses the review-event threshold. This is what keeps
        Step 12's numbers (duration, gap-to-answer, gap-to-previous-cycle,
        rolling frequency) available continuously, not just at the
        moment an anomaly is flagged.
        """
        assert cycle.answered_at is not None
        time_between_return_and_activity = cycle.answered_at - cycle.away_end
        time_since_previous = (
            cycle.answered_at - self._last_cycle_answered_at if self._last_cycle_answered_at is not None else None
        )

        self._cycle_history.append(cycle.answered_at)
        cutoff = cycle.answered_at - self._cycle_window
        self._cycle_history = [t for t in self._cycle_history if t >= cutoff]

        self._timing_metrics.append(
            TimingMetrics(
                timestamp=cycle.answered_at,
                kind="LOOK_AWAY_ANSWER_CYCLE",
                gaze_deviation_duration_seconds=round(cycle.away_duration, 3),
                time_between_return_and_activity_seconds=round(time_between_return_and_activity, 3),
                time_since_previous_cycle_seconds=(
                    round(time_since_previous, 3) if time_since_previous is not None else None
                ),
                cycle_count_in_window=len(self._cycle_history),
                window_seconds=self._cycle_window,
                question_id=self._current_question.question_id if self._current_question else None,
            )
        )
        self._last_cycle_answered_at = cycle.answered_at

    # Explanation:
    #   Evaluates completed cycles within the rolling 45-second window:
    #   - If cycle count reaches threshold (>= 3) -> emits REPEATED_LOOK_AWAY_ANSWER_CYCLE ReviewEvent
    #     and transitions state to POTENTIAL_ANOMALY for human examination.
    def _complete_cycle(self, cycle: _Cycle) -> BehaviorStateChange | None:
        assert cycle.answered_at is not None
        self._completed_cycles.append(cycle)
        cutoff = cycle.answered_at - self._cycle_window
        self._completed_cycles = [
            c for c in self._completed_cycles if c.answered_at is not None and c.answered_at >= cutoff
        ]

        if len(self._completed_cycles) < self._cycle_count_threshold:
            return None

        details: dict = {"away_durations": [round(c.away_duration, 2) for c in self._completed_cycles]}
        if self._current_question is not None:
            details["question"] = self._current_question.model_dump()
            context_note = describe_question_context(self._current_question)
            if context_note is not None:
                details["context_note"] = context_note

        self._review_events.append(
            ReviewEvent(
                timestamp=cycle.answered_at,
                category="REPEATED_LOOK_AWAY_ANSWER_CYCLE",
                description=(
                    f"{len(self._completed_cycles)} look-away -> return -> answer cycles "
                    f"within {self._cycle_window:.0f}s"
                ),
                window_seconds=self._cycle_window,
                occurrence_count=len(self._completed_cycles),
                evidence=cycle_evidence(
                    history=self._history,
                    cycles=[(c.away_start, c.away_end, c.answered_at) for c in self._completed_cycles],
                    directions=set().union(*(c.directions for c in self._completed_cycles)),
                    active_cycles=sum(c.had_activity_during_away for c in self._completed_cycles),
                    question=self._current_question,
                    threshold=self._cycle_count_threshold,
                    window_seconds=self._cycle_window,
                ),
                details=details,
            )
        )
        change = self._transition(
            BehaviorState.POTENTIAL_ANOMALY, cycle.answered_at, "repeated look-away/answer cycle detected"
        )
        # Reset so the same run of cycles doesn't retrigger a review event
        # on every subsequent cycle; let the pattern build up again.
        self._completed_cycles = []
        return change
