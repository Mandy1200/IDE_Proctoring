"""Builds the evidence a reviewer sees beside a flag.

Facts for and against, what the engine cannot know, and what would have
prevented the flag. Text only: it never changes whether a flag is raised,
and it is not a score or a verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from proctor.core.models import Evidence, GazeDirection, QuestionDifficulty, QuestionMetadata
from proctor.perception.editor_monitor import LARGE_INSERTION_MIN_CHARS


@dataclass
class History:
    """Counts and timestamps seen so far; never any typed content."""

    look_aways: int = 0
    insertions: int = 0
    flagged_insertions: int = 0
    answered_returns: int = 0
    largest_delete: int = 0
    tab_hidden_at: list[float] = field(default_factory=list)


def _common(
    history: History,
    away_spans: list[tuple[float, float]],
    directions: set[str],
    question: QuestionMetadata | None,
) -> Evidence:
    evidence = Evidence()
    hidden = sum(1 for t in history.tab_hidden_at if any(a <= t <= b for a, b in away_spans))
    if hidden:
        evidence.supports.append(f"The exam tab was hidden {hidden} time(s) during this sequence.")
    if GazeDirection.UNKNOWN.value in directions:
        evidence.against.append("Gaze could not be read for part of the look-away, so it may not have been a real look-away.")
    if question is not None and question.difficulty == QuestionDifficulty.HARD:
        evidence.against.append("The question is marked hard, where looking away to think is common.")
    evidence.limits.append("Gaze is an approximate webcam estimate, and what the student looked at is unknown.")
    return evidence


def insertion_evidence(
    *,
    history: History,
    away_start: float,
    away_end: float,
    inserted_at: float,
    chars_added: int | None,
    directions: set[str],
    question: QuestionMetadata | None,
    window_seconds: float,
) -> Evidence:
    """Call before this insertion is added to history."""
    gap = inserted_at - away_end
    evidence = _common(history, [(away_start, inserted_at)], directions, question)
    size = f"{chars_added} characters were" if chars_added is not None else "Code was"
    evidence.supports.insert(0, f"{size} inserted at once, {gap:.1f}s after returning from a {away_end - away_start:.1f}s look-away.")
    evidence.supports.insert(1, "No keyboard activity or mouse click was recorded during the look-away.")
    if history.flagged_insertions:
        evidence.supports.append(f"The same sequence was flagged {history.flagged_insertions} time(s) earlier.")

    unflagged = history.insertions - history.flagged_insertions
    if unflagged:
        evidence.against.append(f"{unflagged} earlier insertion(s) did not follow this pattern, so inserting code may be a normal habit.")
    other_aways = history.look_aways - 1 - history.flagged_insertions
    if other_aways > 0:
        evidence.against.append(f"{other_aways} other look-away(s) were not followed by a flagged insertion.")
    if chars_added is not None and chars_added < LARGE_INSERTION_MIN_CHARS:
        evidence.against.append(f"The insertion was small ({chars_added} characters), which could be autocomplete or a short copy.")
    if chars_added is not None and history.largest_delete >= chars_added > 0:
        evidence.against.append(
            f"The student earlier removed {history.largest_delete} characters in one edit, so this could be their own code being moved."
        )
    evidence.limits.append("The source of the inserted text is unknown. It may be the student's own code.")
    evidence.what_if.append(
        f"Not flagged if the insertion came more than {window_seconds:.1f}s after returning "
        f"(it came after {gap:.1f}s)."
    )
    evidence.what_if.append("Not flagged if the student had typed or clicked during the look-away.")
    return evidence


def cycle_evidence(
    *,
    history: History,
    cycles: list[tuple[float, float, float]],  # (away_start, away_end, answered_at)
    directions: set[str],
    active_cycles: int,
    question: QuestionMetadata | None,
    threshold: int,
    window_seconds: float,
) -> Evidence:
    """Call after the final cycle is added to history."""
    evidence = _common(history, [(a, t) for a, _, t in cycles], directions, question)
    gaps = [t - b for _, b, t in cycles]
    span = cycles[-1][2] - cycles[0][2]
    evidence.supports.insert(0, f"{len(cycles)} look-away, return and activity cycles occurred within {span:.1f}s.")
    evidence.supports.insert(1, f"Activity followed each return after {min(gaps):.1f}s to {max(gaps):.1f}s.")
    unanswered = history.look_aways - history.answered_returns
    if unanswered > 0:
        evidence.against.append(f"{unanswered} other look-away(s) were not followed by quick activity.")
    if active_cycles:
        evidence.against.append(f"The student was typing or clicking during {active_cycles} of these look-aways, which fits looking at the keyboard.")
    evidence.limits.append("Any key press or click counts as activity, so ordinary typing can look like an answer.")
    evidence.what_if.append(f"Not flagged with {threshold - 1} cycles instead of {threshold} in this window.")
    evidence.what_if.append(f"Not flagged if these cycles were spread over more than {window_seconds:.0f}s.")
    return evidence
