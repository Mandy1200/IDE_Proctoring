"""Step 13 — question-aware context (informational only).

Per spec: "Do not hard-code cheating thresholds based on question
difficulty yet." This module changes no TemporalBehaviorEngine
threshold and decides nothing. It only produces a human-readable note
explaining how expected a pattern might be given the question the
candidate was working on, for a reviewer's benefit.

The architecture piece that's actually built here is QuestionMetadata
flowing through the engine and getting attached to ReviewEvents/
TimingMetrics (see temporal_engine.set_current_question) — that's what
makes real scoring possible later. The scoring logic itself is
intentionally not built yet.
"""

from __future__ import annotations

from proctor.core.models import QuestionCategory, QuestionDifficulty, QuestionMetadata

# Purely descriptive groupings used only to word the note below — not
# thresholds, and not used anywhere to change a count or a verdict.
_CATEGORIES_WHERE_EXTENDED_THINKING_IS_COMMON = {
    QuestionCategory.DSA,
    QuestionCategory.CODING,
    QuestionCategory.NUMERICAL_APTITUDE,
    QuestionCategory.LOGICAL_REASONING,
}
_CATEGORIES_WHERE_QUICK_ANSWERS_ARE_EXPECTED = {
    QuestionCategory.MCQ,
    QuestionCategory.ENGLISH,
}


def describe_question_context(question: QuestionMetadata | None) -> str | None:
    """Return an advisory note about how expected a pattern might be
    given the active question, or None if there's no question context.

    This is text only, for a human reviewer to read — it never changes
    any occurrence count, threshold, or state the engine computed.
    """
    if question is None:
        return None

    label = f"a {question.difficulty.value} {question.category.value} question ({question.type})"

    if (
        question.difficulty == QuestionDifficulty.HARD
        and question.category in _CATEGORIES_WHERE_EXTENDED_THINKING_IS_COMMON
    ):
        return f"Occurred during {label} — extended thinking/look-away time is plausible here."

    if (
        question.difficulty == QuestionDifficulty.EASY
        and question.category in _CATEGORIES_WHERE_QUICK_ANSWERS_ARE_EXPECTED
    ):
        return f"Occurred during {label} — this pattern is comparatively more noteworthy for a question like this."

    return f"Occurred during {label}."
