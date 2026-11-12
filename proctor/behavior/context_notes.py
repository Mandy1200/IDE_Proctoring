from __future__ import annotations

from proctor.core.models import QuestionCategory, QuestionDifficulty, QuestionMetadata

# ==============================================================================
# QUESTION CONTEXT GROUPINGS
# ==============================================================================
# Purely descriptive groupings used only to word the note below — not
# thresholds, and not used anywhere to change a count or a verdict.
# These help contextualize candidate pauses for human reviewers.

# Categories where a candidate is expected to look away, pause, or write on paper
_CATEGORIES_WHERE_EXTENDED_THINKING_IS_COMMON = {
    QuestionCategory.DSA,
    QuestionCategory.CODING,
    QuestionCategory.NUMERICAL_APTITUDE,
    QuestionCategory.LOGICAL_REASONING,
}

# Categories where questions are short and fast recall is typical
_CATEGORIES_WHERE_QUICK_ANSWERS_ARE_EXPECTED = {
    QuestionCategory.MCQ,
    QuestionCategory.ENGLISH,
}


# ==============================================================================
# CONTEXT DESCRIPTION FUNCTION
# ==============================================================================
# Explanation:
#   Generates a human-friendly advisory note explaining whether looking away
#   or pausing was normal for the specific question currently being solved.
#   For example, looking down for 30s during a Hard DSA coding problem is expected,
#   whereas doing so during a basic 1-line English MCQ might be more noteworthy.
# Inputs:
#   - question: QuestionMetadata object containing category, difficulty, type
# Returns:
#   - A formatted string note for human examiners, or None if question is missing
def describe_question_context(question: QuestionMetadata | None) -> str | None:
    """Return an advisory note about how expected a pattern might be
    given the active question, or None if there's no question context.

    This is text only, for a human reviewer to read — it never changes
    any occurrence count, threshold, or state the engine computed.
    """
    if question is None:
        return None

    label = f"a {question.difficulty.value} {question.category.value} question ({question.type})"

    # Check if extended thinking is expected (e.g. hard DSA question)
    if (
        question.difficulty == QuestionDifficulty.HARD
        and question.category in _CATEGORIES_WHERE_EXTENDED_THINKING_IS_COMMON
    ):
        return f"Occurred during {label} — extended thinking/look-away time is plausible here."

    # Check if quick answers are expected (e.g. easy MCQ)
    if (
        question.difficulty == QuestionDifficulty.EASY
        and question.category in _CATEGORIES_WHERE_QUICK_ANSWERS_ARE_EXPECTED
    ):
        return f"Occurred during {label} — this pattern is comparatively more noteworthy for a question like this."

    # Standard fallback description
    return f"Occurred during {label}."
