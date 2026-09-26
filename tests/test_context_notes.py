from __future__ import annotations

from proctor.behavior.context_notes import describe_question_context
from proctor.core.models import QuestionCategory, QuestionDifficulty, QuestionMetadata


def _question(category: QuestionCategory, difficulty: QuestionDifficulty) -> QuestionMetadata:
    return QuestionMetadata(question_id=1, type="MCQ", category=category, difficulty=difficulty)


def test_none_question_returns_none() -> None:
    assert describe_question_context(None) is None


def test_hard_dsa_notes_extended_thinking_is_plausible() -> None:
    note = describe_question_context(_question(QuestionCategory.DSA, QuestionDifficulty.HARD))
    assert note is not None
    assert "plausible" in note.lower()


def test_easy_mcq_notes_pattern_is_more_noteworthy() -> None:
    note = describe_question_context(_question(QuestionCategory.MCQ, QuestionDifficulty.EASY))
    assert note is not None
    assert "noteworthy" in note.lower()


def test_other_combinations_get_a_plain_descriptive_note() -> None:
    note = describe_question_context(_question(QuestionCategory.COMPREHENSION, QuestionDifficulty.MEDIUM))
    assert note is not None
    assert "MEDIUM" in note
    assert "COMPREHENSION" in note
