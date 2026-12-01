from __future__ import annotations

import pytest

from proctor.behavior.temporal_engine import TemporalBehaviorEngine
from proctor.core.models import Event, EventType, QuestionCategory, QuestionDifficulty, QuestionMetadata


def ev(t: float, kind: EventType, **data) -> Event:
    return Event(timestamp=t, event_type=kind, data=data)


def gaze(t: float, direction: str) -> Event:
    return ev(t, EventType.GAZE_CHANGE, state=direction)


def run(events: list[Event], question: QuestionMetadata | None = None):
    engine = TemporalBehaviorEngine()
    engine.set_current_question(question)
    engine.process_events(events)
    return engine.pop_review_events()


def paste(t: float, chars: int = 120) -> Event:
    return ev(t, EventType.PASTE, chars_added=chars)


FLAGGED = [gaze(10, "DOWN"), gaze(13, "SCREEN"), paste(13.4)]


def test_paste_flag_states_the_measured_sequence() -> None:
    (review,) = run(FLAGGED)
    assert "120 characters" in review.evidence.supports[0]
    assert "0.4s" in review.evidence.supports[0] and "3.0s" in review.evidence.supports[0]
    assert review.evidence.against == []
    assert any("source of the inserted text is unknown" in x for x in review.evidence.limits)


def test_habitual_pasting_and_ordinary_look_aways_count_against() -> None:
    (review,) = run([paste(1), gaze(3, "LEFT"), gaze(4, "SCREEN")] + FLAGGED)
    text = " ".join(review.evidence.against)
    assert "1 earlier insertion(s)" in text and "1 other look-away(s)" in text


def test_moved_code_small_insertion_hard_question_and_unknown_gaze_count_against() -> None:
    hard = QuestionMetadata(question_id=1, type="coding", category=QuestionCategory.DSA, difficulty=QuestionDifficulty.HARD)
    (review,) = run(
        [ev(5, EventType.DELETE, chars_removed=30), gaze(10, "UNKNOWN"), gaze(13, "SCREEN"), paste(13.4, 20)], hard
    )
    text = " ".join(review.evidence.against)
    for expected in ("own code being moved", "small", "marked hard", "could not be read"):
        assert expected in text


def test_tab_hidden_and_earlier_flag_count_in_support() -> None:
    reviews = run(FLAGGED + [gaze(20, "DOWN"), ev(21, EventType.TAB_HIDDEN), gaze(23, "SCREEN"), paste(23.5)])
    text = " ".join(reviews[1].evidence.supports)
    assert "tab was hidden 1" in text and "flagged 1 time(s) earlier" in text
    assert reviews[1].evidence.against == []


@pytest.mark.parametrize(
    "events",
    [
        [gaze(10, "DOWN"), gaze(13, "SCREEN"), paste(15.1)],
        [gaze(10, "DOWN"), ev(11, EventType.KEYBOARD_ACTIVE), gaze(13, "SCREEN"), paste(13.4)],
        [gaze(10, "DOWN"), ev(11, EventType.MOUSE_CLICK), gaze(13, "SCREEN"), paste(13.4)],
    ],
)
def test_paste_what_if_claims_hold_when_replayed(events: list[Event]) -> None:
    assert run(events) == []


def cycles(starts: list[float], active: bool = False) -> list[Event]:
    out: list[Event] = []
    for s in starts:
        out.append(gaze(s, "DOWN"))
        if active:
            out.append(ev(s + 0.5, EventType.KEYBOARD_ACTIVE))
        out += [gaze(s + 2, "SCREEN"), ev(s + 2.5, EventType.KEYBOARD_ACTIVE)]
    return out


def test_cycle_flag_has_both_sides() -> None:
    (review,) = run([gaze(1, "UP"), gaze(2, "SCREEN")] + cycles([10, 20, 30], active=True))
    assert review.evidence.supports[0].startswith("3 look-away") and "20.0s" in review.evidence.supports[0]
    text = " ".join(review.evidence.against)
    assert "1 other look-away(s)" in text and "3 of these look-aways" in text


@pytest.mark.parametrize("starts", [[10, 20], [10, 40, 60]])
def test_cycle_what_if_claims_hold_when_replayed(starts: list[float]) -> None:
    assert run(cycles(starts)) == []


def test_look_away_duration_survives_direction_changes() -> None:
    (review,) = run([gaze(10, "DOWN"), gaze(12, "LEFT"), gaze(13, "SCREEN"), paste(13.4)])
    assert "3.0s look-away" in review.evidence.supports[0]
