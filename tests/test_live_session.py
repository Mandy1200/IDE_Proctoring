from __future__ import annotations

from proctor.live_session import diff_text


def test_diff_text_pure_insertion() -> None:
    assert diff_text("hello", "hello world") == (6, 0)


def test_diff_text_pure_deletion() -> None:
    assert diff_text("hello world", "hello") == (0, 6)


def test_diff_text_no_change() -> None:
    assert diff_text("same", "same") == (0, 0)


def test_diff_text_replacement_reports_net_delta() -> None:
    # A same-length replacement (e.g. selecting a word and retyping a
    # different one of equal length) nets to zero added/removed here —
    # this is a character-count heuristic, not a real diff.
    assert diff_text("abcde", "xyzde") == (0, 0)
