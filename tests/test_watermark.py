from __future__ import annotations

import numpy as np

from proctor.perception.watermark import render_watermark


def test_render_watermark_mutates_frame_in_place() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    original = frame.copy()

    render_watermark(frame, session_id="8F29A", candidate_id="4172", now=1_700_000_000.0)

    assert not np.array_equal(frame, original)
    assert frame.shape == original.shape


def test_render_watermark_handles_tiny_frame_without_crashing() -> None:
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    render_watermark(frame, session_id="X", candidate_id="Y", now=1_700_000_000.0)  # should not raise
