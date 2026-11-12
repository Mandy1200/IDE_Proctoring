"""Step 15 — dynamic watermark.

Purely a traceability/attribution mechanism: renders CONFIDENTIAL /
SESSION / CANDIDATE / TIME onto a frame so a screenshot can be traced
back to a specific session and moment. This provides NO protection
against an external tool (or a person) reading questions off a
screenshot or a second device — it is attribution after the fact, not
prevention, and it cannot compel any AI system to refuse to answer
based on text baked into an image.

This module only renders into whatever frame it's given — it doesn't
know or care whether that frame came from a webcam feed (this
prototype) or a real assessment UI (the eventual web platform).
"""

from __future__ import annotations

import time

import cv2
import numpy as np


# ==============================================================================
# FORENSIC WATERMARK RENDERER
# ==============================================================================
# Explanation:
#   Draws a semi-transparent dark badge containing session attribution metadata
#   in the bottom-right corner of the video frame.
#   - Confirms session confidentiality
#   - Identifies session ID and candidate ID
#   - Stamps current local clock time
#   Provides forensic traceability if exam content or camera feeds are leaked.
# Inputs:
#   - frame: image array to modify in-place
#   - session_id: unique alphanumeric exam session identifier
#   - candidate_id: student / candidate registration ID
#   - now: optional Unix timestamp (defaults to current time)
def render_watermark(
    frame: np.ndarray,
    session_id: str,
    candidate_id: str,
    now: float | None = None,
) -> None:
    """Draw a small translucent watermark block in the frame's bottom-right
    corner, in place (mutates `frame`)."""
    now = now if now is not None else time.time()
    timestamp_str = time.strftime("%H:%M:%S", time.localtime(now))
    lines = [
        "CONFIDENTIAL",
        f"SESSION: {session_id}",
        f"CANDIDATE: {candidate_id}",
        f"TIME: {timestamp_str}",
    ]

    height, width = frame.shape[:2]
    box_w, box_h = 210, 16 + len(lines) * 18
    x0, y0 = max(0, width - box_w - 10), max(0, height - box_h - 10)

    # Render translucent black bounding box
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)

    # Render white metadata text
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x0 + 10, y0 + 20 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
