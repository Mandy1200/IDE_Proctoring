"""Step 16 setup — face enrollment sequence: CENTER -> LEFT -> RIGHT ->
UP -> DOWN -> CENTER.

Captures one FaceSignature (a real FaceNet embedding, see
face_embedding.py) per pose. The candidate presses SPACE once to start
a short capture window (~0.6s of frames, averaged) — not a sustained
hold. cv2.waitKey() reliably reports a single key-down event but does
NOT reliably report "still held" on repeated polls (this bit in
practice on macOS: holding SPACE looked identical to a single tap), so
a hold-to-confirm UX like five-point gaze calibration's mouse click
(which uses real button-down/up events via cv2's mouse callback, not
waitKey) isn't reliable for a keyboard here.
"""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from proctor.core.models import EnrollmentPose, FaceSignature
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_embedding import FaceEmbedder
from proctor.perception.face_landmarker import FaceLandmarker

logger = logging.getLogger(__name__)

WINDOW_NAME = "Face Enrollment"

# CENTER is captured twice (start and end) — matches the spec's sequence
# and gives a chance to redo CENTER if the first capture was awkward,
# since it's the reference every later identity check compares against.
ENROLLMENT_SEQUENCE: list[EnrollmentPose] = [
    EnrollmentPose.CENTER,
    EnrollmentPose.LEFT,
    EnrollmentPose.RIGHT,
    EnrollmentPose.UP,
    EnrollmentPose.DOWN,
    EnrollmentPose.CENTER,
]

CAPTURE_WINDOW_SECONDS = 0.6
CAPTURE_KEY_CODE = 32  # spacebar


class EnrollmentError(RuntimeError):
    pass


# ==============================================================================
# EMBEDDING SIGNATURE AVERAGER
# ==============================================================================
# Explanation:
#   Computes the elementwise mean across multiple 512-D FaceNet embeddings
#   captured during the 0.6s pose window and renormalizes the result to unit length.
#   Ensures the reference signature is robust against single-frame micro-expressions.
# Inputs:
#   - signatures: list of FaceSignature objects captured during pose window
# Returns:
#   - Single averaged and L2-normalized FaceSignature
def _average_signature(signatures: list[FaceSignature]) -> FaceSignature:
    """Elementwise mean of the embeddings, re-normalized to unit length
    (embeddings from FaceEmbedder are always L2-normalized; averaging
    several and renormalizing is the standard way to combine them)."""
    vectors = np.array([s.embedding for s in signatures], dtype=np.float64)
    mean = vectors.mean(axis=0)
    norm = np.linalg.norm(mean)
    normalized = mean / norm if norm > 0 else mean
    return FaceSignature(embedding=normalized.tolist())


# ==============================================================================
# ENROLLMENT HUD OVERLAY
# ==============================================================================
# Explanation:
#   Renders pose guidance text (e.g. "turn your head LEFT"), instructions to
#   press SPACE, and an animated green capture progress bar on the video frame.
def _draw_overlay(frame, pose: EnrollmentPose, capturing: bool, progress: float, pose_index: int, total: int) -> None:
    color = (0, 200, 0) if capturing else (255, 255, 255)
    cv2.putText(
        frame,
        f"Pose {pose_index + 1}/{total}: turn your head {pose.value}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Press SPACE once to capture (hold the pose steady for a moment)",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if capturing:
        cv2.putText(
            frame, f"Capturing... {progress * 100:.0f}%", (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
        )


# ==============================================================================
# SINGLE POSE CAPTURE LOOP
# ==============================================================================
# Explanation:
#   Displays the video feed until the candidate presses SPACE.
#   Once triggered, buffers face embeddings for 0.6 seconds, averages them,
#   and returns the resulting FaceSignature for that pose.
def _capture_pose(
    camera: CameraCapture, landmarker: FaceLandmarker, embedder: FaceEmbedder, pose: EnrollmentPose, index: int
) -> FaceSignature:
    buffer: list[FaceSignature] = []
    capture_started_at: float | None = None

    while True:
        try:
            frame = camera.read()
        except CameraError as exc:
            raise EnrollmentError(f"Camera read failed during enrollment: {exc}") from exc

        face_result = landmarker.process(frame)
        signature = embedder.embed(frame, face_result)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            raise EnrollmentError("Enrollment aborted by user.")

        if key == CAPTURE_KEY_CODE and capture_started_at is None:
            capture_started_at = time.monotonic()
            buffer = []

        capturing = capture_started_at is not None
        if capturing and signature is not None:
            buffer.append(signature)

        elapsed = (time.monotonic() - capture_started_at) if capture_started_at is not None else 0.0
        progress = min(elapsed / CAPTURE_WINDOW_SECONDS, 1.0) if capturing else 0.0

        _draw_overlay(frame, pose, capturing, progress, index, len(ENROLLMENT_SEQUENCE))
        cv2.imshow(WINDOW_NAME, frame)

        if capturing and elapsed >= CAPTURE_WINDOW_SECONDS:
            if buffer:
                logger.info("Captured enrollment signature for %s (%d frames)", pose.value, len(buffer))
                return _average_signature(buffer)
            # No usable frames (face lost mid-capture) — let them retry.
            capture_started_at = None


# ==============================================================================
# FULL MULTI-POSE ENROLLMENT ORCHESTRATOR
# ==============================================================================
# Explanation:
#   Orchestrates the candidate enrollment sequence:
#   CENTER -> LEFT -> RIGHT -> UP -> DOWN -> CENTER.
#   Returns dictionary mapping each pose to its averaged FaceSignature embedding.
def run_enrollment(
    camera: CameraCapture, landmarker: FaceLandmarker, embedder: FaceEmbedder
) -> dict[EnrollmentPose, FaceSignature]:
    """Run the full CENTER/LEFT/RIGHT/UP/DOWN/CENTER sequence and return
    one signature per pose (the second CENTER capture overwrites the
    first in the returned dict, which is the intended "redo" behavior)."""
    cv2.namedWindow(WINDOW_NAME)
    captured: dict[EnrollmentPose, FaceSignature] = {}

    try:
        for index, pose in enumerate(ENROLLMENT_SEQUENCE):
            captured[pose] = _capture_pose(camera, landmarker, embedder, pose, index)
    finally:
        cv2.destroyWindow(WINDOW_NAME)

    return captured
