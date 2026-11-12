"""Identity-check precision/recall harness — real ground truth, no
guessing.

The ground truth here is a human confirming, live, who is actually in
front of the camera right now: press 'g' if it's genuinely the enrolled
candidate, 'i' if it's a different person (an impostor test — get a
friend or family member to sit in for this). That label, plus what
check_identity() predicted at that same moment, is one labeled trial.

Trials accumulate across runs into one dataset file, since a real
impostor test needs a second human being physically present — you'll
likely run this once as yourself, then again later with someone else,
and both runs should count toward the same report.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2

from proctor.core.models import IdentityEnrollment
from proctor.evaluation.metrics import BinaryConfusion
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_embedding import FaceEmbedder
from proctor.perception.face_landmarker import FaceLandmarker
from proctor.perception.identity import check_identity

logger = logging.getLogger(__name__)

WINDOW_NAME = "Identity Accuracy Test"

# Trials predicted the SAME KEYS below are labeled with:
GENUINE_KEY = ord("g")
IMPOSTOR_KEY = ord("i")
QUIT_KEY = ord("q")


class IdentityAccuracyError(RuntimeError):
    pass


# ==============================================================================
# INTERACTIVE IDENTITY LABELING SESSION
# ==============================================================================
# Explanation:
#   Presents a live webcam feed displaying real-time identity checking results.
#   A human tester provides ground-truth labels by keyboard:
#   - Press 'g': Confirms genuine enrolled candidate is in frame.
#   - Press 'i': Confirms an impostor / second person is in frame.
#   Records paired ground truth vs model prediction for empirical accuracy scoring.
def run_identity_labeling_session(
    camera: CameraCapture, landmarker: FaceLandmarker, embedder: FaceEmbedder, enrollment: IdentityEnrollment
) -> list[dict]:
    """Live loop: show the current identity check result, let a human
    press 'g' (genuine) or 'i' (impostor) to label the current instant.
    Returns a list of labeled trial dicts.
    """
    cv2.namedWindow(WINDOW_NAME)
    trials: list[dict] = []

    try:
        while True:
            try:
                frame = camera.read()
            except CameraError as exc:
                raise IdentityAccuracyError(f"Camera read failed: {exc}") from exc

            face_result = landmarker.process(frame)
            live_signature = embedder.embed(frame, face_result) if face_result.face_count == 1 else None
            result = check_identity(enrollment, face_result.face_count, live_signature)

            status = "MISMATCH SUSPECTED" if result.identity_mismatch_suspected else "ok"
            cv2.putText(
                frame,
                f"faces={result.faces_detected}  {status}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255) if result.identity_mismatch_suspected else (0, 200, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Press G = this really is the enrolled person, I = it's someone else, Q = done",
                (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == QUIT_KEY:
                break
            if key in (GENUINE_KEY, IMPOSTOR_KEY):
                ground_truth_is_impostor = key == IMPOSTOR_KEY
                trials.append(
                    {
                        "timestamp": time.time(),
                        "faces_detected": result.faces_detected,
                        "signature_distance": result.signature_distance,
                        "predicted_mismatch": result.identity_mismatch_suspected,
                        "ground_truth_is_impostor": ground_truth_is_impostor,
                    }
                )
                logger.info(
                    "Labeled trial: predicted_mismatch=%s ground_truth_impostor=%s",
                    result.identity_mismatch_suspected,
                    ground_truth_is_impostor,
                )
    finally:
        cv2.destroyWindow(WINDOW_NAME)

    return trials


# ==============================================================================
# DATASET LOADING AND SAVING
# ==============================================================================
# Explanation:
#   Loads historical trial dictionaries from JSON file, returning empty list if missing.
def load_dataset(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text())


# Explanation:
#   Persists the list of trial dictionaries to a formatted JSON file.
def save_dataset(path: Path, trials: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trials, indent=2))


# ==============================================================================
# CONFUSION MATRIX ACCUMULATOR
# ==============================================================================
# Explanation:
#   Converts labeled trials into a BinaryConfusion object:
#   - Positive class: Impostor (predicted_mismatch=True, ground_truth_is_impostor=True).
#   - Negative class: Genuine (predicted_mismatch=False, ground_truth_is_impostor=False).
def compute_confusion(trials: list[dict]) -> BinaryConfusion:
    """predicted_mismatch is treated as "predicted impostor" (positive)."""
    confusion = BinaryConfusion()
    for trial in trials:
        confusion.add(
            predicted_positive=bool(trial["predicted_mismatch"]),
            actual_positive=bool(trial["ground_truth_is_impostor"]),
        )
    return confusion
