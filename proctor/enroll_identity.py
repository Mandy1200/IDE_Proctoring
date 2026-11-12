"""Face enrollment entry point (Step 16 setup).

Run with: python -m proctor.enroll_identity
For each pose (CENTER, LEFT, RIGHT, UP, DOWN, CENTER again): turn your
head into that position, hold steady, and press SPACE once to capture.
Press 'q' at any point to abort.

Saves the reference signatures to
calibration_data/enrollment_<timestamp>.json for later identity checks
(see check_identity in perception/identity.py).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from proctor.core.storage import save_identity_enrollment
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.enrollment import EnrollmentError, run_enrollment
from proctor.perception.face_embedding import FaceEmbedder
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker, FaceLandmarkerError
from proctor.perception.identity import build_enrollment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "calibration_data"


# ==============================================================================
# IDENTITY ENROLLMENT CLI RUNNER
# ==============================================================================
# Explanation:
#   Captures a candidate's baseline face signatures across multiple head poses
#   (CENTER, LEFT, RIGHT, UP, DOWN) using FaceNet deep embeddings.
#   Stores the 512-dimensional embedding vectors into an enrollment JSON file
#   that serves as ground truth to verify the candidate's identity during the exam.
# Process Flow:
#   1. Initialize MediaPipe FaceLandmarker for face bounding/detection.
#   2. Load FaceNet InceptionResnetV1 embedding model.
#   3. Guide candidate through the 5-pose capture sequence.
#   4. Compute L2-normalized 512-float vector for each pose.
#   5. Save the IdentityEnrollment container to calibration_data/enrollment_<timestamp>.json.
def main() -> None:
    # Initialize landmark detector
    try:
        landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    # Load FaceNet neural network for 512-D face embeddings
    logger.info("Loading face embedding model (first run downloads pretrained weights)...")
    embedder = FaceEmbedder()

    # Capture multi-pose facial frames via interactive window
    try:
        with CameraCapture() as camera, landmarker:
            captured = run_enrollment(camera, landmarker, embedder)
    except (CameraError, EnrollmentError) as exc:
        logger.error("Enrollment failed: %s", exc)
        raise SystemExit(1) from exc

    # Package captured embeddings into an IdentityEnrollment object
    enrollment = build_enrollment(captured)

    # Persist reference biometric profile to disk
    output_path = OUTPUT_DIR / f"enrollment_{int(time.time())}.json"
    save_identity_enrollment(output_path, enrollment)
    logger.info("Saved enrollment (%d poses) to %s", len(enrollment.samples), output_path)


if __name__ == "__main__":
    main()
