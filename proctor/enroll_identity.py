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


def main() -> None:
    try:
        landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    logger.info("Loading face embedding model (first run downloads pretrained weights)...")
    embedder = FaceEmbedder()

    try:
        with CameraCapture() as camera, landmarker:
            captured = run_enrollment(camera, landmarker, embedder)
    except (CameraError, EnrollmentError) as exc:
        logger.error("Enrollment failed: %s", exc)
        raise SystemExit(1) from exc

    enrollment = build_enrollment(captured)

    output_path = OUTPUT_DIR / f"enrollment_{int(time.time())}.json"
    save_identity_enrollment(output_path, enrollment)
    logger.info("Saved enrollment (%d poses) to %s", len(enrollment.samples), output_path)


if __name__ == "__main__":
    main()
