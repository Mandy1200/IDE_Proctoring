"""Five-point calibration entry point.

Run with: python -m proctor.calibrate
For each of the 5 targets: look at the circle, click and hold it until
it turns green, then release. Press 'q' at any point to abort.

Samples are saved to calibration_data/<timestamp>.json for later use by
the (not-yet-built) personalized baseline step.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from proctor.core.storage import save_calibration_samples
from proctor.perception.calibration import CalibrationError, run_calibration
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker, FaceLandmarkerError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "calibration_data"


# ==============================================================================
# CALIBRATION CLI RUNNER
# ==============================================================================
# Explanation:
#   Initializes the camera and MediaPipe FaceLandmarker, launches the full-screen
#   5-point calibration protocol where the candidate looks at dots on screen,
#   records confirmed landmark/gaze samples, and saves them to a timestamped JSON file.
# Process Flow:
#   1. Load MediaPipe FaceLandmarker model.
#   2. Open camera video stream.
#   3. Guide candidate through 5 targets (TOP_LEFT, TOP_RIGHT, BOTTOM_RIGHT, BOTTOM_LEFT, CENTER).
#   4. Compute average head pose and gaze metrics for each target.
#   5. Write results to calibration_data/calibration_<timestamp>.json.
def main() -> None:
    # Initialize the facial landmarker
    try:
        landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    # Open camera and execute the interactive 5-point calibration sequence
    try:
        with CameraCapture() as camera, landmarker:
            samples = run_calibration(camera, landmarker)
    except (CameraError, CalibrationError) as exc:
        logger.error("Calibration failed: %s", exc)
        raise SystemExit(1) from exc

    # Save recorded samples to disk for baseline derivation
    output_path = OUTPUT_DIR / f"calibration_{int(time.time())}.json"
    save_calibration_samples(output_path, samples)
    logger.info("Saved %d calibration samples to %s", len(samples), output_path)

    # Log individual sample readings for user feedback
    for sample in samples:
        logger.info(
            "%-14s yaw=%+.1f pitch=%+.1f roll=%+.1f face_center=(%.2f, %.2f)",
            sample.target.value,
            sample.yaw,
            sample.pitch,
            sample.roll,
            sample.face_center_x,
            sample.face_center_y,
        )


if __name__ == "__main__":
    main()
