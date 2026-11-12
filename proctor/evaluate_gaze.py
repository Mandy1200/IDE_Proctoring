"""Gaze-classifier accuracy test entry point.

Run with: python -m proctor.evaluate_gaze [--repetitions N]
For each of 5 targets (CENTER/TOP/BOTTOM/LEFT/RIGHT), repeated N times
in shuffled order: click and hold the circle while looking at it. At
the end, prints a confusion matrix + accuracy against the *known*
expected direction for each target, plus a head-pose repeatability
report (NOT absolute accuracy — see evaluation/gaze_accuracy.py).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from proctor.evaluation.gaze_accuracy import (
    DEFAULT_REPETITIONS,
    GazeAccuracyError,
    repeatability_report,
    run_gaze_accuracy_test,
)
from proctor.evaluation.metrics import multiclass_confusion_matrix, overall_accuracy, per_class_accuracy
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker, FaceLandmarkerError

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "evaluation_data"


# ==============================================================================
# GAZE ACCURACY EVALUATION CLI RUNNER
# ==============================================================================
# Explanation:
#   Conducts an empirical test of the gaze classifier and head-pose stability.
#   Presents 5 target locations (CENTER, TOP, BOTTOM, LEFT, RIGHT) in randomized
#   order N times. Compares the predicted gaze direction with the known ground-truth
#   target to produce a multi-class confusion matrix, per-direction accuracy,
#   and head-pose repeatability metrics (standard deviation).
def main() -> None:
    # Parse CLI flags (repetitions per target, optional random seed)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    # Initialize FaceLandmarker
    try:
        landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    # Run the interactive screen-based gaze target trial sequence
    try:
        with CameraCapture() as camera, landmarker:
            trials = run_gaze_accuracy_test(camera, landmarker, repetitions=args.repetitions, seed=args.seed)
    except (CameraError, GazeAccuracyError) as exc:
        logger.error("Gaze accuracy test failed: %s", exc)
        raise SystemExit(1) from exc

    # Build multiclass confusion matrix (expected vs predicted direction)
    pairs = [(t.expected_direction.value, t.predicted_direction.value) for t in trials]
    matrix = multiclass_confusion_matrix(pairs)

    # Log per-class and overall classification accuracy
    logger.info("\n-- Gaze classifier accuracy (%d trials) --", len(trials))
    for expected, accuracy in per_class_accuracy(matrix).items():
        logger.info("%-8s accuracy=%.0f%%  confused_with=%s", expected, accuracy * 100, dict(matrix[expected]))
    logger.info("OVERALL accuracy=%.0f%%", overall_accuracy(matrix) * 100)

    # Log head pose repeatability metrics (yaw/pitch/roll std dev)
    logger.info("\n-- Head pose repeatability (std dev across repeats, NOT absolute accuracy) --")
    for label, stats in repeatability_report(trials).items():
        logger.info(
            "%-8s yaw_std=%.2f  pitch_std=%.2f  roll_std=%.2f",
            label,
            stats["yaw_std"],
            stats["pitch_std"],
            stats["roll_std"],
        )

    # Export full trial details to evaluation_data/gaze_accuracy_<timestamp>.json
    output_path = OUTPUT_DIR / f"gaze_accuracy_{int(time.time())}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            [
                {
                    "label": t.label,
                    "expected_direction": t.expected_direction.value,
                    "predicted_direction": t.predicted_direction.value,
                    "direction_votes": t.direction_votes,
                    "yaw_values": t.yaw_values,
                    "pitch_values": t.pitch_values,
                    "roll_values": t.roll_values,
                }
                for t in trials
            ],
            indent=2,
        )
    )
    logger.info("\nSaved raw trial data to %s", output_path)


if __name__ == "__main__":
    main()
