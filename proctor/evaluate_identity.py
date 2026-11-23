"""Identity-check precision/recall test entry point.

Run with: python -m proctor.evaluate_identity --enrollment <path>
While it's running, press 'g' every so often while it's really you in
frame, and 'i' whenever it's actually someone else (recruit a friend or
family member for this — it's the only way to get a real impostor
trial). Press 'q' when done. Trials accumulate into
evaluation_data/identity_trials.json across every run of this script,
so you can build up impostor trials over multiple sessions.

Run with --report and no camera needed to just print the confusion
matrix / precision / recall from whatever's been collected so far.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from proctor.core.storage import EnrollmentFormatError, load_identity_enrollment
from proctor.evaluation.identity_accuracy import (
    IdentityAccuracyError,
    compute_confusion,
    load_dataset,
    run_identity_labeling_session,
    save_dataset,
)
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_embedding import FaceEmbedder
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker, FaceLandmarkerError

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DATASET_PATH = Path(__file__).resolve().parent.parent / "evaluation_data" / "identity_trials.json"


# ==============================================================================
# REPORT FORMATTER
# ==============================================================================
# Explanation:
#   Computes the binary confusion matrix (TP, FP, TN, FN), precision, recall,
#   and overall accuracy across all recorded genuine and impostor identity trials,
#   and prints the results to the log.
# Inputs:
#   - trials: list of trial dictionaries containing label and prediction flags
def _print_report(trials: list[dict]) -> None:
    confusion = compute_confusion(trials)
    logger.info("\n-- Identity check accuracy (%d labeled trials) --", confusion.total)
    logger.info("true_positive  (correctly flagged impostor) = %d", confusion.true_positive)
    logger.info("false_positive (genuine wrongly flagged)    = %d", confusion.false_positive)
    logger.info("true_negative  (genuine correctly passed)   = %d", confusion.true_negative)
    logger.info("false_negative (missed impostor)            = %d", confusion.false_negative)
    precision = confusion.precision
    recall = confusion.recall
    accuracy = confusion.accuracy
    logger.info("precision = %s", f"{precision:.0%}" if precision is not None else "n/a (no impostor flags yet)")
    logger.info("recall    = %s", f"{recall:.0%}" if recall is not None else "n/a (no impostor trials yet)")
    logger.info("accuracy  = %s", f"{accuracy:.0%}" if accuracy is not None else "n/a (no trials yet)")


# ==============================================================================
# IDENTITY EVALUATION CLI RUNNER
# ==============================================================================
# Explanation:
#   Runs an interactive live labeling session where the tester presses 'g' for
#   genuine candidate and 'i' for an impostor face. Compares the face embedding
#   against reference enrollment, records trials, and computes accuracy metrics.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enrollment", type=Path, default=None)
    parser.add_argument("--report", action="store_true", help="Only print the report from existing data; no camera.")
    args = parser.parse_args()

    # If --report is passed, skip camera and output stats from existing dataset
    if args.report:
        _print_report(load_dataset(DATASET_PATH))
        return

    # Validate enrollment path requirement
    if args.enrollment is None:
        parser.error("--enrollment is required unless --report is given")

    # Load enrolled candidate face reference
    try:
        enrollment = load_identity_enrollment(args.enrollment)
    except EnrollmentFormatError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    # Initialize landmark detector
    try:
        landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    # Initialize FaceNet embedder
    embedder = FaceEmbedder()

    # Run the interactive live labeling session with webcam
    try:
        with CameraCapture() as camera, landmarker:
            new_trials = run_identity_labeling_session(camera, landmarker, embedder, enrollment)
    except (CameraError, IdentityAccuracyError) as exc:
        logger.error("Identity accuracy session failed: %s", exc)
        raise SystemExit(1) from exc

    # Merge new trials with historical trials and save to disk
    all_trials = load_dataset(DATASET_PATH) + new_trials
    save_dataset(DATASET_PATH, all_trials)
    logger.info("Recorded %d new trials (dataset now has %d total)", len(new_trials), len(all_trials))

    # Print final evaluation metrics
    _print_report(all_trials)


if __name__ == "__main__":
    main()
