"""Build a personalized baseline from a saved calibration file.

Run with: python -m proctor.build_baseline <calibration_json_path>
If no path is given, uses the most recently modified file in
calibration_data/calibration_*.json.

Saves the result to calibration_data/baseline_<timestamp>.json and
prints the resulting per-signal ranges.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from proctor.core.storage import CalibrationFormatError, load_calibration_samples, save_candidate_baseline
from proctor.perception.baseline import BaselineError, build_candidate_baseline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "calibration_data"


# ==============================================================================
# CALIBRATION FILE FINDER
# ==============================================================================
# Explanation:
#   Searches the calibration data directory and returns the path of the most
#   recent calibration session JSON file. Used when the user runs the baseline
#   builder without explicitly specifying a path argument.
# Returns:
#   - Path to the latest calibration_*.json file
# Raises:
#   - SystemExit if no calibration files are found
def _find_latest_calibration_file() -> Path:
    candidates = sorted(DATA_DIR.glob("calibration_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit(f"No calibration_*.json files found in {DATA_DIR}. Run `python -m proctor.calibrate` first.")
    return candidates[-1]


# ==============================================================================
# MAIN CLI ENTRY POINT
# ==============================================================================
# Explanation:
#   Loads 5-point calibration samples from disk, computes the personalized
#   min/max baseline ranges (yaw, pitch, roll, face coordinates, gaze ratios),
#   saves the baseline to a new timestamped JSON file, and prints the summary.
def main() -> None:
    # Set up command-line arguments (optional calibration file path)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_path", nargs="?", type=Path, default=None)
    args = parser.parse_args()

    # Determine calibration file path and load sample records
    calibration_path = args.calibration_path or _find_latest_calibration_file()
    logger.info("Loading calibration samples from %s", calibration_path)
    try:
        samples = load_calibration_samples(calibration_path)
    except CalibrationFormatError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    # Compute the candidate's personalized baseline envelope
    try:
        baseline = build_candidate_baseline(samples)
    except BaselineError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    # Persist baseline to calibration_data/baseline_<timestamp>.json
    output_path = DATA_DIR / f"baseline_{int(time.time())}.json"
    save_candidate_baseline(output_path, baseline)
    logger.info("Saved baseline (%d samples) to %s", baseline.sample_count, output_path)

    # Display calibrated signal ranges on screen for review
    for name in ("yaw", "pitch", "roll", "face_center_x", "face_center_y", "face_width", "face_height"):
        r = getattr(baseline, name)
        logger.info("%-16s [%+7.2f, %+7.2f]", name, r.min, r.max)
    if baseline.gaze_horizontal_ratio is not None:
        logger.info(
            "%-16s [%+7.2f, %+7.2f]",
            "gaze_horizontal",
            baseline.gaze_horizontal_ratio.min,
            baseline.gaze_horizontal_ratio.max,
        )
    if baseline.gaze_vertical_ratio is not None:
        logger.info(
            "%-16s [%+7.2f, %+7.2f]",
            "gaze_vertical",
            baseline.gaze_vertical_ratio.min,
            baseline.gaze_vertical_ratio.max,
        )


if __name__ == "__main__":
    main()
