"""Natural interaction baseline entry point (Step 7).

Run this right after `python -m proctor.calibrate`. It records ~25s of
head pose, gaze, face position, and keyboard/mouse activity while you
interact naturally (type something, move the mouse). Not a cheating
test — it just establishes what normal working behavior looks like for
you before any real assessment content exists.

Run with: python -m proctor.run_baseline_activity [--duration SECONDS]
Press 'q' at any point to abort early.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter
from pathlib import Path

from proctor.core.storage import save_events
from proctor.perception.baseline_activity import BaselineActivityError, DEFAULT_DURATION_SECONDS, run_baseline_activity
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker, FaceLandmarkerError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "calibration_data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SECONDS)
    args = parser.parse_args()

    try:
        landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    try:
        with CameraCapture() as camera, landmarker:
            events = run_baseline_activity(camera, landmarker, duration_seconds=args.duration)
    except (CameraError, BaselineActivityError) as exc:
        logger.error("Baseline activity failed: %s", exc)
        raise SystemExit(1) from exc

    output_path = OUTPUT_DIR / f"baseline_activity_{int(time.time())}.json"
    save_events(output_path, events)
    logger.info("Saved %d events to %s", len(events), output_path)

    counts = Counter(e.event_type.value for e in events)
    for event_type, count in counts.most_common():
        logger.info("%-28s %d", event_type, count)


if __name__ == "__main__":
    main()
