"""Temporal-behavior-engine precision/recall test entry point.

Run with:
  python -m proctor.evaluate_temporal_engine <events.json> <labels.json>

events.json is a saved unified event stream (from run_baseline_activity
or live_session --save-events). labels.json is a JSON list you write by
hand, e.g.:

  [
    {"start_seconds": 14.0, "end_seconds": 24.0, "note": "did the 3x look-away-then-paste pattern on purpose"}
  ]

start_seconds/end_seconds are offsets from the recording's start (i.e.
"14 seconds in"), not epoch time. Anything not covered by a window is
implicitly "should not have been flagged".
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from proctor.core.storage import load_events
from proctor.evaluation.temporal_engine_accuracy import evaluate, load_labels

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# ==============================================================================
# TEMPORAL ENGINE EVALUATION CLI RUNNER
# ==============================================================================
# Explanation:
#   Benchmarks the temporal behavior engine against hand-labeled ground-truth
#   windows of anomalous patterns (e.g. looking away, returning, answering in a loop).
#   Computes precision, recall, caught windows (true positives), missed windows
#   (false negatives), and spurious review events (false positives).
# Inputs:
#   - events_path: JSON file containing raw timestamped events from live/baseline session
#   - labels_path: JSON file specifying known ground-truth anomaly windows
def main() -> None:
    # Set up command line argument parser
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("events_path", type=Path)
    parser.add_argument("labels_path", type=Path)
    args = parser.parse_args()

    # Load input event stream and ground truth labels
    events = load_events(args.events_path)
    labels = load_labels(args.labels_path)
    logger.info("Loaded %d events and %d labeled windows", len(events), len(labels))

    # Evaluate the temporal engine's performance on this dataset
    confusion, review_events, missed_windows = evaluate(events, labels)

    # Log review events raised by the temporal engine
    logger.info("\n-- Review events the engine actually raised (%d) --", len(review_events))
    start_time = min((e.timestamp for e in events), default=0.0)
    for review in review_events:
        logger.info("t=%.1fs  %s: %s", review.timestamp - start_time, review.category, review.description)

    # Log ground truth windows that were missed
    logger.info("\n-- Missed labeled windows (%d) --", len(missed_windows))
    for window in missed_windows:
        logger.info("%.1fs-%.1fs  %s", window.start_seconds, window.end_seconds, window.note)

    # Display final precision and recall metrics
    logger.info("\n-- Scoring --")
    logger.info("true_positive  (labeled window the engine caught)     = %d", confusion.true_positive)
    logger.info("false_negative (labeled window the engine missed)     = %d", confusion.false_negative)
    logger.info("false_positive (engine flagged something unlabeled)   = %d", confusion.false_positive)
    precision = confusion.precision
    recall = confusion.recall
    logger.info("precision = %s", f"{precision:.0%}" if precision is not None else "n/a (no review events fired)")
    logger.info("recall    = %s", f"{recall:.0%}" if recall is not None else "n/a (no labeled windows given)")


if __name__ == "__main__":
    main()
