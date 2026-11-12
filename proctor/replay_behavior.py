"""Replay a saved unified-event-stream JSON file through the temporal
behavior engine and print the resulting state timeline, timing metrics,
and any review events.

Run with: python -m proctor.replay_behavior <events_json_path>
e.g. against a file saved by `python -m proctor.run_baseline_activity`.
"""

from __future__ import annotations

import argparse
import logging
import statistics
from pathlib import Path

from proctor.behavior.temporal_engine import TemporalBehaviorEngine
from proctor.behavior.timing_analysis import keyboard_idle_durations, mouse_interaction_intervals
from proctor.core.models import QuestionCategory, QuestionDifficulty, QuestionMetadata
from proctor.core.storage import load_events

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# ==============================================================================
# SUMMARY STATISTICS HELPER
# ==============================================================================
# Explanation:
#   Computes count, mean, min, and max for a list of floating-point timing
#   measurements (such as keyboard idle durations or mouse intervals) and
#   logs the formatted summary line.
def _summarize(label: str, values: list[float]) -> None:
    if not values:
        logger.info("%-24s (none)", label)
        return
    logger.info(
        "%-24s n=%d mean=%.2fs min=%.2fs max=%.2fs",
        label,
        len(values),
        statistics.fmean(values),
        min(values),
        max(values),
    )


# ==============================================================================
# BEHAVIOR REPLAY CLI RUNNER
# ==============================================================================
# Explanation:
#   Loads an existing session's recorded event JSON file, feeds it step-by-step
#   through the TemporalBehaviorEngine, and reconstructs the candidate's state
#   timeline (NORMAL, LOOKING_AWAY, THINKING, etc.), timing metrics, and any
#   raised ReviewEvent patterns.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events_path", type=Path)
    parser.add_argument(
        "--question-category",
        choices=[c.value for c in QuestionCategory],
        default=None,
        help="Simulate this question category being active for the whole replay (Step 13 context tagging).",
    )
    parser.add_argument(
        "--question-difficulty",
        choices=[d.value for d in QuestionDifficulty],
        default=None,
        help="Simulate this question difficulty (requires --question-category).",
    )
    parser.add_argument("--question-type", default="MCQ", help="Question format label, e.g. MCQ/CODING.")
    parser.add_argument("--question-id", type=int, default=1)
    args = parser.parse_args()

    # Load recorded event stream from JSON
    events = load_events(args.events_path)
    logger.info("Loaded %d events from %s", len(events), args.events_path)

    # Initialize temporal engine and attach optional question context
    engine = TemporalBehaviorEngine()
    if args.question_category is not None:
        if args.question_difficulty is None:
            parser.error("--question-category requires --question-difficulty")
        question = QuestionMetadata(
            question_id=args.question_id,
            type=args.question_type,
            category=QuestionCategory(args.question_category),
            difficulty=QuestionDifficulty(args.question_difficulty),
        )
        engine.set_current_question(question)
        logger.info("Simulating active question: %s", question.model_dump())

    # Feed events through state machine
    changes = engine.process_events(events)

    # Log state transitions
    logger.info("\n-- State timeline --")
    for change in changes:
        logger.info("t=%.2f  %-20s %s", change.timestamp, change.state.value, change.reason)

    # Log timing measurements
    timing_metrics = engine.pop_timing_metrics()
    logger.info("\n-- Timing metrics (%d) --", len(timing_metrics))
    for metric in timing_metrics:
        fields = {
            "gaze_deviation_s": metric.gaze_deviation_duration_seconds,
            "return_to_activity_s": metric.time_between_return_and_activity_seconds,
            "since_prev_cycle_s": metric.time_since_previous_cycle_seconds,
            "cycle_count_in_window": metric.cycle_count_in_window,
            "keyboard_idle_s": metric.keyboard_idle_duration_seconds,
            "question_id": metric.question_id,
        }
        present = {k: v for k, v in fields.items() if v is not None}
        logger.info("t=%.2f  %-24s %s", metric.timestamp, metric.kind, present)

    # Log flagged review events
    review_events = engine.pop_review_events()
    logger.info("\n-- Review events (%d) --", len(review_events))
    for review in review_events:
        logger.info(
            "t=%.2f  %-32s occurrences=%d window=%.0fs\n  %s\n  %s",
            review.timestamp,
            review.category,
            review.occurrence_count,
            review.window_seconds,
            review.description,
            review.details,
        )

    # Output session-wide summary
    logger.info("\n-- Session-wide timing summary --")
    _summarize("mouse intervals", mouse_interaction_intervals(events))
    _summarize("keyboard idle periods", keyboard_idle_durations(events))


if __name__ == "__main__":
    main()
