"""Gaze-classifier accuracy harness — real ground truth, no guessing.

The ground truth here is simply: you are told to look at a specific,
known point on your screen, and you click-and-hold on it to confirm
you're looking there (same interaction as five-point calibration). What
the classifier predicted while you held that pose is compared against
what it *should* have predicted for that screen zone.

This only tests 5 single-axis zones (center + one point per direction)
because the gaze classifier itself only ever picks one dominant axis —
testing a corner (e.g. top-left) wouldn't have one unambiguous correct
answer to grade against.

Head pose (yaw/pitch/roll) has no independent ground truth available
here (that would need a physical rig or precise monitor/camera
geometry) — so this only reports *repeatability* (how consistent the
measurement is across repeated visits to the same point), not absolute
angular accuracy. That distinction is reported explicitly, never
blurred.
"""

from __future__ import annotations

import logging
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2

from proctor.core.models import GazeDirection
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_landmarker import FaceLandmarker
from proctor.perception.gaze import compute_gaze
from proctor.perception.head_pose import compute_head_pose

logger = logging.getLogger(__name__)

WINDOW_NAME = "Gaze Accuracy Test"

# (label, expected_direction, screen_x, screen_y)
TARGETS: list[tuple[str, GazeDirection, float, float]] = [
    ("CENTER", GazeDirection.SCREEN, 0.50, 0.50),
    ("TOP", GazeDirection.UP, 0.50, 0.08),
    ("BOTTOM", GazeDirection.DOWN, 0.50, 0.92),
    ("LEFT", GazeDirection.LEFT, 0.06, 0.50),
    ("RIGHT", GazeDirection.RIGHT, 0.94, 0.50),
]

DEFAULT_REPETITIONS = 3
MIN_HOLD_SECONDS = 0.6
TARGET_CLICK_RADIUS_PX = 45


class GazeAccuracyError(RuntimeError):
    pass


# ==============================================================================
# GAZE TRIAL RECORD CONTAINER
# ==============================================================================
# Explanation:
#   Stores results from a single gaze target trial:
#   - Expected target direction (ground truth from known screen position).
#   - Predicted gaze direction from iris/head-pose classifier.
#   - Vote breakdown across captured frames during the hold window.
#   - Raw yaw/pitch/roll values captured during the trial.
@dataclass
class Trial:
    label: str
    expected_direction: GazeDirection
    screen_x: float
    screen_y: float
    predicted_direction: GazeDirection
    direction_votes: dict[str, int]
    yaw_values: list[float] = field(default_factory=list)
    pitch_values: list[float] = field(default_factory=list)
    roll_values: list[float] = field(default_factory=list)


@dataclass
class _MouseTracker:
    is_down: bool = False
    position: tuple[int, int] = (0, 0)

    def callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        self.position = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.is_down = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.is_down = False


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


# ==============================================================================
# SHUFFLED TRIAL PLAN GENERATOR
# ==============================================================================
# Explanation:
#   Generates an unbiased evaluation sequence: repeats the 5 screen targets
#   N times, shuffling the order within each repetition block.
def build_trial_plan(repetitions: int = DEFAULT_REPETITIONS, seed: int | None = None) -> list[tuple[str, GazeDirection, float, float]]:
    """Repeat the 5 targets `repetitions` times, shuffled within each
    repetition so results aren't biased by a fixed visit order."""
    rng = random.Random(seed)
    plan: list[tuple[str, GazeDirection, float, float]] = []
    for _ in range(repetitions):
        block = list(TARGETS)
        rng.shuffle(block)
        plan.extend(block)
    return plan


# ==============================================================================
# SINGLE GAZE TRIAL CAPTURE
# ==============================================================================
# Explanation:
#   Displays one target on screen, waits for the candidate to click-and-hold it
#   for 0.6 seconds while looking at it, buffers predicted gaze directions,
#   and takes the majority vote as the trial's prediction.
def _capture_trial(
    camera: CameraCapture,
    landmarker: FaceLandmarker,
    tracker: _MouseTracker,
    label: str,
    expected_direction: GazeDirection,
    screen_x: float,
    screen_y: float,
) -> Trial:
    buffer_directions: Counter = Counter()
    yaw_values: list[float] = []
    pitch_values: list[float] = []
    roll_values: list[float] = []
    holding_since: float | None = None

    while True:
        try:
            frame = camera.read()
        except CameraError as exc:
            raise GazeAccuracyError(f"Camera read failed: {exc}") from exc

        height, width = frame.shape[:2]
        target_px = (int(screen_x * width), int(screen_y * height))

        face_result = landmarker.process(frame)
        pose = compute_head_pose(face_result)
        gaze = compute_gaze(face_result, pose)

        near_target = _distance(tracker.position, target_px) <= TARGET_CLICK_RADIUS_PX
        if tracker.is_down and near_target:
            if holding_since is None:
                holding_since = time.monotonic()
            buffer_directions[gaze.direction.value] += 1
            if pose is not None:
                yaw_values.append(pose.yaw)
                pitch_values.append(pose.pitch)
                roll_values.append(pose.roll)
        elif not tracker.is_down:
            holding_since = None
            buffer_directions.clear()
            yaw_values, pitch_values, roll_values = [], [], []

        held_duration = (time.monotonic() - holding_since) if holding_since is not None else 0.0
        color = (0, 200, 0) if held_duration >= MIN_HOLD_SECONDS else (0, 165, 255)
        cv2.circle(frame, target_px, 18, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Look at: {label}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame, "Click and hold the circle", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            raise GazeAccuracyError("Gaze accuracy test aborted by user.")

        if held_duration >= MIN_HOLD_SECONDS and buffer_directions:
            predicted = GazeDirection(buffer_directions.most_common(1)[0][0])
            return Trial(
                label=label,
                expected_direction=expected_direction,
                screen_x=screen_x,
                screen_y=screen_y,
                predicted_direction=predicted,
                direction_votes=dict(buffer_directions),
                yaw_values=yaw_values,
                pitch_values=pitch_values,
                roll_values=roll_values,
            )


# ==============================================================================
# FULL GAZE ACCURACY TEST ORCHESTRATOR
# ==============================================================================
# Explanation:
#   Executes the full randomized gaze accuracy sequence across all planned targets
#   and returns the list of completed Trial results.
def run_gaze_accuracy_test(
    camera: CameraCapture, landmarker: FaceLandmarker, repetitions: int = DEFAULT_REPETITIONS, seed: int | None = None
) -> list[Trial]:
    plan = build_trial_plan(repetitions, seed=seed)
    tracker = _MouseTracker()
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, tracker.callback)

    trials: list[Trial] = []
    try:
        for label, expected_direction, screen_x, screen_y in plan:
            trial = _capture_trial(camera, landmarker, tracker, label, expected_direction, screen_x, screen_y)
            trials.append(trial)
            logger.info(
                "%-8s expected=%-8s predicted=%-8s votes=%s",
                label,
                expected_direction.value,
                trial.predicted_direction.value,
                trial.direction_votes,
            )
    finally:
        cv2.destroyWindow(WINDOW_NAME)

    return trials


# ==============================================================================
# HEAD-POSE REPEATABILITY REPORT GENERATOR
# ==============================================================================
# Explanation:
#   Computes standard deviation (std dev) of yaw, pitch, and roll across repeats
#   of the same target to assess sensor consistency and measurement stability.
def repeatability_report(trials: list[Trial]) -> dict[str, dict[str, float]]:
    """Standard deviation of yaw/pitch/roll across all trials for each
    target label — a measurement-consistency metric, NOT accuracy
    against any absolute ground truth (none exists here).
    """
    report: dict[str, dict[str, float]] = {}
    by_label: dict[str, list[Trial]] = {}
    for trial in trials:
        by_label.setdefault(trial.label, []).append(trial)

    for label, group in by_label.items():
        yaw_means = [statistics.fmean(t.yaw_values) for t in group if t.yaw_values]
        pitch_means = [statistics.fmean(t.pitch_values) for t in group if t.pitch_values]
        roll_means = [statistics.fmean(t.roll_values) for t in group if t.roll_values]
        report[label] = {
            "yaw_std": statistics.pstdev(yaw_means) if len(yaw_means) > 1 else 0.0,
            "pitch_std": statistics.pstdev(pitch_means) if len(pitch_means) > 1 else 0.0,
            "roll_std": statistics.pstdev(roll_means) if len(roll_means) > 1 else 0.0,
        }
    return report
