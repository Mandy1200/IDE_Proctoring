"""Five-point active calibration.

Displays one target at a time (TOP_LEFT -> TOP_RIGHT -> BOTTOM_RIGHT ->
BOTTOM_LEFT -> CENTER). The candidate looks at the target and clicks and
holds on it; while held, we buffer per-frame face/pose/gaze signals, and
on release (if held long enough) average them into one CalibrationSample.

This module only *collects* calibration samples. It does not compute a
personalized baseline/envelope from them — that's a separate, later step
that consumes CalibrationSample data.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2

from proctor.core.models import (
    CalibrationSample,
    CalibrationTarget,
    Landmark3D,
)
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_geometry import compute_face_position
from proctor.perception.face_landmarker import FaceLandmarker
from proctor.perception.gaze import compute_gaze
from proctor.perception.head_pose import compute_head_pose

logger = logging.getLogger(__name__)

WINDOW_NAME = "Five-Point Calibration"

CALIBRATION_SEQUENCE: list[CalibrationTarget] = [
    CalibrationTarget.TOP_LEFT,
    CalibrationTarget.TOP_RIGHT,
    CalibrationTarget.BOTTOM_RIGHT,
    CalibrationTarget.BOTTOM_LEFT,
    CalibrationTarget.CENTER,
]

# Normalized (0-1) screen position of each target. Kept in one place so
# nothing else has to know target layout.
TARGET_SCREEN_POSITIONS: dict[CalibrationTarget, tuple[float, float]] = {
    CalibrationTarget.TOP_LEFT: (0.06, 0.08),
    CalibrationTarget.TOP_RIGHT: (0.94, 0.08),
    CalibrationTarget.BOTTOM_RIGHT: (0.94, 0.92),
    CalibrationTarget.BOTTOM_LEFT: (0.06, 0.92),
    CalibrationTarget.CENTER: (0.50, 0.50),
}

MIN_HOLD_SECONDS = 0.6
TARGET_CLICK_RADIUS_PX = 45


class CalibrationError(RuntimeError):
    pass


# ==============================================================================
# PER-FRAME SIGNAL BUFFER CONTAINER
# ==============================================================================
# Explanation:
#   Data structure buffering raw head pose, bounding geometry, and gaze ratios
#   for a single video frame while the candidate holds down a calibration target.
@dataclass
class FrameSignals:
    timestamp: float
    yaw: float
    pitch: float
    roll: float
    face_center_x: float
    face_center_y: float
    face_width: float
    face_height: float
    gaze_horizontal_ratio: float | None
    gaze_vertical_ratio: float | None
    landmarks: list[Landmark3D]


# ==============================================================================
# OPENCV MOUSE TRACKER
# ==============================================================================
# Explanation:
#   Maintains live mouse coordinates and left-button press state inside the
#   OpenCV calibration window via GUI callback.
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
# FRAME SIGNALS AGGREGATION
# ==============================================================================
# Explanation:
#   Averages buffered FrameSignals collected over the hold period into a single
#   stable CalibrationSample. Filters out single-frame camera jitter/noise.
# Inputs:
#   - target: active CalibrationTarget enum
#   - screen_x, screen_y: normalized target coordinates
#   - signals: list of FrameSignals recorded during the hold window
# Returns:
#   - CalibrationSample instance with averaged measurements
def aggregate_frame_signals(
    target: CalibrationTarget,
    screen_x: float,
    screen_y: float,
    signals: list[FrameSignals],
) -> CalibrationSample:
    """Average a buffer of per-frame signals into one CalibrationSample.

    Pulled out as its own function (rather than inlined in the capture
    loop) so it can be unit tested without a camera or a display.
    """
    if not signals:
        raise CalibrationError(f"No signals buffered for target {target}.")

    n = len(signals)
    gaze_h = [s.gaze_horizontal_ratio for s in signals if s.gaze_horizontal_ratio is not None]
    gaze_v = [s.gaze_vertical_ratio for s in signals if s.gaze_vertical_ratio is not None]

    landmark_count = len(signals[0].landmarks)
    averaged_landmarks = [
        Landmark3D(
            x=sum(s.landmarks[i].x for s in signals) / n,
            y=sum(s.landmarks[i].y for s in signals) / n,
            z=sum(s.landmarks[i].z for s in signals) / n,
        )
        for i in range(landmark_count)
    ]

    return CalibrationSample(
        target=target,
        screen_x=screen_x,
        screen_y=screen_y,
        timestamp=signals[-1].timestamp,
        yaw=sum(s.yaw for s in signals) / n,
        pitch=sum(s.pitch for s in signals) / n,
        roll=sum(s.roll for s in signals) / n,
        face_center_x=sum(s.face_center_x for s in signals) / n,
        face_center_y=sum(s.face_center_y for s in signals) / n,
        face_width=sum(s.face_width for s in signals) / n,
        face_height=sum(s.face_height for s in signals) / n,
        gaze_horizontal_ratio=(sum(gaze_h) / len(gaze_h)) if gaze_h else None,
        gaze_vertical_ratio=(sum(gaze_v) / len(gaze_v)) if gaze_v else None,
        landmarks=averaged_landmarks,
    )


# ==============================================================================
# CALIBRATION VISUAL OVERLAY
# ==============================================================================
# Explanation:
#   Renders the interactive calibration UI onto the frame:
#   - Draws target crosshair circle at screen coordinates.
#   - Changes color from red -> orange (holding) -> green (completed).
#   - Shows expanding progress ring corresponding to hold duration.
#   - Displays instructions and target counter (e.g. Target 2/5).
def _draw_calibration_overlay(
    frame,
    target: CalibrationTarget,
    target_px: tuple[int, int],
    tracker: _MouseTracker,
    near_target: bool,
    held_fraction: float,
    target_index: int,
    total_targets: int,
) -> None:
    color = (0, 200, 0) if held_fraction >= 1.0 else ((0, 165, 255) if near_target and tracker.is_down else (0, 0, 255))
    cv2.circle(frame, target_px, 18, color, 2, cv2.LINE_AA)
    cv2.circle(frame, target_px, 4, color, -1, cv2.LINE_AA)
    if held_fraction > 0:
        radius = int(18 + 10 * min(held_fraction, 1.0))
        cv2.circle(frame, target_px, radius, color, 2, cv2.LINE_AA)

    cv2.putText(
        frame,
        f"Target {target_index + 1}/{total_targets}: {target.value}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Click and hold the circle until it turns green",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


# ==============================================================================
# SINGLE TARGET CAPTURE LOOP
# ==============================================================================
# Explanation:
#   Runs the frame loop for a single calibration dot.
#   Monitors mouse clicks and holds near the target position.
#   Buffers valid frames while held down. Once held for MIN_HOLD_SECONDS (0.6s),
#   aggregates the buffered signals and returns the sample.
def _capture_target(
    camera: CameraCapture,
    landmarker: FaceLandmarker,
    tracker: _MouseTracker,
    target: CalibrationTarget,
    target_index: int,
) -> CalibrationSample:
    buffer: list[FrameSignals] = []
    holding_since: float | None = None
    screen_x, screen_y = TARGET_SCREEN_POSITIONS[target]

    while True:
        try:
            frame = camera.read()
        except CameraError as exc:
            raise CalibrationError(f"Camera read failed during calibration: {exc}") from exc

        height, width = frame.shape[:2]
        target_px = (int(screen_x * width), int(screen_y * height))

        face_result = landmarker.process(frame)
        pose = compute_head_pose(face_result)
        gaze = compute_gaze(face_result, pose)
        face_position = compute_face_position(face_result)

        near_target = _distance(tracker.position, target_px) <= TARGET_CLICK_RADIUS_PX
        usable = pose is not None and face_position is not None

        if tracker.is_down and near_target and usable:
            if holding_since is None:
                holding_since = time.monotonic()
            buffer.append(
                FrameSignals(
                    timestamp=face_result.timestamp,
                    yaw=pose.yaw,
                    pitch=pose.pitch,
                    roll=pose.roll,
                    face_center_x=face_position.center_x,
                    face_center_y=face_position.center_y,
                    face_width=face_position.width,
                    face_height=face_position.height,
                    gaze_horizontal_ratio=gaze.horizontal_ratio,
                    gaze_vertical_ratio=gaze.vertical_ratio,
                    landmarks=face_result.landmarks,
                )
            )
        elif not tracker.is_down:
            holding_since = None
            buffer.clear()

        held_duration = (time.monotonic() - holding_since) if holding_since is not None else 0.0
        held_fraction = held_duration / MIN_HOLD_SECONDS

        _draw_calibration_overlay(
            frame, target, target_px, tracker, near_target, held_fraction, target_index, len(CALIBRATION_SEQUENCE)
        )
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            raise CalibrationError("Calibration aborted by user.")

        if held_duration >= MIN_HOLD_SECONDS and buffer:
            logger.info("Captured calibration sample for %s (%d frames)", target.value, len(buffer))
            return aggregate_frame_signals(target, screen_x, screen_y, buffer)


# ==============================================================================
# COMPLETION CONFIRMATION DISPLAY
# ==============================================================================
# Explanation:
#   Briefly displays a green "Calibration complete" banner for smooth UX transition.
def _show_completion_frame(camera: CameraCapture, duration_seconds: float = 1.5) -> None:
    """Briefly show a confirmation frame so the window closing doesn't feel abrupt."""
    end_at = time.monotonic() + duration_seconds
    while time.monotonic() < end_at:
        try:
            frame = camera.read()
        except CameraError:
            break
        cv2.putText(
            frame,
            "Calibration complete",
            (12, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 200, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_NAME, frame)
        cv2.waitKey(1)


# ==============================================================================
# FULL 5-POINT CALIBRATION SEQUENCE ORCHESTRATOR
# ==============================================================================
# Explanation:
#   Orchestrates the entire 5-target calibration flow:
#   1. Creates OpenCV window with mouse listener callback.
#   2. Iterates through targets in order: TOP_LEFT -> TOP_RIGHT -> BOTTOM_RIGHT -> BOTTOM_LEFT -> CENTER.
#   3. Captures confirmed hold sample for each point.
#   4. Shows completion feedback and closes window.
# Returns:
#   - List of 5 CalibrationSample objects representing the candidate's screen bounds
def run_calibration(camera: CameraCapture, landmarker: FaceLandmarker) -> list[CalibrationSample]:
    """Run the full five-point calibration sequence and return the samples."""
    tracker = _MouseTracker()
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, tracker.callback)

    samples: list[CalibrationSample] = []
    try:
        for index, target in enumerate(CALIBRATION_SEQUENCE):
            sample = _capture_target(camera, landmarker, tracker, target, index)
            samples.append(sample)
        _show_completion_frame(camera)
    finally:
        cv2.destroyWindow(WINDOW_NAME)

    return samples
