"""Step 7 — natural interaction baseline.

A short (~20-30s), optional activity period run immediately after
five-point calibration. The candidate interacts naturally with a
placeholder task while we record head pose, gaze, face position,
keyboard activity, and mouse activity as a unified event stream.

This is explicitly NOT a cheating test, and it does not encode any
hard rule like "20 seconds away from screen = cheating" — it only
establishes what this candidate's normal working behavior looks like.
Turning any of this into a reviewable signal is the temporal behavior
engine's job, not this module's.
"""

from __future__ import annotations

import logging
import time

import cv2

from proctor.core.models import Event, EventType, GazeDirection
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_landmarker import FaceLandmarker
from proctor.perception.gaze import compute_gaze
from proctor.perception.head_pose import compute_head_pose
from proctor.perception.keyboard_monitor import KeyboardMonitor
from proctor.perception.mouse_monitor import MouseMonitor

logger = logging.getLogger(__name__)

WINDOW_NAME = "Natural Interaction Baseline"
DEFAULT_DURATION_SECONDS = 25.0
HEAD_POSE_SAMPLE_INTERVAL_SECONDS = 0.5

INSTRUCTIONS = [
    "Natural interaction baseline (not a cheating test)",
    "Please type a few sentences and move your mouse naturally.",
]


class BaselineActivityError(RuntimeError):
    pass


def face_state_event(previous: bool | None, detected: bool, timestamp: float) -> Event | None:
    """Return a FACE_DETECTED/FACE_LOST event only on a state change."""
    if previous is not None and detected == previous:
        return None
    return Event(
        timestamp=timestamp,
        event_type=EventType.FACE_DETECTED if detected else EventType.FACE_LOST,
    )


def gaze_change_event(
    previous: GazeDirection | None, direction: GazeDirection, timestamp: float
) -> Event | None:
    """Return a GAZE_CHANGE event only when the gaze bucket changes."""
    if previous == direction:
        return None
    return Event(timestamp=timestamp, event_type=EventType.GAZE_CHANGE, data={"state": direction.value})


def head_pose_sample_event(
    last_sample_time: float, now: float, pose, sample_interval_seconds: float
) -> Event | None:
    """Return a periodic HEAD_POSE snapshot event, throttled to sample_interval_seconds."""
    if pose is None or (now - last_sample_time) < sample_interval_seconds:
        return None
    return Event(
        timestamp=pose.timestamp,
        event_type=EventType.HEAD_POSE,
        data={"yaw": pose.yaw, "pitch": pose.pitch, "roll": pose.roll},
    )


def _draw_overlay(frame, remaining_seconds: float) -> None:
    for i, line in enumerate(INSTRUCTIONS):
        cv2.putText(frame, line, (12, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"Time remaining: {max(0, int(remaining_seconds))}s",
        (12, 30 + len(INSTRUCTIONS) * 28 + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 200, 0),
        2,
        cv2.LINE_AA,
    )


def run_baseline_activity(
    camera: CameraCapture,
    landmarker: FaceLandmarker,
    duration_seconds: float = DEFAULT_DURATION_SECONDS,
) -> list[Event]:
    """Run the natural-interaction baseline period and return its unified event stream."""
    events: list[Event] = [Event(timestamp=time.time(), event_type=EventType.BASELINE_ACTIVITY_STARTED)]
    last_gaze_direction: GazeDirection | None = None
    last_face_detected: bool | None = None
    last_head_pose_sample_time = 0.0

    cv2.namedWindow(WINDOW_NAME)
    start_time = time.monotonic()
    end_time = start_time + duration_seconds

    with KeyboardMonitor() as keyboard_monitor, MouseMonitor() as mouse_monitor:
        try:
            while True:
                now = time.monotonic()
                remaining = end_time - now
                if remaining <= 0:
                    break

                try:
                    frame = camera.read()
                except CameraError as exc:
                    raise BaselineActivityError(f"Camera read failed during baseline activity: {exc}") from exc

                face_result = landmarker.process(frame)
                pose = compute_head_pose(face_result)
                gaze = compute_gaze(face_result, pose)

                face_event = face_state_event(last_face_detected, face_result.detected, face_result.timestamp)
                if face_event is not None:
                    events.append(face_event)
                last_face_detected = face_result.detected

                gaze_event = gaze_change_event(last_gaze_direction, gaze.direction, face_result.timestamp)
                if gaze_event is not None:
                    events.append(gaze_event)
                last_gaze_direction = gaze.direction

                pose_event = head_pose_sample_event(last_head_pose_sample_time, now, pose, HEAD_POSE_SAMPLE_INTERVAL_SECONDS)
                if pose_event is not None:
                    events.append(pose_event)
                    last_head_pose_sample_time = now

                keyboard_monitor.poll_idle()
                events.extend(keyboard_monitor.drain_events())
                events.extend(mouse_monitor.drain_events())

                _draw_overlay(frame, remaining)
                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    raise BaselineActivityError("Baseline activity aborted by user.")
        finally:
            cv2.destroyWindow(WINDOW_NAME)

    events.append(Event(timestamp=time.time(), event_type=EventType.BASELINE_ACTIVITY_ENDED))
    events.sort(key=lambda e: e.timestamp)
    return events
