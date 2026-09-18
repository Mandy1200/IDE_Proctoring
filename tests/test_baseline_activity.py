from __future__ import annotations

from proctor.core.models import EventType, GazeDirection, HeadPose
from proctor.perception.baseline_activity import (
    face_state_event,
    gaze_change_event,
    head_pose_sample_event,
)


def test_face_state_event_none_on_first_observation_when_detected() -> None:
    # First observation still gets an event (previous=None), just like a
    # real transition — there's no "prior state" to compare against.
    event = face_state_event(previous=None, detected=True, timestamp=1.0)
    assert event is not None
    assert event.event_type == EventType.FACE_DETECTED


def test_face_state_event_none_when_unchanged() -> None:
    assert face_state_event(previous=True, detected=True, timestamp=1.0) is None
    assert face_state_event(previous=False, detected=False, timestamp=1.0) is None


def test_face_state_event_on_transition() -> None:
    lost = face_state_event(previous=True, detected=False, timestamp=2.0)
    assert lost is not None
    assert lost.event_type == EventType.FACE_LOST

    detected = face_state_event(previous=False, detected=True, timestamp=3.0)
    assert detected is not None
    assert detected.event_type == EventType.FACE_DETECTED


def test_gaze_change_event_none_when_unchanged() -> None:
    assert gaze_change_event(GazeDirection.SCREEN, GazeDirection.SCREEN, timestamp=1.0) is None


def test_gaze_change_event_on_transition() -> None:
    event = gaze_change_event(GazeDirection.SCREEN, GazeDirection.DOWN, timestamp=1.0)
    assert event is not None
    assert event.event_type == EventType.GAZE_CHANGE
    assert event.data == {"state": "DOWN"}


def test_head_pose_sample_event_throttled() -> None:
    pose = HeadPose(timestamp=5.0, yaw=1.0, pitch=2.0, roll=3.0)
    # Not enough time elapsed since last sample.
    assert head_pose_sample_event(last_sample_time=10.0, now=10.2, pose=pose, sample_interval_seconds=0.5) is None
    # Enough time elapsed.
    event = head_pose_sample_event(last_sample_time=10.0, now=10.6, pose=pose, sample_interval_seconds=0.5)
    assert event is not None
    assert event.event_type == EventType.HEAD_POSE
    assert event.data == {"yaw": 1.0, "pitch": 2.0, "roll": 3.0}


def test_head_pose_sample_event_none_without_pose() -> None:
    assert head_pose_sample_event(last_sample_time=0.0, now=10.0, pose=None, sample_interval_seconds=0.5) is None
