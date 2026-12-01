from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from proctor.core.models import FaceLandmarkResult, FacePosition, FaceSignature, GazeDirection, HeadPose, Landmark3D
from proctor.testlab.results import aggregate, load_records, wilson_interval
from proctor.testlab.scenarios import CALIBRATION_POINTS, ENROLLMENT_POSES, SCENARIOS_BY_ID, score_trial
from proctor.testlab.server import Lab, create_server
from proctor.testlab.session import FrameAnalysis, GazeStabilizer, LabError, LabSession

META = {"participant_id": "P01", "consent": True, "adult_or_guardian": True, "device": "laptop_webcam", "lighting": "normal", "glasses": "no"}


class FakePerception:
    def __init__(self) -> None:
        self.faces, self.yaw, self.pitch = 1, 0.0, 0.0
        self.embedding = [1.0, 0.0]

    def analyze(self, frame, want_embedding):
        result = FaceLandmarkResult(detected=self.faces > 0, timestamp=0.0, image_width=640, image_height=360,
                                    landmarks=[Landmark3D(x=0.5, y=0.5, z=0.0)] if self.faces else [], face_count=self.faces)
        pose = HeadPose(timestamp=0.0, yaw=self.yaw, pitch=self.pitch, roll=0.0) if self.faces else None
        position = FacePosition(center_x=0.5, center_y=0.5, width=0.3, height=0.4) if self.faces else None
        signature = FaceSignature(embedding=self.embedding) if want_embedding and self.faces == 1 else None
        return FrameAnalysis(result, pose, position, signature)


FRAME = np.zeros((10, 10, 3), np.uint8)


def calibrated(tmp_path: Path) -> tuple[LabSession, FakePerception, float]:
    perception = FakePerception()
    session = LabSession(META, perception, tmp_path)
    t = 100.0
    for index, (target, _, _) in enumerate(CALIBRATION_POINTS):
        session.start_calibration(target.value)
        perception.yaw, perception.pitch = (index % 3 - 1) * 3.0, 20 + (index % 3 - 1) * 3.0
        for _ in range(5):
            t += 0.1
            session.process_frame(FRAME, t)
        session.finish_calibration()
    perception.yaw, perception.pitch = 0.0, 20.0
    return session, perception, t


def frames(session: LabSession, t: float, count: int) -> float:
    for _ in range(count):
        t += 0.1
        session.process_frame(FRAME, t)
    return t


def test_stabilizer_ignores_one_frame_flicker() -> None:
    stabilizer = GazeStabilizer(3)
    assert [stabilizer.update(GazeDirection.SCREEN) for _ in range(3)][-1] == GazeDirection.SCREEN
    assert stabilizer.update(GazeDirection.DOWN) is None
    assert stabilizer.update(GazeDirection.SCREEN) is None
    assert stabilizer.stable == GazeDirection.SCREEN


def test_calibration_builds_personal_baseline_and_on_screen_trial_passes(tmp_path: Path) -> None:
    session, _, t = calibrated(tmp_path)
    assert session.baseline is not None
    session.start_trial("read_screen", t)
    t = frames(session, t, 30)
    assert session.finish_trial(t)["passed"] is True


def test_off_screen_trial_detects_look_down(tmp_path: Path) -> None:
    session, perception, t = calibrated(tmp_path)
    session.start_trial("look_desk", t)
    perception.pitch = 60.0
    t = frames(session, t, 30)
    assert session.finish_trial(t)["passed"] is True


def test_paste_after_look_away_is_scored_end_to_end(tmp_path: Path) -> None:
    session, perception, t = calibrated(tmp_path)
    t = frames(session, t, 5)
    session.start_trial("paste_after_look", t)
    perception.pitch = 60.0
    t = frames(session, t, 10)
    perception.pitch = 20.0
    t = frames(session, t, 4)
    session.browser_event({"type": "KEYBOARD_ACTIVE"}, t)
    session.browser_event({"type": "TEXT_CHANGE", "added": 120, "removed": 0, "paste": True}, t + 0.1)
    assert session.finish_trial(t + 0.5)["passed"] is True


def test_identity_is_only_scored_with_enough_checks(tmp_path: Path) -> None:
    trial = score_trial(SCENARIOS_BY_ID["same_person"], 0, 5, [{"t": 2, "faces": 1, "gaze": "SCREEN", "mismatch": False}], [], [])
    assert trial["passed"] is None


def test_enrollment_and_impostor_trial_without_persisting_embedding(tmp_path: Path) -> None:
    session, perception, t = calibrated(tmp_path)
    for pose in dict.fromkeys(p.value for p in ENROLLMENT_POSES):
        session.start_enrollment(pose)
        t = frames(session, t, 3)
        session.finish_enrollment()
    session.start_trial("swap_person", t)
    perception.embedding = [0.0, 1.0]
    t = frames(session, t, 80)
    assert session.finish_trial(t)["passed"] is True
    saved = session.path.read_text()
    assert "embedding" not in saved and "landmarks" not in saved


def test_browser_event_rejects_unknown_and_stores_no_key_values(tmp_path: Path) -> None:
    session = LabSession(META, FakePerception(), tmp_path)
    with pytest.raises(LabError):
        session.browser_event({"type": "GAZE_CHANGE"})
    session.browser_event({"type": "KEYBOARD_ACTIVE", "key": "secret"}, 1.0)
    assert "secret" not in json.dumps(session.record())


def test_results_exclude_unconsented_and_invalid_data(tmp_path: Path) -> None:
    session, _, t = calibrated(tmp_path)
    session.start_trial("read_screen", t)
    t = frames(session, t, 30)
    trial = session.finish_trial(t)
    session.finish()
    assert aggregate(load_records(tmp_path))["valid_trials"] == 1
    session.set_trial_valid(trial["id"], False)
    assert aggregate(load_records(tmp_path))["valid_trials"] == 0
    assert aggregate([{"data_source": "demo", "status": "completed", "metadata": {"consent": True}}])["sessions"] == 0


def test_wilson_interval_stays_honest_for_small_samples() -> None:
    low, high = wilson_interval(5, 5)
    assert low < 0.6 and high == pytest.approx(1.0)


@pytest.fixture
def server(tmp_path: Path):
    httpd = create_server(Lab(FakePerception(), tmp_path), 0)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = __import__("proctor.testlab.server", fromlist=["make_handler"]).make_handler(Lab(FakePerception(), tmp_path), port)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield port
    httpd.shutdown()
    httpd.server_close()


def call(port, path, data=None, origin=True, content="application/json", method=None):
    headers = {"Content-Type": content}
    if origin:
        headers["Origin"] = f"http://127.0.0.1:{port}"
    body = data if isinstance(data, bytes) else json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body, headers, method=method)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_server_requires_consent_blocks_cross_origin_and_accepts_frame(server: int) -> None:
    assert call(server, "/api/sessions", {**META, "consent": False})[0] == 400
    assert call(server, "/api/sessions", {**META, "participant_id": "Real Name"})[0] == 400
    assert call(server, "/api/sessions", META, origin=False)[0] == 403
    status, created = call(server, "/api/sessions", META)
    assert status == 201
    ok, jpeg = cv2.imencode(".jpg", FRAME)
    assert ok
    assert call(server, "/api/active/frame", jpeg.tobytes(), content="image/jpeg")[1]["faces"] == 1
    assert call(server, f"/api/sessions/{created['id']}", method="DELETE")[0] == 200
    assert call(server, f"/api/sessions/{created['id']}")[0] == 404


def test_server_blocks_path_traversal(server: int) -> None:
    assert call(server, "/static/..%2fserver.py")[0] == 404
    assert call(server, "/api/sessions/..%2f..%2fsecret")[0] == 404


def test_only_exams_meeting_minimum_count_toward_false_alarms(tmp_path: Path) -> None:
    from proctor.testlab.scenarios import MIN_EXAM_SECONDS

    session, _, t = calibrated(tmp_path)
    session.start_exam(t)
    assert session.finish_exam(t + MIN_EXAM_SECONDS - 1)["counted"] is False
    session.finish()
    assert aggregate(load_records(tmp_path))["natural_exam"]["counted_exams"] == 0

    longer, _, t = calibrated(tmp_path / "long")
    longer.start_exam(t)
    assert longer.finish_exam(t + MIN_EXAM_SECONDS)["counted"] is True
    longer.finish()
    assert aggregate(load_records(tmp_path / "long"))["natural_exam"]["counted_exams"] == 1


def test_missing_face_is_scored_as_no_data_not_fail(tmp_path: Path) -> None:
    session, perception, t = calibrated(tmp_path)
    session.start_trial("look_desk", t)
    perception.faces = 0
    t = frames(session, t, 40)
    result = session.finish_trial(t)
    assert result["passed"] is None and "face missing" in result["measured"]


def test_missing_face_cannot_pass_behavior_tests_by_accident(tmp_path: Path) -> None:
    session, perception, t = calibrated(tmp_path)
    session.start_trial("long_think", t)
    perception.faces = 0
    t = frames(session, t, 40)
    assert session.finish_trial(t)["passed"] is None


def test_test_cannot_start_without_recent_face(tmp_path: Path) -> None:
    session, perception, t = calibrated(tmp_path)
    perception.faces = 0
    t = frames(session, t, 30)
    with pytest.raises(LabError, match="cannot see your face"):
        session.start_trial("look_left", t)
    session.start_trial("leave_frame", t)


def test_too_few_frames_is_no_data(tmp_path: Path) -> None:
    session, _, t = calibrated(tmp_path)
    session.start_trial("look_left", t)
    for _ in range(6):
        t += 1.0
        session.process_frame(FRAME, t)
    result = session.finish_trial(t)
    assert result["passed"] is None and "frames/s" in result["measured"]


def test_sessions_recorded_with_old_head_angles_are_excluded(tmp_path: Path) -> None:
    session, _, _ = calibrated(tmp_path)
    session.finish()
    record = load_records(tmp_path)[0]
    assert aggregate([record])["sessions"] == 1
    assert aggregate([{**record, "schema_version": 1}])["sessions"] == 0
