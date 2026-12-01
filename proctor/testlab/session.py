"""One recorded Test Lab session. Video frames and face embeddings are never saved."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from proctor.behavior.temporal_engine import TemporalBehaviorEngine
from proctor.core.models import CandidateBaseline, EnrollmentPose, Event, EventType, FacePosition, FaceLandmarkResult, FaceSignature, GazeDirection, HeadPose, IdentityEnrollment
from proctor.perception.baseline import build_candidate_baseline
from proctor.perception.baseline_activity import face_state_event
from proctor.perception.calibration import FrameSignals, aggregate_frame_signals
from proctor.perception.editor_monitor import EditorMonitor
from proctor.perception.gaze import compute_gaze
from proctor.perception.identity import DEFAULT_MISMATCH_THRESHOLD, build_enrollment, check_identity
from proctor.perception.keyboard_monitor import IDLE_THRESHOLD_SECONDS
from proctor.core.models import CalibrationTarget
from proctor.testlab.scenarios import FACE_RECENT_SECONDS, MIN_EXAM_SECONDS, CALIBRATION_POINTS, ENROLLMENT_POSES, QUESTIONS_BY_ID, SCENARIOS_BY_ID, score_trial

SCHEMA_VERSION = 2  # 1 used mislabeled head angles
STABLE_GAZE_FRAMES = 3
IDENTITY_CHECK_INTERVAL_SECONDS = 1.0
MIN_CAPTURE_FRAMES = 4
BROWSER_EVENTS = {
    EventType.KEYBOARD_ACTIVE, EventType.MOUSE_MOVE, EventType.MOUSE_CLICK, EventType.RUN, EventType.COMPILE,
    EventType.SUBMIT, EventType.TAB_HIDDEN, EventType.TAB_VISIBLE, EventType.WINDOW_BLUR, EventType.WINDOW_FOCUS,
    EventType.FULLSCREEN_EXIT,
}


class LabError(ValueError):
    pass


@dataclass
class FrameAnalysis:
    face_result: FaceLandmarkResult
    pose: HeadPose | None
    position: FacePosition | None
    signature: FaceSignature | None


class Perception(Protocol):
    def analyze(self, frame: np.ndarray, want_embedding: bool) -> FrameAnalysis: ...


class GazeStabilizer:
    """Requires a direction to persist for several frames before reporting a change."""

    def __init__(self, required_frames: int = STABLE_GAZE_FRAMES) -> None:
        self.required_frames = required_frames
        self.stable: GazeDirection | None = None
        self._candidate: GazeDirection | None = None
        self._count = 0

    def update(self, direction: GazeDirection) -> GazeDirection | None:
        if direction == self.stable:
            self._candidate, self._count = None, 0
            return None
        self._count = self._count + 1 if direction == self._candidate else 1
        self._candidate = direction
        if self._count < self.required_frames:
            return None
        self.stable, self._candidate, self._count = direction, None, 0
        return direction


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[2]
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=3).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


class LabSession:
    def __init__(self, metadata: dict, perception: Perception, data_dir: Path) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.metadata = metadata
        self.perception = perception
        self.path = data_dir / f"{self.id}.json"
        self.created_at = time.time()
        self.status = "active"
        self.engine = TemporalBehaviorEngine()
        self.editor = EditorMonitor()
        self.stabilizer = GazeStabilizer()
        self.baseline: CandidateBaseline | None = None
        self.calibration: dict[str, object] = {}
        self.samples: list[dict] = []
        self.events: list[Event] = []
        self.reviews: list[dict] = []
        self.browser: list[dict] = []
        self.trials: list[dict] = []
        self.notes: list[dict] = []
        self.exam: dict | None = None
        self.camera: dict = {}
        self._capture_target: CalibrationTarget | None = None
        self._capture_frames: list[FrameSignals] = []
        self._enrollment: IdentityEnrollment | None = None
        self._enroll_pose: EnrollmentPose | None = None
        self._enroll_frames: list[FaceSignature] = []
        self._enrolled: dict[EnrollmentPose, FaceSignature] = {}
        self._last_identity = 0.0
        self._last_face: bool | None = None
        self._last_key: float | None = None
        self._idle_sent = False
        self._active_trial: dict | None = None
        self.commit = _git_commit()

    def process_frame(self, frame: np.ndarray, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        identity_due = self._enrollment is not None and now - self._last_identity >= IDENTITY_CHECK_INTERVAL_SECONDS
        analysis = self.perception.analyze(frame, want_embedding=self._enroll_pose is not None or identity_due)
        result = analysis.face_result
        faces = result.face_count if result.detected else 0
        gaze = compute_gaze(result, analysis.pose, self.baseline)

        if self._capture_target is not None and analysis.pose is not None and analysis.position is not None and faces == 1:
            self._capture_frames.append(FrameSignals(now, analysis.pose.yaw, analysis.pose.pitch, analysis.pose.roll,
                analysis.position.center_x, analysis.position.center_y, analysis.position.width, analysis.position.height,
                gaze.horizontal_ratio, gaze.vertical_ratio, []))
        if self._enroll_pose is not None and analysis.signature is not None and faces == 1:
            self._enroll_frames.append(analysis.signature)

        identity = None
        if identity_due and faces > 0:
            self._last_identity = now
            identity = check_identity(self._enrollment, faces, analysis.signature if faces == 1 else None, timestamp=now)

        self.engine.tick(now)
        face_event = face_state_event(self._last_face, faces > 0, now)
        self._last_face = faces > 0
        if face_event is not None:
            self._feed(face_event)
        changed = self.stabilizer.update(gaze.direction)
        if changed is not None:
            self._feed(Event(timestamp=now, event_type=EventType.GAZE_CHANGE, data={"state": changed.value}))
        if self._last_key is not None and not self._idle_sent and now - self._last_key >= IDLE_THRESHOLD_SECONDS:
            self._idle_sent = True
            self._feed(Event(timestamp=now, event_type=EventType.KEYBOARD_IDLE, data={"idle_seconds": round(now - self._last_key, 3)}))
        self.engine.pop_timing_metrics()

        stable = (self.stabilizer.stable or gaze.direction).value
        sample = {"t": round(now, 3), "faces": faces, "gaze": stable, "state": self.engine.current_state.value}
        if analysis.pose is not None:
            sample.update(yaw=round(analysis.pose.yaw, 2), pitch=round(analysis.pose.pitch, 2), roll=round(analysis.pose.roll, 2))
        if identity is not None and faces == 1 and identity.signature_distance is not None:
            sample.update(mismatch=identity.identity_mismatch_suspected, distance=identity.signature_distance)
        self.samples.append(sample)
        return {**sample, "baseline": self.baseline is not None, "enrolled": self._enrollment is not None,
                "identity": identity.reason if identity else None, "review_count": len(self.reviews),
                "capture_frames": len(self._capture_frames) if self._capture_target else len(self._enroll_frames)}

    def _feed(self, event: Event) -> None:
        self.events.append(event)
        self.engine.process_event(event)
        for review in self.engine.pop_review_events():
            self.reviews.append({"t": review.timestamp, "category": review.category, "description": review.description,
                                 "evidence": review.evidence.model_dump(),
                                 "question_id": (review.details.get("question") or {}).get("question_id")})

    def browser_event(self, payload: dict, now: float | None = None) -> None:
        now = time.time() if now is None else now
        kind = payload.get("type")
        if kind == "TEXT_CHANGE":
            added, removed = payload.get("added", 0), payload.get("removed", 0)
            if not all(isinstance(v, int) and 0 <= v <= 1_000_000 for v in (added, removed)) or added + removed == 0:
                raise LabError("Invalid text change.")
            event = self.editor.on_text_change(added, removed, explicit_paste=payload.get("paste") is True, timestamp=now)
        else:
            try:
                event_type = EventType(kind)
            except ValueError as exc:
                raise LabError("Unknown browser event.") from exc
            if event_type not in BROWSER_EVENTS:
                raise LabError("Unknown browser event.")
            event = Event(timestamp=now, event_type=event_type)
        if event.event_type == EventType.KEYBOARD_ACTIVE or event.event_type == EventType.KEYBOARD_TYPING:
            self._last_key, self._idle_sent = now, False
        self.browser.append({"t": round(now, 3), "type": event.event_type.value})
        self._feed(event)

    def set_camera(self, payload: dict) -> dict:
        self.camera = {k: payload.get(k) for k in ("width", "height", "fps", "label")}
        return self.camera

    def start_calibration(self, target: str) -> None:
        try:
            self._capture_target = CalibrationTarget(target)
        except ValueError as exc:
            raise LabError("Unknown calibration target.") from exc
        self._capture_frames = []

    def finish_calibration(self) -> dict:
        target = self._capture_target
        if target is None:
            raise LabError("No calibration capture is running.")
        frames, self._capture_target, self._capture_frames = self._capture_frames, None, []
        if len(frames) < MIN_CAPTURE_FRAMES:
            raise LabError("Not enough clear face frames. Face the camera and try this point again.")
        x, y = next((px, py) for t, px, py in CALIBRATION_POINTS if t == target)
        self.calibration[target.value] = aggregate_frame_signals(target, x, y, frames)
        complete = len(self.calibration) == len(CALIBRATION_POINTS)
        if complete:
            self.baseline = build_candidate_baseline(list(self.calibration.values()))
        return {"target": target.value, "frames": len(frames), "complete": complete}

    def start_enrollment(self, pose: str) -> None:
        try:
            self._enroll_pose = EnrollmentPose(pose)
        except ValueError as exc:
            raise LabError("Unknown enrollment pose.") from exc
        self._enroll_frames = []

    def finish_enrollment(self) -> dict:
        pose = self._enroll_pose
        if pose is None:
            raise LabError("No enrollment capture is running.")
        frames, self._enroll_pose, self._enroll_frames = self._enroll_frames, None, []
        if len(frames) < 2:
            raise LabError("Not enough clear face frames. Hold the pose and try again.")
        mean = np.mean([f.embedding for f in frames], axis=0)
        self._enrolled[pose] = FaceSignature(embedding=(mean / np.linalg.norm(mean)).tolist())
        complete = set(ENROLLMENT_POSES) <= set(self._enrolled)
        if complete:
            self._enrollment = build_enrollment(self._enrolled)
        return {"pose": pose.value, "frames": len(frames), "complete": complete}

    def start_trial(self, scenario_id: str, now: float | None = None) -> dict:
        scenario = SCENARIOS_BY_ID.get(scenario_id)
        if scenario is None:
            raise LabError("Unknown scenario.")
        if self.baseline is None:
            raise LabError("Finish calibration first.")
        if scenario.needs_enrollment and self._enrollment is None:
            raise LabError("Finish face enrollment first.")
        if self._active_trial is not None or self.exam and "end" not in self.exam:
            raise LabError("Finish the current test first.")
        start = time.time() if now is None else now
        if scenario.needs_face and not any(s["faces"] > 0 and start - s["t"] <= FACE_RECENT_SECONDS for s in self.samples[-60:]):
            raise LabError("The camera cannot see your face. Face the camera, check the preview, then try again.")
        self.engine = TemporalBehaviorEngine()
        self._active_trial = {"id": uuid.uuid4().hex[:8], "scenario": scenario.id, "start": start, "valid": True}
        return self._active_trial

    def finish_trial(self, now: float | None = None) -> dict:
        trial = self._active_trial
        if trial is None:
            raise LabError("No test is running.")
        self._active_trial = None
        trial["end"] = time.time() if now is None else now
        scenario = SCENARIOS_BY_ID[trial["scenario"]]
        samples = [s for s in self.samples if trial["start"] <= s["t"] <= trial["end"]]
        trial.update(score_trial(scenario, trial["start"], trial["end"], samples, self.reviews, self.browser))
        trial["expectation"] = scenario.expectation
        self.trials.append(trial)
        self.save()
        return trial

    def set_trial_valid(self, trial_id: str, valid: bool) -> dict:
        for trial in self.trials:
            if trial["id"] == trial_id:
                trial["valid"] = valid
                self.save()
                return trial
        raise LabError("Unknown test attempt.")

    def start_exam(self, now: float | None = None) -> dict:
        if self.baseline is None:
            raise LabError("Finish calibration first.")
        if self._active_trial is not None:
            raise LabError("Finish the current test first.")
        self.engine = TemporalBehaviorEngine()
        self.exam = {"start": time.time() if now is None else now}
        return self.exam

    def start_question(self, question_id: int, now: float | None = None) -> None:
        question = QUESTIONS_BY_ID.get(question_id)
        if question is None or not self.exam or "end" in self.exam:
            raise LabError("Start the mock exam first.")
        self._feed(Event(timestamp=time.time() if now is None else now, event_type=EventType.QUESTION_STARTED, data=question.model_dump(mode="json")))

    def finish_exam(self, now: float | None = None) -> dict:
        if not self.exam or "end" in self.exam:
            raise LabError("No mock exam is running.")
        self.exam["end"] = time.time() if now is None else now
        self.exam["counted"] = self.exam["end"] - self.exam["start"] >= MIN_EXAM_SECONDS
        self.exam["reviews"] = sum(1 for r in self.reviews if self.exam["start"] <= r["t"] <= self.exam["end"])
        self.save()
        return self.exam

    def add_note(self, text: str, now: float | None = None) -> dict:
        text = text.strip()
        if not text or len(text) > 500:
            raise LabError("Notes must be 1 to 500 characters.")
        note = {"t": time.time() if now is None else now, "text": text}
        self.notes.append(note)
        self.save()
        return note

    def finish(self) -> dict:
        if self._active_trial is not None:
            raise LabError("Finish the current test first.")
        if self.exam and "end" not in self.exam:
            self.finish_exam()
        self.status = "completed"
        self.save()
        return self.summary()

    def summary(self) -> dict:
        return {"id": self.id, "status": self.status, "created_at": self.created_at, "metadata": self.metadata,
                "calibrated": self.baseline is not None, "enrolled": self._enrollment is not None,
                "trials": self.trials, "exam": self.exam, "notes": self.notes, "review_count": len(self.reviews)}

    def record(self) -> dict:
        return {**self.summary(), "schema_version": SCHEMA_VERSION, "data_source": "live_camera", "camera": self.camera,
                "provenance": {"git_commit": self.commit, "identity_threshold": DEFAULT_MISMATCH_THRESHOLD, "stable_gaze_frames": STABLE_GAZE_FRAMES},
                "baseline": self.baseline.model_dump() if self.baseline else None,
                "samples": self.samples, "reviews": self.reviews, "browser": self.browser,
                "events": [e.model_dump(mode="json") for e in self.events if e.event_type != EventType.MOUSE_MOVE]}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.record()))
        os.replace(temporary, self.path)
