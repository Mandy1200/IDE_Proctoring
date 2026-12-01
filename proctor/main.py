"""Milestone 1 entry point.

Pipeline: open webcam -> detect face -> extract landmarks -> compute
yaw/pitch/roll -> display live values. No behavioral decisions here —
this only exercises the perception layer.

Run with: python -m proctor.main
Optionally: python -m proctor.main --baseline calibration_data/baseline_XXXX.json
  shows IN RANGE / OUT OF RANGE next to each signal, purely as a visual
  check that the personalized baseline (Step 6) looks sane against a
  live feed. This is a raw signal-vs-range comparison for debugging,
  not a cheating verdict of any kind.

Press 'q' in the video window to quit.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from proctor.core.models import CandidateBaseline, IdentityEnrollment
from proctor.core.storage import CalibrationFormatError, EnrollmentFormatError, load_candidate_baseline, load_identity_enrollment
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.face_geometry import compute_face_position
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker, FaceLandmarkerError
from proctor.perception.face_embedding import FaceEmbedder
from proctor.perception.gaze import compute_gaze
from proctor.perception.head_pose import compute_head_pose
from proctor.perception.identity import check_identity
from proctor.perception.watermark import render_watermark

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ==============================================================================
# RANGE TAG HELPER
# ==============================================================================
# Explanation:
#   Checks if a live numerical signal (e.g. current yaw angle) falls inside
#   the candidate's personal calibrated range. Returns "(in range)" or "(OUT OF RANGE)"
#   for visual debugging HUD.
# Inputs:
#   - baseline_range: FeatureRange object containing calibrated min/max limits
#   - value: current measured float value (or None if unavailable)
# Returns:
#   - Formatted string status
def _range_tag(baseline_range, value: float | None) -> str:
    if baseline_range is None or value is None:
        return ""
    return "(in range)" if baseline_range.contains(value) else "(OUT OF RANGE)"


# ==============================================================================
# HEADS-UP DISPLAY (HUD) OVERLAY
# ==============================================================================
# Explanation:
#   Renders live computer vision telemetry directly onto the video frame:
#   - Face detection status (DETECTED / NOT DETECTED)
#   - Real-time frame rate (FPS)
#   - Head pose (Yaw, Pitch, Roll) with baseline range indicators
#   - Gaze direction bucket (SCREEN, UP, DOWN, LEFT, RIGHT)
#   - Face bounding box center coordinates
#   - Identity verification status and face count
# Inputs:
#   - frame: OpenCV video frame image (numpy array)
#   - detected: boolean whether a face is in view
#   - fps: smoothed frames per second
#   - pose, gaze, face_position, baseline, identity_result: live estimation objects
def _draw_overlay(frame, detected: bool, fps: float, pose, gaze, face_position, baseline: CandidateBaseline | None, identity_result) -> None:
    lines = [
        f"FACE: {'DETECTED' if detected else 'NOT DETECTED'}",
        f"FPS: {fps:.1f}",
    ]
    if pose is not None:
        yaw_tag = _range_tag(baseline.yaw, pose.yaw) if baseline else ""
        pitch_tag = _range_tag(baseline.pitch, pose.pitch) if baseline else ""
        roll_tag = _range_tag(baseline.roll, pose.roll) if baseline else ""
        lines.append(f"YAW: {pose.yaw:+.1f} {yaw_tag}  PITCH: {pose.pitch:+.1f} {pitch_tag}  ROLL: {pose.roll:+.1f} {roll_tag}")
    if gaze is not None:
        lines.append(f"GAZE: {gaze.direction.value}")
    if baseline and face_position is not None:
        cx_tag = _range_tag(baseline.face_center_x, face_position.center_x)
        cy_tag = _range_tag(baseline.face_center_y, face_position.center_y)
        lines.append(f"FACE POS: ({face_position.center_x:.2f}, {face_position.center_y:.2f}) {cx_tag} {cy_tag}")
    if identity_result is not None:
        flag = "MISMATCH SUSPECTED" if identity_result.identity_mismatch_suspected else "ok"
        lines.append(f"IDENTITY: faces={identity_result.faces_detected} {flag}")

    # Draw text lines on the video frame
    for i, line in enumerate(lines):
        y = 30 + i * 28
        color = (0, 200, 0) if detected else (0, 0, 255)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


# ==============================================================================
# MAIN LIVE PERCEPTION CLI
# ==============================================================================
# Explanation:
#   Streams live webcam video, extracts 3D face mesh landmarks, estimates head
#   pose, classifies eye gaze, verifies identity against reference enrollment,
#   draws a debug HUD, and overlays traceability watermarks in real-time.
def main() -> None:
    # Parse CLI flags (optional baseline, enrollment, session ID, candidate ID)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=None, help="Path to a saved CandidateBaseline JSON file")
    parser.add_argument("--session-id", default=None, help="Show a Step 15 traceability watermark with this session id")
    parser.add_argument("--candidate-id", default="UNKNOWN", help="Candidate id shown in the watermark")
    parser.add_argument(
        "--enrollment", type=Path, default=None, help="Path to a saved IdentityEnrollment JSON file (Step 16)"
    )
    args = parser.parse_args()

    # Load baseline profile if provided
    baseline: CandidateBaseline | None = None
    if args.baseline is not None:
        try:
            baseline = load_candidate_baseline(args.baseline)
        except CalibrationFormatError as exc:
            logger.error(str(exc))
            raise SystemExit(1) from exc
        logger.info("Loaded baseline from %s (%d calibration samples)", args.baseline, baseline.sample_count)

    # Load biometric identity enrollment profile if provided
    enrollment: IdentityEnrollment | None = None
    if args.enrollment is not None:
        try:
            enrollment = load_identity_enrollment(args.enrollment)
        except EnrollmentFormatError as exc:
            logger.error(str(exc))
            raise SystemExit(1) from exc
        logger.info("Loaded identity enrollment from %s", args.enrollment)

    # Initialize FaceLandmarker (detect up to 2 faces when identity checking is active)
    try:
        # num_faces=2 so a second face in frame is actually detected
        # rather than silently discarded (see FaceLandmarker docstring);
        # otherwise stay at the default of 1 for lower overhead.
        landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH, num_faces=2 if enrollment else 1)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    embedder = FaceEmbedder() if enrollment is not None else None

    fps = 0.0
    last_time = time.monotonic()

    # Open video capture loop
    try:
        with CameraCapture() as camera, landmarker:
            while True:
                try:
                    frame = camera.read()
                except CameraError as exc:
                    logger.error("Camera read failed: %s", exc)
                    break

                # Run perception pipeline on current frame
                face_result = landmarker.process(frame)
                pose = compute_head_pose(face_result)
                gaze = compute_gaze(face_result, pose, baseline)
                face_position = compute_face_position(face_result)
                
                # Biometric identity verification
                identity_result = None
                if enrollment is not None and embedder is not None:
                    live_signature = embedder.embed(frame, face_result) if face_result.face_count == 1 else None
                    identity_result = check_identity(enrollment, face_result.face_count, live_signature)

                # Compute frame rate
                now = time.monotonic()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps = (0.9 * fps) + (0.1 * (1.0 / dt)) if fps else (1.0 / dt)

                # Draw on-screen telemetry and watermark
                _draw_overlay(frame, face_result.detected, fps, pose, gaze, face_position, baseline, identity_result)
                if args.session_id is not None:
                    render_watermark(frame, session_id=args.session_id, candidate_id=args.candidate_id)
                cv2.imshow("Proctoring Engine - Milestone 1", frame)

                # Exit on 'q'
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except CameraError as exc:
        logger.error("Could not start camera: %s", exc)
        raise SystemExit(1) from exc
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
