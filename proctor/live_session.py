"""Combined live prototype session.

Runs everything built so far together, in real time, in one process:
  - live webcam perception (face / head pose / gaze / face position)
  - Step 16 identity checking, if an enrollment file is given
  - Step 15's watermark, if a session id is given
  - global keyboard/mouse activity monitoring (Steps 8/9)
  - a minimal Tkinter "code editor" pane that exercises Step 14's
    editor telemetry with real keystrokes (paste/large-insertion
    detection, Run/Compile/Submit buttons) — the fake stand-in for the
    real assessment editor that doesn't exist yet
  - the Step 11 temporal behavior engine consuming ALL of the above
    live, producing BehaviorState + ReviewEvents in real time — this is
    the piece that previously only worked via replay_behavior.py

This assumes calibration/enrollment already happened separately (as a
real platform would: calibrate/enroll once at session start, then run
the actual monitored session) — it loads their saved output rather than
redoing them.

Run with:
  python -m proctor.live_session \\
      --baseline calibration_data/baseline_<ts>.json \\
      --enrollment calibration_data/enrollment_<ts>.json \\
      --session-id 8F29A --candidate-id 4172

Both --baseline and --enrollment are optional. Add --save-events PATH
to record the full raw event stream for later scoring with
evaluate_temporal_engine.py. Close the window to end the session.
"""

from __future__ import annotations

import argparse
import logging
import time
import tkinter as tk
from pathlib import Path
from tkinter import scrolledtext

import cv2
from PIL import Image, ImageTk

from proctor.behavior.temporal_engine import TemporalBehaviorEngine
from proctor.core.models import CandidateBaseline, Event, IdentityEnrollment
from proctor.core.storage import (
    CalibrationFormatError,
    EnrollmentFormatError,
    load_candidate_baseline,
    load_identity_enrollment,
    save_events,
)
from proctor.perception.baseline_activity import gaze_change_event
from proctor.perception.camera import CameraCapture, CameraError
from proctor.perception.editor_monitor import EditorMonitor
from proctor.perception.face_embedding import FaceEmbedder
from proctor.perception.face_geometry import compute_face_position
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker, FaceLandmarkerError
from proctor.perception.gaze import compute_gaze
from proctor.perception.head_pose import compute_head_pose
from proctor.perception.identity import check_identity
from proctor.perception.keyboard_monitor import KeyboardMonitor
from proctor.perception.mouse_monitor import MouseMonitor
from proctor.perception.watermark import render_watermark

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Polling interval for GUI event loop and video frame processing (150ms ~= 6.6 FPS)
POLL_INTERVAL_MS = 150
PREVIEW_WIDTH = 480


# ==============================================================================
# TEXT CONTENT DIFFING HELPER
# ==============================================================================
# Explanation:
#   Computes net character differences between two snapshots of the editor text.
#   Returns (chars_added, chars_removed) without inspecting the actual code content.
def diff_text(previous: str, current: str) -> tuple[int, int]:
    """Return (chars_added, chars_removed) for a polled content diff.

    Pulled out as a standalone function so it's unit-testable without a
    Tkinter Text widget — the poll loop just computes character-count
    deltas between successive reads of the editor's content.
    """
    delta = len(current) - len(previous)
    return max(delta, 0), max(-delta, 0)


# ==============================================================================
# INTEGRATED LIVE SESSION APPLICATION CLASS
# ==============================================================================
# Explanation:
#   Desktop Tkinter prototype integrating the entire proctoring pipeline:
#   - Live webcam feed with face landmarks, head pose, and gaze tracking.
#   - Real-time identity verification against candidate FaceNet enrollment.
#   - OS-level keyboard/mouse activity monitoring.
#   - Simulated code editor with Run, Compile, Submit, and Paste telemetry.
#   - Live TemporalBehaviorEngine classifying states and logging ReviewEvent items.
#   - On-screen watermark and status display.
class LiveSession:
    # Explanation:
    #   Initializes hardware, models, monitors, temporal engine, and builds UI window.
    def __init__(
        self,
        root: tk.Tk,
        baseline: CandidateBaseline | None,
        enrollment: IdentityEnrollment | None,
        session_id: str | None,
        candidate_id: str,
        save_events_path: Path | None = None,
    ) -> None:
        self.root = root
        self.baseline = baseline
        self.enrollment = enrollment
        self.session_id = session_id
        self.candidate_id = candidate_id
        self.save_events_path = save_events_path
        self._recorded_events: list[Event] = []

        self.camera = CameraCapture()
        self.camera.open()
        self.landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH, num_faces=2 if enrollment else 1)
        self.embedder = FaceEmbedder() if enrollment is not None else None
        self.keyboard_monitor = KeyboardMonitor()
        self.keyboard_monitor.start()
        self.mouse_monitor = MouseMonitor()
        self.mouse_monitor.start()
        self.editor_monitor = EditorMonitor()
        self.engine = TemporalBehaviorEngine()

        self._last_gaze_direction = None
        self._last_editor_content = ""
        self._explicit_paste_pending = False
        self._closing = False

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(POLL_INTERVAL_MS, self._poll)

    # Explanation:
    #   Constructs the 2-column Tkinter layout: left pane for camera video + status,
    #   right pane for code editor text widget, action buttons, and review event log.
    def _build_ui(self) -> None:
        self.root.title("Proctoring Engine - Live Session")

        left = tk.Frame(self.root)
        left.grid(row=0, column=0, padx=8, pady=8, sticky="n")
        self.video_label = tk.Label(left)
        self.video_label.pack()

        self.status_text = tk.Label(left, justify="left", anchor="w", font=("Menlo", 11), width=48)
        self.status_text.pack(fill="x", pady=(8, 0))

        right = tk.Frame(self.root)
        right.grid(row=0, column=1, padx=8, pady=8, sticky="n")

        tk.Label(right, text="Code editor (Step 14 stand-in)", font=("Menlo", 11, "bold")).pack(anchor="w")
        self.editor_text = tk.Text(right, width=60, height=18, font=("Menlo", 11))
        self.editor_text.pack()
        self.editor_text.bind("<<Paste>>", self._on_paste_shortcut)

        button_row = tk.Frame(right)
        button_row.pack(fill="x", pady=4)
        tk.Button(button_row, text="Run", command=self._on_run).pack(side="left", padx=4)
        tk.Button(button_row, text="Compile", command=self._on_compile).pack(side="left", padx=4)
        tk.Button(button_row, text="Submit", command=self._on_submit).pack(side="left", padx=4)

        tk.Label(right, text="Review events (worth a human looking at)", font=("Menlo", 11, "bold")).pack(
            anchor="w", pady=(8, 0)
        )
        self.review_log = scrolledtext.ScrolledText(right, width=60, height=10, font=("Menlo", 10), state="disabled")
        self.review_log.pack()

    # Explanation:
    #   Routes an event into the live TemporalBehaviorEngine and optionally saves it.
    def _feed_event(self, event: Event) -> None:
        """Route one Event through the engine, and record it if
        --save-events was given (so a real session can later be
        replayed through evaluate_temporal_engine.py against hand-
        written ground-truth labels)."""
        self.engine.process_event(event)
        if self.save_events_path is not None:
            self._recorded_events.append(event)

    # Explanation:
    #   Captures OS clipboard paste shortcut (Cmd+V / Ctrl+V) in the text widget.
    def _on_paste_shortcut(self, _event: object) -> None:
        self._explicit_paste_pending = True

    # Explanation:
    #   Action callback when candidate clicks "Run".
    def _on_run(self) -> None:
        self._feed_event(self.editor_monitor.on_run(timestamp=time.time()))
        self._append_review_log("-- RUN clicked --")

    # Explanation:
    #   Action callback when candidate clicks "Compile".
    def _on_compile(self) -> None:
        self._feed_event(self.editor_monitor.on_compile(timestamp=time.time()))
        self._append_review_log("-- COMPILE clicked --")

    # Explanation:
    #   Action callback when candidate clicks "Submit".
    def _on_submit(self) -> None:
        self._feed_event(self.editor_monitor.on_submit(timestamp=time.time()))
        self._append_review_log("-- SUBMIT clicked --")

    # Explanation:
    #   Appends a timestamped log entry to the scrolled review event log box.
    def _append_review_log(self, text: str) -> None:
        self.review_log.configure(state="normal")
        self.review_log.insert("end", text + "\n")
        self.review_log.see("end")
        self.review_log.configure(state="disabled")

    # Explanation:
    #   Primary periodic polling loop (every 150ms):
    #   - Reads camera frame, extracts landmarks, pose, gaze, face position.
    #   - Checks biometric identity match if enrollment profile provided.
    #   - Feeds gaze changes, keyboard idle, and mouse events into temporal engine.
    #   - Diffs editor text and passes text change / paste events.
    #   - Pops and displays newly triggered ReviewEvent items.
    #   - Updates video label and textual telemetry status.
    def _poll(self) -> None:
        if self._closing:
            return

        now = time.time()
        try:
            frame = self.camera.read()
        except CameraError as exc:
            logger.error("Camera read failed: %s", exc)
            self.root.after(POLL_INTERVAL_MS, self._poll)
            return

        face_result = self.landmarker.process(frame)
        pose = compute_head_pose(face_result)
        gaze = compute_gaze(face_result, pose, self.baseline)
        face_position = compute_face_position(face_result)
        identity_result = None
        if self.enrollment is not None and self.embedder is not None:
            live_signature = self.embedder.embed(frame, face_result) if face_result.face_count == 1 else None
            identity_result = check_identity(self.enrollment, face_result.face_count, live_signature, timestamp=now)

        # -- feed the temporal behavior engine, live --
        self.engine.tick(now)
        gaze_event = gaze_change_event(self._last_gaze_direction, gaze.direction, face_result.timestamp)
        if gaze_event is not None:
            self._feed_event(gaze_event)
        self._last_gaze_direction = gaze.direction

        self.keyboard_monitor.poll_idle(now)
        for event in [*self.keyboard_monitor.drain_events(), *self.mouse_monitor.drain_events()]:
            self._feed_event(event)

        current_content = self.editor_text.get("1.0", "end-1c")
        if current_content != self._last_editor_content:
            chars_added, chars_removed = diff_text(self._last_editor_content, current_content)
            editor_event = self.editor_monitor.on_text_change(
                chars_added=chars_added,
                chars_removed=chars_removed,
                explicit_paste=self._explicit_paste_pending,
                timestamp=now,
            )
            self._explicit_paste_pending = False
            self._feed_event(editor_event)
            self._last_editor_content = current_content

        for review in self.engine.pop_review_events():
            self._append_review_log(
                f"[{time.strftime('%H:%M:%S', time.localtime(review.timestamp))}] {review.category}: {review.description}"
            )
            for label, lines in (
                ("FOR", review.evidence.supports),
                ("AGAINST", review.evidence.against),
                ("UNKNOWN", review.evidence.limits),
                ("WHAT IF", review.evidence.what_if),
            ):
                for line in lines:
                    self._append_review_log(f"    {label}: {line}")
        self.engine.pop_timing_metrics()  # drained to keep memory bounded; not shown in this simple UI

        # -- render preview + status --
        self._draw_frame_overlay(frame, face_result.detected, pose, gaze, identity_result)
        if self.session_id is not None:
            render_watermark(frame, session_id=self.session_id, candidate_id=self.candidate_id, now=now)
        self._update_video_label(frame)
        self._update_status(face_result.detected, pose, gaze, face_position, identity_result)

        self.root.after(POLL_INTERVAL_MS, self._poll)

    def _draw_frame_overlay(self, frame, detected: bool, pose, gaze, identity_result) -> None:
        color = (0, 200, 0) if detected else (0, 0, 255)
        cv2.putText(frame, f"FACE: {'DETECTED' if detected else 'NOT DETECTED'}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        if gaze is not None:
            cv2.putText(frame, f"GAZE: {gaze.direction.value}", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"BEHAVIOR: {self.engine.current_state.value}",
            (12, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255) if self.engine.current_state.value == "POTENTIAL_ANOMALY" else color,
            2,
            cv2.LINE_AA,
        )
        if identity_result is not None:
            id_color = (0, 0, 255) if identity_result.identity_mismatch_suspected else (0, 200, 0)
            cv2.putText(
                frame,
                f"IDENTITY: faces={identity_result.faces_detected}",
                (12, 98),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                id_color,
                2,
                cv2.LINE_AA,
            )

    def _update_video_label(self, frame) -> None:
        height, width = frame.shape[:2]
        scale = PREVIEW_WIDTH / width
        preview = cv2.resize(frame, (PREVIEW_WIDTH, int(height * scale)))
        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=photo)
        self.video_label.image = photo  # keep a reference so it isn't garbage-collected

    def _update_status(self, detected: bool, pose, gaze, face_position, identity_result) -> None:
        lines = [f"FACE: {'DETECTED' if detected else 'NOT DETECTED'}"]
        if pose is not None:
            yaw_tag = self._range_tag(self.baseline.yaw if self.baseline else None, pose.yaw)
            pitch_tag = self._range_tag(self.baseline.pitch if self.baseline else None, pose.pitch)
            roll_tag = self._range_tag(self.baseline.roll if self.baseline else None, pose.roll)
            lines.append(f"YAW: {pose.yaw:+.1f} {yaw_tag}  PITCH: {pose.pitch:+.1f} {pitch_tag}  ROLL: {pose.roll:+.1f} {roll_tag}")
        if gaze is not None:
            lines.append(f"GAZE: {gaze.direction.value}")
        if identity_result is not None:
            flag = "MISMATCH SUSPECTED" if identity_result.identity_mismatch_suspected else "ok"
            lines.append(f"IDENTITY: faces={identity_result.faces_detected} {flag} ({identity_result.reason})")
        lines.append(f"BEHAVIOR STATE: {self.engine.current_state.value}")
        self.status_text.configure(text="\n".join(lines))

    @staticmethod
    def _range_tag(baseline_range, value: float | None) -> str:
        if baseline_range is None or value is None:
            return ""
        return "(in range)" if baseline_range.contains(value) else "(OUT OF RANGE)"

    def _on_close(self) -> None:
        self._closing = True
        self.keyboard_monitor.stop()
        self.mouse_monitor.stop()
        self.landmarker.close()
        self.camera.release()
        if self.save_events_path is not None:
            save_events(self.save_events_path, self._recorded_events)
            logger.info("Saved %d recorded events to %s", len(self._recorded_events), self.save_events_path)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--enrollment", type=Path, default=None)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--candidate-id", default="UNKNOWN")
    parser.add_argument(
        "--save-events",
        type=Path,
        default=None,
        help="Save the full raw event stream here on close, for evaluate_temporal_engine.py",
    )
    args = parser.parse_args()

    try:
        baseline = load_candidate_baseline(args.baseline) if args.baseline else None
    except CalibrationFormatError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc
    try:
        enrollment = load_identity_enrollment(args.enrollment) if args.enrollment else None
    except EnrollmentFormatError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    root = tk.Tk()
    try:
        session = LiveSession(root, baseline, enrollment, args.session_id, args.candidate_id, args.save_events)
    except FaceLandmarkerError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc
    except CameraError as exc:
        logger.error("Could not start camera: %s", exc)
        raise SystemExit(1) from exc

    root.mainloop()


if __name__ == "__main__":
    main()
