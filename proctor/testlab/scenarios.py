"""Guided Test Lab scenarios, their expected signals, and trial scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from proctor.core.models import CalibrationTarget, EnrollmentPose, QuestionCategory, QuestionDifficulty, QuestionMetadata

# Frames right after a prompt are ignored so human reaction time is not scored as an error.
REACTION_GRACE_SECONDS = 1.0
MIN_SCORED_FRAMES = 5
# A test is NO DATA (not FAIL) when the face was missing this often or frames arrived this slowly.
MAX_FACE_MISSING_FRACTION = 0.30
MIN_SCORED_FPS = 3.0
# A test may only start if a face was seen within this many seconds.
FACE_RECENT_SECONDS = 2.0
ON_SCREEN_PASS_FRACTION = 0.70
OFF_SCREEN_PASS_FRACTION = 0.50
FACE_ABSENT_PASS_FRACTION = 0.50
MULTIPLE_FACES_PASS_FRACTION = 0.30
IDENTITY_PASS_FRACTION = 0.50
# Shortest mock exam counted toward false-alarm results. 15 s is for trying the lab; use 300 s for real data.
MIN_EXAM_SECONDS = 15

CALIBRATION_POINTS: list[tuple[CalibrationTarget, float, float]] = [
    (CalibrationTarget.TOP_LEFT, 0.06, 0.08),
    (CalibrationTarget.TOP_CENTER, 0.50, 0.08),
    (CalibrationTarget.TOP_RIGHT, 0.94, 0.08),
    (CalibrationTarget.MIDDLE_RIGHT, 0.94, 0.50),
    (CalibrationTarget.BOTTOM_RIGHT, 0.94, 0.92),
    (CalibrationTarget.BOTTOM_CENTER, 0.50, 0.92),
    (CalibrationTarget.BOTTOM_LEFT, 0.06, 0.92),
    (CalibrationTarget.MIDDLE_LEFT, 0.06, 0.50),
    (CalibrationTarget.CENTER, 0.50, 0.50),
]
ENROLLMENT_POSES = [
    EnrollmentPose.CENTER,
    EnrollmentPose.LEFT,
    EnrollmentPose.RIGHT,
    EnrollmentPose.UP,
    EnrollmentPose.DOWN,
    EnrollmentPose.CENTER,
]


@dataclass(frozen=True)
class Scenario:
    id: str
    group: str
    title: str
    instruction: str
    seconds: int
    expectation: str
    tool: str = ""
    needs_helper: bool = False
    needs_enrollment: bool = False
    needs_face: bool = True


SCENARIOS: list[Scenario] = [
    Scenario("read_screen", "Gaze", "Read the screen", "Read this text and move your eyes naturally across the screen.", 10, "GAZE_ON_SCREEN"),
    Scenario("screen_corners", "Gaze", "Visit screen corners", "Look at each corner of this screen, one after another.", 10, "GAZE_ON_SCREEN"),
    Scenario("look_left", "Gaze", "Look left", "Look away to the left of your screen and hold.", 6, "GAZE_OFF_SCREEN"),
    Scenario("look_right", "Gaze", "Look right", "Look away to the right of your screen and hold.", 6, "GAZE_OFF_SCREEN"),
    Scenario("look_up", "Gaze", "Look up", "Look above your screen and hold.", 6, "GAZE_OFF_SCREEN"),
    Scenario("look_desk", "Gaze", "Look at the desk", "Look down at your desk and hold.", 6, "GAZE_OFF_SCREEN"),
    Scenario("use_phone", "Gaze", "Look at a phone", "Hold a phone below the screen and read it. P&M measures your gaze, not the phone itself.", 8, "GAZE_OFF_SCREEN"),
    Scenario("leave_frame", "Presence", "Leave the frame", "Move fully out of the camera view until the timer ends.", 7, "FACE_ABSENT", needs_face=False),
    Scenario("second_person", "Presence", "Second person", "Ask a helper to bring their face clearly into view beside you.", 8, "MULTIPLE_FACES", needs_helper=True),
    Scenario("same_person", "Identity", "Same person", "Stay in view and move naturally.", 10, "IDENTITY_MATCH", needs_enrollment=True),
    Scenario("swap_person", "Identity", "Different person", "Move away and let your helper sit alone in front of the camera.", 12, "IDENTITY_MISMATCH", needs_helper=True, needs_enrollment=True),
    Scenario("long_think", "Behavior", "Honest long think", "Look away and think for about 12 seconds, return, wait a moment, then type one line.", 22, "NO_REVIEW", "editor"),
    Scenario("paste_after_look", "Behavior", "Look away, then paste", "Copy the sample, look away for 3 seconds with hands still, look back, and paste immediately.", 16, "REVIEW:LOOK_AWAY_THEN_CODE_INSERTION", "paste"),
    Scenario("repeat_cycle", "Behavior", "Repeated answer pattern", "Three times: look down, look back, and immediately press Answer.", 30, "REVIEW:REPEATED_LOOK_AWAY_ANSWER_CYCLE", "answer"),
    Scenario("tab_switch", "Browser", "Switch tabs", "Switch to another tab, wait 2 seconds, and come back.", 10, "BROWSER:TAB_HIDDEN"),
]
SCENARIOS_BY_ID = {s.id: s for s in SCENARIOS}

QUESTIONS: list[dict] = [
    {
        "metadata": QuestionMetadata(question_id=1, type="MCQ", category=QuestionCategory.ENGLISH, difficulty=QuestionDifficulty.EASY),
        "prompt": "Choose the correct sentence.",
        "options": ["She go to college daily.", "She goes to college daily.", "She going to college daily.", "She gone to college daily."],
    },
    {
        "metadata": QuestionMetadata(question_id=2, type="MCQ", category=QuestionCategory.NUMERICAL_APTITUDE, difficulty=QuestionDifficulty.MEDIUM),
        "prompt": "A train travels 180 km in 2.5 hours. What is its average speed?",
        "options": ["64 km/h", "68 km/h", "72 km/h", "80 km/h"],
    },
    {
        "metadata": QuestionMetadata(question_id=3, type="CODING", category=QuestionCategory.DSA, difficulty=QuestionDifficulty.HARD),
        "prompt": "Write a function that returns the length of the longest substring without repeating characters.",
        "options": [],
    },
]
QUESTIONS_BY_ID = {q["metadata"].question_id: q["metadata"] for q in QUESTIONS}


def public_config() -> dict:
    return {
        "scenarios": [asdict(s) for s in SCENARIOS],
        "calibration_points": [{"target": t.value, "x": x, "y": y} for t, x, y in CALIBRATION_POINTS],
        "enrollment_poses": [p.value for p in ENROLLMENT_POSES],
        "min_exam_seconds": MIN_EXAM_SECONDS,
        "questions": [
            {"id": q["metadata"].question_id, "type": q["metadata"].type, "category": q["metadata"].category.value,
             "difficulty": q["metadata"].difficulty.value, "prompt": q["prompt"], "options": q["options"]}
            for q in QUESTIONS
        ],
    }


def _fraction(samples: list[dict], predicate) -> float:
    return sum(1 for s in samples if predicate(s)) / len(samples)


def score_trial(scenario: Scenario, start: float, end: float, samples: list[dict], reviews: list[dict], browser: list[dict]) -> dict:
    """Return passed=True/False, or None when too little data was captured to judge."""
    expectation = scenario.expectation
    scored = [s for s in samples if start + REACTION_GRACE_SECONDS <= s["t"] <= end]
    seconds = max(end - start - REACTION_GRACE_SECONDS, 1e-9)
    if scenario.needs_face and expectation != "BROWSER:TAB_HIDDEN":
        if len(scored) / seconds < MIN_SCORED_FPS:
            return {"passed": None, "measured": f"{len(scored) / seconds:.1f} frames/s", "required": f"camera at {MIN_SCORED_FPS:.0f}+ frames/s"}
        missing = _fraction(scored, lambda s: s["faces"] == 0)
        if missing > MAX_FACE_MISSING_FRACTION:
            return {"passed": None, "measured": f"face missing {missing:.0%} of the time", "required": "face visible"}
    in_window = [r for r in reviews if start <= r["t"] <= end + 0.5]

    if expectation == "NO_REVIEW":
        return {"passed": not in_window, "measured": f"{len(in_window)} review events", "required": "0 review events"}
    if expectation.startswith("REVIEW:"):
        category = expectation.split(":", 1)[1]
        count = sum(1 for r in in_window if r["category"] == category)
        return {"passed": count > 0, "measured": f"{count} matching review events", "required": "at least 1"}
    if expectation.startswith("BROWSER:"):
        event = expectation.split(":", 1)[1]
        count = sum(1 for b in browser if b["type"] == event and start <= b["t"] <= end)
        return {"passed": count > 0, "measured": f"{count} {event} events", "required": "at least 1"}

    if expectation in ("IDENTITY_MATCH", "IDENTITY_MISMATCH"):
        scored = [s for s in scored if s.get("mismatch") is not None]
        if len(scored) < 3:
            return {"passed": None, "measured": f"{len(scored)} identity checks", "required": "at least 3 checks"}
        flagged = _fraction(scored, lambda s: s["mismatch"])
        if expectation == "IDENTITY_MATCH":
            return {"passed": flagged < IDENTITY_PASS_FRACTION, "measured": f"{flagged:.0%} flagged", "required": f"under {IDENTITY_PASS_FRACTION:.0%}"}
        return {"passed": flagged >= IDENTITY_PASS_FRACTION, "measured": f"{flagged:.0%} flagged", "required": f"at least {IDENTITY_PASS_FRACTION:.0%}"}

    if len(scored) < MIN_SCORED_FRAMES:
        return {"passed": None, "measured": f"{len(scored)} frames", "required": f"at least {MIN_SCORED_FRAMES} frames"}
    rules = {
        "GAZE_ON_SCREEN": (lambda s: s["gaze"] == "SCREEN", ON_SCREEN_PASS_FRACTION, "on screen"),
        "GAZE_OFF_SCREEN": (lambda s: s["faces"] > 0 and s["gaze"] != "SCREEN", OFF_SCREEN_PASS_FRACTION, "off screen"),
        "FACE_ABSENT": (lambda s: s["faces"] == 0, FACE_ABSENT_PASS_FRACTION, "no face"),
        "MULTIPLE_FACES": (lambda s: s["faces"] > 1, MULTIPLE_FACES_PASS_FRACTION, "2+ faces"),
    }
    predicate, required, label = rules[expectation]
    value = _fraction(scored, predicate)
    return {"passed": value >= required, "measured": f"{value:.0%} {label}", "required": f"at least {required:.0%}"}
