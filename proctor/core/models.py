"""Shared typed data models for the perception layer.

These are pure data containers. None of them decide anything about
cheating/anomalies — that judgment happens much later in the pipeline
(temporal behavior engine), which does not exist yet in this milestone.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


# ==============================================================================
# PERCEPTION DATA MODELS
# ==============================================================================

# Explanation:
#   Normalized 3D facial coordinate (x, y, z) output by MediaPipe Face Landmarker.
#   x, y are normalized to [0.0, 1.0] by image width/height; z represents depth.
class Landmark3D(BaseModel):
    x: float
    y: float
    z: float


# Explanation:
#   Per-frame detection container holding landmarks, face count, and dimensions.
class FaceLandmarkResult(BaseModel):
    """Structured output of the FaceLandmarker abstraction for one frame.

    `landmarks` is always the single most-confident face (everything in
    Steps 1-13 only ever needs one). `face_count` is the total number of
    faces MediaPipe found in the frame (0, 1, or more) — kept as a
    separate field rather than a full per-face landmark list because
    the only thing Step 16's identity check needs from extra faces is
    "how many", not their geometry.
    """

    detected: bool
    timestamp: float
    image_width: int
    image_height: int
    landmarks: list[Landmark3D] = Field(default_factory=list)
    face_count: int = 0


# Bump when the meaning of stored angles or gaze ratios changes. Version 1
# (files without the field) had mislabeled axes and reversed left/right.
POSE_VERSION = 2


# Explanation:
#   Head orientation angles in degrees:
#   - yaw: subject's left (+) / right (-)
#   - pitch: down (+) / up (-)
#   - roll: clockwise tilt in the unmirrored image (+)
class HeadPose(BaseModel):
    """Raw perception signal. Not a judgment of any kind."""

    timestamp: float
    yaw: float
    pitch: float
    roll: float


class GazeDirection(str, Enum):
    """Approximate gaze bucket. Not a judgment of any kind on its own."""

    SCREEN = "SCREEN"
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UNKNOWN = "UNKNOWN"


class GazeEstimate(BaseModel):
    """Raw perception signal describing approximate gaze direction.

    horizontal_ratio / vertical_ratio are intermediate iris-position
    features (0.5 == centered) kept for debugging/tuning; they are not
    meant to be precise eye-tracking coordinates.
    """

    timestamp: float
    direction: GazeDirection
    horizontal_ratio: float | None = None
    vertical_ratio: float | None = None


class FacePosition(BaseModel):
    """Normalized (0-1) face bounding-box center and size. Pure geometry —
    no orientation math (see HeadPose) and no judgment of any kind."""

    center_x: float
    center_y: float
    width: float
    height: float


# ==============================================================================
# CALIBRATION & PERSONAL BASELINE MODELS
# ==============================================================================

class CalibrationTarget(str, Enum):
    """Calibration points. The CLI uses the first five; the Test Lab uses all nine."""

    TOP_LEFT = "TOP_LEFT"
    TOP_RIGHT = "TOP_RIGHT"
    BOTTOM_RIGHT = "BOTTOM_RIGHT"
    BOTTOM_LEFT = "BOTTOM_LEFT"
    CENTER = "CENTER"
    TOP_CENTER = "TOP_CENTER"
    MIDDLE_RIGHT = "MIDDLE_RIGHT"
    BOTTOM_CENTER = "BOTTOM_CENTER"
    MIDDLE_LEFT = "MIDDLE_LEFT"


# Explanation:
#   Averaged head pose, gaze ratio, and facial dimensions for a single calibration target.
class CalibrationSample(BaseModel):
    """One calibration point: where the candidate looked, and what their
    face/gaze signals looked like while looking there. Values are
    averaged over the confirmed hold window to reduce single-frame noise.
    """

    pose_version: int = POSE_VERSION
    target: CalibrationTarget
    screen_x: float
    screen_y: float
    timestamp: float

    yaw: float
    pitch: float
    roll: float

    face_center_x: float
    face_center_y: float
    face_width: float
    face_height: float

    gaze_horizontal_ratio: float | None = None
    gaze_vertical_ratio: float | None = None

    landmarks: list[Landmark3D] = Field(default_factory=list)


# Explanation:
#   A calibrated [min, max] envelope representing expected values for one signal.
class FeatureRange(BaseModel):
    """A candidate-specific expected range for one signal, built from
    calibration data. Describes what "normal screen-facing" looks like
    for this person — it is not a judgment about any particular value.
    """

    min: float
    max: float

    def contains(self, value: float) -> bool:
        return self.min <= value <= self.max


# Explanation:
#   Complete personalized envelope for a candidate across all tracked signals.
class CandidateBaseline(BaseModel):
    """Personalized head-pose/gaze/face-position envelope, built once
    from five-point calibration data. Everything here is descriptive
    (this candidate's own observed range), never a cheating verdict —
    that judgment belongs to the temporal behavior engine, using this
    baseline as one input among several.
    """

    pose_version: int = POSE_VERSION
    created_at: float
    sample_count: int

    yaw: FeatureRange
    pitch: FeatureRange
    roll: FeatureRange

    face_center_x: FeatureRange
    face_center_y: FeatureRange
    face_width: FeatureRange
    face_height: FeatureRange

    gaze_horizontal_ratio: FeatureRange | None = None
    gaze_vertical_ratio: FeatureRange | None = None


# ==============================================================================
# UNIFIED EVENT VOCABULARY & EVENT STREAM
# ==============================================================================

# Explanation:
#   Complete enumeration of discrete events emitted across perception, monitors, and editor.
class EventType(str, Enum):
    """The unified event vocabulary. Every module (camera-derived
    perception, keyboard, mouse, calibration) emits events from this
    same set so the whole session timeline can be reconstructed later.
    """

    FACE_DETECTED = "FACE_DETECTED"
    FACE_LOST = "FACE_LOST"
    HEAD_POSE = "HEAD_POSE"
    GAZE_CHANGE = "GAZE_CHANGE"
    KEYBOARD_ACTIVE = "KEYBOARD_ACTIVE"
    KEYBOARD_IDLE = "KEYBOARD_IDLE"
    MOUSE_MOVE = "MOUSE_MOVE"
    MOUSE_CLICK = "MOUSE_CLICK"
    CALIBRATION_POINT_COMPLETED = "CALIBRATION_POINT_COMPLETED"
    BASELINE_ACTIVITY_STARTED = "BASELINE_ACTIVITY_STARTED"
    BASELINE_ACTIVITY_ENDED = "BASELINE_ACTIVITY_ENDED"
    QUESTION_STARTED = "QUESTION_STARTED"

    # Step 14 — code editor telemetry.
    KEYBOARD_TYPING = "KEYBOARD_TYPING"
    PASTE = "PASTE"
    LARGE_CODE_INSERTION = "LARGE_CODE_INSERTION"
    DELETE = "DELETE"
    RUN = "RUN"
    COMPILE = "COMPILE"
    SUBMIT = "SUBMIT"

    # Browser focus signals from the Test Lab.
    TAB_HIDDEN = "TAB_HIDDEN"
    TAB_VISIBLE = "TAB_VISIBLE"
    WINDOW_BLUR = "WINDOW_BLUR"
    WINDOW_FOCUS = "WINDOW_FOCUS"
    FULLSCREEN_EXIT = "FULLSCREEN_EXIT"


# Explanation:
#   Individual timestamped event payload stored in the session timeline.
class Event(BaseModel):
    """One entry in the unified, timestamped event stream.

    `data` holds event-specific structured fields (e.g. {"state": "DOWN"}
    for a GAZE_CHANGE event). This is a record of what happened — it
    carries no judgment about whether it's normal or anomalous. That
    judgment is the temporal behavior engine's job, using sequences of
    these events as input.
    """

    timestamp: float
    event_type: EventType
    data: dict = Field(default_factory=dict)


# ==============================================================================
# BEHAVIORAL STATE & REVIEW MODELS
# ==============================================================================

# Explanation:
#   States tracked by the temporal state machine as the candidate interacts.
class BehaviorState(str, Enum):
    """States the temporal behavior engine tracks candidates moving
    through. None of these are a verdict — POTENTIAL_ANOMALY means "a
    pattern here is worth a human reviewing", not "this is cheating".
    """

    NORMAL = "NORMAL"
    LOOKING_AWAY = "LOOKING_AWAY"
    THINKING = "THINKING"
    RETURNING_TO_SCREEN = "RETURNING_TO_SCREEN"
    INTERACTING = "INTERACTING"
    POTENTIAL_ANOMALY = "POTENTIAL_ANOMALY"


# Explanation:
#   A discrete state transition record accompanied by an explainable human reason.
class BehaviorStateChange(BaseModel):
    """One state transition made by the temporal behavior engine, with
    a human-readable reason — explainable events over opaque scores.
    """

    timestamp: float
    state: BehaviorState
    reason: str


# Explanation:
#   Surfaces a noteworthy behavioral pattern (e.g. repeated cycles) for a human examiner.
class Evidence(BaseModel):
    """What a reviewer should weigh. Facts only, not a score or verdict."""

    supports: list[str] = Field(default_factory=list)
    against: list[str] = Field(default_factory=list)
    limits: list[str] = Field(default_factory=list)
    what_if: list[str] = Field(default_factory=list)


class ReviewEvent(BaseModel):
    """A behavioral pattern flagged as worth a human reviewing.

    This is explicitly NOT a cheating verdict. It only means: this
    specific, named pattern (e.g. a repeated look-away/answer cycle)
    occurred `occurrence_count` times within `window_seconds`, which is
    unusual enough to surface — a person, not this engine, decides what
    it means.
    """

    timestamp: float
    category: str
    description: str
    window_seconds: float
    occurrence_count: int
    evidence: Evidence = Field(default_factory=Evidence)
    details: dict = Field(default_factory=dict)


# Explanation:
#   Objective duration and timing metrics for a behavioral interval.
class TimingMetrics(BaseModel):
    """Explicit, explainable timing measurements for one behavioral
    moment (a gaze deviation, a look-away/return/answer cycle, an idle
    period). Every field here is a plain, named duration or count — no
    opaque combined score. This is Step 12's "time-based analysis":
    numbers the temporal behavior engine and later steps reason over,
    not a judgment by itself.
    """

    timestamp: float
    kind: str  # e.g. "GAZE_DEVIATION", "LOOK_AWAY_ANSWER_CYCLE", "KEYBOARD_IDLE"

    gaze_deviation_duration_seconds: float | None = None
    time_between_return_and_activity_seconds: float | None = None
    time_since_previous_cycle_seconds: float | None = None
    cycle_count_in_window: int | None = None
    window_seconds: float | None = None
    keyboard_idle_duration_seconds: float | None = None

    # Which question was active when this was recorded, if any (Step 13).
    # Purely a correlation tag — it does not change any of the numbers
    # above or how they were computed.
    question_id: int | None = None


class QuestionCategory(str, Enum):
    """Subject-matter category of a question. Purely descriptive
    context for the temporal behavior engine — see behavior.context_notes
    for how (not yet) it's allowed to influence anything.
    """

    DSA = "DSA"
    MCQ = "MCQ"
    ENGLISH = "ENGLISH"
    COMPREHENSION = "COMPREHENSION"
    LOGICAL_REASONING = "LOGICAL_REASONING"
    NUMERICAL_APTITUDE = "NUMERICAL_APTITUDE"
    CODING = "CODING"


class QuestionDifficulty(str, Enum):
    EASY = "EASY"
    MEDIUM = "MEDIUM"
    HARD = "HARD"


class QuestionMetadata(BaseModel):
    """Describes the question a candidate is currently working on.

    This is context, not a rule engine input yet: per the spec, question
    difficulty must NOT be hard-coded into any cheating threshold until
    there's validation data. Right now this only travels alongside
    ReviewEvents/TimingMetrics so a human reviewer has it, and so the
    architecture is ready for real scoring later.
    """

    question_id: int
    type: str
    category: QuestionCategory
    difficulty: QuestionDifficulty


class EnrollmentPose(str, Enum):
    """Step 16's identity-enrollment head-turn sequence."""

    CENTER = "CENTER"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    UP = "UP"
    DOWN = "DOWN"


class FaceSignature(BaseModel):
    """A real face embedding — 512 floats from a pretrained FaceNet
    (InceptionResnetV1, VGGFace2 weights via facenet-pytorch), L2-
    normalized. This is an explicit, deliberate departure from Phase
    1's "no ML model" rule for this one component: identity matching
    needs a trained embedding to be meaningfully accurate, unlike gaze/
    head-pose (fixed geometry) or the behavior engine (kept rule-based
    on purpose, for explainability). The embedding model itself is not
    trained here — it's used exactly as MediaPipe's face model is,
    off-the-shelf and pretrained.

    This is still not a secure biometric check: the distance threshold
    used to call something a "mismatch" is an unvalidated prototype
    default (see identity.py) until real genuine/impostor trial data
    exists — see evaluate_identity.py.
    """

    embedding: list[float]


class IdentityEnrollment(BaseModel):
    """Reference face signatures captured across the CENTER/LEFT/RIGHT/
    UP/DOWN enrollment sequence, keyed by pose name."""

    created_at: float
    samples: dict[str, FaceSignature]


class IdentityCheckResult(BaseModel):
    """Result of comparing a live frame against the enrolled reference.

    Explicitly descriptive, same spirit as everything else in this
    codebase: this flags "worth a human checking", never "this is a
    different person" as a verdict. Kept architecturally separate from
    BehaviorState/ReviewEvent — identity and behavioral anomaly are
    different questions (spec: "Keep IDENTITY VERIFICATION separate
    from BEHAVIORAL ANOMALY DETECTION").
    """

    timestamp: float
    faces_detected: int
    signature_distance: float | None = None
    identity_mismatch_suspected: bool = False
    reason: str
