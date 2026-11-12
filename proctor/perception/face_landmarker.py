"""MediaPipe Face Landmarker abstraction.

Wraps the MediaPipe Tasks API so the rest of the system never touches
landmark indices or MediaPipe-specific types directly. Everything else
in the codebase consumes the structured FaceLandmarkResult model.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions

from proctor.core.models import FaceLandmarkResult, Landmark3D

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


# ==============================================================================
# LANDMARKER ERROR EXCEPTION
# ==============================================================================
class FaceLandmarkerError(RuntimeError):
    """Raised when the MediaPipe face landmarker model cannot be loaded or executed."""


# ==============================================================================
# FACELANDMARKER WRAPPER CLASS
# ==============================================================================
# Explanation:
#   High-level interface over MediaPipe's FaceLandmarker vision task.
#   Converts raw OpenCV BGR frames to MediaPipe sRGB images, executes landmark
#   detection in VIDEO mode, and maps output keypoints into typed Landmark3D
#   and FaceLandmarkResult objects. Also tracks face count (for multi-person alerts).
class FaceLandmarker:
    """Runs MediaPipe's Face Landmarker on individual frames."""

    # Explanation:
    #   Loads the face landmarker model bundle and configures confidence thresholds.
    # Inputs:
    #   - model_path: path to the .task model file (default face_landmarker.task)
    #   - num_faces: maximum faces to track (1 for standard, 2 for multi-face alert checks)
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, num_faces: int = 1) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FaceLandmarkerError(
                f"Face landmarker model not found at {model_path}. "
                "Download it first (see README/setup instructions)."
            )

        options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._start_time = time.monotonic()

    # Explanation:
    #   Processes a single OpenCV BGR video frame and extracts 478 3D landmarks.
    # Inputs:
    #   - frame_bgr: NumPy array (H x W x 3) BGR image
    # Returns:
    #   - FaceLandmarkResult object with detected flag, 3D landmarks, and face count
    def process(self, frame_bgr: np.ndarray) -> FaceLandmarkResult:
        """Run detection on a single BGR frame (as returned by OpenCV)."""
        height, width = frame_bgr.shape[:2]
        # Convert OpenCV BGR to MediaPipe RGB
        rgb = frame_bgr[:, :, ::-1]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        timestamp_ms = int((time.monotonic() - self._start_time) * 1000)

        # Execute MediaPipe video frame inference
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        now = time.time()

        # Handle case where no face is visible
        if not result.face_landmarks:
            return FaceLandmarkResult(
                detected=False, timestamp=now, image_width=width, image_height=height, face_count=0
            )

        # Extract 3D normalized coordinates (x, y, z) for the primary face
        landmarks = [
            Landmark3D(x=lm.x, y=lm.y, z=lm.z) for lm in result.face_landmarks[0]
        ]
        return FaceLandmarkResult(
            detected=True,
            timestamp=now,
            image_width=width,
            image_height=height,
            landmarks=landmarks,
            face_count=len(result.face_landmarks),
        )

    # Explanation:
    #   Closes the underlying MediaPipe landmarker instance.
    def close(self) -> None:
        self._landmarker.close()

    # Context manager entry
    def __enter__(self) -> "FaceLandmarker":
        return self

    # Context manager exit
    def __exit__(self, *exc_info: object) -> None:
        self.close()
