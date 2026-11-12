"""Webcam capture layer.

Responsibility: open the camera and hand back frames. Nothing in this
module knows about faces, landmarks, or behavior — it stays independent
of the decision logic per the architecture rule.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ==============================================================================
# CAMERA ERROR EXCEPTION
# ==============================================================================
# Explanation:
#   Custom runtime exception thrown when camera initialization fails, device
#   permissions are denied, or frames cannot be captured from the hardware.
class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read from."""


# ==============================================================================
# CAMERA CAPTURE CLASS
# ==============================================================================
# Explanation:
#   Encapsulates OpenCV video stream acquisition. Provides clean initialization,
#   custom resolution configuration, frame reading with error checks, and
#   context-manager support (`with CameraCapture() as camera:`) for guaranteed cleanup.
# Attributes:
#   - device_index: hardware camera device number (default 0)
#   - width: requested video frame width in pixels (default 1280)
#   - height: requested video frame height in pixels (default 720)
class CameraCapture:
    """Thin, testable wrapper around cv2.VideoCapture."""

    # Explanation:
    #   Configures video device index and target dimensions.
    def __init__(self, device_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

    # Explanation:
    #   Initializes OpenCV VideoCapture object, checks if hardware device is
    #   accessible, and sets frame width and height properties.
    def open(self) -> None:
        cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            raise CameraError(
                f"Could not open webcam at index {self.device_index}. "
                "Check that no other application is using it and that "
                "camera permissions are granted."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap
        logger.info("Camera %s opened", self.device_index)

    # Explanation:
    #   Reads and returns a single video frame as a NumPy BGR image array.
    #   Raises CameraError if read fails.
    def read(self) -> np.ndarray:
        if self._cap is None:
            raise CameraError("Camera is not open. Call open() first.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError("Failed to read a frame from the webcam.")
        return frame

    # Explanation:
    #   Safely releases the webcam hardware back to the operating system.
    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera %s released", self.device_index)

    # Explanation:
    #   Context manager enter method: opens camera on entering `with` block.
    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    # Explanation:
    #   Context manager exit method: ensures camera is released even on exception.
    def __exit__(self, *exc_info: object) -> None:
        self.release()
