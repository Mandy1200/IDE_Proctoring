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


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read from."""


class CameraCapture:
    """Thin, testable wrapper around cv2.VideoCapture."""

    def __init__(self, device_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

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

    def read(self) -> np.ndarray:
        if self._cap is None:
            raise CameraError("Camera is not open. Call open() first.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError("Failed to read a frame from the webcam.")
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera %s released", self.device_index)

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()
