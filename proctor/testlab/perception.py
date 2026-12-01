"""Runs the existing P&M perception modules on frames received from the browser."""

from __future__ import annotations

import numpy as np

from proctor.perception.face_geometry import compute_face_position
from proctor.perception.face_landmarker import DEFAULT_MODEL_PATH, FaceLandmarker
from proctor.perception.head_pose import compute_head_pose
from proctor.testlab.session import FrameAnalysis


class LabPerception:
    def __init__(self) -> None:
        self.landmarker = FaceLandmarker(model_path=DEFAULT_MODEL_PATH, num_faces=2)
        self._embedder = None

    def analyze(self, frame: np.ndarray, want_embedding: bool) -> FrameAnalysis:
        result = self.landmarker.process(frame)
        signature = None
        if want_embedding and result.face_count == 1:
            if self._embedder is None:
                from proctor.perception.face_embedding import FaceEmbedder

                self._embedder = FaceEmbedder()
            signature = self._embedder.embed(frame, result)
        return FrameAnalysis(result, compute_head_pose(result), compute_face_position(result), signature)

    def close(self) -> None:
        self.landmarker.close()
