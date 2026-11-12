"""Real face-embedding extraction for identity verification (Step 16).

Uses a pretrained FaceNet (InceptionResnetV1, VGGFace2 weights, via the
facenet-pytorch package) to turn a face crop into a 512-dimensional
embedding. This is the one deliberate, explicit exception to "no ML
model" in this codebase: identity matching needs a trained embedding to
be meaningfully accurate, the same way gaze/head-pose needed real
geometry and the behavior engine needed to stay rule-based. The model
itself is not trained by this code — it's used pretrained, exactly like
MediaPipe's face landmark model.

The face crop comes from the FaceLandmarker's own landmark bounding box
(see face_geometry.py) plus a margin, resized to FaceNet's expected
160x160 input — no separate face detector is needed since MediaPipe
already found the face.
"""

from __future__ import annotations

import numpy as np
import torch  # noqa: F401 — importing this prints a one-time, harmless
# "Failed to initialize NumPy: _ARRAY_API not found" message: this torch
# build's numpy C-API bridge doesn't match numpy 2.x's ABI. It's written
# directly to stderr by numpy's C extension (not a catchable Python
# warning), so it can't be cleanly suppressed — but it's cosmetic only:
# this module never uses that bridge (see _preprocess's tolist()-based
# workaround below), and the full test suite (including a real forward
# pass) passes despite it.
from facenet_pytorch import InceptionResnetV1

from proctor.core.models import FaceLandmarkResult, FaceSignature

EMBEDDING_INPUT_SIZE = 160
CROP_MARGIN_RATIO = 0.25  # expand the landmark bounding box outward by this fraction on each side


# ==============================================================================
# FACENET EMBEDDER CLASS
# ==============================================================================
# Explanation:
#   Loads InceptionResnetV1 pretrained on VGGFace2 in evaluation mode.
#   Extracts 512-dimensional L2-normalized biometric embeddings from facial crops.
#   Used as ground-truth reference signatures for verifying candidate identity.
class FaceEmbedder:
    """Loads the pretrained FaceNet model once and embeds face crops.

    Model loading takes a second or two — construct one instance and
    reuse it across frames/sessions rather than creating a new one per
    call.
    """

    # Explanation:
    #   Initializes pretrained FaceNet model.
    def __init__(self) -> None:
        self._model = InceptionResnetV1(pretrained="vggface2").eval()

    # Explanation:
    #   Crops the face region from a video frame using MediaPipe landmarks and
    #   passes it to embed_crop. Returns FaceSignature or None if crop fails.
    def embed(self, frame_bgr: np.ndarray, face_result: FaceLandmarkResult) -> FaceSignature | None:
        """Crop the face out of `frame_bgr` using `face_result`'s
        landmark bounding box and return its embedding, or None if
        there's no usable face to crop.
        """
        crop = _crop_face(frame_bgr, face_result)
        if crop is None:
            return None
        return self.embed_crop(crop)

    # Explanation:
    #   Preprocesses a cropped face BGR image, performs forward neural network
    #   inference, and returns L2-normalized 512-D float list.
    def embed_crop(self, face_crop_bgr: np.ndarray) -> FaceSignature:
        """Embed an already-cropped BGR face image directly."""
        tensor = _preprocess(face_crop_bgr)
        with torch.no_grad():
            raw = self._model(tensor)[0]
        normalized = torch.nn.functional.normalize(raw, dim=0)
        return FaceSignature(embedding=normalized.tolist())


# ==============================================================================
# FACE BOUNDING BOX CROPPER
# ==============================================================================
# Explanation:
#   Extracts an expanded sub-image centered on the face from the main frame.
#   Expands the MediaPipe landmark bounding box outward by CROP_MARGIN_RATIO (25%)
#   to include chin and forehead context needed by FaceNet.
def _crop_face(frame_bgr: np.ndarray, face_result: FaceLandmarkResult) -> np.ndarray | None:
    if not face_result.detected or not face_result.landmarks:
        return None

    height, width = frame_bgr.shape[:2]
    xs = [lm.x for lm in face_result.landmarks]
    ys = [lm.y for lm in face_result.landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    box_w = max_x - min_x
    box_h = max_y - min_y
    if box_w <= 0 or box_h <= 0:
        return None

    min_x -= box_w * CROP_MARGIN_RATIO
    max_x += box_w * CROP_MARGIN_RATIO
    min_y -= box_h * CROP_MARGIN_RATIO
    max_y += box_h * CROP_MARGIN_RATIO

    x0 = max(0, int(min_x * width))
    x1 = min(width, int(max_x * width))
    y0 = max(0, int(min_y * height))
    y1 = min(height, int(max_y * height))

    if x1 <= x0 or y1 <= y0:
        return None

    return frame_bgr[y0:y1, x0:x1]


# ==============================================================================
# INPUT TENSOR PREPROCESSOR
# ==============================================================================
# Explanation:
#   Prepares an OpenCV BGR face crop for FaceNet:
#   - Resizes to standard 160x160 pixels.
#   - Converts BGR to RGB color space.
#   - Normalizes pixel values to [-1.0, 1.0] range: (pixel - 127.5) / 128.0.
#   - Rearranges dimensions from (H, W, C) to PyTorch (C, H, W).
#   - Returns a batch tensor of shape (1, 3, 160, 160).
def _preprocess(face_crop_bgr: np.ndarray) -> torch.Tensor:
    import cv2

    resized = cv2.resize(face_crop_bgr, (EMBEDDING_INPUT_SIZE, EMBEDDING_INPUT_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    # facenet-pytorch's pretrained weights expect inputs roughly in
    # [-1, 1] (its own fixed_image_standardization convention).
    normalized = (rgb - 127.5) / 128.0
    chw = np.transpose(normalized, (2, 0, 1))
    # torch.from_numpy()/torch.tensor(ndarray) go through torch's numpy
    # C-API bridge, which this torch build's ABI mismatch against numpy
    # 2.x breaks (RuntimeError: Numpy is not available) — going through
    # a plain Python list sidesteps that bridge entirely.
    return torch.tensor(chw.tolist(), dtype=torch.float32).unsqueeze(0)
