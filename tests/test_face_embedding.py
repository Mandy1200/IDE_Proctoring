"""Integration test for the real pretrained FaceNet embedder.

Unlike the rest of the test suite, this actually loads the pretrained
model and runs a forward pass — slower than a pure unit test, but this
is the one component in the codebase that's a genuine ML model, so it's
worth verifying the wiring (not just the surrounding logic) actually
works end to end.
"""

from __future__ import annotations

import numpy as np
import pytest

from proctor.core.models import FaceLandmarkResult, Landmark3D
from proctor.perception.face_embedding import EMBEDDING_INPUT_SIZE, FaceEmbedder

WIDTH, HEIGHT = 320, 240


@pytest.fixture(scope="module")
def embedder() -> FaceEmbedder:
    return FaceEmbedder()


def _synthetic_face_result() -> FaceLandmarkResult:
    # A handful of landmarks spanning a plausible face-sized box; content
    # doesn't matter for this test, only that the crop is well-formed.
    landmarks = [
        Landmark3D(x=0.3, y=0.3, z=0.0),
        Landmark3D(x=0.7, y=0.3, z=0.0),
        Landmark3D(x=0.3, y=0.8, z=0.0),
        Landmark3D(x=0.7, y=0.8, z=0.0),
    ]
    return FaceLandmarkResult(
        detected=True, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT, landmarks=landmarks, face_count=1
    )


def test_embed_crop_returns_unit_normalized_512d_vector(embedder: FaceEmbedder) -> None:
    dummy_crop = np.random.default_rng(0).integers(0, 255, size=(200, 180, 3), dtype=np.uint8)
    signature = embedder.embed_crop(dummy_crop)

    assert len(signature.embedding) == 512
    norm = sum(x**2 for x in signature.embedding) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-3)


def test_embed_crop_deterministic_for_same_input(embedder: FaceEmbedder) -> None:
    dummy_crop = np.random.default_rng(1).integers(0, 255, size=(200, 180, 3), dtype=np.uint8)
    signature_a = embedder.embed_crop(dummy_crop)
    signature_b = embedder.embed_crop(dummy_crop)
    assert signature_a.embedding == pytest.approx(signature_b.embedding)


def test_embed_from_frame_and_face_result(embedder: FaceEmbedder) -> None:
    frame = np.random.default_rng(2).integers(0, 255, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
    signature = embedder.embed(frame, _synthetic_face_result())
    assert signature is not None
    assert len(signature.embedding) == 512


def test_embed_returns_none_when_no_face_detected(embedder: FaceEmbedder) -> None:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    result = FaceLandmarkResult(detected=False, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT, face_count=0)
    assert embedder.embed(frame, result) is None


def test_embedding_input_size_is_facenet_standard() -> None:
    assert EMBEDDING_INPUT_SIZE == 160
