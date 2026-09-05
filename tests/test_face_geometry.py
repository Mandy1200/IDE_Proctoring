from __future__ import annotations

import pytest

from proctor.core.models import FaceLandmarkResult, Landmark3D
from proctor.perception.face_geometry import compute_face_position

WIDTH, HEIGHT = 640, 480


def test_no_face_returns_none() -> None:
    result = FaceLandmarkResult(detected=False, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT)
    assert compute_face_position(result) is None


def test_bounding_box_center_and_size() -> None:
    landmarks = [
        Landmark3D(x=0.2, y=0.3, z=0.0),
        Landmark3D(x=0.6, y=0.3, z=0.0),
        Landmark3D(x=0.2, y=0.7, z=0.0),
        Landmark3D(x=0.6, y=0.7, z=0.0),
    ]
    result = FaceLandmarkResult(
        detected=True, timestamp=0.0, image_width=WIDTH, image_height=HEIGHT, landmarks=landmarks
    )
    position = compute_face_position(result)
    assert position is not None
    assert position.center_x == pytest.approx(0.4)
    assert position.center_y == pytest.approx(0.5)
    assert position.width == pytest.approx(0.4)
    assert position.height == pytest.approx(0.4)
