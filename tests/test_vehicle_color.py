import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vehicle_color import VehicleColorEstimator  # noqa: E402


def _solid(bgr):
    return np.full((100, 100, 3), bgr, dtype=np.uint8)


@pytest.mark.parametrize("bgr, expected", [
    ((0, 0, 200), "Red"),
    ((200, 0, 0), "Blue"),
    ((0, 200, 0), "Green"),
    ((0, 200, 200), "Yellow"),
    ((20, 20, 20), "Black"),
    ((240, 240, 240), "White"),
    ((128, 128, 128), "Gray"),
])
def test_estimate_solid_colors(bgr, expected):
    assert VehicleColorEstimator().estimate(_solid(bgr)) == expected


def test_estimate_empty_crop():
    assert VehicleColorEstimator().estimate(np.zeros((0, 0, 3), dtype=np.uint8)) == "Unknown"
    assert VehicleColorEstimator().estimate(None) == "Unknown"


def test_hue_boundaries():
    to_name = VehicleColorEstimator.hue_to_name
    assert to_name(0) == "Red"
    assert to_name(179) == "Red"
    assert to_name(150) == "Purple"
    assert cv2.cvtColor(_solid((0, 0, 200)), cv2.COLOR_BGR2HSV)[0, 0, 0] == 0
