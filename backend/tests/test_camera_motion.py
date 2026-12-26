"""Regression tests for background camera-motion compensation."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from app.services.camera_motion import (
    CameraMotionCompensator,
    estimate_camera_motion,
)


class CameraMotionTests(unittest.TestCase):
    def test_affine_estimator_finds_a_small_camera_pan(self) -> None:
        rng = np.random.default_rng(1234)
        previous = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        expected = np.asarray([[1.0, 0.0, 9.0], [0.0, 1.0, -5.0]], dtype=np.float32)
        current = cv2.warpAffine(previous, expected, (320, 240))

        transform, quality = estimate_camera_motion(previous, current)

        self.assertGreaterEqual(quality, 0.28)
        self.assertAlmostEqual(float(transform[0, 2]), 9.0, delta=1.5)
        self.assertAlmostEqual(float(transform[1, 2]), -5.0, delta=1.5)

    def test_compensator_maps_current_camera_coordinates_to_reference(self) -> None:
        compensator = CameraMotionCompensator()
        transform = np.asarray([[1.0, 0.0, 12.0], [0.0, 1.0, -4.0]], dtype=np.float32)

        compensator.update(transform, quality=0.8)
        x, y = compensator.stabilise_point(112.0, 46.0)

        self.assertAlmostEqual(x, 100.0, delta=0.01)
        self.assertAlmostEqual(y, 50.0, delta=0.01)
        self.assertEqual(compensator.accepted_transforms, 1)

    def test_missing_frame_returns_identity_without_confidence(self) -> None:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)

        transform, quality = estimate_camera_motion(None, frame)

        np.testing.assert_allclose(
            transform,
            np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        )
        self.assertEqual(quality, 0.0)


if __name__ == "__main__":
    unittest.main()
