"""Tests for lightweight appearance feature extraction that do not download model weights."""
from __future__ import annotations

import unittest

import numpy as np

from app.services.reid_features import ReIdFeatureExtractor


class ReIdFeatureTests(unittest.TestCase):
    def test_colour_histogram_is_normalised_and_compact(self) -> None:
        crop = np.zeros((80, 120, 3), dtype=np.uint8)
        crop[:, :, 2] = 220
        descriptor = ReIdFeatureExtractor.colour_histogram(crop)

        self.assertEqual(len(descriptor), 48)
        self.assertAlmostEqual(float(np.linalg.norm(descriptor)), 1.0, places=4)

    def test_empty_crop_returns_no_colour_descriptor(self) -> None:
        self.assertEqual(
            ReIdFeatureExtractor.colour_histogram(np.empty((0, 0, 3), dtype=np.uint8)),
            [],
        )


if __name__ == "__main__":
    unittest.main()
