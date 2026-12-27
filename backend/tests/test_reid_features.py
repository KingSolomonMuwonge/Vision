"""Tests for lightweight appearance feature extraction that do not download model weights."""
from __future__ import annotations

import unittest

import numpy as np

from app.services.reid_features import (
    REID_MAX_SAMPLES_PER_TRACK,
    ReIdFeatureExtractor,
    _MODEL_SPECS,
    reid_sample_interval_seconds,
)


class ReIdFeatureTests(unittest.TestCase):
    def test_person_reid_uses_official_osnet_0286_weights(self) -> None:
        person = _MODEL_SPECS["person"]
        self.assertIn("person-reidentification-retail-0286", person["url"])
        self.assertEqual(person["checksum_algorithm"], "sha384")
        self.assertEqual(len(person["checksum"]), 96)
        self.assertEqual(person["size"], 6147141)
        self.assertEqual(person["width"], 128)
        self.assertEqual(person["height"], 256)
        self.assertEqual(person["embedding_dimensions"], 256)

    def test_reid_sampling_captures_up_to_thirty_two_viewpoints(self) -> None:
        self.assertEqual(REID_MAX_SAMPLES_PER_TRACK, 32)

    def test_reid_sampling_interval_is_shorter_for_a_28_second_clip(self) -> None:
        self.assertAlmostEqual(reid_sample_interval_seconds(28.0), 28.0 / 36.0, places=6)

    def test_reid_sampling_interval_has_a_safe_minimum_for_short_clips(self) -> None:
        self.assertEqual(reid_sample_interval_seconds(5.0), 0.75)
        self.assertEqual(reid_sample_interval_seconds(None), 0.75)

    def test_reid_sampling_interval_handles_invalid_duration(self) -> None:
        self.assertEqual(reid_sample_interval_seconds(float("nan")), 0.75)
        self.assertEqual(reid_sample_interval_seconds(-5.0), 0.75)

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
