"""Regression tests for per-track visual identity profiles."""
import unittest

import cv2
import numpy as np

from app.services.object_identity import (
    build_object_identity_profiles,
    extract_visual_attributes,
)


class ObjectIdentityTests(unittest.TestCase):
    def test_visual_attributes_estimate_dominant_color_and_box_shape(self) -> None:
        frame = np.full((120, 200, 3), 110, dtype=np.uint8)
        frame[25:85, 35:165] = (255, 0, 0)  # Blue in OpenCV BGR order.

        attributes = extract_visual_attributes(
            frame,
            (35, 25, 165, 85),
            "car",
            confidence=0.9,
        )

        self.assertEqual(attributes["dominant_color"], "blue")
        self.assertGreater(attributes["color_consistency"], 0.5)
        self.assertAlmostEqual(attributes["aspect_ratio"], 130 / 60, places=2)
        self.assertEqual(attributes["shape_description"], "long, wide silhouette")
        self.assertGreater(attributes["relative_size_percent"], 0)

    def test_profiles_preserve_class_local_ids_and_movement_history(self) -> None:
        frame = np.full((100, 200, 3), 100, dtype=np.uint8)
        appearance = {
            "dominant_color": "blue",
            "color_consistency": 0.8,
            "aspect_ratio": 2.0,
            "shape_description": "long, wide silhouette",
            "relative_size_percent": 4.0,
            "quality_score": 20.0,
        }
        tracks = {
            21: [
                {"frame_number": 0, "class_id": 2, "class_name": "car", "class_tracking_id": 1,
                 "confidence": 0.9, "x1": 10, "y1": 20, "x2": 70, "y2": 50, "appearance": appearance},
                {"frame_number": 20, "class_id": 2, "class_name": "car", "class_tracking_id": 1,
                 "confidence": 0.8, "x1": 40, "y1": 20, "x2": 100, "y2": 50, "appearance": appearance},
            ],
            22: [
                {"frame_number": 5, "class_id": 0, "class_name": "person", "class_tracking_id": 1,
                 "confidence": 0.85, "x1": 110, "y1": 10, "x2": 130, "y2": 80, "appearance": appearance},
                {"frame_number": 25, "class_id": 0, "class_name": "person", "class_tracking_id": 1,
                 "confidence": 0.8, "x1": 120, "y1": 10, "x2": 140, "y2": 80, "appearance": appearance},
            ],
        }

        profiles = build_object_identity_profiles(tracks, fps=10, frame_width=200, frame_height=100)

        self.assertEqual(len(profiles), 2)
        car = next(profile for profile in profiles if profile["class_name"] == "car")
        person = next(profile for profile in profiles if profile["class_name"] == "person")
        self.assertEqual(car["class_tracking_id"], 1)
        self.assertEqual(person["class_tracking_id"], 1)
        self.assertEqual(car["observation_count"], 2)
        self.assertEqual(car["first_seen_seconds"], 0)
        self.assertEqual(car["last_seen_seconds"], 2)
        self.assertEqual(len(car["path"]), 2)
        self.assertLess(car["path"][0]["x"], car["path"][1]["x"])
        self.assertEqual(car["identification_scope"], "This video only")
        self.assertEqual(car["object_id"], "OBJ-0001")
        self.assertEqual(car["tracklet_count"], 1)

    def test_profiles_use_canonical_object_metadata_for_merged_tracklets(self) -> None:
        appearance = {
            "dominant_color": "red",
            "color_consistency": 0.9,
            "aspect_ratio": 1.8,
            "shape_description": "balanced vehicle silhouette",
            "relative_size_percent": 3.0,
            "quality_score": 24.0,
        }
        tracks = {
            7: [
                {"frame_number": 0, "class_id": 2, "class_name": "car",
                 "class_tracking_id": 1, "confidence": 0.9,
                 "x1": 10, "y1": 10, "x2": 60, "y2": 40, "appearance": appearance},
                {"frame_number": 10, "class_id": 2, "class_name": "car",
                 "class_tracking_id": 1, "confidence": 0.9,
                 "x1": 20, "y1": 10, "x2": 70, "y2": 40, "appearance": appearance},
            ],
        }
        metadata = {
            7: {
                "object_id": "OBJ-0007",
                "tracklet_count": 3,
                "tracklet_ids": [7, 11, 18],
                "identity_confidence": 0.91,
                "identity_method": "vehicle ReID embedding + colour + motion",
            },
        }

        profiles = build_object_identity_profiles(
            tracks,
            fps=10,
            frame_width=200,
            frame_height=100,
            object_metadata=metadata,
        )

        self.assertEqual(profiles[0]["object_id"], "OBJ-0007")
        self.assertEqual(profiles[0]["tracklet_count"], 3)
        self.assertEqual(profiles[0]["tracklet_ids"], [7, 11, 18])
        self.assertEqual(profiles[0]["identity_confidence"], 0.91)


if __name__ == "__main__":
    unittest.main()
