from __future__ import annotations

import unittest

from app.services.annotated_video import interpolate_track_boxes


def observation(frame: int, x1: float, x2: float) -> dict:
    return {
        "frame_number": frame,
        "class_name": "car",
        "confidence": 0.8,
        "x1": x1,
        "y1": 10.0,
        "x2": x2,
        "y2": 50.0,
    }


class AnnotatedVideoInterpolationTests(unittest.TestCase):
    def test_box_moves_smoothly_between_sampled_frames(self) -> None:
        history = {7: [observation(0, 0, 20), observation(10, 100, 120)]}
        boxes = interpolate_track_boxes(history, 5)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["tracking_id"], 7)
        self.assertAlmostEqual(boxes[0]["x1"], 50.0)
        self.assertAlmostEqual(boxes[0]["x2"], 70.0)

    def test_track_is_not_drawn_before_first_or_after_last_observation(self) -> None:
        history = {3: [observation(10, 20, 40), observation(20, 40, 60)]}
        self.assertEqual(interpolate_track_boxes(history, 9), [])
        self.assertEqual(interpolate_track_boxes(history, 21), [])

    def test_multiple_tracks_are_interpolated_independently(self) -> None:
        history = {
            1: [observation(0, 0, 20), observation(10, 100, 120)],
            2: [observation(0, 200, 220), observation(10, 100, 120)],
        }
        boxes = interpolate_track_boxes(history, 5)
        self.assertEqual({item["tracking_id"] for item in boxes}, {1, 2})
        positions = {item["tracking_id"]: item["x1"] for item in boxes}
        self.assertAlmostEqual(positions[1], 50.0)
        self.assertAlmostEqual(positions[2], 150.0)

    def test_single_observation_is_drawn_only_on_its_source_frame(self) -> None:
        history = {9: [observation(6, 20, 40)]}
        self.assertEqual(interpolate_track_boxes(history, 5), [])
        box = interpolate_track_boxes(history, 6)
        self.assertEqual(len(box), 1)
        self.assertEqual(box[0]["tracking_id"], 9)


if __name__ == "__main__":
    unittest.main()
