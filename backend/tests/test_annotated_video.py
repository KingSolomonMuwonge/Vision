from __future__ import annotations

import unittest

from app.services.annotated_video import (
    filter_renderable_tracks,
    interpolate_track_boxes,
    match_clip_frame_range,
)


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
    def test_match_clip_is_eight_seconds_and_centred_on_best_appearance(self) -> None:
        self.assertEqual(match_clip_frame_range(250, 25.0, 1000, 8.0), (150, 350))

    def test_match_clip_is_bounded_at_video_start_and_end(self) -> None:
        self.assertEqual(match_clip_frame_range(10, 25.0, 1000, 8.0), (0, 200))
        self.assertEqual(match_clip_frame_range(995, 25.0, 1000, 8.0), (800, 1000))

    def test_short_source_uses_its_available_frames(self) -> None:
        self.assertEqual(match_clip_frame_range(15, 25.0, 50, 8.0), (0, 50))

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


    def test_render_filter_removes_low_confidence_and_one_off_tracks(self) -> None:
        history = {
            1: [observation(0, 0, 20) | {"confidence": 0.42}, observation(10, 20, 40) | {"confidence": 0.36}],
            2: [observation(0, 10, 30) | {"confidence": 0.8}],
            3: [observation(0, 20, 40) | {"confidence": 0.7}, observation(10, 30, 50) | {"confidence": 0.9}],
        }
        filtered = filter_renderable_tracks(history, confidence_threshold=0.45, minimum_observations=2)
        self.assertEqual(set(filtered), {3})
        self.assertEqual(len(filtered[3]), 2)


    def test_confirmed_track_keeps_matched_low_confidence_observations(self) -> None:
        history = {
            8: [
                observation(0, 0, 20) | {"confidence": 0.72},
                observation(5, 10, 30) | {"confidence": 0.18},
                observation(10, 20, 40) | {"confidence": 0.22},
            ],
        }
        filtered = filter_renderable_tracks(
            history,
            confidence_threshold=0.35,
            minimum_observations=2,
            minimum_visible_confidence=0.10,
        )
        self.assertEqual(set(filtered), {8})
        self.assertEqual([item["confidence"] for item in filtered[8]], [0.72, 0.18, 0.22])


    def test_prediction_alone_does_not_confirm_a_one_hit_track(self) -> None:
        history = {
            11: [
                observation(0, 0, 20) | {"confidence": 0.85},
                observation(5, 10, 30) | {"confidence": 0.65, "predicted": True},
            ],
        }
        filtered = filter_renderable_tracks(history, confidence_threshold=0.35, minimum_observations=2)
        self.assertEqual(filtered, {})


    def test_predicted_estimate_boxes_are_excluded_from_renderable_tracks(self) -> None:
        history = {
            12: [
                observation(0, 0, 20) | {"confidence": 0.80},
                observation(5, 5, 25) | {"confidence": 0.60, "predicted": True},
                observation(10, 10, 30) | {"confidence": 0.65},
            ],
        }
        filtered = filter_renderable_tracks(
            history,
            confidence_threshold=0.35,
            minimum_observations=2,
            minimum_visible_confidence=0.10,
        )
        self.assertEqual(set(filtered), {12})
        self.assertEqual([item["frame_number"] for item in filtered[12]], [0, 10])
        self.assertTrue(all(not item.get("predicted") for item in filtered[12]))

    def test_track_numbers_restart_at_one_for_each_class(self) -> None:
        history = {
            10: [observation(0, 0, 20) | {"class_id": 16, "class_name": "dog"},
                 observation(10, 10, 30) | {"class_id": 16, "class_name": "dog"}],
            11: [observation(1, 40, 60) | {"class_id": 16, "class_name": "dog"},
                 observation(11, 50, 70) | {"class_id": 16, "class_name": "dog"}],
            12: [observation(2, 80, 100) | {"class_id": 2, "class_name": "car"},
                 observation(12, 90, 110) | {"class_id": 2, "class_name": "car"}],
            13: [observation(3, 120, 140) | {"class_id": 0, "class_name": "person"},
                 observation(13, 130, 150) | {"class_id": 0, "class_name": "person"}],
            14: [observation(4, 160, 180) | {"class_id": 2, "class_name": "car"},
                 observation(14, 170, 190) | {"class_id": 2, "class_name": "car"}],
        }
        filtered = filter_renderable_tracks(history, confidence_threshold=0.35, minimum_observations=2)
        labels = {track_id: items[0]["class_tracking_id"] for track_id, items in filtered.items()}
        self.assertEqual(labels, {10: 1, 11: 2, 12: 1, 13: 1, 14: 2})

    def test_long_gap_is_not_interpolated(self) -> None:
        history = {4: [observation(0, 0, 20), observation(100, 100, 120)]}
        self.assertEqual(interpolate_track_boxes(history, 50, max_gap_frames=30), [])
        self.assertEqual(interpolate_track_boxes(history, 0, max_gap_frames=30)[0]["tracking_id"], 4)

    def test_single_observation_is_drawn_only_on_its_source_frame(self) -> None:
        history = {9: [observation(6, 20, 40)]}
        self.assertEqual(interpolate_track_boxes(history, 5), [])
        box = interpolate_track_boxes(history, 6)
        self.assertEqual(len(box), 1)
        self.assertEqual(box[0]["tracking_id"], 9)


if __name__ == "__main__":
    unittest.main()
