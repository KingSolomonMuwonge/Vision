"""Regression tests for conservative tracker-fragment reconciliation."""
import unittest

from app.services.track_reconciliation import reconcile_track_fragments


def observation(frame: int, x1: float, colour: str = "blue", confidence: float = 0.8) -> dict:
    return {
        "frame_number": frame,
        "class_id": 2,
        "class_name": "car",
        "confidence": confidence,
        "x1": x1,
        "y1": 10.0,
        "x2": x1 + 50.0,
        "y2": 40.0,
        "appearance": {
            "dominant_color": colour,
            "color_consistency": 0.8,
        },
    }


class TrackReconciliationTests(unittest.TestCase):
    def test_short_continuous_fragment_is_merged_into_earliest_track(self) -> None:
        history = {
            10: [observation(0, 20), observation(8, 24)],
            11: [observation(16, 28), observation(24, 32)],
        }
        merged, mapping, count = reconcile_track_fragments(history, fps=30)

        self.assertEqual(count, 1)
        self.assertEqual(set(merged), {10})
        self.assertEqual(mapping, {10: 10, 11: 10})
        self.assertEqual([item["frame_number"] for item in merged[10]], [0, 8, 16, 24])

    def test_far_apart_objects_are_not_merged(self) -> None:
        history = {
            10: [observation(0, 20), observation(8, 24)],
            11: [observation(16, 320), observation(24, 324)],
        }
        merged, mapping, count = reconcile_track_fragments(history, fps=30)

        self.assertEqual(count, 0)
        self.assertEqual(set(merged), {10, 11})
        self.assertEqual(mapping, {10: 10, 11: 11})

    def test_different_reliable_colours_are_not_merged(self) -> None:
        history = {
            10: [observation(0, 20, "blue"), observation(8, 24, "blue")],
            11: [observation(16, 28, "red"), observation(24, 32, "red")],
        }
        merged, _, count = reconcile_track_fragments(history, fps=30)

        self.assertEqual(count, 0)
        self.assertEqual(set(merged), {10, 11})

    def test_simultaneous_same_class_detections_are_never_merged(self) -> None:
        history = {
            10: [observation(0, 20), observation(8, 24)],
            11: [observation(0, 22), observation(8, 26)],
        }
        merged, _, count = reconcile_track_fragments(history, fps=30)

        self.assertEqual(count, 0)
        self.assertEqual(set(merged), {10, 11})

    def test_alternating_ids_with_repeatedly_overlapping_boxes_are_merged(self) -> None:
        history = {
            10: [observation(0, 20), observation(4, 22), observation(8, 24)],
            11: [observation(2, 21), observation(6, 23), observation(10, 25)],
        }
        merged, mapping, count = reconcile_track_fragments(history, fps=4)

        self.assertEqual(count, 1)
        self.assertEqual(set(merged), {10})
        self.assertEqual(mapping[11], 10)
        self.assertEqual(len(merged[10]), 6)


if __name__ == "__main__":
    unittest.main()
