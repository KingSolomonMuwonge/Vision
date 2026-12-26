from __future__ import annotations

import unittest

from app.services.object_tracking import IoUTracker


def detection(x1: float, y1: float, x2: float, y2: float, class_id: int = 0) -> dict:
    return {
        "class_id": class_id,
        "class_name": "person" if class_id == 0 else "car",
        "confidence": 0.9,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


class IoUTrackerTests(unittest.TestCase):
    def test_same_object_keeps_id_when_box_moves_with_overlap(self) -> None:
        tracker = IoUTracker()
        first = tracker.update([detection(10, 10, 50, 80)])
        second = tracker.update([detection(15, 12, 55, 82)])
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)

    def test_different_classes_do_not_share_track(self) -> None:
        tracker = IoUTracker()
        first = tracker.update([detection(10, 10, 50, 80, class_id=0)])
        second = tracker.update([detection(10, 10, 50, 80, class_id=2)])
        self.assertNotEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 2)

    def test_short_occlusion_can_recover_existing_id(self) -> None:
        tracker = IoUTracker(max_missed_frames=2)
        first = tracker.update([detection(10, 10, 50, 80)])
        tracker.update([])
        recovered = tracker.update([detection(12, 10, 52, 80)])
        self.assertEqual(first[0]["tracking_id"], recovered[0]["tracking_id"])

    def test_expired_track_gets_new_id(self) -> None:
        tracker = IoUTracker(max_missed_frames=1)
        first = tracker.update([detection(10, 10, 50, 80)])
        tracker.update([])
        tracker.update([])
        replacement = tracker.update([detection(10, 10, 50, 80)])
        self.assertNotEqual(first[0]["tracking_id"], replacement[0]["tracking_id"])


if __name__ == "__main__":
    unittest.main()
