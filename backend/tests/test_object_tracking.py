from __future__ import annotations

import unittest

from app.services.object_tracking import ByteTrack


def detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int = 0,
    confidence: float = 0.9,
) -> dict:
    return {
        "class_id": class_id,
        "class_name": "person" if class_id == 0 else "car",
        "confidence": confidence,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


class ByteTrackTests(unittest.TestCase):
    def test_track_id_survives_moving_object(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(10, 10, 50, 80)], delta_seconds=0.5)
        second = tracker.update([detection(16, 12, 56, 82)], delta_seconds=0.5)
        third = tracker.update([detection(24, 14, 64, 84)], delta_seconds=0.5)
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(first[0]["tracking_id"], third[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)

    def test_low_confidence_detection_recovers_existing_track(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(10, 10, 50, 80, confidence=0.9)])
        recovered = tracker.update([detection(12, 10, 52, 80, confidence=0.2)])
        self.assertEqual(first[0]["tracking_id"], recovered[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)


    def test_confidence_qualified_detections_keep_a_single_track(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(10, 10, 50, 80, class_id=2, confidence=0.92)])
        second = tracker.update([detection(16, 10, 56, 80, class_id=2, confidence=0.48)])
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)

    def test_duplicate_overlapping_vehicle_hypotheses_do_not_create_two_visible_tracks(self) -> None:
        tracker = ByteTrack()
        detections = [
            detection(100, 100, 200, 180, class_id=2, confidence=0.94),
            detection(102, 101, 201, 181, class_id=7, confidence=0.76),
        ]
        visible = tracker.update(detections)
        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0]["class_name"], "car")
        self.assertEqual(tracker.tracked_entity_count, 1)

    def test_weak_misclassification_keeps_established_vehicle_class(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([
            detection(10, 10, 50, 80, class_id=2, confidence=0.90)
        ])
        weak = detection(13, 10, 53, 80, class_id=0, confidence=0.12)
        second = tracker.update([weak], delta_seconds=0.25)
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(second[0]["class_id"], 2)
        self.assertEqual(second[0]["class_name"], "car")

    def test_low_confidence_detection_does_not_start_new_track(self) -> None:
        tracker = ByteTrack()
        self.assertEqual(tracker.update([detection(10, 10, 50, 80, confidence=0.2)]), [])
        self.assertEqual(tracker.tracked_entity_count, 0)
        created = tracker.update([detection(10, 10, 50, 80, confidence=0.9)])
        self.assertEqual(created[0]["tracking_id"], 1)

    def test_different_classes_do_not_share_track(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(10, 10, 50, 80, class_id=0)])
        second = tracker.update([detection(10, 10, 50, 80, class_id=2)])
        self.assertNotEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 2)

    def test_two_moving_objects_keep_separate_ids(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([
            detection(0, 10, 30, 40),
            detection(100, 10, 130, 40),
        ])
        second = tracker.update([
            detection(12, 10, 42, 40),
            detection(112, 10, 142, 40),
        ])
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(first[1]["tracking_id"], second[1]["tracking_id"])
        self.assertNotEqual(second[0]["tracking_id"], second[1]["tracking_id"])

    def test_short_occlusion_can_recover_existing_id(self) -> None:
        tracker = ByteTrack(max_missed_seconds=1.0)
        first = tracker.update([detection(10, 10, 50, 80)])
        tracker.update([], delta_seconds=0.5)
        recovered = tracker.update([detection(12, 10, 52, 80)], delta_seconds=0.5)
        self.assertEqual(first[0]["tracking_id"], recovered[0]["tracking_id"])


    def test_fast_vehicle_motion_keeps_identity_without_box_overlap(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(10, 10, 30, 30)], delta_seconds=0.25)
        second = tracker.update([detection(40, 10, 60, 30)], delta_seconds=0.25)
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)

    def test_large_size_jump_does_not_hijack_existing_vehicle_track(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(10, 10, 30, 30)])
        second = tracker.update([detection(10, 10, 110, 110)])
        self.assertNotEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 2)

    def test_vehicle_reappearing_after_a_missed_sample_keeps_identity(self) -> None:
        tracker = ByteTrack(max_missed_seconds=3.0)
        first = tracker.update([detection(10, 10, 30, 30)], delta_seconds=0.25)
        tracker.update([], delta_seconds=0.25)
        recovered = tracker.update([detection(40, 10, 60, 30)], delta_seconds=0.25)
        self.assertEqual(first[0]["tracking_id"], recovered[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)


    def test_distant_entering_car_does_not_take_over_lost_identity(self) -> None:
        tracker = ByteTrack(max_missed_seconds=3.0)
        first = tracker.update([detection(10, 10, 30, 30)], delta_seconds=0.25)
        tracker.update([], delta_seconds=0.25)
        tracker.update([], delta_seconds=0.25)
        new_car = tracker.update([detection(210, 10, 230, 30)], delta_seconds=0.25)
        self.assertNotEqual(first[0]["tracking_id"], new_car[0]["tracking_id"])


    def test_brief_miss_returns_estimated_box_then_expires(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(10, 10, 50, 80)], delta_seconds=0.25)
        tracker.update([], delta_seconds=0.25)
        predicted = tracker.predicted_observations()
        self.assertEqual(len(predicted), 1)
        self.assertEqual(predicted[0]["tracking_id"], first[0]["tracking_id"])
        self.assertTrue(predicted[0]["predicted"])
        tracker.update([], delta_seconds=0.75)
        self.assertEqual(tracker.predicted_observations(), [])

    def test_expired_track_gets_new_id(self) -> None:
        tracker = ByteTrack(max_missed_seconds=0.5)
        first = tracker.update([detection(10, 10, 50, 80)])
        tracker.update([], delta_seconds=0.4)
        tracker.update([], delta_seconds=0.4)
        replacement = tracker.update([detection(10, 10, 50, 80)])
        self.assertNotEqual(first[0]["tracking_id"], replacement[0]["tracking_id"])


if __name__ == "__main__":
    unittest.main()
