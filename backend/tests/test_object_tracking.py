from __future__ import annotations

import unittest

import numpy as np

from app.services.object_tracking import ByteTrack


def detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int = 0,
    confidence: float = 0.9,
    class_name: str | None = None,
) -> dict:
    default_name = {0: "person", 2: "car", 5: "bus", 7: "truck"}.get(class_id, "object")
    return {
        "class_id": class_id,
        "class_name": class_name or default_name,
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

    def test_moderate_perspective_scale_change_keeps_vehicle_track(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(30, 30, 80, 60, class_id=2)])
        second = tracker.update([detection(20, 20, 110, 70, class_id=2)])
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)

    def test_background_camera_pan_is_removed_before_motion_matching(self) -> None:
        tracker = ByteTrack()
        first = tracker.update([detection(0, 0, 20, 20, class_id=2)])
        camera_pan = np.asarray([[1.0, 0.0, 100.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        second = tracker.update(
            [detection(100, 0, 120, 20, class_id=2)],
            delta_seconds=0.25,
            camera_motion=camera_pan,
        )
        self.assertEqual(first[0]["tracking_id"], second[0]["tracking_id"])
        self.assertEqual(tracker.tracked_entity_count, 1)

    def test_bus_truck_class_prediction_flip_keeps_one_motion_track(self) -> None:
        tracker = ByteTrack()
        bus = tracker.update([detection(40, 20, 140, 70, class_id=5, class_name="bus")])
        truck = tracker.update([detection(42, 20, 142, 70, class_id=7, class_name="truck")])
        self.assertEqual(bus[0]["tracking_id"], truck[0]["tracking_id"])
        self.assertEqual(truck[0]["class_id"], 7)
        self.assertEqual(tracker.tracked_entity_count, 1)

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
