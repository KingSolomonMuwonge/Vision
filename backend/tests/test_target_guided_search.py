"""Regression tests for target-guided candidate ranking."""
import unittest

from app.services.annotated_video import MIN_TRACK_OBSERVATIONS
from app.services.video_analysis import (
    _minimum_profile_observations,
    _rank_target_search_results,
    _should_keep_target_detection,
    _target_allowed_classes,
    _top_target_tracking_ids,
)


class TargetGuidedRankingTests(unittest.TestCase):
    def test_ranks_distinct_tracks_by_mean_of_three_strongest_samples(self):
        scores = {
            1: {"scores": [0.60, 0.95, 0.90, 0.20], "best_score": 0.95,
                "best_timestamp_seconds": 4.2, "best_frame_number": 105},
            2: {"scores": [0.80, 0.82], "best_score": 0.82,
                "best_timestamp_seconds": 8.0, "best_frame_number": 200},
            3: {"scores": [0.99], "best_score": 0.99,
                "best_timestamp_seconds": 1.0, "best_frame_number": 25},
        }
        profiles = [
            {"tracking_id": 1, "object_id": "OBJ-0001", "class_name": "person"},
            {"tracking_id": 2, "object_id": "OBJ-0002", "class_name": "person"},
            {"tracking_id": 3, "object_id": "OBJ-0003", "class_name": "person"},
        ]

        result = _rank_target_search_results(scores, profiles, "person")

        self.assertEqual(result["candidate_count"], 3)
        self.assertEqual([item["tracking_id"] for item in result["results"]], [3, 1, 2])
        self.assertAlmostEqual(result["results"][1]["similarity_score"], (0.95 + 0.90 + 0.60) / 3, places=4)
        self.assertEqual(result["results"][1]["best_frame_number"], 105)
        self.assertTrue(result["human_review_required"])

    def test_omits_tracks_without_a_profile_or_valid_samples(self):
        scores = {
            1: {"scores": [], "best_score": -1},
            2: {"scores": [0.7], "best_score": 0.7},
        }
        profiles = [{"tracking_id": 2, "class_name": "car"}]

        result = _rank_target_search_results(scores, profiles, "vehicle")

        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual([item["tracking_id"] for item in result["results"]], [2])

    def test_combines_scores_for_tracklets_merged_into_one_canonical_object(self):
        scores = {
            10: {
                "scores": [0.60, 0.95],
                "best_score": 0.95,
                "best_timestamp_seconds": 4.2,
                "best_frame_number": 105,
            },
            22: {
                "scores": [0.90, 0.85],
                "best_score": 0.90,
                "best_timestamp_seconds": 8.0,
                "best_frame_number": 200,
            },
        }
        profiles = [
            {"tracking_id": 10, "object_id": "OBJ-0001", "class_name": "car"},
        ]

        result = _rank_target_search_results(
            scores,
            profiles,
            "vehicle",
            track_id_map={10: 10, 22: 10},
        )

        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(len(result["results"]), 1)
        match = result["results"][0]
        self.assertEqual(match["tracking_id"], 10)
        self.assertEqual(match["sample_count"], 4)
        self.assertAlmostEqual(match["similarity_score"], (0.95 + 0.90 + 0.85) / 3, places=4)
        self.assertEqual(match["best_timestamp_seconds"], 4.2)
        self.assertEqual(match["best_frame_number"], 105)

    def test_target_search_accepts_a_single_clear_appearance(self):
        self.assertEqual(_minimum_profile_observations(True), 1)
        self.assertEqual(
            _minimum_profile_observations(False),
            MIN_TRACK_OBSERVATIONS,
        )

    def test_only_top_five_canonical_candidates_are_selected_for_thumbnails(self):
        scores = {
            1: {"scores": [0.60, 0.70, 0.80], "best_score": 0.80},
            2: {"scores": [0.90, 0.92], "best_score": 0.92},
            3: {"scores": [0.60, 0.95], "best_score": 0.95},
            4: {"scores": [0.30], "best_score": 0.30},
            5: {"scores": [0.88], "best_score": 0.88},
            6: {"scores": [0.86], "best_score": 0.86},
            7: {"scores": [0.65], "best_score": 0.65},
            70: {"scores": [0.94], "best_score": 0.94},
        }

        selected = _top_target_tracking_ids(
            scores,
            track_id_map={70: 2},
            limit=5,
        )

        self.assertEqual(selected, {1, 2, 3, 5, 6})

    def test_target_search_persists_only_requested_classes(self):
        person_classes = _target_allowed_classes("person")
        vehicle_classes = _target_allowed_classes("vehicle")

        self.assertTrue(_should_keep_target_detection("person", True, person_classes))
        self.assertFalse(_should_keep_target_detection("car", True, person_classes))
        self.assertTrue(_should_keep_target_detection("car", True, vehicle_classes))
        self.assertTrue(_should_keep_target_detection("bus", True, vehicle_classes))
        self.assertTrue(_should_keep_target_detection("truck", True, vehicle_classes))
        self.assertTrue(_should_keep_target_detection("car", False, set()))

    def test_target_type_selects_only_its_supported_detector_classes(self):
        self.assertEqual(_target_allowed_classes("person"), {"person"})
        self.assertEqual(_target_allowed_classes("PERSON"), {"person"})
        self.assertEqual(_target_allowed_classes("vehicle"), {"car", "bus", "truck"})
        self.assertEqual(_target_allowed_classes("unknown"), set())

    def test_returns_no_more_than_five_distinct_tracks(self):
        scores = {
            tracking_id: {
                "scores": [tracking_id / 10, tracking_id / 10],
                "best_score": tracking_id / 10,
                "best_timestamp_seconds": float(tracking_id),
                "best_frame_number": tracking_id * 25,
            }
            for tracking_id in range(1, 8)
        }
        profiles = [
            {"tracking_id": tracking_id, "class_name": "car"}
            for tracking_id in range(1, 8)
        ]

        result = _rank_target_search_results(scores, profiles, "vehicle")

        self.assertEqual(result["candidate_count"], 7)
        self.assertEqual(len(result["results"]), 5)
        self.assertEqual([item["tracking_id"] for item in result["results"]], [7, 6, 5, 4, 3])


if __name__ == "__main__":
    unittest.main()
