"""Regression tests for target-guided candidate ranking."""
import unittest

from app.services.video_analysis import _rank_target_search_results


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
        self.assertAlmostEqual(result["results"][0]["similarity_score"], (0.95 + 0.90 + 0.60) / 3, places=4)
        self.assertEqual(result["results"][0]["best_frame_number"], 105)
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
