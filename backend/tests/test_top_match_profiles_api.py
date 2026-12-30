"""Regression tests for exposing only top-five target match profiles."""
from __future__ import annotations

import unittest

from app.api.routes.videos import _target_match_profiles


class TargetMatchProfileExposureTests(unittest.TestCase):
    def test_legacy_object_profiles_are_filtered_to_ranked_top_five(self) -> None:
        profiles = [
            {"tracking_id": tracking_id, "object_id": f"OBJ-{tracking_id:04d}"}
            for tracking_id in range(1, 9)
        ]
        summary = {
            "object_profiles": profiles,
            "target_search": {
                "results": [
                    {"tracking_id": 8},
                    {"tracking_id": 7},
                    {"tracking_id": 6},
                    {"tracking_id": 5},
                    {"tracking_id": 4},
                    {"tracking_id": 3},
                ]
            },
        }

        exposed = _target_match_profiles(summary)

        self.assertEqual([profile["tracking_id"] for profile in exposed], [8, 7, 6, 5, 4])
        self.assertLessEqual(len(exposed), 5)

    def test_jobs_without_target_search_do_not_expose_bulk_profiles(self) -> None:
        summary = {
            "object_profiles": [{"tracking_id": 1}, {"tracking_id": 2}],
            "target_search": None,
        }

        self.assertEqual(_target_match_profiles(summary), [])

    def test_missing_or_duplicate_profiles_are_handled_safely(self) -> None:
        summary = {
            "object_profiles": [
                {"tracking_id": 2, "object_id": "OBJ-0002"},
                {"tracking_id": 2, "object_id": "OBJ-0002-duplicate"},
            ],
            "target_search": {
                "results": [{"tracking_id": 2}, {"tracking_id": "invalid"}]
            },
        }

        self.assertEqual(
            _target_match_profiles(summary),
            [{"tracking_id": 2, "object_id": "OBJ-0002-duplicate"}],
        )


if __name__ == "__main__":
    unittest.main()
