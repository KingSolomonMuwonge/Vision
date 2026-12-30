"""Regression tests for exposing only top-five target match profiles."""
from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from app.api.routes.videos import (
    _expose_target_match_clip_urls,
    _target_match_clip_storage_path,
    _target_match_profiles,
)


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

    def test_only_top_five_clip_urls_are_exposed_and_storage_paths_are_hidden(self) -> None:
        summary = {
            "target_search": {
                "results": [
                    {"tracking_id": tracking_id, "clip_storage_path": f"appwrite://clip-{tracking_id}"}
                    for tracking_id in range(1, 8)
                ]
            }
        }

        exposed = _expose_target_match_clip_urls("job-1", summary)
        results = exposed["target_search"]["results"]

        self.assertEqual(
            [item.get("match_clip_url") for item in results[:5]],
            [f"/api/v1/videos/jobs/job-1/matches/{tracking_id}/clip" for tracking_id in range(1, 6)],
        )
        self.assertTrue(all("clip_storage_path" not in item for item in results))
        self.assertTrue(all("match_clip_url" not in item for item in results[5:]))

    @patch("app.api.routes.videos.get_connection")
    def test_clip_storage_path_is_available_only_for_ranked_top_five(self, get_connection) -> None:
        connection = MagicMock()
        get_connection.return_value.__enter__.return_value = connection
        connection.execute.return_value.fetchone.return_value = {
            "summary_json": json.dumps({
                "target_search": {
                    "results": [
                        {"tracking_id": tracking_id, "clip_storage_path": f"appwrite://clip-{tracking_id}"}
                        for tracking_id in range(1, 8)
                    ]
                }
            })
        }

        self.assertEqual(
            _target_match_clip_storage_path("job-1", 3),
            "appwrite://clip-3",
        )
        with self.assertRaises(HTTPException) as raised:
            _target_match_clip_storage_path("job-1", 7)
        self.assertEqual(raised.exception.status_code, 404)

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
