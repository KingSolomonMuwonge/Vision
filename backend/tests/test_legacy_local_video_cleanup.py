"""Regression tests for deleting explicitly selected legacy local video uploads."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.services import database


class LegacyLocalVideoCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.old_data_dir = database.DATA_DIR
        self.old_db_path = database.DB_PATH
        self.data_dir = Path(self.temp.name) / "data"
        self.upload_dir = self.data_dir / "uploads"
        self.analysis_dir = self.data_dir / "analysis"
        self.upload_dir.mkdir(parents=True)
        self.analysis_dir.mkdir(parents=True)
        database.DATA_DIR = self.data_dir
        database.DB_PATH = self.data_dir / "vision.db"
        database.init_db()

    def tearDown(self) -> None:
        database.DATA_DIR = self.old_data_dir
        database.DB_PATH = self.old_db_path
        self.temp.cleanup()

    def _insert_video(self, video_id: str, storage_path: str, status: str = "completed") -> None:
        with database.get_connection() as connection:
            connection.execute(
                """INSERT INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES (?, 'clip.mp4', ?, 'video/mp4', 1024,
                           '2026-12-27T05:00:00+00:00')""",
                (video_id, storage_path),
            )
            connection.execute(
                """INSERT INTO analysis_jobs
                   (id, video_id, status, created_at, summary_json)
                   VALUES (?, ?, ?, '2026-12-27T05:01:00+00:00', ?)""",
                (
                    f"job-{video_id}",
                    video_id,
                    status,
                    json.dumps({"target_search": {
                        "reference_path": str(
                            self.analysis_dir / "target-references" / f"{video_id}.jpg"
                        )
                    }}),
                ),
            )

    def test_deletes_local_source_and_its_analysis_artifacts_but_keeps_appwrite_video(self) -> None:
        local_video = self.upload_dir / "local-video.mp4"
        local_video.write_bytes(b"local-video-data")
        job_dir = self.analysis_dir / "job-local-video"
        job_dir.mkdir(parents=True)
        (job_dir / "preview.jpg").write_bytes(b"preview")
        target_dir = self.analysis_dir / "target-references"
        target_dir.mkdir(parents=True)
        target_reference = target_dir / "local-video.jpg"
        target_reference.write_bytes(b"reference")

        self._insert_video("local-video", str(local_video))
        self._insert_video("appwrite-video", "appwrite://remote-file")

        result = database.cleanup_legacy_local_videos(
            ["local-video", "appwrite-video"],
            upload_dir=self.upload_dir,
        )

        self.assertEqual([item["video_id"] for item in result["deleted"]], ["local-video"])
        self.assertEqual(result["skipped"][0]["video_id"], "appwrite-video")
        self.assertGreaterEqual(result["bytes_freed"], len(b"local-video-data"))
        self.assertFalse(local_video.exists())
        self.assertFalse(job_dir.exists())
        self.assertFalse(target_reference.exists())

        with database.get_connection() as connection:
            local_row = connection.execute(
                "SELECT id FROM videos WHERE id = 'local-video'"
            ).fetchone()
            remote_row = connection.execute(
                "SELECT id FROM videos WHERE id = 'appwrite-video'"
            ).fetchone()
            local_job = connection.execute(
                "SELECT id FROM analysis_jobs WHERE id = 'job-local-video'"
            ).fetchone()
        self.assertIsNone(local_row)
        self.assertIsNotNone(remote_row)
        self.assertIsNone(local_job)

    def test_does_not_delete_local_video_with_an_active_job(self) -> None:
        local_video = self.upload_dir / "active-video.mp4"
        local_video.write_bytes(b"still-processing")
        self._insert_video("active-video", str(local_video), status="processing")

        result = database.cleanup_legacy_local_videos(
            ["active-video"],
            upload_dir=self.upload_dir,
        )

        self.assertEqual(result["deleted"], [])
        self.assertEqual(result["skipped"][0]["reason"], "video has an active analysis job")
        self.assertTrue(local_video.is_file())

    def test_refuses_to_remove_a_local_path_outside_the_upload_directory(self) -> None:
        outside_video = self.data_dir / "important.mp4"
        outside_video.write_bytes(b"keep-me")
        self._insert_video("outside-video", str(outside_video))

        result = database.cleanup_legacy_local_videos(
            ["outside-video"],
            upload_dir=self.upload_dir,
        )

        self.assertEqual(result["deleted"], [])
        self.assertIn("outside", result["skipped"][0]["reason"])
        self.assertTrue(outside_video.is_file())


if __name__ == "__main__":
    unittest.main()
