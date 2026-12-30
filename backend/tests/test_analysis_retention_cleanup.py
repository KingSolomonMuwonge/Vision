"""Regression tests for automatic cleanup of expired analysis jobs."""
from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.services import database


class ExpiredAnalysisJobCleanupTests(unittest.TestCase):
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
        self.now = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
        self.source = self.upload_dir / "source.mp4"
        self.source.write_bytes(b"keep-source-video")

    def tearDown(self) -> None:
        database.DATA_DIR = self.old_data_dir
        database.DB_PATH = self.old_db_path
        self.temp.cleanup()

    def _insert_job(
        self,
        job_id: str,
        *,
        status: str = "completed",
        age_days: int = 45,
        preview_path: str | None = None,
        annotated_video_path: str | None = None,
        summary_json: str | None = None,
    ) -> None:
        with database.get_connection() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES ('source-video', 'source.mp4', ?, 'video/mp4', 17, ?)""",
                (str(self.source), (self.now - timedelta(days=age_days)).isoformat()),
            )
            connection.execute(
                """INSERT INTO analysis_jobs
                   (id, video_id, status, created_at, preview_path,
                    annotated_video_path, summary_json)
                   VALUES (?, 'source-video', ?, ?, ?, ?, ?)""",
                (
                    job_id,
                    status,
                    (self.now - timedelta(days=age_days)).isoformat(),
                    preview_path,
                    annotated_video_path,
                    summary_json,
                ),
            )

    def test_expired_local_job_removes_thumbnails_preview_and_annotated_file_only(self) -> None:
        job_dir = self.analysis_dir / "old-local-job"
        objects_dir = job_dir / "objects"
        objects_dir.mkdir(parents=True)
        thumbnail = objects_dir / "1.jpg"
        preview = job_dir / "preview.jpg"
        annotated = job_dir / "annotated.mp4"
        thumbnail.write_bytes(b"thumbnail")
        preview.write_bytes(b"preview")
        annotated.write_bytes(b"annotated-output")
        self._insert_job(
            "old-local-job",
            preview_path=str(preview),
            annotated_video_path=str(annotated),
        )

        result = database.cleanup_expired_analysis_jobs(
            retention_days=30,
            now=self.now,
        )

        self.assertEqual([item["job_id"] for item in result["deleted"]], ["old-local-job"])
        self.assertGreaterEqual(result["bytes_freed"], len(b"thumbnailpreviewannotated-output"))
        self.assertFalse(job_dir.exists())
        self.assertTrue(self.source.is_file())
        with database.get_connection() as connection:
            self.assertIsNotNone(connection.execute(
                "SELECT id FROM videos WHERE id = 'source-video'"
            ).fetchone())
            self.assertIsNone(connection.execute(
                "SELECT id FROM analysis_jobs WHERE id = 'old-local-job'"
            ).fetchone())

    def test_expired_appwrite_output_is_removed_before_job_record(self) -> None:
        job_dir = self.analysis_dir / "old-cloud-job"
        job_dir.mkdir(parents=True)
        (job_dir / "preview.jpg").write_bytes(b"preview")
        deleted_assets: list[str] = []
        self._insert_job(
            "old-cloud-job",
            preview_path=str(job_dir / "preview.jpg"),
            annotated_video_path="appwrite://annotated-file-id",
        )

        result = database.cleanup_expired_analysis_jobs(
            retention_days=30,
            now=self.now,
            remote_asset_deleter=deleted_assets.append,
        )

        self.assertEqual(deleted_assets, ["annotated-file-id"])
        self.assertEqual(result["remote_assets_deleted"], 1)
        self.assertEqual([item["job_id"] for item in result["deleted"]], ["old-cloud-job"])
        self.assertFalse(job_dir.exists())
        self.assertTrue(self.source.is_file())

    def test_recent_and_active_jobs_are_preserved(self) -> None:
        recent_dir = self.analysis_dir / "recent-job"
        active_dir = self.analysis_dir / "active-job"
        recent_dir.mkdir()
        active_dir.mkdir()
        recent_preview = recent_dir / "preview.jpg"
        active_preview = active_dir / "preview.jpg"
        recent_preview.write_bytes(b"recent")
        active_preview.write_bytes(b"active")
        self._insert_job("recent-job", age_days=5, preview_path=str(recent_preview))
        self._insert_job("active-job", status="processing", preview_path=str(active_preview))

        result = database.cleanup_expired_analysis_jobs(
            retention_days=30,
            now=self.now,
        )

        self.assertEqual(result["deleted"], [])
        self.assertTrue(recent_dir.is_dir())
        self.assertTrue(active_dir.is_dir())
        with database.get_connection() as connection:
            self.assertIsNotNone(connection.execute(
                "SELECT id FROM analysis_jobs WHERE id = 'recent-job'"
            ).fetchone())
            self.assertIsNotNone(connection.execute(
                "SELECT id FROM analysis_jobs WHERE id = 'active-job'"
            ).fetchone())


if __name__ == "__main__":
    unittest.main()
