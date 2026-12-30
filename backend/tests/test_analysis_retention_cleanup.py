"""Regression tests for automatic cleanup of expired analysis jobs."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.services import appwrite_storage, database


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
        completed_days_ago: int | None = None,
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
                    annotated_video_path, summary_json, completed_at)
                   VALUES (?, 'source-video', ?, ?, ?, ?, ?, ?)""",
                (
                    job_id,
                    status,
                    (self.now - timedelta(days=age_days)).isoformat(),
                    preview_path,
                    annotated_video_path,
                    summary_json,
                    (
                        (self.now - timedelta(days=completed_days_ago)).isoformat()
                        if completed_days_ago is not None else None
                    ),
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
        target_dir = self.analysis_dir / "target-references"
        target_dir.mkdir()
        target_reference = target_dir / "old-local-job.jpg"
        target_reference.write_bytes(b"target-reference")
        self._insert_job(
            "old-local-job",
            preview_path=str(preview),
            annotated_video_path=str(annotated),
            summary_json=json.dumps({"target_search": {"reference_path": str(target_reference)}}),
        )

        result = database.cleanup_expired_analysis_jobs(
            retention_days=30,
            now=self.now,
        )

        self.assertEqual([item["job_id"] for item in result["deleted"]], ["old-local-job"])
        self.assertGreaterEqual(result["bytes_freed"], len(b"thumbnailpreviewannotated-output"))
        self.assertFalse(job_dir.exists())
        self.assertFalse(target_reference.exists())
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

    def test_remote_deletion_failure_keeps_job_record_for_retry(self) -> None:
        self._insert_job(
            "retryable-cloud-job",
            annotated_video_path="appwrite://unavailable-file",
        )

        def fail_remote_delete(_: str) -> None:
            raise RuntimeError("Appwrite is temporarily unavailable")

        result = database.cleanup_expired_analysis_jobs(
            retention_days=30,
            now=self.now,
            remote_asset_deleter=fail_remote_delete,
        )

        self.assertEqual(result["deleted"], [])
        self.assertEqual(result["skipped"][0]["job_id"], "retryable-cloud-job")
        with database.get_connection() as connection:
            self.assertIsNotNone(connection.execute(
                "SELECT id FROM analysis_jobs WHERE id = 'retryable-cloud-job'"
            ).fetchone())

    def test_appwrite_media_deletion_removes_file_and_metadata_row(self) -> None:
        storage = MagicMock()
        tables = MagicMock()
        tables.list_rows.return_value = {"rows": [{"$id": "metadata-row"}]}

        with (
            patch.object(appwrite_storage, "_services", return_value=(storage, tables)),
            patch.object(appwrite_storage, "BUCKET_ID", "vision-assets"),
            patch.object(appwrite_storage, "DATABASE_ID", "vision-db"),
            patch.object(appwrite_storage, "TABLE_ID", "media_assets"),
        ):
            appwrite_storage.delete_media_asset("annotated-file")

        storage.delete_file.assert_called_once_with(
            bucket_id="vision-assets",
            file_id="annotated-file",
        )
        tables.list_rows.assert_called_once()
        tables.delete_row.assert_called_once_with(
            database_id="vision-db",
            table_id="media_assets",
            row_id="metadata-row",
        )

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
        self._insert_job(
            "recently-completed-job",
            age_days=90,
            completed_days_ago=2,
        )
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
            self.assertIsNotNone(connection.execute(
                "SELECT id FROM analysis_jobs WHERE id = 'recently-completed-job'"
            ).fetchone())


if __name__ == "__main__":
    unittest.main()
