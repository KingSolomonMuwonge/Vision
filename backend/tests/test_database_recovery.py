from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.services import database


class DatabaseRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.old_data_dir = database.DATA_DIR
        self.old_db_path = database.DB_PATH
        database.DATA_DIR = Path(self.temp.name)
        database.DB_PATH = database.DATA_DIR / "vision.db"
        database.init_db()

    def tearDown(self) -> None:
        database.DATA_DIR = self.old_data_dir
        database.DB_PATH = self.old_db_path
        self.temp.cleanup()

    def test_recovery_requeues_processing_and_queued_jobs_and_marks_legacy_failed(self) -> None:
        preview = database.DATA_DIR / "analysis" / "processing-job" / "preview.jpg"
        preview.parent.mkdir(parents=True)
        preview.write_bytes(b"preview")
        target_reference = database.DATA_DIR / "analysis" / "target-references" / "target-job.jpg"
        target_reference.parent.mkdir(parents=True)
        target_reference.write_bytes(b"reference-image")
        target_config = {
            "target_search": {
                "object_type": "vehicle",
                "reference_path": str(target_reference),
            }
        }

        with database.get_connection() as connection:
            connection.execute(
                """INSERT INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES ('video-1', 'clip.mp4', '/tmp/clip.mp4', 'video/mp4', 4, '2026-01-01T00:00:00+00:00')"""
            )
            for job_id, job_status, preview_path in (
                ("processing-job", "processing", str(preview)),
                ("queued-job", "queued", None),
                ("legacy-job", "awaiting_engine", None),
            ):
                connection.execute(
                    """INSERT INTO analysis_jobs
                       (id, video_id, status, created_at, progress, processed_frames,
                        detection_count, preview_path, message)
                       VALUES (?, 'video-1', ?, '2026-01-01T00:00:00+00:00', 45, 3, 2, ?, 'old')""",
                    (job_id, job_status, preview_path),
                )
            connection.execute(
                """INSERT INTO analysis_jobs
                   (id, video_id, status, created_at, progress, summary_json, message)
                   VALUES ('target-job', 'video-1', 'processing',
                           '2026-01-01T00:00:01+00:00', 35, ?, 'target search')""",
                (json.dumps(target_config),),
            )
            connection.execute(
                """INSERT INTO object_detections
                   (id, job_id, frame_number, timestamp_seconds, class_id, class_name,
                    confidence, x1, y1, x2, y2, frame_width, frame_height)
                   VALUES ('det-1', 'processing-job', 1, 1.0, 1, 'person',
                           0.9, 0.1, 0.1, 0.3, 0.4, 640, 480)"""
            )

        recovered = database.recover_interrupted_jobs()
        self.assertEqual(set(recovered), {"processing-job", "queued-job", "target-job"})
        self.assertFalse(preview.exists())

        with database.get_connection() as connection:
            statuses = {
                row["id"]: row["status"]
                for row in connection.execute(
                    "SELECT id, status FROM analysis_jobs"
                ).fetchall()
            }
            processing = connection.execute(
                "SELECT progress, processed_frames, detection_count FROM analysis_jobs WHERE id = 'processing-job'"
            ).fetchone()
            detection_count = connection.execute(
                "SELECT COUNT(*) AS count FROM object_detections"
            ).fetchone()["count"]
            target_summary_json = connection.execute(
                "SELECT summary_json FROM analysis_jobs WHERE id = 'target-job'"
            ).fetchone()["summary_json"]

        self.assertEqual(statuses["processing-job"], "queued")
        self.assertEqual(statuses["queued-job"], "queued")
        self.assertEqual(statuses["legacy-job"], "failed")
        self.assertEqual(tuple(processing), (0.0, 0, 0))
        self.assertEqual(detection_count, 0)
        self.assertEqual(json.loads(target_summary_json), target_config)
        self.assertTrue(target_reference.is_file())


if __name__ == "__main__":
    unittest.main()
