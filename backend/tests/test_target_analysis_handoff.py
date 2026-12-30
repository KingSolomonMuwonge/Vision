"""Integration checks for target reference upload and worker handoff."""
from __future__ import annotations

import asyncio
import io
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np
from fastapi import UploadFile
from starlette.datastructures import Headers

from app.api.routes import videos as video_routes
from app.services import database, video_analysis


class TargetAnalysisHandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.old_data_dir = database.DATA_DIR
        self.old_db_path = database.DB_PATH
        self.old_routes_data_dir = video_routes.DATA_DIR
        self.old_analysis_data_dir = video_analysis.DATA_DIR
        data_dir = Path(self.temp.name)
        database.DATA_DIR = data_dir
        database.DB_PATH = data_dir / "vision.db"
        video_routes.DATA_DIR = data_dir
        video_analysis.DATA_DIR = data_dir
        database.init_db()
        with database.get_connection() as connection:
            connection.execute(
                """INSERT INTO videos
                   (id, filename, storage_path, content_type, size_bytes, created_at)
                   VALUES ('video-1', 'clip.mp4', '/tmp/clip.mp4', 'video/mp4', 4,
                           '2026-01-01T00:00:00+00:00')"""
            )

    def tearDown(self) -> None:
        database.DATA_DIR = self.old_data_dir
        database.DB_PATH = self.old_db_path
        video_routes.DATA_DIR = self.old_routes_data_dir
        video_analysis.DATA_DIR = self.old_analysis_data_dir
        self.temp.cleanup()

    @staticmethod
    def _target_upload() -> UploadFile:
        image = np.full((96, 96, 3), 180, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Could not create target image fixture.")
        return UploadFile(
            file=io.BytesIO(encoded.tobytes()),
            filename="target.png",
            headers=Headers({"content-type": "image/png"}),
        )

    def test_person_and_vehicle_reference_uploads_create_target_jobs(self) -> None:
        async def enqueue(_: str) -> bool:
            return True

        for object_type in ("person", "vehicle"):
            with self.subTest(object_type=object_type):
                with patch.object(video_routes, "worker_is_running", return_value=True), patch.object(
                    video_routes, "enqueue_analysis_job", new=AsyncMock(side_effect=enqueue)
                ):
                    job = asyncio.run(
                        video_routes.request_target_analysis(
                            "video-1",
                            self._target_upload(),
                            object_type,
                        )
                    )

                self.assertEqual(job.status, "queued")
                self.assertIsNotNone(job.summary)
                self.assertEqual(job.summary.target_search["object_type"], object_type)
                with database.get_connection() as connection:
                    row = connection.execute(
                        "SELECT summary_json FROM analysis_jobs WHERE id = ?",
                        (job.id,),
                    ).fetchone()
                config = json.loads(row["summary_json"])["target_search"]
                self.assertEqual(config["object_type"], object_type)
                reference_path = Path(config["reference_path"])
                self.assertTrue(reference_path.is_file())
                self.assertEqual(reference_path.parent.name, "target-references")

    def test_worker_receives_target_reference_and_cleans_it_after_handoff(self) -> None:
        reference_path = (
            database.DATA_DIR / "analysis" / "target-references" / "worker-job.jpg"
        )
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        reference_path.write_bytes(b"saved-reference")
        with database.get_connection() as connection:
            connection.execute(
                """INSERT INTO analysis_jobs
                   (id, video_id, status, created_at, progress, summary_json, message)
                   VALUES ('worker-job', 'video-1', 'queued',
                           '2026-01-01T00:00:00+00:00', 0, ?, 'queued')""",
                (
                    json.dumps({
                        "target_search": {
                            "object_type": "vehicle",
                            "reference_path": str(reference_path),
                        }
                    }),
                ),
            )

        source_video = Path(self.temp.name) / "source.mp4"
        source_video.write_bytes(b"video")

        @contextmanager
        def materialize_video(_: str):
            yield source_video

        with patch.object(video_analysis, "materialize_video", materialize_video), patch.object(
            video_analysis, "_run_job_with_video"
        ) as run_job:
            video_analysis._run_job("worker-job")

        kwargs = run_job.call_args.kwargs
        self.assertEqual(kwargs["target_image_path"], reference_path)
        self.assertEqual(kwargs["target_type"], "vehicle")
        self.assertEqual(kwargs["video_id"], "video-1")
        self.assertFalse(reference_path.exists())


if __name__ == "__main__":
    unittest.main()
