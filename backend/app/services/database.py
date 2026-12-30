"""SQLite persistence, schema migrations and recovery for Vision."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

DATA_DIR = Path(os.getenv("VISION_DATA_DIR", "data"))
DB_PATH = DATA_DIR / "vision.db"


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 20000")
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_connection() as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_jobs (
                id TEXT PRIMARY KEY,
                video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS object_detections (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL REFERENCES analysis_jobs(id) ON DELETE CASCADE,
                frame_number INTEGER NOT NULL,
                timestamp_seconds REAL NOT NULL,
                tracking_id INTEGER,
                class_id INTEGER NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL,
                frame_width INTEGER NOT NULL,
                frame_height INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_object_detections_job_time
                ON object_detections(job_id, timestamp_seconds);

            CREATE INDEX IF NOT EXISTS idx_analysis_jobs_status_created
                ON analysis_jobs(status, created_at);

            CREATE TABLE IF NOT EXISTS upload_sessions (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                chunk_size INTEGER NOT NULL,
                expected_chunks INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS upload_chunks (
                upload_id TEXT NOT NULL REFERENCES upload_sessions(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (upload_id, chunk_index)
            );
            """
        )

        detection_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(object_detections)").fetchall()
        }
        if "tracking_id" not in detection_columns:
            connection.execute("ALTER TABLE object_detections ADD COLUMN tracking_id INTEGER")

        existing_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(analysis_jobs)").fetchall()
        }
        migrations = {
            "progress": "REAL NOT NULL DEFAULT 0",
            "processed_frames": "INTEGER NOT NULL DEFAULT 0",
            "total_frames": "INTEGER NOT NULL DEFAULT 0",
            "detection_count": "INTEGER NOT NULL DEFAULT 0",
            "duration_seconds": "REAL",
            "summary_json": "TEXT",
            "preview_path": "TEXT",
            "annotated_video_path": "TEXT",
            "model_name": "TEXT",
            "message": "TEXT NOT NULL DEFAULT 'Queued for processing'",
            "error": "TEXT",
            "started_at": "TEXT",
            "completed_at": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in existing_columns:
                connection.execute(
                    f"ALTER TABLE analysis_jobs ADD COLUMN {column} {definition}"
                )


def recover_interrupted_jobs() -> list[str]:
    """Requeue unfinished jobs after a process restart and discard partial output."""
    now = datetime.now(UTC).isoformat()
    preview_paths: list[str] = []
    annotated_video_paths: list[str] = []

    with get_connection() as connection:
        interrupted = connection.execute(
            """SELECT id, preview_path, annotated_video_path, summary_json
               FROM analysis_jobs
               WHERE status IN ('queued', 'processing')"""
        ).fetchall()

        job_ids = [row["id"] for row in interrupted]
        preview_paths = [row["preview_path"] for row in interrupted if row["preview_path"]]
        annotated_video_paths = [row["annotated_video_path"] for row in interrupted if row["annotated_video_path"]]
        recoverable_target_configs: list[tuple[str, str]] = []
        target_reference_root = (DATA_DIR / "analysis" / "target-references").resolve()
        for row in interrupted:
            try:
                saved_summary = json.loads(row["summary_json"] or "{}")
                target_config = saved_summary.get("target_search")
                reference_path = Path(str(target_config.get("reference_path", ""))).resolve()
                if (
                    isinstance(target_config, dict)
                    and reference_path.is_file()
                    and target_reference_root in reference_path.parents
                ):
                    recoverable_target_configs.append((
                        json.dumps({"target_search": target_config}),
                        str(row["id"]),
                    ))
            except (AttributeError, TypeError, ValueError, OSError):
                # A malformed or stale target config must not prevent recovery
                # of the underlying video-analysis queue.
                continue

        if job_ids:
            connection.executemany(
                "DELETE FROM object_detections WHERE job_id = ?",
                [(job_id,) for job_id in job_ids],
            )
            connection.execute(
                """UPDATE analysis_jobs
                   SET status = 'queued',
                       progress = 0,
                       processed_frames = 0,
                       total_frames = 0,
                       detection_count = 0,
                       duration_seconds = NULL,
                       summary_json = NULL,
                       preview_path = NULL,
                       annotated_video_path = NULL,
                       model_name = NULL,
                       error = NULL,
                       started_at = NULL,
                       completed_at = NULL,
                       message = 'Analysis requeued after an API restart.'
                   WHERE status IN ('queued', 'processing')"""
            )
            if recoverable_target_configs:
                connection.executemany(
                    "UPDATE analysis_jobs SET summary_json = ? WHERE id = ?",
                    recoverable_target_configs,
                )

        connection.execute(
            """UPDATE analysis_jobs
               SET status = 'failed',
                   progress = 0,
                   message = 'This job predates the object-detection worker. Please run analysis again.',
                   error = 'Legacy awaiting_engine job',
                   completed_at = ?
               WHERE status = 'awaiting_engine'""",
            (now,),
        )

        queued = connection.execute(
            "SELECT id FROM analysis_jobs WHERE status = 'queued' ORDER BY created_at ASC"
        ).fetchall()

    for raw_path in preview_paths + annotated_video_paths:
        try:
            Path(raw_path).unlink(missing_ok=True)
        except OSError:
            pass

    return [row["id"] for row in queued]


def count_active_analysis_jobs() -> int:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS count FROM analysis_jobs WHERE status IN ('queued', 'processing')"
        ).fetchone()
    return int(row["count"])


def list_queued_analysis_jobs(limit: int = 100) -> list[str]:
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id FROM analysis_jobs WHERE status = 'queued' ORDER BY created_at ASC LIMIT ?",
            (limit,),
        ).fetchall()
    return [row["id"] for row in rows]


def cleanup_stale_upload_sessions(max_age_hours: int = 24) -> list[str]:
    """Delete abandoned upload-session records older than the configured age."""
    from datetime import timedelta

    cutoff = (datetime.now(UTC) - timedelta(hours=max_age_hours)).isoformat()
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id FROM upload_sessions WHERE created_at < ?",
            (cutoff,),
        ).fetchall()
        upload_ids = [row["id"] for row in rows]
        if upload_ids:
            connection.executemany(
                "DELETE FROM upload_sessions WHERE id = ?",
                [(upload_id,) for upload_id in upload_ids],
            )
    return upload_ids
