"""Small SQLite persistence layer for the initial Vision API.

SQLite is suitable for local development and a single-instance prototype.
Use managed Postgres before running multiple API instances in production.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DATA_DIR = Path(os.getenv("VISION_DATA_DIR", "data"))
DB_PATH = DATA_DIR / "vision.db"


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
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
            """
        )

        existing_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(analysis_jobs)").fetchall()
        }
        migrations = {
            "progress": "REAL NOT NULL DEFAULT 0",
            "processed_frames": "INTEGER NOT NULL DEFAULT 0",
            "total_frames": "INTEGER NOT NULL DEFAULT 0",
            "detection_count": "INTEGER NOT NULL DEFAULT 0",
            "duration_seconds": "REAL",
            "summary_json": "TEXT",
            "preview_path": "TEXT",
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
