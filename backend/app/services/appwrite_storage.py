"""Appwrite-backed durable video storage with temporary local processing copies."""
from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from appwrite.client import Client
from appwrite.id import ID
from appwrite.input_file import InputFile
from appwrite.services.storage import Storage
from appwrite.services.tables_db import TablesDB

ENDPOINT = os.getenv("APPWRITE_ENDPOINT", "").strip()
PROJECT_ID = os.getenv("APPWRITE_PROJECT_ID", "").strip()
API_KEY = os.getenv("APPWRITE_API_KEY", "").strip()
DATABASE_ID = os.getenv("APPWRITE_DATABASE_ID", "").strip()
BUCKET_ID = os.getenv("APPWRITE_BUCKET_ID", "").strip()
TABLE_ID = os.getenv("APPWRITE_MEDIA_TABLE_ID", "media_assets").strip()
MAX_FILE_BYTES = int(os.getenv("APPWRITE_MAX_FILE_BYTES", "50000000"))
MAX_UPLOAD_CHUNK_BYTES = 5 * 1024 * 1024
REMOTE_PREFIX = "appwrite://"


def is_configured() -> bool:
    return all((ENDPOINT, PROJECT_ID, API_KEY, DATABASE_ID, BUCKET_ID, TABLE_ID))


def _client() -> Client:
    if not is_configured():
        raise RuntimeError("Appwrite storage is not configured.")
    return Client().set_endpoint(ENDPOINT).set_project(PROJECT_ID).set_key(API_KEY)


def _services():
    client = _client()
    return Storage(client), TablesDB(client)


def record_video_metadata(
    file_id: str,
    *,
    video_id: str,
    filename: str,
    content_type: str,
    size_bytes: int,
    created_at: str,
    asset_type: str = "video",
    row_id: str | None = None,
) -> None:
    """Create an idempotent Appwrite media row for an already-uploaded file."""
    storage, tables = _services()
    remote_file = storage.get_file(bucket_id=BUCKET_ID, file_id=file_id)
    if int(remote_file.sizeoriginal) != int(size_bytes):
        raise RuntimeError("Appwrite video size does not match the upload session.")
    if int(remote_file.chunksuploaded) != int(remote_file.chunkstotal):
        raise RuntimeError("Appwrite has not received every video chunk.")

    data = {
        "file_id": file_id,
        "file_name": filename[:255],
        "content_type": (content_type or "application/octet-stream")[:128],
        "size_bytes": int(size_bytes),
        "asset_type": asset_type,
        "video_id": video_id,
        "created_at": created_at,
    }
    metadata_row_id = row_id or video_id
    try:
        tables.create_row(
            database_id=DATABASE_ID,
            table_id=TABLE_ID,
            row_id=metadata_row_id,
            data=data,
        )
    except Exception as create_error:
        # A retry after a successful Appwrite write must not create duplicate rows.
        try:
            existing = tables.get_row(
                database_id=DATABASE_ID,
                table_id=TABLE_ID,
                row_id=metadata_row_id,
            )
        except Exception:
            raise create_error
        if (existing.data or {}).get("file_id") != file_id:
            raise create_error


def upload_video(
    path: Path,
    *,
    video_id: str,
    filename: str,
    content_type: str,
    size_bytes: int,
    created_at: str,
) -> str:
    """Upload a complete video and its metadata; return the Appwrite file ID."""
    if size_bytes <= 0 or size_bytes > MAX_FILE_BYTES:
        raise ValueError(f"Appwrite accepts video files up to {MAX_FILE_BYTES // 1_000_000} MB.")
    storage, _ = _services()
    file_id = ID.unique()
    uploaded = False
    try:
        storage.create_file(
            bucket_id=BUCKET_ID,
            file_id=file_id,
            file=InputFile.from_path(str(path)),
        )
        uploaded = True
        record_video_metadata(
            file_id,
            video_id=video_id,
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            created_at=created_at,
        )
        return file_id
    except Exception:
        if uploaded:
            try:
                storage.delete_file(bucket_id=BUCKET_ID, file_id=file_id)
            except Exception:
                pass
        raise


def upload_media_asset(
    path: Path,
    *,
    video_id: str,
    filename: str,
    content_type: str,
    asset_type: str,
    created_at: str,
) -> str:
    """Upload a generated media asset and keep its metadata in Appwrite."""
    size_bytes = path.stat().st_size
    if size_bytes <= 0 or size_bytes > MAX_FILE_BYTES:
        raise ValueError(
            f"Generated media must be between 1 byte and {MAX_FILE_BYTES // 1_000_000} MB."
        )
    storage, _ = _services()
    file_id = ID.unique()
    uploaded = False
    try:
        storage.create_file(
            bucket_id=BUCKET_ID,
            file_id=file_id,
            file=InputFile.from_path(str(path)),
        )
        uploaded = True
        record_video_metadata(
            file_id,
            video_id=video_id,
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            created_at=created_at,
            asset_type=asset_type,
            row_id=ID.unique(),
        )
        return file_id
    except Exception:
        if uploaded:
            try:
                storage.delete_file(bucket_id=BUCKET_ID, file_id=file_id)
            except Exception:
                pass
        raise


def upload_video_chunk(
    file_id: str,
    chunk: bytes,
    *,
    filename: str,
    content_type: str,
    start: int,
    total_size: int,
) -> dict:
    """Forward one in-memory browser chunk directly to Appwrite Storage."""
    if not chunk or len(chunk) > MAX_UPLOAD_CHUNK_BYTES:
        raise ValueError("Upload chunk must contain between 1 byte and 5 MB.")
    end = start + len(chunk) - 1
    if start < 0 or end >= total_size:
        raise ValueError("Upload chunk range is outside the declared video size.")

    client = _client()
    return client.call(
        "post",
        f"/storage/buckets/{BUCKET_ID}/files",
        {
            "X-Appwrite-Project": PROJECT_ID,
            "content-type": "multipart/form-data",
            "accept": "application/json",
            "content-range": f"bytes {start}-{end}/{total_size}",
            "x-appwrite-id": file_id,
        },
        {
            "fileId": file_id,
            "file": InputFile.from_bytes(chunk, filename, content_type),
        },
    )


def is_video_chunk_uploaded(file_id: str, chunk_index: int) -> bool:
    """Check Appwrite progress after a client/network retry."""
    try:
        storage, _ = _services()
        remote_file = storage.get_file(bucket_id=BUCKET_ID, file_id=file_id)
        return int(remote_file.chunksuploaded) > int(chunk_index)
    except Exception:
        return False


def delete_video_upload(file_id: str) -> None:
    """Best-effort removal of an incomplete Appwrite upload."""
    try:
        storage, _ = _services()
        storage.delete_file(bucket_id=BUCKET_ID, file_id=file_id)
    except Exception:
        pass


def delete_media_asset(file_id: str) -> None:
    """Delete a generated Appwrite media file and its metadata row idempotently."""
    from appwrite.query import Query

    if not file_id:
        return
    storage, tables = _services()
    try:
        storage.delete_file(bucket_id=BUCKET_ID, file_id=file_id)
    except Exception as error:
        # A retry after a prior successful file deletion should still remove
        # its metadata row; all other failures must keep the analysis job.
        if getattr(error, "code", None) != 404:
            raise

    result = tables.list_rows(
        database_id=DATABASE_ID,
        table_id=TABLE_ID,
        queries=[Query.equal("file_id", [file_id]), Query.limit(100)],
    )
    for row in result.get("rows", []):
        row_id = row.get("$id")
        if row_id:
            tables.delete_row(
                database_id=DATABASE_ID,
                table_id=TABLE_ID,
                row_id=row_id,
            )


def download_video(file_id: str) -> bytes:
    storage, _ = _services()
    return storage.get_file_download(bucket_id=BUCKET_ID, file_id=file_id)


@contextmanager
def materialize_video(storage_path: str):
    """Yield a local path for processing, downloading Appwrite objects on demand."""
    if not storage_path.startswith(REMOTE_PREFIX):
        yield Path(storage_path)
        return
    file_id = storage_path[len(REMOTE_PREFIX):]
    with tempfile.NamedTemporaryFile(prefix="vision-source-", suffix=".mp4", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        temporary_path.write_bytes(download_video(file_id))
        yield temporary_path
    finally:
        temporary_path.unlink(missing_ok=True)


def health_check() -> dict:
    if not is_configured():
        return {"configured": False, "connected": False, "reason": "Appwrite environment variables are missing."}
    try:
        storage, tables = _services()
        storage.list_files(bucket_id=BUCKET_ID, queries=[])
        tables.list_tables(database_id=DATABASE_ID, queries=[])
        return {"configured": True, "connected": True, "bucket": BUCKET_ID, "database": DATABASE_ID, "table": TABLE_ID}
    except Exception as error:
        return {"configured": True, "connected": False, "error": str(error)[:300]}
