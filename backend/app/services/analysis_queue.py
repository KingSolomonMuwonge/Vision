"""Single-consumer, bounded analysis queue with restart recovery."""
from __future__ import annotations

import asyncio
import logging
import os

from app.services.database import list_queued_analysis_jobs, recover_interrupted_jobs
from app.services.video_analysis import process_analysis_job

logger = logging.getLogger(__name__)
MAX_ACTIVE_ANALYSIS_JOBS = max(1, int(os.getenv("VISION_MAX_ACTIVE_ANALYSIS_JOBS", "8")))

_QUEUE: asyncio.Queue[str] | None = None
_WORKER_TASK: asyncio.Task | None = None
_ENQUEUED: set[str] = set()


def worker_is_running() -> bool:
    return _WORKER_TASK is not None and not _WORKER_TASK.done() and _QUEUE is not None


async def _refill_queue() -> None:
    if _QUEUE is None:
        return

    try:
        queued_ids = list_queued_analysis_jobs(limit=MAX_ACTIVE_ANALYSIS_JOBS)
    except Exception:
        logger.exception("Could not refresh the persisted analysis queue; will retry.")
        await asyncio.sleep(1)
        return

    for job_id in queued_ids:
        if _QUEUE.full():
            break
        if job_id in _ENQUEUED:
            continue
        _QUEUE.put_nowait(job_id)
        _ENQUEUED.add(job_id)


async def _worker_loop() -> None:
    assert _QUEUE is not None
    queue = _QUEUE

    while True:
        job_id = await queue.get()
        try:
            await asyncio.to_thread(process_analysis_job, job_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Unexpected worker-loop error for analysis job %s", job_id)
        finally:
            _ENQUEUED.discard(job_id)
            queue.task_done()
        await _refill_queue()


async def start_analysis_worker() -> None:
    global _QUEUE, _WORKER_TASK
    if worker_is_running():
        return

    _ENQUEUED.clear()
    _QUEUE = asyncio.Queue(maxsize=MAX_ACTIVE_ANALYSIS_JOBS)
    recovered_ids = recover_interrupted_jobs()

    for job_id in recovered_ids[:MAX_ACTIVE_ANALYSIS_JOBS]:
        _QUEUE.put_nowait(job_id)
        _ENQUEUED.add(job_id)

    _WORKER_TASK = asyncio.create_task(_worker_loop(), name="vision-analysis-worker")
    logger.info(
        "Vision analysis worker started with one consumer; recovered %d pending jobs.",
        len(recovered_ids),
    )


async def stop_analysis_worker() -> None:
    global _QUEUE, _WORKER_TASK
    task = _WORKER_TASK
    _WORKER_TASK = None
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    _QUEUE = None
    _ENQUEUED.clear()


async def enqueue_analysis_job(job_id: str) -> bool:
    if not worker_is_running() or _QUEUE is None or _QUEUE.full():
        return False
    if job_id in _ENQUEUED:
        return True
    _QUEUE.put_nowait(job_id)
    _ENQUEUED.add(job_id)
    return True
