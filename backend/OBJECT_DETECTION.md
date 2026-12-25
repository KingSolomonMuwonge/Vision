# Vision object detection and upload pipeline

## Current detector

The active CPU detector is SSD MobileNet V2, pretrained on COCO and exported to ONNX Runtime. It returns common COCO object categories, confidence scores and bounding boxes. The model is loaded lazily on the first analysis job and cached on the persistent Railway volume.

Pinned model artifact:
https://huggingface.co/Kalray/ssd-mobilenet-v2/tree/25a67532e30418eb68d1f49888374c16e8abfa73

The model repository declares Apache-2.0 and identifies the ONNX file as a TensorFlow SSD MobileNet V2 export. The linked TensorFlow COCO model family also declares Apache 2.0. The file is pinned to that repository revision and checked against SHA-256:

f0d9458cd8ae5c0cde8eadf22b75c6451059f4d9dd46df266e996dcbec417a8f

This replaces the previous YOLO26 model because the third-party ONNX mirror's Apache label conflicted with Ultralytics' upstream licensing statement for YOLO26 weights. Keep the pinned source and licence notices when redistributing this model. For a commercial release, retain the upstream model card and TensorFlow model documentation with the release materials.

Sources:
- Kalray model card and artifact metadata: https://huggingface.co/Kalray/ssd-mobilenet-v2
- TensorFlow Object Detection API: https://github.com/tensorflow/models/tree/master/research/object_detection
- TensorFlow COCO SSD MobileNet V2 model details: https://www.kaggle.com/models/tensorflow/ssd-mobilenet-v2

## What is implemented

- Chunked video uploads through Netlify's /api proxy. Each chunk is 2 MiB by default so an individual request stays below the proxy's request timeout in ordinary network conditions.
- Upload sessions and chunk receipts are persisted in SQLite; chunks are streamed to disk and assembled without loading the full clip into RAM.
- CPU inference using ONNX Runtime and SSD MobileNet V2.
- One bounded, single-consumer analysis worker. Inference runs in a worker thread rather than blocking the ASGI event loop.
- Restart recovery: queued and interrupted processing jobs are reset, partial detections are discarded, and jobs are requeued. Legacy placeholder jobs are marked failed with a clear message.
- Queue capacity is enforced before job creation; overload returns HTTP 429 with Retry-After.
- Video sampling defaults to one frame per second, capped at 120 sampled frames. The returned sampling interval reports the actual interval used.
- Detection rows store class, confidence, frame timestamp and normalised bounding box.
- Results include progress, per-class counts, detections and an annotated-frame preview.
- Truncated or corrupt videos produce a partial result rather than a misleading complete result.
- Database lock and busy writes are retried before a job is marked failed.
- The browser cancels stale polling when a different video is selected, retries temporary status errors with backoff, and stores the job ID locally so polling can be resumed after a refresh or network interruption.

## API

Chunked browser upload:
1. POST /api/v1/videos/uploads with JSON filename, content_type and size_bytes.
2. PUT /api/v1/videos/uploads/{upload_id}/chunks/{chunk_index} with a raw binary chunk body.
3. POST /api/v1/videos/uploads/{upload_id}/complete.
4. POST /api/v1/videos/{video_id}/analysis.
5. Poll GET /api/v1/videos/jobs/{job_id}.
6. Fetch the annotated frame from the returned preview_url.

The legacy multipart POST /api/v1/videos endpoint remains available for API clients. The browser UI uses chunked upload because the Netlify proxy has a 26-second per-request timeout. Each session reserves remaining upload space against the persistent volume and enforces a safety reserve. During assembly, source chunks are deleted as they are copied so the volume does not need a second complete copy of the video. Abandoned upload sessions older than the configured TTL are removed at startup and when a new upload begins.

## Worker and storage settings

Railway should keep one API replica and mount its persistent volume at /app/data. The default database, upload files, chunks, ONNX model and annotated previews are stored under that volume.

Optional environment variables:
- VISION_MODEL_URL
- VISION_MODEL_SHA256
- VISION_MODEL_PATH
- VISION_DETECTION_CONFIDENCE (default 0.35)
- VISION_DETECTION_IMAGE_SIZE (default 300)
- VISION_FRAME_INTERVAL_SECONDS (default 1.0)
- VISION_MAX_ANALYSIS_FRAMES (default 120)
- VISION_MAX_DETECTIONS_PER_FRAME (default 50)
- VISION_INFERENCE_THREADS (default 2)
- VISION_MAX_ACTIVE_ANALYSIS_JOBS (default 8)
- VISION_UPLOAD_CHUNK_BYTES (default 2 MiB)

This is a single-instance prototype. The worker queue is bounded and single-consumer within this process; before adding Railway replicas or multiple API processes, move work dispatch to a shared queue and use shared relational storage. Multi-tenant authentication, upload-session expiry enforcement, object storage and tenant isolation remain production-readiness work.

## Model limitations

This COCO model detects common visual object categories. It is not trained specifically for industrial security footage, weapons, identity recognition, multi-object tracking or threat classification. Detection confidence is not a security judgement. Human review is required.
