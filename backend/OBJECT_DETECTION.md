# Vision object detection and upload pipeline

## Current detector

The active CPU detector is YOLOX-Nano, the official ONNX export from Megvii's 0.1.1rc0 release, pretrained on COCO-80. It is an anchor-free detector with 0.91 million parameters. The model is downloaded lazily on first analysis, SHA-256 verified, and cached on Railway's persistent volume.

Pinned source:
https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx

Model SHA-256:
c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d

Model artefact size: 3,659,407 bytes (about 3.49 MiB).

The upstream YOLOX source repository's 0.1.1rc0 tag includes an Apache License 2.0 licence. The pinned ONNX export's model card records the same Megvii release provenance, input/output signature and Apache-2.0 attribution. Keep the upstream copyright and licence notice with any redistribution.

References:
- Megvii YOLOX ONNXRuntime model list and download links: https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/README.md
- Exact source release 0.1.1rc0: https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0
- Apache-2.0 licence at that release: https://github.com/Megvii-BaseDetection/YOLOX/blob/0.1.1rc0/LICENSE
- Pinned ONNX model card and I/O contract: https://huggingface.co/inference4j/yolox-nano

### Model I/O and post-processing

- Input: images, float32 [1, 3, 416, 416].
- Preprocessing: top-left anchored letterbox; resize using r = min(416 / h, 416 / w), bilinear interpolation, pad the right and bottom with pixel value 114. Preserve BGR channel order and raw 0–255 values; transpose to NCHW.
- Output: output, float32 [1, 3549, 85]. Each row is [x, y, w, h, objectness, 80 class scores].
- Decode the 3549 points over strides 8, 16 and 32 in row-major grid order. Apply the grid/stride transform, multiply objectness by the highest class score, map the boxes back through the letterbox scale, then class-aware NMS at IoU 0.45 so overlapping detections from different classes do not suppress one another.
- The exported model already applies sigmoid to objectness and class scores. No additional sigmoid is applied in Vision.

## What is implemented

- Chunked browser uploads through Netlify's same-origin /api proxy. Each chunk is 2 MiB by default to keep each request below the proxy's per-request timeout under ordinary network conditions.
- Upload sessions and chunk receipts persist in SQLite; chunks are streamed to disk and assembled without loading the full clip into RAM.
- Upload storage reservation checks free space and concurrent outstanding uploads. Assembly deletes chunk files as they are copied. Abandoned sessions are expired after 24 hours by default.
- CPU inference using ONNX Runtime and YOLOX-Nano.
- One bounded, single-consumer analysis worker. Inference runs in a worker thread rather than blocking the ASGI event loop.
- Restart recovery: queued and interrupted processing jobs are reset, partial detections are discarded, and jobs are requeued. Legacy placeholder jobs are marked failed with a clear message.
- Queue capacity is enforced before job creation; overload returns HTTP 429 with Retry-After.
- Video sampling defaults to four frames per second (0.25-second intervals), capped at 360 sampled frames. Long clips are sampled more sparsely as needed to respect the cap; the returned summary reports the actual interval used.
- Detection rows store class, confidence, frame timestamp, normalised bounding box and a per-analysis tracking ID.
- ByteTrack-style tracking uses a Kalman motion model, class-aware Hungarian assignment, and two-stage high-/low-confidence matching. Low-confidence detections can recover existing tracks but cannot start new IDs. Tracks are retained for up to three seconds without a match, subject to motion and size gating.
- Analysis responses include `tracking_id` per tracked observation, `tracked_entities` (unique IDs created), and `tracking_model` in the summary; annotated preview labels include the track ID.
- Results include progress, per-class counts, detections, an annotated-frame preview, and a full-length annotated MP4.
- The annotated MP4 is rendered at the source video's frame rate. Track boxes are linearly interpolated between sampled ByteTrack observations and drawn on every rendered frame; the detector itself still runs only at the configured sampling interval.
- FFmpeg encodes H.264 video with fast-start metadata and muxes the original audio when present. The API exposes separate inline playback and download endpoints.
- Annotated-video rendering checks free space before creating intermediate and final copies. If storage or encoding prevents rendering, the detection result remains available and the job summary reports `annotated_video_warning`.
- Truncated or corrupt videos produce a partial result rather than a misleading complete result.
- SQLite lock/busy writes are retried before a job is marked failed.
- The browser retries chunk uploads and status checks, cancels stale work when replacing a video, and stores job IDs in localStorage so status polling can be resumed after refresh.

## Multi-object tracking

Tracking runs on the sampled detection frames. The tracker uses Kalman constant-velocity prediction, class gating, bounding-box size gating, Mahalanobis centre-distance gating, explicit unmatched assignments and two-stage high-/low-score Hungarian association. Detections are passed to tracking down to 1% confidence. Low-score detections can maintain an existing track but cannot create a new identity; new IDs are created only from detections at or above 35% confidence. Tracks remain eligible for matching for up to three seconds after a missed observation, subject to hard motion and size gates that prevent distant detections from taking over a lost ID. Kalman prediction overlays are currently disabled: the annotated video displays only detector-backed matched observations. The tracker's prediction helper remains available for a later controlled reintroduction, but it is not added to render history. IDs are unique within one analysis job, not across separate uploads. This is not appearance-based re-identification; severe occlusion, visually similar adjacent cars or movement outside the motion gate can still cause an ID switch. Sampling defaults to 0.25 seconds (four analysed frames per second), with a 360-frame cap; longer clips are sampled less frequently to stay within the cap. The renderer confirms a track after at least two matched observations, including at least one detection at or above 35% confidence. After confirmation, every detector-matched observation is retained for display regardless of its current confidence; confidence is used to establish trust once, not to repeatedly hide an established object. Very weak class-ambiguous matches below 15% may be associated using motion and size gates, but the track keeps its original trusted class label. The renderer interpolates between observations only when the gap is at most 1.25 seconds by default; these are estimated positions, not per-frame detector outputs. Large gaps are deliberately left unlabelled rather than drawing a stale box across the scene.

## API

Chunked browser upload:
1. POST /api/v1/videos/uploads with JSON filename, content_type and size_bytes.
2. PUT /api/v1/videos/uploads/{upload_id}/chunks/{chunk_index} with a raw binary chunk body.
3. POST /api/v1/videos/uploads/{upload_id}/complete.
4. POST /api/v1/videos/{video_id}/analysis.
5. Poll GET /api/v1/videos/jobs/{job_id}.
6. Fetch the annotated frame from `preview_url` or play the complete clip from `annotated_video_url`.
7. Download the rendered MP4 from `annotated_video_download_url`.

The legacy multipart POST /api/v1/videos endpoint remains available for API clients.

## Worker and storage settings

Railway should keep one API replica and mount its persistent volume at /app/data. The default database, uploaded videos, upload chunks, ONNX model and annotated previews are stored under that volume.

Optional environment variables:
- VISION_MODEL_URL
- VISION_MODEL_SHA256
- VISION_MODEL_PATH
- VISION_DETECTION_CONFIDENCE (default 0.35)
- VISION_DETECTION_NMS (default 0.45)
- VISION_FRAME_INTERVAL_SECONDS (default 0.25)
- VISION_MAX_ANALYSIS_FRAMES (default 360)
- VISION_TRACK_HIGH_THRESHOLD (default 0.35)
- VISION_TRACK_LOW_THRESHOLD (default 0.01)
- VISION_TRACK_CLASS_OVERRIDE_THRESHOLD (default 0.15; weak class mismatch may associate to an established track while retaining its trusted class)
- VISION_TRACK_MATCH_IOU (default 0.08)
- VISION_TRACK_BUFFER_SECONDS (default 3.0)
- VISION_TRACK_MAHALANOBIS_GATE (default 7.0; motion-distance gate)
- VISION_TRACK_MAX_SIZE_RATIO (default 2.5; per-match box-size gate)
- VISION_TRACK_PREDICTION_SECONDS (default 0.75; brief dropout estimate)
- VISION_ANNOTATION_CONFIDENCE (default 0.35; at least one confirming detection per track)
- VISION_ANNOTATION_MIN_OBSERVATIONS (default 2; minimum matched observations per track)
- VISION_ANNOTATION_MAX_GAP_SECONDS (default 1.25; maximum gap bridged by interpolated boxes)
- VISION_MAX_DETECTIONS_PER_FRAME (default 50)
- VISION_INFERENCE_THREADS (default 2)
- VISION_MAX_ACTIVE_ANALYSIS_JOBS (default 8)
- VISION_UPLOAD_CHUNK_BYTES (default 2 MiB)
- VISION_UPLOAD_DISK_RESERVE_BYTES (default 128 MiB)
- VISION_UPLOAD_SESSION_TTL_HOURS (default 24)

This is a single-instance prototype. Before adding Railway replicas or multiple API processes, move work dispatch to a shared queue and use shared relational storage. Multi-tenant authentication, object-storage offload, and tenant isolation remain production-readiness work.

## Model limitations

COCO is a general-purpose object dataset. This model is not specifically trained for industrial security footage, weapons, identity recognition, multi-object tracking or threat classification. Detection confidence is not a security judgement. Human review is required.
