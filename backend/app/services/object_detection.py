"""CPU object detection using a pinned YOLO26n ONNX model.

The model is downloaded on first use into the persistent Railway volume.
The SHA-256 check prevents silently using a changed or incomplete model file.
"""
from __future__ import annotations

import ast
import hashlib
import logging
import os
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import onnxruntime as ort

from app.services.database import DATA_DIR

logger = logging.getLogger(__name__)

MODEL_NAME = "YOLO26n (COCO)"
MODEL_URL = os.getenv(
    "VISION_MODEL_URL",
    "https://huggingface.co/josazar/yolo26n-onnx/resolve/1c5ae3d/yolo26n.onnx?download=true",
)
MODEL_SHA256 = os.getenv(
    "VISION_MODEL_SHA256",
    "5627079e1a5be5aa47a20b8c42bb0350831ea32d51cb38b729744dbeefe5548d",
)
MODEL_PATH = Path(os.getenv("VISION_MODEL_PATH", str(DATA_DIR / "models" / "yolo26n.onnx")))
DEFAULT_IMAGE_SIZE = int(os.getenv("VISION_DETECTION_IMAGE_SIZE", "640"))
DEFAULT_CONFIDENCE = float(os.getenv("VISION_DETECTION_CONFIDENCE", "0.35"))
MAX_DETECTIONS_PER_FRAME = int(os.getenv("VISION_MAX_DETECTIONS_PER_FRAME", "50"))

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

_SESSION: ort.InferenceSession | None = None
_SESSION_LOCK = threading.Lock()
_MODEL_NAMES: dict[int, str] = {}
_INPUT_NAME = "images"
_INPUT_SIZE = DEFAULT_IMAGE_SIZE


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_model() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and _sha256(MODEL_PATH) == MODEL_SHA256:
        return MODEL_PATH

    temporary_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".part")
    temporary_path.unlink(missing_ok=True)
    request = Request(MODEL_URL, headers={"User-Agent": "Vision-Object-Detection/1.0"})
    logger.info("Downloading YOLO26n ONNX model into %s", MODEL_PATH)

    try:
        with urlopen(request, timeout=90) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)

        actual_sha256 = _sha256(temporary_path)
        if actual_sha256.lower() != MODEL_SHA256.lower():
            raise RuntimeError(
                "Downloaded detector model failed its SHA-256 integrity check "
                f"(expected {MODEL_SHA256}, got {actual_sha256})."
            )
        temporary_path.replace(MODEL_PATH)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return MODEL_PATH


def _read_names(metadata: dict[str, str]) -> dict[int, str]:
    raw_names = metadata.get("names")
    if raw_names:
        try:
            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, dict):
                return {int(key): str(value) for key, value in parsed.items()}
            if isinstance(parsed, (list, tuple)):
                return {index: str(value) for index, value in enumerate(parsed)}
        except (SyntaxError, ValueError, TypeError):
            logger.warning("YOLO model names metadata could not be parsed; using COCO defaults.")
    return {index: name for index, name in enumerate(COCO_NAMES)}


def _read_image_size(metadata: dict[str, str], input_shape: list[object]) -> int:
    if len(input_shape) >= 4 and isinstance(input_shape[-1], int):
        return int(input_shape[-1])
    raw_size = metadata.get("imgsz")
    if raw_size:
        try:
            parsed = ast.literal_eval(raw_size)
            if isinstance(parsed, (list, tuple)) and parsed:
                return int(parsed[-1])
            return int(parsed)
        except (SyntaxError, ValueError, TypeError):
            pass
    return DEFAULT_IMAGE_SIZE


def _get_session() -> tuple[ort.InferenceSession, dict[int, str], int, str]:
    global _SESSION, _MODEL_NAMES, _INPUT_SIZE, _INPUT_NAME
    if _SESSION is not None:
        return _SESSION, _MODEL_NAMES, _INPUT_SIZE, MODEL_NAME

    with _SESSION_LOCK:
        if _SESSION is None:
            model_path = _ensure_model()
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, int(os.getenv("VISION_INFERENCE_THREADS", "2")))
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            _SESSION = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            model_input = _SESSION.get_inputs()[0]
            _INPUT_NAME = model_input.name
            metadata = _SESSION.get_modelmeta().custom_metadata_map
            _MODEL_NAMES = _read_names(metadata)
            _INPUT_SIZE = _read_image_size(metadata, model_input.shape)
            logger.info(
                "Loaded %s on CPU (input=%s, image_size=%s, classes=%s)",
                MODEL_NAME,
                _INPUT_NAME,
                _INPUT_SIZE,
                len(_MODEL_NAMES),
            )

    return _SESSION, _MODEL_NAMES, _INPUT_SIZE, MODEL_NAME


def _letterbox(frame: np.ndarray, image_size: int) -> tuple[np.ndarray, float, int, int]:
    height, width = frame.shape[:2]
    scale = min(image_size / width, image_size / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    left = (image_size - resized_width) // 2
    top = (image_size - resized_height) // 2
    canvas = np.full((image_size, image_size, 3), 114, dtype=np.uint8)
    canvas[top:top + resized_height, left:left + resized_width] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return tensor, scale, left, top


def _map_box_to_frame(
    box: np.ndarray,
    scale: float,
    left: int,
    top: int,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(value) for value in box]
    x1 = min(max((x1 - left) / scale, 0.0), float(frame_width))
    y1 = min(max((y1 - top) / scale, 0.0), float(frame_height))
    x2 = min(max((x2 - left) / scale, 0.0), float(frame_width))
    y2 = min(max((y2 - top) / scale, 0.0), float(frame_height))
    return x1, y1, x2, y2


def detect_objects(frame: np.ndarray, confidence_threshold: float | None = None) -> tuple[list[dict], str]:
    """Return frame-space boxes, class ids/names and confidence values."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot run object detection on an empty video frame.")

    session, class_names, image_size, model_name = _get_session()
    threshold = DEFAULT_CONFIDENCE if confidence_threshold is None else confidence_threshold
    frame_height, frame_width = frame.shape[:2]
    tensor, scale, left, top = _letterbox(frame, image_size)

    outputs = session.run(None, {_INPUT_NAME: tensor})
    if not outputs:
        raise RuntimeError("The object detector returned no output tensors.")

    predictions = np.asarray(outputs[0])
    predictions = np.squeeze(predictions, axis=0) if predictions.ndim == 3 and predictions.shape[0] == 1 else predictions
    candidates: list[tuple[np.ndarray, float, int]] = []

    # YOLO26 end-to-end ONNX exports return [x1, y1, x2, y2, score, class_id].
    if predictions.ndim == 2 and predictions.shape[-1] == 6:
        for row in predictions:
            score = float(row[4])
            class_id = int(row[5])
            if not np.isfinite(score) or score < threshold or class_id < 0:
                continue
            candidates.append((row[:4], score, class_id))
    else:
        # Standard YOLO ONNX exports return [cx, cy, width, height, class scores].
        if predictions.ndim != 2:
            raise RuntimeError(f"Unsupported detector output shape: {predictions.shape}")
        if predictions.shape[0] < predictions.shape[1] and predictions.shape[0] <= 256:
            predictions = predictions.transpose()

        if predictions.shape[1] < 5:
            raise RuntimeError(f"Unsupported detector output shape: {predictions.shape}")

        class_scores = predictions[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
        valid_indices = np.where(np.isfinite(scores) & (scores >= threshold))[0]
        boxes_xywh = predictions[valid_indices, :4]
        valid_scores = scores[valid_indices]
        valid_classes = class_ids[valid_indices]

        xyxy = np.empty_like(boxes_xywh)
        xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        if len(xyxy):
            boxes_for_nms = [
                [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])]
                for box in xyxy
            ]
            keep = cv2.dnn.NMSBoxes(boxes_for_nms, valid_scores.tolist(), threshold, 0.45)
            keep_indices = np.asarray(keep).reshape(-1).tolist() if len(keep) else []
            for index in keep_indices:
                candidates.append((xyxy[index], float(valid_scores[index]), int(valid_classes[index])))

    results: list[dict] = []
    for box, score, class_id in sorted(candidates, key=lambda item: item[1], reverse=True):
        if class_id not in class_names:
            continue
        x1, y1, x2, y2 = _map_box_to_frame(
            box, scale, left, top, frame_width, frame_height
        )
        if x2 <= x1 or y2 <= y1:
            continue
        results.append(
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "confidence": round(score, 5),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
            }
        )
        if len(results) >= MAX_DETECTIONS_PER_FRAME:
            break

    return results, model_name
