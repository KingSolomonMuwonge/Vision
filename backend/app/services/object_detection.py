"""CPU YOLOX-Nano object detection with pinned Apache-2.0 ONNX weights."""
from __future__ import annotations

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

MODEL_NAME = "YOLOX-Nano (COCO)"
MODEL_REVISION = "0.1.1rc0"
MODEL_URL = os.getenv(
    "VISION_MODEL_URL",
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
)
MODEL_SHA256 = os.getenv(
    "VISION_MODEL_SHA256",
    "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
)
MODEL_PATH = Path(os.getenv("VISION_MODEL_PATH", str(DATA_DIR / "models" / "yolox_nano.onnx")))
IMAGE_SIZE = 416
STRIDES = (8, 16, 32)
CONFIDENCE_THRESHOLD = float(os.getenv("VISION_DETECTION_CONFIDENCE", "0.35"))
NMS_THRESHOLD = float(os.getenv("VISION_DETECTION_NMS", "0.45"))
MAX_DETECTIONS_PER_FRAME = max(1, int(os.getenv("VISION_MAX_DETECTIONS_PER_FRAME", "50")))

# COCO-80 labels in the ordering used by the official YOLOX export.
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
if len(COCO_NAMES) != 80:
    raise RuntimeError("YOLOX-Nano requires exactly 80 COCO class labels.")

_SESSION: ort.InferenceSession | None = None
_SESSION_LOCK = threading.Lock()
_INPUT_NAME = "images"
_OUTPUT_NAME = "output"
_GRID: np.ndarray | None = None
_EXPANDED_STRIDES: np.ndarray | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_model() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    expected = MODEL_SHA256.strip().lower()

    # Retired detector files are not used after the model switch. Remove them
    # only once the new model is present and its checksum has been verified.
    temporary_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".part")
    if not MODEL_PATH.exists() or _sha256(MODEL_PATH).lower() != expected:
        temporary_path.unlink(missing_ok=True)
        request = Request(MODEL_URL, headers={"User-Agent": "Vision-Object-Detection/1.0"})
        logger.info("Downloading %s ONNX model into %s", MODEL_NAME, MODEL_PATH)
        try:
            with urlopen(request, timeout=180) as response, temporary_path.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)

            actual = _sha256(temporary_path).lower()
            if actual != expected:
                raise RuntimeError(
                    "Downloaded YOLOX-Nano model failed SHA-256 verification "
                    f"(expected {expected}, got {actual})."
                )
            temporary_path.replace(MODEL_PATH)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    for legacy_name in ("ssd_mobilenet_v2.onnx", "yolo26n.onnx"):
        legacy_path = DATA_DIR / "models" / legacy_name
        legacy_path.unlink(missing_ok=True)
        legacy_path.with_suffix(legacy_path.suffix + ".part").unlink(missing_ok=True)

    return MODEL_PATH


def _build_grid() -> tuple[np.ndarray, np.ndarray]:
    grids: list[np.ndarray] = []
    expanded_strides: list[np.ndarray] = []

    # YOLOX output is row-major, concatenated in stride order 8, 16, 32.
    for stride in STRIDES:
        grid_height = IMAGE_SIZE // stride
        grid_width = IMAGE_SIZE // stride
        grid_y, grid_x = np.meshgrid(
            np.arange(grid_height, dtype=np.float32),
            np.arange(grid_width, dtype=np.float32),
            indexing="ij",
        )
        grid = np.stack((grid_x, grid_y), axis=-1).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(
            np.full((1, grid.shape[1], 1), stride, dtype=np.float32)
        )

    return np.concatenate(grids, axis=1), np.concatenate(expanded_strides, axis=1)


def _get_session() -> ort.InferenceSession:
    global _SESSION, _INPUT_NAME, _OUTPUT_NAME, _GRID, _EXPANDED_STRIDES
    if _SESSION is not None:
        return _SESSION

    with _SESSION_LOCK:
        if _SESSION is None:
            model_path = _ensure_model()
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, int(os.getenv("VISION_INFERENCE_THREADS", "2")))
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            session = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if len(inputs) != 1 or inputs[0].name != "images":
                raise RuntimeError(
                    f"Unexpected YOLOX-Nano ONNX input contract: "
                    f"{[(item.name, item.shape, item.type) for item in inputs]}"
                )
            if inputs[0].shape != [1, 3, IMAGE_SIZE, IMAGE_SIZE] or inputs[0].type != "tensor(float)":
                raise RuntimeError(
                    f"Unexpected YOLOX-Nano input shape/type: {inputs[0].shape} / {inputs[0].type}"
                )
            if len(outputs) != 1 or outputs[0].name != "output":
                raise RuntimeError(
                    f"Unexpected YOLOX-Nano ONNX output contract: "
                    f"{[(item.name, item.shape, item.type) for item in outputs]}"
                )
            if outputs[0].shape != [1, 3549, 85] or outputs[0].type != "tensor(float)":
                raise RuntimeError(
                    f"Unexpected YOLOX-Nano output shape/type: {outputs[0].shape} / {outputs[0].type}"
                )

            _INPUT_NAME = inputs[0].name
            _OUTPUT_NAME = outputs[0].name
            _GRID, _EXPANDED_STRIDES = _build_grid()
            _SESSION = session
            logger.info(
                "Loaded %s on CPU (input=%s %s, output=%s %s)",
                MODEL_NAME,
                inputs[0].name,
                inputs[0].shape,
                outputs[0].name,
                outputs[0].shape,
            )

    return _SESSION


def _letterbox(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize with top-left anchoring and pad right/bottom with 114 (YOLOX export contract)."""
    height, width = frame.shape[:2]
    scale = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized_width = max(1, int(width * scale))
    resized_height = max(1, int(height * scale))
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )

    canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 114, dtype=np.uint8)
    canvas[:resized_height, :resized_width] = resized

    # This export expects raw 0-255 BGR, NCHW float32; do not RGB-convert or normalize.
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, scale


def _decode_predictions(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode YOLOX [1,3549,85] outputs into input-space boxes and class scores."""
    if raw.shape != (1, 3549, 85):
        raise RuntimeError(f"Unexpected YOLOX-Nano output tensor shape: {raw.shape}")
    assert _GRID is not None and _EXPANDED_STRIDES is not None

    predictions = raw.copy()
    predictions[..., :2] = (predictions[..., :2] + _GRID) * _EXPANDED_STRIDES
    predictions[..., 2:4] = (
        np.exp(np.clip(predictions[..., 2:4], -10.0, 10.0)) * _EXPANDED_STRIDES
    )

    center_x = predictions[0, :, 0]
    center_y = predictions[0, :, 1]
    box_width = predictions[0, :, 2]
    box_height = predictions[0, :, 3]

    boxes = np.empty((predictions.shape[1], 4), dtype=np.float32)
    boxes[:, 0] = center_x - box_width / 2
    boxes[:, 1] = center_y - box_height / 2
    boxes[:, 2] = center_x + box_width / 2
    boxes[:, 3] = center_y + box_height / 2

    # This ONNX export already applies sigmoid to objectness and class logits.
    class_scores = predictions[0, :, 5:85]
    scores = predictions[0, :, 4:5] * class_scores
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(scores.shape[0]), class_ids]
    return boxes, confidences, class_ids


def _class_aware_nms(
    boxes: list[list[float]],
    scores: list[float],
    class_ids: list[int],
    score_threshold: float,
    nms_threshold: float,
) -> list[int]:
    """Apply NMS independently per class so overlapping classes don't suppress each other."""
    keep_indices: list[int] = []
    for class_id in sorted(set(class_ids)):
        source_indices = [index for index, value in enumerate(class_ids) if value == class_id]
        class_boxes = [boxes[index] for index in source_indices]
        class_scores = [scores[index] for index in source_indices]
        keep = cv2.dnn.NMSBoxes(
            class_boxes,
            class_scores,
            float(score_threshold),
            float(nms_threshold),
        )
        if keep is None or len(keep) == 0:
            continue
        local_indices = np.asarray(keep).reshape(-1).tolist()
        keep_indices.extend(source_indices[index] for index in local_indices)
    return sorted(set(keep_indices), key=lambda index: scores[index], reverse=True)


def detect_objects(
    frame: np.ndarray,
    confidence_threshold: float | None = None,
) -> tuple[list[dict], str]:
    """Return original-frame boxes, COCO-80 class labels and confidence scores."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot run object detection on an empty video frame.")

    session = _get_session()
    threshold = CONFIDENCE_THRESHOLD if confidence_threshold is None else confidence_threshold
    frame_height, frame_width = frame.shape[:2]

    tensor, scale = _letterbox(frame)
    raw = session.run([_OUTPUT_NAME], {_INPUT_NAME: tensor})[0]
    boxes, scores, class_ids = _decode_predictions(np.asarray(raw))

    selected = np.where(np.isfinite(scores) & (scores >= threshold))[0]
    if selected.size == 0:
        return [], MODEL_NAME

    candidate_boxes: list[list[float]] = []
    candidate_scores: list[float] = []
    candidate_classes: list[int] = []

    for index in selected:
        x1, y1, x2, y2 = (boxes[index] / scale).tolist()
        x1 = min(max(x1, 0.0), float(frame_width))
        y1 = min(max(y1, 0.0), float(frame_height))
        x2 = min(max(x2, 0.0), float(frame_width))
        y2 = min(max(y2, 0.0), float(frame_height))
        if x2 <= x1 or y2 <= y1:
            continue

        candidate_boxes.append([x1, y1, x2 - x1, y2 - y1])
        candidate_scores.append(float(scores[index]))
        candidate_classes.append(int(class_ids[index]))

    if not candidate_boxes:
        return [], MODEL_NAME

    # Suppress duplicate boxes within a class without allowing a nearby
    # person/bicycle/etc. to suppress a distinct car detection.
    keep_indices = _class_aware_nms(
        candidate_boxes,
        candidate_scores,
        candidate_classes,
        float(threshold),
        float(NMS_THRESHOLD),
    )

    detections: list[dict] = []
    for index in keep_indices:
        x, y, width, height = candidate_boxes[index]
        class_id = candidate_classes[index]
        detections.append(
            {
                "class_id": class_id,
                "class_name": COCO_NAMES[class_id],
                "confidence": round(candidate_scores[index], 5),
                "x1": round(x, 2),
                "y1": round(y, 2),
                "x2": round(x + width, 2),
                "y2": round(y + height, 2),
            }
        )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return detections[:MAX_DETECTIONS_PER_FRAME], MODEL_NAME
