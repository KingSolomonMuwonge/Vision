"""Build evidence-based visual identity profiles for confirmed video tracks."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from statistics import median

import cv2
import numpy as np

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "train", "boat"}
MAX_PATH_POINTS = 100


def _color_name(hsv_region: np.ndarray) -> tuple[str, float]:
    """Estimate the dominant visible color from a central object crop.

    The returned consistency is a pixel-histogram share, not a calibrated
    probability. Neutral colors are handled separately from chromatic hues.
    """
    pixels = hsv_region.reshape(-1, 3)
    if pixels.size == 0:
        return "unclear", 0.0

    saturation = pixels[:, 1].astype(np.float32)
    value = pixels[:, 2].astype(np.float32)
    chromatic = (saturation >= 38) & (value >= 32)
    chromatic_share = float(np.count_nonzero(chromatic)) / max(1, len(pixels))

    if chromatic_share < 0.16:
        median_value = float(np.median(value))
        if median_value < 48:
            return "black", max(0.0, 1.0 - median_value / 96.0)
        if median_value > 210:
            return "white", min(1.0, median_value / 255.0)
        if median_value > 145:
            return "silver", min(1.0, median_value / 255.0)
        return "gray", 0.65

    colored = pixels[chromatic]
    hue_bins = np.clip((colored[:, 0].astype(np.int32) // 10), 0, 17)
    counts = np.bincount(hue_bins, minlength=18)
    dominant_bin = int(np.argmax(counts))
    selected = colored[hue_bins == dominant_bin]
    hue = float(np.median(selected[:, 0]))
    median_value = float(np.median(selected[:, 2]))
    median_saturation = float(np.median(selected[:, 1]))

    if hue < 8 or hue >= 170:
        name = "red"
    elif hue < 20:
        name = "orange"
    elif hue < 34:
        name = "yellow"
    elif hue < 86:
        name = "green"
    elif hue < 130:
        name = "blue"
    elif hue < 158:
        name = "purple"
    else:
        name = "red"

    if name in {"orange", "yellow"} and median_value < 112:
        name = "brown"
    elif name in {"orange", "yellow"} and median_saturation < 100 and median_value > 175:
        name = "beige"

    consistency = float(counts[dominant_bin]) / max(1, len(colored))
    return name, round(consistency, 3)


def _shape_description(class_name: str, aspect_ratio: float) -> str:
    name = class_name.casefold()
    if name in VEHICLE_CLASSES:
        if aspect_ratio >= 2.0:
            return "long, wide silhouette"
        if aspect_ratio >= 1.25:
            return "balanced vehicle silhouette"
        return "tall or front-facing silhouette"
    if name == "person":
        if aspect_ratio <= 0.65:
            return "tall, narrow silhouette"
        if aspect_ratio <= 1.0:
            return "upright silhouette"
        return "wide silhouette"
    if aspect_ratio >= 1.4:
        return "wide silhouette"
    if aspect_ratio <= 0.72:
        return "tall silhouette"
    return "balanced silhouette"


def extract_visual_attributes(
    frame: np.ndarray,
    box: tuple[float, float, float, float],
    class_name: str,
    confidence: float = 1.0,
) -> dict:
    """Estimate appearance cues from a detector bounding box in one frame."""
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_width, x2), min(frame_height, y2)
    crop = frame[y1:y2, x1:x2]
    crop_height, crop_width = crop.shape[:2] if crop.size else (0, 0)

    if crop_width <= 1 or crop_height <= 1:
        return {
            "dominant_color": "unclear",
            "color_consistency": 0.0,
            "aspect_ratio": 0.0,
            "shape_description": "insufficient visual detail",
            "relative_size_percent": 0.0,
            "quality_score": 0.0,
        }

    aspect_ratio = crop_width / max(1.0, float(crop_height))
    area_percent = (crop_width * crop_height) / max(1.0, frame_width * frame_height) * 100.0

    # Focus on the centre of the object to reduce background contamination.
    if class_name.casefold() in VEHICLE_CLASSES:
        roi = crop[int(crop_height * 0.28):max(1, int(crop_height * 0.86)),
                   int(crop_width * 0.12):max(1, int(crop_width * 0.88))]
    elif class_name.casefold() == "person":
        roi = crop[int(crop_height * 0.16):max(1, int(crop_height * 0.90)),
                   int(crop_width * 0.16):max(1, int(crop_width * 0.84))]
    else:
        roi = crop[int(crop_height * 0.14):max(1, int(crop_height * 0.88)),
                   int(crop_width * 0.14):max(1, int(crop_width * 0.88))]
    if roi.size == 0:
        roi = crop

    # Bound the work for unusually large detections.
    roi_height, roi_width = roi.shape[:2]
    scale = min(1.0, 160.0 / max(roi_width, roi_height))
    if scale < 1.0:
        roi = cv2.resize(
            roi,
            (max(1, int(roi_width * scale)), max(1, int(roi_height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    dominant_color, color_consistency = _color_name(hsv)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    quality_score = math.sqrt(crop_width * crop_height) * max(0.05, float(confidence)) * math.log1p(
        max(0.0, sharpness)
    )

    return {
        "dominant_color": dominant_color,
        "color_consistency": color_consistency,
        "aspect_ratio": round(aspect_ratio, 3),
        "shape_description": _shape_description(class_name, aspect_ratio),
        "relative_size_percent": round(area_percent, 4),
        "quality_score": round(quality_score, 3),
    }


def build_object_identity_profiles(
    renderable_tracks: dict[int, list[dict]],
    fps: float,
    frame_width: int,
    frame_height: int,
    object_metadata: dict[int, dict] | None = None,
) -> list[dict]:
    """Summarise only confirmed tracks, preserving class-local display numbers."""
    safe_fps = fps if math.isfinite(fps) and fps > 0 else 25.0
    frame_area = max(1, frame_width * frame_height)
    profiles: list[dict] = []

    ordered_tracks = sorted(
        renderable_tracks.items(),
        key=lambda pair: (
            int(pair[1][0].get("frame_number", 0)),
            int(pair[0]),
        ),
    )
    for sequence, (tracking_id, raw_observations) in enumerate(ordered_tracks, start=1):
        observations = sorted(raw_observations, key=lambda item: int(item["frame_number"]))
        metadata = (object_metadata or {}).get(int(tracking_id), {})
        if not observations:
            continue

        first = observations[0]
        class_name = str(first["class_name"])
        class_tracking_id = int(first.get("class_tracking_id", tracking_id))
        ratios = [
            float(item["appearance"]["aspect_ratio"])
            for item in observations
            if item.get("appearance", {}).get("aspect_ratio", 0) > 0
        ]
        sizes = [
            float(item["appearance"]["relative_size_percent"])
            for item in observations
            if item.get("appearance", {}).get("relative_size_percent", 0) >= 0
        ]
        colors = [
            str(item["appearance"]["dominant_color"])
            for item in observations
            if item.get("appearance", {}).get("dominant_color") not in (None, "unclear")
        ]
        color_counts = Counter(colors)
        dominant_color = color_counts.most_common(1)[0][0] if color_counts else "unclear"
        color_consistency = (
            color_counts[dominant_color] / len(colors) if colors else 0.0
        )
        aspect_ratio = float(median(ratios)) if ratios else 0.0
        relative_size_percent = float(median(sizes)) if sizes else 0.0
        shape_description = _shape_description(class_name, aspect_ratio) if aspect_ratio else "insufficient visual detail"

        path_points = []
        for item in observations:
            x1, y1, x2, y2 = (float(item[key]) for key in ("x1", "y1", "x2", "y2"))
            path_points.append({
                "frame_number": int(item["frame_number"]),
                "timestamp_seconds": round(int(item["frame_number"]) / safe_fps, 3),
                "x": round(max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, frame_width))), 4),
                "y": round(max(0.0, min(1.0, ((y1 + y2) / 2.0) / max(1, frame_height))), 4),
                "box_width": round(max(0.0, x2 - x1) / max(1, frame_width), 4),
                "box_height": round(max(0.0, y2 - y1) / max(1, frame_height), 4),
            })

        if len(path_points) > MAX_PATH_POINTS:
            stride = math.ceil(len(path_points) / MAX_PATH_POINTS)
            sampled_path = path_points[::stride]
            if sampled_path[-1] != path_points[-1]:
                sampled_path.append(path_points[-1])
            path_points = sampled_path

        best_observation = max(
            observations,
            key=lambda item: float(item.get("appearance", {}).get("quality_score", 0.0)),
        )
        first_frame = int(first["frame_number"])
        last_frame = int(observations[-1]["frame_number"])
        average_confidence = sum(float(item["confidence"]) for item in observations) / len(observations)
        if relative_size_percent < 1.0:
            relative_size_label = "small in frame"
        elif relative_size_percent < 5.0:
            relative_size_label = "medium in frame"
        else:
            relative_size_label = "large in frame"

        visual_summary = (
            f"{dominant_color.title()} appearance · {shape_description} · "
            f"{aspect_ratio:.2f}:1 bounding-box ratio"
            if aspect_ratio else f"{dominant_color.title()} appearance · shape unclear"
        )

        vehicle_observations = [
            item.get("vehicle_recognition", {})
            for item in observations
            if item.get("vehicle_recognition", {}).get("make")
            or item.get("vehicle_recognition", {}).get("model")
        ]
        make_votes = Counter(
            str(item["make"]) for item in vehicle_observations
            if item.get("make") and float(item.get("make_confidence", 0.0)) >= 0.35
        )
        model_votes = Counter(
            str(item["model"]) for item in vehicle_observations
            if item.get("model") and float(item.get("model_confidence", 0.0)) >= 0.25
        )
        vehicle_make = make_votes.most_common(1)[0][0] if make_votes else None
        vehicle_model = model_votes.most_common(1)[0][0] if model_votes else None
        make_confidence_values = [
            float(item.get("make_confidence", 0.0)) for item in vehicle_observations
            if item.get("make") == vehicle_make
        ]
        model_confidence_values = [
            float(item.get("model_confidence", 0.0)) for item in vehicle_observations
            if item.get("model") == vehicle_model
        ]
        vehicle_dino_vectors = [
            item.get("vehicle_dino_embedding") for item in observations
            if item.get("vehicle_dino_embedding")
        ]
        vehicle_profile_confidence = (
            round(float(sum(make_confidence_values) / len(make_confidence_values)), 3)
            if make_confidence_values else 0.0
        )
        vehicle_make_consistency = round(make_votes[vehicle_make] / len(vehicle_observations), 3) if vehicle_make and vehicle_observations else 0.0
        vehicle_model_consistency = round(model_votes[vehicle_model] / len(vehicle_observations), 3) if vehicle_model and vehicle_observations else 0.0
        profiles.append({
            "tracking_id": int(tracking_id),
            "object_id": str(metadata.get("object_id", f"OBJ-{sequence:04d}")),
            "tracklet_count": int(metadata.get("tracklet_count", 1)),
            "tracklet_ids": [int(value) for value in metadata.get("tracklet_ids", [tracking_id])],
            "identity_confidence": float(metadata.get("identity_confidence", 1.0)),
            "identity_method": str(metadata.get("identity_method", "single confirmed tracking segment")),
            "identity_status": str(metadata.get("identity_status", "verified")),
            "class_id": int(first.get("class_id", -1)),
            "class_name": class_name,
            "class_tracking_id": class_tracking_id,
            "first_seen_seconds": round(first_frame / safe_fps, 3),
            "last_seen_seconds": round(last_frame / safe_fps, 3),
            "first_seen_frame": first_frame,
            "last_seen_frame": last_frame,
            "observation_count": len(observations),
            "average_confidence": round(average_confidence, 3),
            "dominant_color": dominant_color,
            "color_consistency": round(color_consistency, 3),
            "shape_description": shape_description,
            "aspect_ratio": round(aspect_ratio, 3),
            "relative_size_percent": round(relative_size_percent, 3),
            "relative_size_label": relative_size_label,
            "visual_summary": visual_summary,
            "vehicle_make": vehicle_make,
            "vehicle_model": vehicle_model,
            "vehicle_make_confidence": vehicle_profile_confidence,
            "vehicle_model_confidence": round(float(sum(model_confidence_values) / len(model_confidence_values)), 3) if model_confidence_values else 0.0,
            "vehicle_make_consistency": vehicle_make_consistency,
            "vehicle_model_consistency": vehicle_model_consistency,
            "vehicle_recognition_model": "VehicleDINO INT8" if vehicle_observations else None,
            "vehicle_recognition_observations": len(vehicle_observations),
            "vehicle_reid_embedding_samples": len(vehicle_dino_vectors),
            "sample_frame_number": int(best_observation["frame_number"]),
            "path": path_points,
            "identification_scope": "This video only",
            "limitations": [
                "Color is estimated from visible pixels and can change with lighting, distance and occlusion.",
                "Shape describes the detector bounding box, not the object's exact make or model.",
                "The current detector does not read registration plates or identify a real-world owner.",
                "Appearance re-identification is video-local and can still be uncertain for tiny, blurred, or heavily occluded objects.",
                "The identity match score is a heuristic similarity score, not a calibrated probability.",
            ],
        })

    return profiles


def save_track_thumbnail(
    capture: cv2.VideoCapture,
    observations: list[dict],
    destination: Path,
) -> bool:
    """Save a JPEG crop from the clearest sampled observation for this track."""
    if not observations:
        return False
    best = max(
        observations,
        key=lambda item: float(item.get("appearance", {}).get("quality_score", 0.0)),
    )
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(best["frame_number"]))
    ok, frame = capture.read()
    if not ok or frame is None:
        return False

    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(best[key]))) for key in ("x1", "y1", "x2", "y2"))
    width, height = max(1, x2 - x1), max(1, y2 - y1)
    pad_x, pad_y = int(width * 0.06), int(height * 0.06)
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(frame_width, x2 + pad_x), min(frame_height, y2 + pad_y)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False

    crop_height, crop_width = crop.shape[:2]
    scale = min(1.0, 480.0 / max(crop_width, crop_height))
    if scale < 1.0:
        crop = cv2.resize(
            crop,
            (max(1, int(crop_width * scale)), max(1, int(crop_height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(destination), crop, [cv2.IMWRITE_JPEG_QUALITY, 86]))
