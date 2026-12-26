"""Lightweight class-aware IoU multi-object tracker for sampled video frames.

Track IDs are stable within one analysis job. This deliberately avoids an
additional native dependency on the small Railway CPU service.
"""
from __future__ import annotations

from dataclasses import dataclass

IOU_MATCH_THRESHOLD = 0.20
MAX_MISSED_FRAMES = 2


def _iou(a: dict, b: dict) -> float:
    left = max(float(a["x1"]), float(b["x1"]))
    top = max(float(a["y1"]), float(b["y1"]))
    right = min(float(a["x2"]), float(b["x2"]))
    bottom = min(float(a["y2"]), float(b["y2"]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(a["x2"]) - float(a["x1"])) * max(0.0, float(a["y2"]) - float(a["y1"]))
    area_b = max(0.0, float(b["x2"]) - float(b["x1"])) * max(0.0, float(b["y2"]) - float(b["y1"]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    detection: dict
    missed: int = 0


class IoUTracker:
    """Greedy IoU association with class gating and short occlusion tolerance."""

    def __init__(
        self,
        iou_threshold: float = IOU_MATCH_THRESHOLD,
        max_missed_frames: int = MAX_MISSED_FRAMES,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def update(self, detections: list[dict]) -> list[dict]:
        """Return copied detections enriched with stable track_id values."""
        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for index, detection in enumerate(detections):
                if track.detection["class_id"] != detection["class_id"]:
                    continue
                overlap = _iou(track.detection, detection)
                if overlap >= self.iou_threshold:
                    candidates.append((overlap, track_id, index))

        candidates.sort(reverse=True)
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        output = [dict(item) for item in detections]

        for _, track_id, index in candidates:
            if track_id in matched_tracks or index in matched_detections:
                continue
            matched_tracks.add(track_id)
            matched_detections.add(index)
            self._tracks[track_id].detection = dict(detections[index])
            self._tracks[track_id].missed = 0
            output[index]["tracking_id"] = track_id

        for track_id in list(self._tracks):
            if track_id not in matched_tracks:
                self._tracks[track_id].missed += 1
                if self._tracks[track_id].missed > self.max_missed_frames:
                    del self._tracks[track_id]

        for index, detection in enumerate(detections):
            if index in matched_detections:
                continue
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _Track(track_id, dict(detection))
            output[index]["tracking_id"] = track_id

        return output

    @property
    def tracked_entity_count(self) -> int:
        return self._next_id - 1
