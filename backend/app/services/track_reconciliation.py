"""Conservatively reconcile fragmented tracker IDs into video-local object identities."""
from __future__ import annotations

import math
from collections import Counter
from statistics import median


MAX_FRAGMENT_GAP_SECONDS = 0.75
OVERLAP_TIME_TOLERANCE_SECONDS = 0.35
MAX_FRAGMENT_SIZE_RATIO = 2.0


def _class_key(observations: list[dict]) -> tuple[str, object]:
    first = observations[0]
    if first.get("class_id") is not None:
        return ("id", int(first["class_id"]))
    return ("name", str(first.get("class_name", "object")).strip().casefold())


def _center(item: dict) -> tuple[float, float]:
    return (
        (float(item["x1"]) + float(item["x2"])) / 2.0,
        (float(item["y1"]) + float(item["y2"])) / 2.0,
    )


def _dimensions(item: dict) -> tuple[float, float]:
    return (
        max(1.0, float(item["x2"]) - float(item["x1"])),
        max(1.0, float(item["y2"]) - float(item["y1"])),
    )


def _box_iou(first: dict, second: dict) -> float:
    left = max(float(first["x1"]), float(second["x1"]))
    top = max(float(first["y1"]), float(second["y1"]))
    right = min(float(first["x2"]), float(second["x2"]))
    bottom = min(float(first["y2"]), float(second["y2"]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_width, first_height = _dimensions(first)
    second_width, second_height = _dimensions(second)
    union = first_width * first_height + second_width * second_height - intersection
    return intersection / union if union > 0 else 0.0


def _normalised_center_distance(first: dict, second: dict) -> float:
    first_x, first_y = _center(first)
    second_x, second_y = _center(second)
    first_width, first_height = _dimensions(first)
    second_width, second_height = _dimensions(second)
    average_diagonal = (
        math.hypot(first_width, first_height)
        + math.hypot(second_width, second_height)
    ) / 2.0
    return math.hypot(first_x - second_x, first_y - second_y) / max(18.0, average_diagonal)


def _size_ratio(first: dict, second: dict) -> float:
    first_width, first_height = _dimensions(first)
    second_width, second_height = _dimensions(second)
    return max(
        first_width / second_width,
        second_width / first_width,
        first_height / second_height,
        second_height / first_height,
    )


def _colour_signature(observations: list[dict]) -> tuple[str, float]:
    colours = [
        str(item.get("appearance", {}).get("dominant_color", "unclear"))
        for item in observations
    ]
    colours = [value for value in colours if value not in ("", "unclear", "None")]
    if not colours:
        return "unclear", 0.0
    counts = Counter(colours)
    colour, count = counts.most_common(1)[0]
    return colour, count / len(colours)


def _colours_compatible(first: list[dict], second: list[dict]) -> bool:
    first_colour, first_consistency = _colour_signature(first)
    second_colour, second_consistency = _colour_signature(second)
    # Do not let uncertain, small, or partially occluded crops veto a match.
    if first_colour == "unclear" or second_colour == "unclear":
        return True
    if min(first_consistency, second_consistency) < 0.55:
        return True
    return first_colour == second_colour


def _interleaved_match_score(
    first: list[dict],
    second: list[dict],
    fps: float,
) -> float | None:
    """Match alternating IDs only when their boxes repeatedly overlap strongly."""
    first_frames = {int(item["frame_number"]) for item in first}
    second_frames = {int(item["frame_number"]) for item in second}
    if first_frames & second_frames:
        # Two same-class detections in the same frame are distinct observations.
        return None

    shorter, longer = (first, second) if len(first) <= len(second) else (second, first)
    tolerance = max(1, int(math.ceil(fps * OVERLAP_TIME_TOLERANCE_SECONDS)))
    measurements: list[tuple[float, float, float]] = []

    for item in shorter:
        frame_number = int(item["frame_number"])
        nearby = [
            other for other in longer
            if abs(int(other["frame_number"]) - frame_number) <= tolerance
        ]
        if not nearby:
            continue
        best = min(
            nearby,
            key=lambda other: (
                _normalised_center_distance(item, other),
                -_box_iou(item, other),
            ),
        )
        measurements.append((
            _box_iou(item, best),
            _normalised_center_distance(item, best),
            _size_ratio(item, best),
        ))

    required_pairs = max(2, int(math.ceil(len(shorter) * 0.65)))
    if len(measurements) < required_pairs:
        return None

    median_iou = median(value[0] for value in measurements)
    median_distance = median(value[1] for value in measurements)
    median_size_ratio = median(value[2] for value in measurements)
    if median_size_ratio > MAX_FRAGMENT_SIZE_RATIO:
        return None
    if not (
        median_iou >= 0.50
        or (median_iou >= 0.35 and median_distance <= 0.20)
    ):
        return None
    return (1.0 - median_iou) + median_distance


def _sequential_match_score(
    earlier: list[dict],
    later: list[dict],
    fps: float,
) -> float | None:
    """Join a short, spatially continuous fragment after a track disappears."""
    last = earlier[-1]
    first = later[0]
    gap_frames = int(first["frame_number"]) - int(last["frame_number"])
    gap_seconds = gap_frames / fps
    if gap_frames <= 0 or gap_seconds > MAX_FRAGMENT_GAP_SECONDS:
        return None

    if _size_ratio(last, first) > MAX_FRAGMENT_SIZE_RATIO:
        return None

    last_x, last_y = _center(last)
    predicted_x, predicted_y = last_x, last_y
    if len(earlier) >= 2:
        previous = earlier[-2]
        previous_frame = int(previous["frame_number"])
        elapsed_frames = max(1, int(last["frame_number"]) - previous_frame)
        previous_x, previous_y = _center(previous)
        velocity_x = (last_x - previous_x) / elapsed_frames
        velocity_y = (last_y - previous_y) / elapsed_frames
        shift_x = velocity_x * gap_frames
        shift_y = velocity_y * gap_frames
        diagonal = math.hypot(*_dimensions(last))
        shift_length = math.hypot(shift_x, shift_y)
        max_shift = max(12.0, diagonal * 0.75)
        if shift_length > max_shift:
            scale = max_shift / shift_length
            shift_x *= scale
            shift_y *= scale
        predicted_x += shift_x
        predicted_y += shift_y

    first_x, first_y = _center(first)
    diagonal = (
        math.hypot(*_dimensions(last)) + math.hypot(*_dimensions(first))
    ) / 2.0
    normalised_distance = math.hypot(
        predicted_x - first_x, predicted_y - first_y
    ) / max(18.0, diagonal)
    overlap = _box_iou(last, first)

    # A short gap is not enough on its own: the object must remain near its
    # predicted path or substantially overlap its last observed box.
    if normalised_distance > 0.60:
        return None
    if normalised_distance > 0.38 and overlap < 0.35:
        return None
    return normalised_distance + 0.25 * (1.0 - overlap)


def _pair_match_score(
    first_id: int,
    first: list[dict],
    second_id: int,
    second: list[dict],
    fps: float,
) -> float | None:
    if not first or not second or _class_key(first) != _class_key(second):
        return None
    if not _colours_compatible(first, second):
        return None

    first_order = (int(first[0]["frame_number"]), int(first_id))
    second_order = (int(second[0]["frame_number"]), int(second_id))
    earlier, later = (first, second) if first_order < second_order else (second, first)

    if int(earlier[-1]["frame_number"]) < int(later[0]["frame_number"]):
        return _sequential_match_score(earlier, later, fps)
    return _interleaved_match_score(earlier, later, fps)


def reconcile_track_fragments(
    track_history: dict[int, list[dict]],
    fps: float,
) -> tuple[dict[int, list[dict]], dict[int, int], int]:
    """Combine only strongly supported fragments; return histories and old-to-new IDs.

    Detection policy and ByteTrack itself are left unchanged. The returned
    canonical ID is the ID of the earliest fragment in each reconciled group.
    """
    safe_fps = float(fps) if math.isfinite(float(fps)) and float(fps) > 0 else 25.0
    ordered_tracks = {
        int(track_id): sorted(observations, key=lambda item: int(item["frame_number"]))
        for track_id, observations in track_history.items()
        if observations
    }
    track_ids = list(ordered_tracks)
    candidates: list[tuple[float, int, int]] = []

    for index, first_id in enumerate(track_ids):
        for second_id in track_ids[index + 1:]:
            first = ordered_tracks[first_id]
            second = ordered_tracks[second_id]
            score = _pair_match_score(first_id, first, second_id, second, safe_fps)
            if score is not None:
                first_order = (int(first[0]["frame_number"]), first_id)
                second_order = (int(second[0]["frame_number"]), second_id)
                earlier_id, later_id = (
                    (first_id, second_id) if first_order < second_order else (second_id, first_id)
                )
                candidates.append((score, earlier_id, later_id))

    # A fragment can have only one predecessor and one successor. This stops
    # one busy track from absorbing multiple nearby objects.
    candidates.sort()
    predecessor: dict[int, int] = {}
    successor: dict[int, int] = {}
    for _, earlier_id, later_id in candidates:
        if earlier_id in successor or later_id in predecessor:
            continue
        successor[earlier_id] = later_id
        predecessor[later_id] = earlier_id

    groups: dict[int, list[int]] = {}
    for track_id in track_ids:
        root = track_id
        while root in predecessor:
            root = predecessor[root]
        groups.setdefault(root, []).append(track_id)

    reconciled: dict[int, list[dict]] = {}
    old_to_new: dict[int, int] = {}
    merged_fragments = 0
    for canonical_id, members in groups.items():
        combined = [
            item
            for member_id in members
            for item in ordered_tracks[member_id]
        ]
        combined.sort(key=lambda item: (int(item["frame_number"]), float(item.get("confidence", 0.0))))
        reconciled[canonical_id] = combined
        for member_id in members:
            old_to_new[member_id] = canonical_id
        merged_fragments += max(0, len(members) - 1)

    reconciled = dict(sorted(
        reconciled.items(),
        key=lambda pair: (int(pair[1][0]["frame_number"]), int(pair[0])),
    ))
    return reconciled, old_to_new, merged_fragments
