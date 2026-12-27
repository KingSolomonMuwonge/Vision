"""Video-local object re-identification across fragmented tracker tracklets."""
from __future__ import annotations

import math
from collections import Counter
from statistics import median

import numpy as np


VEHICLE_CLASSES = {"car", "bus", "truck"}
PERSON_CLASSES = {"person"}
MAX_REID_GAP_SECONDS = 10.0
VEHICLE_EMBEDDING_THRESHOLD = 0.82
PERSON_EMBEDDING_THRESHOLD = 0.78
SAME_FRAME_DUPLICATE_THRESHOLD = 0.94


def class_family(class_name: str) -> str:
    name = str(class_name).strip().casefold()
    if name in VEHICLE_CLASSES:
        return "road_vehicle"
    if name in PERSON_CLASSES:
        return "person"
    return name or "object"


def _unit_vector(value: object) -> np.ndarray | None:
    try:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size < 16 or not np.all(np.isfinite(vector)):
        return None
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-8 else None


def _cosine(first: object, second: object) -> float | None:
    a, b = _unit_vector(first), _unit_vector(second)
    if a is None or b is None or a.shape != b.shape:
        return None
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _embedding_samples(observations: list[dict], field: str = "reid_embedding") -> list[dict]:
    samples = []
    for item in observations:
        vector = _unit_vector(item.get(field))
        if vector is None:
            continue
        samples.append({
            "vector": vector,
            "quality": float(item.get("appearance", {}).get("quality_score", 0.0)),
            "frame": int(item["frame_number"]),
        })
    samples.sort(key=lambda value: (value["quality"], value["frame"]), reverse=True)
    return samples[:8]


def _embedding_similarity(first: list[dict], second: list[dict], field: str = "reid_embedding") -> float | None:
    a, b = _embedding_samples(first, field), _embedding_samples(second, field)
    if not a or not b:
        return None
    similarities = []
    for left in a[:5]:
        for right in b[:5]:
            if left["vector"].shape == right["vector"].shape:
                similarities.append(float(np.dot(left["vector"], right["vector"])))
    if not similarities:
        return None
    # A robust upper-middle score tolerates viewpoint changes without using
    # one isolated lucky crop as the entire identity decision.
    similarities.sort(reverse=True)
    selected = similarities[: min(5, len(similarities))]
    return float(median(selected))


def _histogram_similarity(first: list[dict], second: list[dict]) -> float | None:
    first_hist = [
        _unit_vector(item.get("colour_histogram"))
        for item in first
        if item.get("colour_histogram")
    ]
    second_hist = [
        _unit_vector(item.get("colour_histogram"))
        for item in second
        if item.get("colour_histogram")
    ]
    first_hist = [value for value in first_hist if value is not None]
    second_hist = [value for value in second_hist if value is not None]
    scores = [
        float(np.dot(a, b))
        for a in first_hist[:6]
        for b in second_hist[:6]
        if a.shape == b.shape
    ]
    return max(scores) if scores else None


def _stable_colour(observations: list[dict]) -> tuple[str, float]:
    colours = [
        str(item.get("appearance", {}).get("dominant_color", "unclear"))
        for item in observations
    ]
    colours = [value for value in colours if value not in ("", "unclear", "None")]
    if not colours:
        return "unclear", 0.0
    counts = Counter(colours)
    name, amount = counts.most_common(1)[0]
    return name, amount / len(colours)


def _class_vote(observations: list[dict]) -> tuple[int, str]:
    totals: dict[tuple[int, str], float] = {}
    for item in observations:
        key = (int(item.get("class_id", -1)), str(item.get("class_name", "object")))
        confidence = float(item.get("confidence", 0.0))
        quality = float(item.get("appearance", {}).get("quality_score", 0.0))
        weight = max(0.05, confidence) * (1.0 + min(1.0, math.log1p(max(0.0, quality)) / 12.0))
        totals[key] = totals.get(key, 0.0) + weight
    if not totals:
        return -1, "object"
    return max(totals.items(), key=lambda pair: (pair[1], pair[0][1]))[0]


def _centre(item: dict, stabilised: bool = True) -> tuple[float, float]:
    if stabilised and item.get("camera_center_x") is not None and item.get("camera_center_y") is not None:
        return float(item["camera_center_x"]), float(item["camera_center_y"])
    return (
        (float(item["x1"]) + float(item["x2"])) / 2.0,
        (float(item["y1"]) + float(item["y2"])) / 2.0,
    )


def _box_dimensions(item: dict) -> tuple[float, float]:
    return (
        max(1.0, float(item["x2"]) - float(item["x1"])),
        max(1.0, float(item["y2"]) - float(item["y1"])),
    )


def _iou(first: dict, second: dict) -> float:
    left = max(float(first["x1"]), float(second["x1"]))
    top = max(float(first["y1"]), float(second["y1"]))
    right = min(float(first["x2"]), float(second["x2"]))
    bottom = min(float(first["y2"]), float(second["y2"]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    a_width, a_height = _box_dimensions(first)
    b_width, b_height = _box_dimensions(second)
    union = a_width * a_height + b_width * b_height - intersection
    return intersection / union if union > 0 else 0.0


def _nearest_motion_distance(first: list[dict], second: list[dict], fps: float) -> tuple[float, float]:
    """Return best normalised distance for observations close in time."""
    tolerance_frames = max(1, int(math.ceil(fps * 1.0)))
    distances = []
    for item in first:
        nearest = min(
            second,
            key=lambda candidate: abs(int(candidate["frame_number"]) - int(item["frame_number"])),
        )
        gap = abs(int(nearest["frame_number"]) - int(item["frame_number"]))
        if gap > tolerance_frames:
            continue
        ax, ay = _centre(item)
        bx, by = _centre(nearest)
        aw, ah = _box_dimensions(item)
        bw, bh = _box_dimensions(nearest)
        diagonal = (math.hypot(aw, ah) + math.hypot(bw, bh)) / 2.0
        distance = math.hypot(ax - bx, ay - by) / max(18.0, diagonal)
        distances.append((distance, _iou(item, nearest)))
    if not distances:
        return float("inf"), 0.0
    distances.sort(key=lambda value: value[0])
    return float(median(value[0] for value in distances[: min(3, len(distances))])), float(
        median(value[1] for value in distances[: min(3, len(distances))])
    )


def _predicted_trajectory_distance(
    earlier: list[dict],
    later: list[dict],
    fps: float,
) -> float:
    """Predict the later segment's first position from camera-stabilised motion."""
    last = earlier[-1]
    gap_frames = max(0, int(later[0]["frame_number"]) - int(last["frame_number"]))
    last_x, last_y = _centre(last)
    recent = earlier[-4:]
    velocities: list[tuple[float, float]] = []
    for previous, current in zip(recent, recent[1:]):
        frame_delta = int(current["frame_number"]) - int(previous["frame_number"])
        if frame_delta <= 0:
            continue
        previous_x, previous_y = _centre(previous)
        current_x, current_y = _centre(current)
        velocities.append((
            (current_x - previous_x) / frame_delta,
            (current_y - previous_y) / frame_delta,
        ))
    if velocities:
        velocity_x = float(median(value[0] for value in velocities))
        velocity_y = float(median(value[1] for value in velocities))
    else:
        velocity_x = velocity_y = 0.0

    # Avoid unbounded extrapolation when a vehicle turns or changes speed.
    last_width, last_height = _box_dimensions(last)
    maximum_shift = max(30.0, math.hypot(last_width, last_height) * 12.0)
    shift_x = velocity_x * gap_frames
    shift_y = velocity_y * gap_frames
    shift_length = math.hypot(shift_x, shift_y)
    if shift_length > maximum_shift:
        scale = maximum_shift / shift_length
        shift_x *= scale
        shift_y *= scale

    predicted_x = last_x + shift_x
    predicted_y = last_y + shift_y
    observed_x, observed_y = _centre(later[0])
    later_width, later_height = _box_dimensions(later[0])
    reference_diagonal = (
        math.hypot(last_width, last_height)
        + math.hypot(later_width, later_height)
    ) / 2.0
    return math.hypot(predicted_x - observed_x, predicted_y - observed_y) / max(
        18.0, reference_diagonal
    )


def _same_frame_conflict(first: list[dict], second: list[dict]) -> tuple[bool, float]:
    second_by_frame = {int(item["frame_number"]): item for item in second}
    shared = []
    for item in first:
        other = second_by_frame.get(int(item["frame_number"]))
        if other is not None:
            shared.append((item, other))
    if not shared:
        return False, 0.0
    embeddings = []
    for left, right in shared:
        similarity = _cosine(left.get("reid_embedding"), right.get("reid_embedding"))
        if similarity is not None:
            embeddings.append((similarity, _iou(left, right)))
    if not embeddings:
        return True, 0.0
    best_similarity = max(value[0] for value in embeddings)
    best_overlap = max(value[1] for value in embeddings)
    # Simultaneous same-class boxes are separate objects. A cross-class duplicate
    # is only considered the same object at near-identical geometry and embedding.
    class_pairs = {
        (str(left.get("class_name", "")).casefold(), str(right.get("class_name", "")).casefold())
        for left, right in shared
    }
    exact_class_duplicate = all(left == right for left, right in class_pairs)
    if exact_class_duplicate:
        return True, best_similarity
    return not (best_similarity >= SAME_FRAME_DUPLICATE_THRESHOLD and best_overlap >= 0.86), best_similarity


def _vehicle_attributes_conflict(first: list[dict], second: list[dict]) -> bool:
    """Reject only repeated, high-confidence specialist attribute disagreement."""
    def stable_value(items: list[dict], key: str, confidence_key: str, threshold: float):
        votes = []
        for item in items:
            attributes = item.get("vehicle_recognition") or {}
            value = attributes.get(key)
            confidence = float(attributes.get(confidence_key, 0.0) or 0.0)
            if value and confidence >= threshold:
                votes.append(str(value).strip().casefold())
        if len(votes) < 2:
            return None
        counts = Counter(votes)
        value, count = counts.most_common(1)[0]
        return value if count >= 2 and count / len(votes) >= 0.67 else None

    first_make = stable_value(first, "make", "make_confidence", 0.75)
    second_make = stable_value(second, "make", "make_confidence", 0.75)
    if first_make and second_make and first_make != second_make:
        return True
    first_model = stable_value(first, "model", "model_confidence", 0.70)
    second_model = stable_value(second, "model", "model_confidence", 0.70)
    return bool(first_model and second_model and first_model != second_model)


def _tracklet_match(
    first: list[dict],
    second: list[dict],
    fps: float,
) -> tuple[float, str] | None:
    if not first or not second:
        return None
    first_class = class_family(str(first[0].get("class_name", "object")))
    second_class = class_family(str(second[0].get("class_name", "object")))
    if first_class != second_class:
        return None

    first = sorted(first, key=lambda item: int(item["frame_number"]))
    second = sorted(second, key=lambda item: int(item["frame_number"]))
    first_start, first_end = int(first[0]["frame_number"]), int(first[-1]["frame_number"])
    second_start, second_end = int(second[0]["frame_number"]), int(second[-1]["frame_number"])
    gap_frames = max(0, max(first_start, second_start) - min(first_end, second_end))
    if gap_frames / max(fps, 1.0) > MAX_REID_GAP_SECONDS:
        return None

    conflict, simultaneous_similarity = _same_frame_conflict(first, second)
    if conflict or (first_class == "road_vehicle" and _vehicle_attributes_conflict(first, second)):
        return None

    osnet_score = _embedding_similarity(first, second)
    vehicle_dino_score = _embedding_similarity(first, second, "vehicle_dino_embedding")
    if osnet_score is not None:
        embedding_score = osnet_score
        embedding_basis = (
            f"OSNet ReID + VehicleDINO corroboration ({vehicle_dino_score:.2f})"
            if vehicle_dino_score is not None else "OSNet ReID"
        )
    elif vehicle_dino_score is not None and vehicle_dino_score >= 0.92:
        embedding_score = vehicle_dino_score
        embedding_basis = "high-confidence VehicleDINO ReID"
    else:
        embedding_score = None
        embedding_basis = "no calibrated ReID embedding"
    histogram_score = _histogram_similarity(first, second)
    first_colour, first_colour_quality = _stable_colour(first)
    second_colour, second_colour_quality = _stable_colour(second)
    colours_disagree = (
        first_colour != "unclear"
        and second_colour != "unclear"
        and min(first_colour_quality, second_colour_quality) >= 0.65
        and first_colour != second_colour
    )

    if embedding_score is not None:
        threshold = VEHICLE_EMBEDDING_THRESHOLD if first_class == "road_vehicle" else PERSON_EMBEDDING_THRESHOLD
        if embedding_score < threshold:
            return None
        if colours_disagree and embedding_score < threshold + 0.08:
            return None
        if histogram_score is not None and histogram_score < 0.08 and embedding_score < threshold + 0.06:
            return None
        motion_distance, overlap = _nearest_motion_distance(first, second, fps)
        frame_gap_seconds = min(
            abs(first_start - second_end),
            abs(second_start - first_end),
        ) / max(fps, 1.0)
        earlier, later = (first, second) if first_end < second_start else (second, first)
        if frame_gap_seconds <= 1.25:
            trajectory_distance = motion_distance
        else:
            trajectory_distance = _predicted_trajectory_distance(earlier, later, fps)
        time_intervals_overlap = max(first_start, second_start) <= min(first_end, second_end)
        if time_intervals_overlap and trajectory_distance > 0.25 and overlap < 0.55:
            return None
        # A good visual match must still be consistent with the camera-stabilised
        # trajectory. This prevents two similar parked cars from being merged
        # merely because their embeddings and body colours look alike.
        maximum_trajectory_distance = 2.0
        if trajectory_distance > maximum_trajectory_distance:
            return None
        score = 0.68 * embedding_score + 0.16 * (histogram_score or 0.0)
        score += 0.16 * max(0.0, 1.0 - min(trajectory_distance, 1.0))
        if simultaneous_similarity:
            score = max(score, 0.94)
        return float(score), f"{first_class} {embedding_basis} + colour + motion"

    # Without a learned embedding, only person/road-vehicle tracklets have a
    # conservative short-gap fallback. Other COCO classes stay separate until
    # a class-appropriate ReID model is available. Colour alone is never enough.
    if first_class not in {"road_vehicle", "person"}:
        return None
    if colours_disagree or histogram_score is None or histogram_score < 0.92:
        return None
    motion_distance, overlap = _nearest_motion_distance(first, second, fps)
    frame_gap_seconds = min(
        abs(first_start - second_end),
        abs(second_start - first_end),
    ) / max(fps, 1.0)
    if frame_gap_seconds > 0.65 or (motion_distance > 0.20 and overlap < 0.75):
        return None
    return 0.76, f"{first_class} short-gap motion + colour fallback"


def _clusters_conflict(
    first_members: list[int],
    second_members: list[int],
    tracks: dict[int, list[dict]],
    fps: float,
) -> bool:
    for first_id in first_members:
        for second_id in second_members:
            conflict, _ = _same_frame_conflict(tracks[first_id], tracks[second_id])
            if conflict:
                return True
    return False


def reconcile_object_tracklets(
    tracklets: dict[int, list[dict]],
    fps: float,
) -> tuple[dict[int, list[dict]], dict[int, int], dict[int, dict], int]:
    """Merge strongly matching tracklets while preventing simultaneous identity collisions."""
    safe_fps = float(fps) if math.isfinite(float(fps)) and float(fps) > 0 else 25.0
    tracks = {
        int(track_id): sorted(observations, key=lambda item: int(item["frame_number"]))
        for track_id, observations in tracklets.items()
        if observations
    }
    ids = list(tracks)
    candidates: list[tuple[float, int, int, str]] = []
    for index, first_id in enumerate(ids):
        for second_id in ids[index + 1:]:
            match = _tracklet_match(tracks[first_id], tracks[second_id], safe_fps)
            if match is None:
                continue
            score, basis = match
            candidates.append((score, first_id, second_id, basis))

    candidates.sort(reverse=True)
    parent = {track_id: track_id for track_id in ids}
    members = {track_id: [track_id] for track_id in ids}
    accepted_scores: dict[int, list[float]] = {track_id: [] for track_id in ids}
    accepted_bases: dict[int, set[str]] = {track_id: set() for track_id in ids}

    def root(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for score, first_id, second_id, basis in candidates:
        first_root, second_root = root(first_id), root(second_id)
        if first_root == second_root:
            continue
        if _clusters_conflict(members[first_root], members[second_root], tracks, safe_fps):
            continue
        # Earliest tracklet ID is not necessarily earliest time; choose the
        # canonical root by first observed frame, then by original tracker ID.
        first_key = min(
            (int(tracks[item][0]["frame_number"]), item) for item in members[first_root]
        )
        second_key = min(
            (int(tracks[item][0]["frame_number"]), item) for item in members[second_root]
        )
        if first_key <= second_key:
            canonical, absorbed = first_root, second_root
        else:
            canonical, absorbed = second_root, first_root
        parent[absorbed] = canonical
        members[canonical].extend(members.pop(absorbed))
        accepted_scores[canonical].extend(accepted_scores.pop(absorbed, []))
        accepted_scores[canonical].append(score)
        accepted_bases[canonical].update(accepted_bases.pop(absorbed, set()))
        accepted_bases[canonical].add(basis)

    groups: dict[int, list[int]] = {}
    for track_id in ids:
        groups.setdefault(root(track_id), []).append(track_id)

    reconciled: dict[int, list[dict]] = {}
    old_to_new: dict[int, int] = {}
    metadata: dict[int, dict] = {}
    merged_tracklets = 0
    ordered_groups = sorted(
        groups.items(),
        key=lambda pair: min((int(tracks[item][0]["frame_number"]), item) for item in pair[1]),
    )
    for sequence, (canonical_id, group_ids) in enumerate(ordered_groups, start=1):
        combined = [
            observation
            for track_id in group_ids
            for observation in tracks[track_id]
        ]
        combined.sort(key=lambda item: (int(item["frame_number"]), float(item.get("confidence", 0.0))))
        class_id, class_name = _class_vote(combined)
        for item in combined:
            # Keep the physical identity stable if the detector flips between
            # bus and truck on different views of the same heavy vehicle.
            item["class_id"] = class_id
            item["class_name"] = class_name
        reconciled[canonical_id] = combined
        for track_id in group_ids:
            old_to_new[track_id] = canonical_id
        scores = accepted_scores.get(canonical_id, [])
        bases = sorted(accepted_bases.get(canonical_id, set()))
        metadata[canonical_id] = {
            "object_id": f"OBJ-{sequence:04d}",
            "tracklet_count": len(group_ids),
            "tracklet_ids": sorted(group_ids),
            "identity_confidence": round(float(median(scores)), 3) if scores else 1.0,
            "identity_method": " + ".join(bases) if bases else "single confirmed tracklet",
        }
        merged_tracklets += max(0, len(group_ids) - 1)

    return reconciled, old_to_new, metadata, merged_tracklets


def camera_stabilised_center(item: dict) -> tuple[float, float]:
    return _centre(item, stabilised=True)



def _candidate_has_enough_identity_evidence(observations: list[dict], fps: float) -> bool:
    """Require two quality embeddings from the same model at least 0.5s apart.

    VehicleDINO and OSNet embeddings occupy different vector spaces and must
    never be mixed. A road vehicle can use either specialist; people continue
    to require the person OSNet model.
    """
    # Four detections plus two well-separated learned embeddings are enough
    # for a short, clean tracklet. The independent-embedding and 0.5s checks
    # below remain mandatory, so a few adjacent boxes alone cannot verify it.
    if len(observations) < 4:
        return False
    safe_fps = max(1.0, float(fps))
    family = class_family(str(observations[0].get("class_name", "object")))
    fields = (
        ("reid_embedding", "vehicle_dino_embedding")
        if family == "road_vehicle" else
        ("reid_embedding",) if family == "person" else
        ()
    )
    for field in fields:
        embeddings = _embedding_samples(observations, field)
        reliable = [sample for sample in embeddings if sample["quality"] > 0]
        # Adjacent duplicate crops are not enough to verify a physical identity.
        if len(reliable) >= 2:
            frame_span = max(sample["frame"] for sample in reliable) - min(
                sample["frame"] for sample in reliable
            )
            if frame_span / safe_fps >= 0.5:
                return True
    return False


def verify_tracklets_against_profile_registry(
    tracklets: dict[int, list[dict]],
    fps: float,
) -> tuple[dict[int, list[dict]], dict[int, int], dict[int, dict], int, dict]:
    """Sequential identity gate: compare each candidate with canonical profiles before creating one.

    Strong matches update an existing profile. Borderline candidates remain visible
    as provisional identities; they are never silently merged or promoted.
    """
    safe_fps = float(fps) if math.isfinite(float(fps)) and float(fps) > 0 else 25.0
    tracks = {
        int(track_id): sorted(items, key=lambda item: int(item["frame_number"]))
        for track_id, items in tracklets.items() if items
    }
    ordered = sorted(tracks, key=lambda key: (int(tracks[key][0]["frame_number"]), key))
    registry: list[dict] = []
    mapping: dict[int, int] = {}
    decisions: list[dict] = []
    merged = 0

    for track_id in ordered:
        candidate = tracks[track_id]
        comparisons = []
        borderline = False
        for profile in registry:
            existing = profile["observations"]
            conflict, _ = _same_frame_conflict(candidate, existing)
            if conflict:
                comparisons.append({
                    "object_id": profile["object_id"], "score": 0.0,
                    "decision": "conflict", "reason": "simultaneous distinct detections",
                })
                continue
            match = _tracklet_match(existing, candidate, safe_fps)
            if match is not None:
                score, basis = match
                comparisons.append({
                    "object_id": profile["object_id"], "score": round(float(score), 3),
                    "decision": "match" if score >= 0.75 else "uncertain",
                    "reason": basis,
                })
                if score < 0.75:
                    borderline = True
            else:
                family_a = class_family(str(existing[0].get("class_name", "object")))
                family_b = class_family(str(candidate[0].get("class_name", "object")))
                if family_a == family_b:
                    appearance_score = _embedding_similarity(existing, candidate)
                    vehicle_dino_score = _embedding_similarity(existing, candidate, "vehicle_dino_embedding")
                    histogram_score = _histogram_similarity(existing, candidate)
                    threshold = VEHICLE_EMBEDDING_THRESHOLD if family_a == "road_vehicle" else PERSON_EMBEDDING_THRESHOLD
                    if (
                        (appearance_score is not None and appearance_score >= threshold - 0.08)
                        or (family_a == "road_vehicle" and vehicle_dino_score is not None and vehicle_dino_score >= 0.84)
                    ):
                        borderline = True
                        best_appearance_score = (
                            appearance_score if appearance_score is not None else vehicle_dino_score
                        )
                        comparisons.append({
                            "object_id": profile["object_id"],
                            "score": round(float(best_appearance_score), 3),
                            "decision": "uncertain",
                            "reason": "appearance is close but motion or secondary evidence did not pass",
                            "osnet_similarity": round(float(appearance_score), 3) if appearance_score is not None else None,
                            "vehicle_dino_similarity": round(float(vehicle_dino_score), 3) if vehicle_dino_score is not None else None,
                            "colour_similarity": round(float(histogram_score), 3) if histogram_score is not None else None,
                        })
                    else:
                        # Colour histograms are intentionally corroborative only.
                        # Similar colour cannot identify two objects as the same,
                        # nor should it quarantine a well-supported new identity:
                        # common paint colours and scene illumination create many
                        # unrelated high histogram scores.
                        comparisons.append({
                            "object_id": profile["object_id"],
                            "score": round(float(histogram_score), 3) if histogram_score is not None else None,
                            "decision": "no_match",
                            "reason": (
                                "colour similarity is corroborative only; learned appearance did not pass"
                                if histogram_score is not None and histogram_score >= 0.88 else
                                "identity evidence below threshold"
                            ),
                        })
                else:
                    comparisons.append({
                        "object_id": profile["object_id"], "score": None,
                        "decision": "no_match", "reason": "different object class family",
                    })

        strong = [
            item for item in comparisons
            if item["decision"] == "match" and item["score"] is not None
        ]
        strong.sort(key=lambda item: item["score"], reverse=True)
        if strong:
            chosen_id = next(
                profile["tracking_id"] for profile in registry
                if profile["object_id"] == strong[0]["object_id"]
            )
            profile = next(item for item in registry if item["tracking_id"] == chosen_id)
            profile["observations"].extend(candidate)
            profile["observations"].sort(key=lambda item: int(item["frame_number"]))
            if _candidate_has_enough_identity_evidence(profile["observations"], safe_fps):
                profile["status"] = "verified"
            profile["tracklet_ids"].append(track_id)
            profile["scores"].append(float(strong[0]["score"]))
            profile["comparisons"].append({
                "tracklet_id": track_id, "best_match": strong[0]["object_id"],
                "score": strong[0]["score"], "decision": "matched",
            })
            mapping[track_id] = chosen_id
            merged += 1
            decisions.append({
                "tracklet_id": track_id, "object_id": strong[0]["object_id"],
                "decision": "matched", "score": strong[0]["score"],
                "comparisons": comparisons,
            })
            continue

        sequence = len(registry) + 1
        object_id = f"OBJ-{sequence:04d}"
        # A candidate close to an existing profile is deliberately quarantined
        # from permanent identity claims until more evidence becomes available.
        status = (
            "provisional"
            if borderline or not _candidate_has_enough_identity_evidence(candidate, safe_fps)
            else "verified"
        )
        profile = {
            "tracking_id": track_id, "object_id": object_id,
            "observations": list(candidate), "tracklet_ids": [track_id],
            "scores": [], "status": status, "comparisons": [],
        }
        registry.append(profile)
        mapping[track_id] = track_id
        decisions.append({
            "tracklet_id": track_id, "object_id": object_id,
            "decision": status, "score": None, "comparisons": comparisons,
            "reason": (
                "near-match needs more evidence; no permanent identity merge made"
                if borderline else
                "insufficient independent appearance samples to finalize a new identity"
                if status == "provisional" else
                "no existing profile passed the identity gate and repeated appearance evidence is sufficient"
            ),
        })

    reconciled: dict[int, list[dict]] = {}
    metadata: dict[int, dict] = {}
    for profile in registry:
        observations = profile["observations"]
        class_id, class_name = _class_vote(observations)
        for item in observations:
            item["class_id"] = class_id
            item["class_name"] = class_name
        canonical_id = profile["tracking_id"]
        reconciled[canonical_id] = observations
        scores = profile["scores"]
        metadata[canonical_id] = {
            "object_id": profile["object_id"],
            "tracklet_count": len(profile["tracklet_ids"]),
            "tracklet_ids": sorted(profile["tracklet_ids"]),
            "identity_confidence": round(float(median(scores)), 3) if scores else (
                0.5 if profile["status"] == "provisional" else 1.0
            ),
            "identity_method": "profile registry: " + (
                "multi-cue verified match" if scores else "new candidate; no prior profile matched"
            ),
            "identity_status": profile["status"],
        }

    diagnostics = {
        "mode": "sequential_profile_registry",
        "profiles_created": len(registry),
        "tracklets_compared": len(ordered),
        "matched_tracklets": merged,
        "provisional_profiles": sum(1 for item in registry if item["status"] == "provisional"),
        "decisions": decisions,
    }
    return reconciled, mapping, metadata, merged, diagnostics
