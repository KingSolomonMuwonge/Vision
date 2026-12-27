"""Regression tests for multi-cue video-local object re-identification."""
from __future__ import annotations

import unittest

from app.services.object_reidentification import (
    reconcile_object_tracklets,
    verify_tracklets_against_profile_registry,
    _tracklet_match,
)


def descriptor(index: int) -> list[float]:
    values = [0.0] * 32
    values[index] = 1.0
    return values


def observation(
    frame: int,
    x1: float,
    *,
    class_id: int = 2,
    class_name: str = "car",
    embedding: list[float] | None = None,
    vehicle_dino_embedding: list[float] | None = None,
    colour: str = "blue",
    confidence: float = 0.9,
    width: float = 50.0,
    height: float = 30.0,
) -> dict:
    return {
        "frame_number": frame,
        "class_id": class_id,
        "class_name": class_name,
        "confidence": confidence,
        "x1": x1,
        "y1": 20.0,
        "x2": x1 + width,
        "y2": 20.0 + height,
        "camera_center_x": x1 + width / 2.0,
        "camera_center_y": 20.0 + height / 2.0,
        "reid_embedding": embedding,
        "vehicle_dino_embedding": vehicle_dino_embedding,
        "colour_histogram": descriptor(0),
        "appearance": {
            "dominant_color": colour,
            "color_consistency": 0.9,
            "quality_score": 30.0,
        },
    }


class ObjectReIdentificationTests(unittest.TestCase):
    def test_same_vehicle_is_reidentified_after_scale_and_viewpoint_change(self) -> None:
        vehicle = descriptor(0)
        tracklets = {
            10: [
                observation(0, 20, embedding=vehicle, width=48, height=28),
                observation(1, 21, embedding=vehicle, width=50, height=30),
                observation(2, 22, embedding=vehicle, width=52, height=31),
            ],
            22: [
                observation(4, 23, embedding=vehicle, width=94, height=56),
                observation(5, 24, embedding=vehicle, width=98, height=58),
                observation(6, 25, embedding=vehicle, width=100, height=60),
            ],
        }

        objects, mapping, metadata, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 1)
        self.assertEqual(set(objects), {10})
        self.assertEqual(mapping, {10: 10, 22: 10})
        self.assertEqual(metadata[10]["object_id"], "OBJ-0001")
        self.assertEqual(metadata[10]["tracklet_count"], 2)
        self.assertEqual(len(objects[10]), 6)

    def test_same_colour_different_embeddings_do_not_merge(self) -> None:
        tracklets = {
            1: [
                observation(0, 20, embedding=descriptor(0), colour="blue"),
                observation(1, 21, embedding=descriptor(0), colour="blue"),
            ],
            2: [
                observation(3, 22, embedding=descriptor(1), colour="blue"),
                observation(4, 23, embedding=descriptor(1), colour="blue"),
            ],
        }

        objects, mapping, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {1, 2})
        self.assertEqual(mapping, {1: 1, 2: 2})


    def test_interleaved_tracklets_for_one_object_can_rejoin(self) -> None:
        vehicle = descriptor(5)
        tracklets = {
            1: [
                observation(0, 20, embedding=vehicle),
                observation(2, 21, embedding=vehicle),
                observation(4, 22, embedding=vehicle),
            ],
            2: [
                observation(1, 20, embedding=vehicle),
                observation(3, 21, embedding=vehicle),
                observation(5, 22, embedding=vehicle),
            ],
        }

        objects, mapping, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 1)
        self.assertEqual(set(objects), {1})
        self.assertEqual(mapping[2], 1)

    def test_interleaved_nearby_but_separate_vehicles_stay_distinct(self) -> None:
        same_looking_vehicle = descriptor(5)
        tracklets = {
            1: [
                observation(0, 20, embedding=same_looking_vehicle),
                observation(2, 21, embedding=same_looking_vehicle),
                observation(4, 22, embedding=same_looking_vehicle),
            ],
            2: [
                observation(1, 95, embedding=same_looking_vehicle),
                observation(3, 96, embedding=same_looking_vehicle),
                observation(5, 97, embedding=same_looking_vehicle),
            ],
        }

        objects, _, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {1, 2})

    def test_simultaneous_same_class_objects_never_merge_even_with_similar_embedding(self) -> None:
        same_vehicle_look = descriptor(0)
        tracklets = {
            1: [
                observation(0, 20, embedding=same_vehicle_look),
                observation(1, 21, embedding=same_vehicle_look),
                observation(2, 22, embedding=same_vehicle_look),
            ],
            2: [
                observation(0, 120, embedding=same_vehicle_look),
                observation(1, 121, embedding=same_vehicle_look),
                observation(2, 122, embedding=same_vehicle_look),
            ],
        }

        objects, _, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {1, 2})

    def test_bus_truck_class_flip_keeps_one_object_and_refines_class(self) -> None:
        same_vehicle = descriptor(2)
        tracklets = {
            10: [
                observation(0, 30, class_id=5, class_name="bus", embedding=same_vehicle, confidence=0.98),
                observation(1, 31, class_id=5, class_name="bus", embedding=same_vehicle, confidence=0.98),
                observation(2, 32, class_id=5, class_name="bus", embedding=same_vehicle, confidence=0.98),
            ],
            11: [
                observation(4, 33, class_id=7, class_name="truck", embedding=same_vehicle, confidence=0.55),
                observation(5, 34, class_id=7, class_name="truck", embedding=same_vehicle, confidence=0.55),
                observation(6, 35, class_id=7, class_name="truck", embedding=same_vehicle, confidence=0.55),
            ],
        }

        objects, mapping, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 1)
        self.assertEqual(mapping[11], 10)
        self.assertTrue(all(item["class_name"] == "bus" for item in objects[10]))
        self.assertTrue(all(item["class_id"] == 5 for item in objects[10]))

    def test_short_gap_fallback_requires_colour_and_motion_together(self) -> None:
        tracklets = {
            5: [
                observation(0, 40, embedding=None),
                observation(1, 41, embedding=None),
                observation(2, 42, embedding=None),
            ],
            9: [
                observation(4, 43, embedding=None),
                observation(5, 44, embedding=None),
                observation(6, 45, embedding=None),
            ],
        }

        objects, mapping, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 1)
        self.assertEqual(set(objects), {5})
        self.assertEqual(mapping[9], 5)


    def test_same_vehicle_can_be_matched_across_a_longer_straight_trajectory_gap(self) -> None:
        vehicle = descriptor(3)
        tracklets = {
            4: [
                observation(0, 10, embedding=vehicle),
                observation(10, 20, embedding=vehicle),
                observation(20, 30, embedding=vehicle),
            ],
            8: [
                observation(40, 50, embedding=vehicle),
                observation(50, 60, embedding=vehicle),
                observation(60, 70, embedding=vehicle),
            ],
        }

        objects, mapping, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 1)
        self.assertEqual(set(objects), {4})
        self.assertEqual(mapping[8], 4)

    def test_distant_parked_vehicle_is_not_merged_on_embedding_alone(self) -> None:
        similar_vehicle = descriptor(4)
        tracklets = {
            4: [
                observation(0, 10, embedding=similar_vehicle),
                observation(10, 10, embedding=similar_vehicle),
                observation(20, 10, embedding=similar_vehicle),
            ],
            8: [
                observation(40, 220, embedding=similar_vehicle),
                observation(50, 220, embedding=similar_vehicle),
                observation(60, 220, embedding=similar_vehicle),
            ],
        }

        objects, _, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {4, 8})

    def test_vehicle_and_motorcycle_do_not_share_a_reidentification_family(self) -> None:
        same_appearance = descriptor(0)
        tracklets = {
            4: [
                observation(0, 10, class_id=2, class_name="car", embedding=same_appearance),
                observation(1, 11, class_id=2, class_name="car", embedding=same_appearance),
            ],
            8: [
                observation(3, 12, class_id=3, class_name="motorcycle", embedding=same_appearance),
                observation(4, 13, class_id=3, class_name="motorcycle", embedding=same_appearance),
            ],
        }

        objects, _, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {4, 8})

    def test_colour_only_does_not_merge_a_long_disappearance(self) -> None:
        tracklets = {
            5: [
                observation(0, 40, embedding=None),
                observation(1, 41, embedding=None),
                observation(2, 42, embedding=None),
            ],
            9: [
                observation(20, 43, embedding=None),
                observation(21, 44, embedding=None),
                observation(22, 45, embedding=None),
            ],
        }

        objects, _, _, merged = reconcile_object_tracklets(tracklets, fps=10)

        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {5, 9})


    def test_registry_compares_candidate_to_existing_profile_and_updates_it(self) -> None:
        vehicle = descriptor(7)
        tracklets = {
            10: [observation(0, 20, embedding=vehicle), observation(1, 21, embedding=vehicle), observation(2, 22, embedding=vehicle)],
            22: [observation(4, 23, embedding=vehicle), observation(5, 24, embedding=vehicle), observation(6, 25, embedding=vehicle)],
        }
        objects, mapping, metadata, merged, diagnostics = verify_tracklets_against_profile_registry(tracklets, 10)
        self.assertEqual(merged, 1)
        self.assertEqual(set(objects), {10})
        self.assertEqual(mapping, {10: 10, 22: 10})
        self.assertEqual(metadata[10]["identity_status"], "verified")
        self.assertEqual(diagnostics["decisions"][1]["decision"], "matched")
        self.assertEqual(diagnostics["decisions"][1]["comparisons"][0]["decision"], "match")

    def test_registry_keeps_simultaneous_objects_as_separate_profiles(self) -> None:
        vehicle = descriptor(3)
        tracklets = {
            1: [observation(0, 20, embedding=vehicle), observation(1, 21, embedding=vehicle), observation(2, 22, embedding=vehicle)],
            2: [observation(0, 120, embedding=vehicle), observation(1, 121, embedding=vehicle), observation(2, 122, embedding=vehicle)],
        }
        objects, mapping, _, merged, diagnostics = verify_tracklets_against_profile_registry(tracklets, 10)
        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {1, 2})
        self.assertEqual(mapping, {1: 1, 2: 2})
        self.assertEqual(diagnostics["decisions"][1]["comparisons"][0]["decision"], "conflict")


    def test_colour_similarity_alone_does_not_quarantine_well_supported_new_identity(self) -> None:
        first_embedding = descriptor(0)
        second_embedding = descriptor(1)
        tracklets = {
            1: [
                observation(frame, 20 + frame, embedding=first_embedding)
                for frame in range(6)
            ],
            2: [
                observation(frame, 40 + frame, embedding=second_embedding)
                for frame in range(6, 12)
            ],
        }
        objects, mapping, metadata, merged, diagnostics = verify_tracklets_against_profile_registry(tracklets, 10)
        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {1, 2})
        self.assertEqual(mapping, {1: 1, 2: 2})
        # Both candidates have strong independent embeddings; identical colour
        # histograms must not make the second candidate provisional.
        self.assertEqual(metadata[2]["identity_status"], "verified")
        self.assertEqual(diagnostics["decisions"][1]["decision"], "verified")
        self.assertTrue(
            any(
                item["reason"].startswith("colour similarity is corroborative only")
                for item in diagnostics["decisions"][1]["comparisons"]
            )
        )

    def test_registry_quarantines_borderline_candidate_as_provisional(self) -> None:
        near_match = [0.78, (1.0 - 0.78 ** 2) ** 0.5] + [0.0] * 30
        tracklets = {
            1: [observation(0, 20, embedding=descriptor(0)), observation(1, 21, embedding=descriptor(0)), observation(2, 22, embedding=descriptor(0))],
            2: [observation(4, 23, embedding=near_match), observation(5, 24, embedding=near_match), observation(6, 25, embedding=near_match)],
        }
        objects, mapping, metadata, merged, diagnostics = verify_tracklets_against_profile_registry(tracklets, 10)
        self.assertEqual(merged, 0)
        self.assertEqual(set(objects), {1, 2})
        self.assertEqual(mapping[2], 2)
        self.assertEqual(metadata[2]["identity_status"], "provisional")
        self.assertEqual(diagnostics["decisions"][1]["decision"], "provisional")

    def test_conflicting_high_confidence_vehicle_make_blocks_match(self) -> None:
        first = [observation(0, 20, embedding=descriptor(4)), observation(1, 21, embedding=descriptor(4)), observation(2, 22, embedding=descriptor(4))]
        second = [observation(4, 23, embedding=descriptor(4)), observation(5, 24, embedding=descriptor(4)), observation(6, 25, embedding=descriptor(4))]
        for item in first:
            item["vehicle_recognition"] = {"make": "Toyota", "make_confidence": 0.95}
        for item in second:
            item["vehicle_recognition"] = {"make": "Honda", "make_confidence": 0.96}
        self.assertIsNone(_tracklet_match(first, second, 10))

    def test_registry_does_not_finalize_short_unmatched_tracklet(self) -> None:
        vehicle = descriptor(12)
        tracklets = {
            1: [
                observation(0, 20, embedding=vehicle),
                observation(1, 21, embedding=vehicle),
                observation(2, 22, embedding=vehicle),
            ],
        }
        _, _, metadata, _, diagnostics = verify_tracklets_against_profile_registry(tracklets, 10)
        self.assertEqual(metadata[1]["identity_status"], "provisional")
        self.assertEqual(diagnostics["decisions"][0]["decision"], "provisional")

    def test_four_observations_with_two_separated_osnet_embeddings_can_verify(self) -> None:
        vehicle = descriptor(14)
        track = [
            observation(0, 20, embedding=vehicle),
            observation(1, 21, embedding=None),
            observation(4, 22, embedding=None),
            observation(5, 23, embedding=vehicle),
        ]
        _, _, metadata, _, diagnostics = verify_tracklets_against_profile_registry({1: track}, 10)
        self.assertEqual(metadata[1]["identity_status"], "verified")
        self.assertEqual(diagnostics["decisions"][0]["decision"], "verified")

    def test_vehicle_dino_embeddings_can_verify_a_new_vehicle_without_osnet(self) -> None:
        dino_embedding = descriptor(9)
        track = [
            observation(
                frame, 20 + frame, embedding=None,
                vehicle_dino_embedding=dino_embedding if frame in (0, 5) else None,
            )
            for frame in range(6)
        ]
        _, _, metadata, _, diagnostics = verify_tracklets_against_profile_registry({1: track}, 10)
        self.assertEqual(metadata[1]["identity_status"], "verified")
        self.assertEqual(diagnostics["decisions"][0]["decision"], "verified")

    def test_vehicle_dino_embeddings_must_be_temporally_separated(self) -> None:
        dino_embedding = descriptor(9)
        track = [
            observation(
                frame, 20 + frame, embedding=None,
                vehicle_dino_embedding=dino_embedding if frame in (0, 2) else None,
            )
            for frame in range(6)
        ]
        _, _, metadata, _, diagnostics = verify_tracklets_against_profile_registry({1: track}, 10)
        self.assertEqual(metadata[1]["identity_status"], "provisional")
        self.assertEqual(diagnostics["decisions"][0]["decision"], "provisional")

    def test_vehicle_dino_embeddings_do_not_verify_a_person(self) -> None:
        dino_embedding = descriptor(9)
        track = [
            observation(
                frame, 20 + frame, class_id=0, class_name="person", embedding=None,
                vehicle_dino_embedding=dino_embedding if frame in (0, 5) else None,
            )
            for frame in range(6)
        ]
        _, _, metadata, _, diagnostics = verify_tracklets_against_profile_registry({1: track}, 10)
        self.assertEqual(metadata[1]["identity_status"], "provisional")
        self.assertEqual(diagnostics["decisions"][0]["decision"], "provisional")


if __name__ == "__main__":
    unittest.main()
