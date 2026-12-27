"""API response schemas must preserve specialist model and identity diagnostics."""
import unittest
from app.schemas.video import AnalysisSummary, ObjectIdentityRead


class VideoSchemaDiagnosticsTests(unittest.TestCase):
    def test_analysis_summary_preserves_vehicle_model_diagnostics(self):
        summary = AnalysisSummary.model_validate({
            "frames_analyzed": 12,
            "vehicle_recognition": {
                "name": "VehicleDINO INT8", "status": "unavailable",
                "inferences": 0, "inference_failures": 3, "error": "checksum failed",
            },
            "identity_registry": {"provisional_profiles": 4},
        })
        payload = summary.model_dump()
        self.assertEqual(payload["vehicle_recognition"]["status"], "unavailable")
        self.assertEqual(payload["vehicle_recognition"]["inference_failures"], 3)
        self.assertEqual(payload["identity_registry"]["provisional_profiles"], 4)

    def test_object_profile_preserves_identity_and_vehicle_attributes(self):
        profile = ObjectIdentityRead.model_validate({
            "tracking_id": 1, "class_id": 2, "class_name": "car", "class_tracking_id": 1,
            "first_seen_seconds": 0, "last_seen_seconds": 2, "first_seen_frame": 0,
            "last_seen_frame": 20, "observation_count": 8, "average_confidence": .9,
            "dominant_color": "red", "color_consistency": .8, "shape_description": "wide",
            "aspect_ratio": 1.8, "relative_size_percent": 3, "relative_size_label": "medium",
            "visual_summary": "red car", "sample_frame_number": 0,
            "identity_status": "provisional", "vehicle_make": "Toyota", "vehicle_model": "Corolla",
            "vehicle_make_confidence": .8, "vehicle_model_confidence": .7,
        })
        self.assertEqual(profile.identity_status, "provisional")
        self.assertEqual(profile.vehicle_make, "Toyota")
        self.assertEqual(profile.vehicle_model, "Corolla")


if __name__ == "__main__":
    unittest.main()
