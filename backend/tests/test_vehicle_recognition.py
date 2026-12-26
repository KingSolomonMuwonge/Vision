"""Contract tests for VehicleDINO postprocessing; no weights are downloaded."""
from __future__ import annotations
import unittest
import numpy as np
from app.services.vehicle_recognition import _top_label

class VehicleDINOOutputTests(unittest.TestCase):
    def test_label_decoding_returns_confident_label(self):
        result = _top_label(np.array([0.0, 4.0, 1.0]), ["Unknown", "Toyota", "Honda"], 0.35)
        self.assertEqual(result["label"], "Toyota")
        self.assertGreater(result["confidence"], 0.8)

    def test_unknown_or_low_confidence_is_not_guessed(self):
        result = _top_label(np.array([4.0, 0.0]), ["Unknown", "Toyota"], 0.35)
        self.assertIsNone(result["label"])
        uncertain = _top_label(np.array([0.0, 0.0]), ["Toyota", "Honda"], 0.7)
        self.assertIsNone(uncertain["label"])

    def test_invalid_dimensions_are_rejected(self):
        result = _top_label(np.array([1.0, 2.0]), ["Toyota"], 0.1)
        self.assertIsNone(result["label"])
        self.assertEqual(result["confidence"], 0.0)

if __name__ == "__main__":
    unittest.main()
