from __future__ import annotations

import io
import unittest

from PIL import Image

from .inference import ThermalSegmenter
from .main import health, readiness


class ThermalContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.segmenter = ThermalSegmenter(weights_path="missing-test-weights.pt")

    def test_rgb_fallback_is_disabled(self) -> None:
        image = Image.new("RGB", (8, 6), (240, 80, 40))
        payload = io.BytesIO()
        image.save(payload, format="JPEG")

        with self.assertRaisesRegex(ValueError, "Thermal input required"):
            self.segmenter.classify(payload.getvalue(), "human", 62)

    def test_trained_path_rejects_rgb_without_thermal_channel(self) -> None:
        self.segmenter.model = object()  # type: ignore[assignment]
        image = Image.new("RGB", (4, 4), (20, 20, 20))
        payload = io.BytesIO()
        image.save(payload, format="PNG")

        with self.assertRaisesRegex(ValueError, "Thermal input required"):
            self.segmenter.classify(payload.getvalue(), "urban", 62)

    def test_grayscale_thermal_input_is_supported(self) -> None:
        image = Image.new("L", (8, 6), 220)
        payload = io.BytesIO()
        image.save(payload, format="PNG")

        result = self.segmenter.classify(payload.getvalue(), "urban", 62)

        self.assertEqual(result.sensor_contract, "thermal-only-grayscale")
        self.assertEqual(result.confidence_method, "thermal-intensity-heuristic")
        self.assertEqual(sum(result.counts), 48)

    def test_health_requires_thermal_input(self) -> None:
        self.assertTrue(health()["thermal_required"])
        self.assertEqual(readiness()["status"], "ready")


if __name__ == "__main__":
    unittest.main()
