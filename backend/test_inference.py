from __future__ import annotations

import io
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from .inference import ThermalSegmenter
from .main import get_latest_result, health, readiness


class ThermalContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.segmenter = ThermalSegmenter(weights_path="missing-test-weights.pt")

    def test_rgb_photo_is_passed_through_without_thermal_segmentation(self) -> None:
        image = Image.new("RGB", (8, 6), (240, 80, 40))
        payload = io.BytesIO()
        image.save(payload, format="JPEG")

        result = self.segmenter.classify(payload.getvalue(), "human", 62)

        self.assertEqual(result.sensor_contract, "visible-rgb-pass-through")
        self.assertEqual(result.labels, ["visible-light photo"])
        self.assertEqual(sum(result.counts), 48)
        self.assertEqual(result.confidence_method, "not-applicable")
        self.assertIsNone(result.mask.getchannel("A").getbbox())

    def test_visible_rgb_is_transferable_when_thermal_model_is_loaded(self) -> None:
        self.segmenter.model = object()  # type: ignore[assignment]
        image = Image.new("RGB", (4, 4), (20, 20, 20))
        payload = io.BytesIO()
        image.save(payload, format="PNG")

        result = self.segmenter.classify(payload.getvalue(), "urban", 62)

        self.assertEqual(result.sensor_contract, "visible-rgb-pass-through")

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
        self.assertTrue(health()["visible_photo_transfer_supported"])
        self.assertIn("visible-rgb-pass-through", health()["supported_sensor_contracts"])
        self.assertEqual(readiness()["status"], "ready")

    def test_receiver_waits_until_a_result_is_available(self) -> None:
        with patch("backend.main.latest_result", None):
            with self.assertRaises(HTTPException) as error:
                get_latest_result()

        self.assertEqual(error.exception.status_code, 404)

    def test_receiver_returns_the_latest_result(self) -> None:
        result = {"eventId": "camera-test", "reconstruction": "frame", "mask": "mask"}
        with patch("backend.main.latest_result", result):
            self.assertEqual(get_latest_result(), result)


if __name__ == "__main__":
    unittest.main()
