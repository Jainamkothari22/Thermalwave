from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .mfnet_model import MFNet


@dataclass(frozen=True)
class SegmentationResult:
    mask: Image.Image
    labels: list[str]
    counts: list[int]
    minimum: int
    maximum: int
    confidence: int
    confidence_method: str
    sensor_contract: str


PROFILES: dict[str, dict[str, object]] = {
    "urban": {
        "labels": ["hot object", "human", "vehicle", "structure", "cool background"],
        "thresholds": [0.88, 0.72, 0.57, 0.37],
        "colors": [(240, 90, 54), (229, 139, 153), (225, 184, 62), (86, 136, 213), (71, 187, 177)],
    },
    "human": {
        "labels": ["human", "warm object", "cool background"],
        "thresholds": [0.70, 0.45],
        "colors": [(229, 139, 153), (240, 90, 54), (71, 187, 177)],
    },
    "agriculture": {
        "labels": ["warm crop", "soil / structure", "cool foliage", "background"],
        "thresholds": [0.80, 0.59, 0.35],
        "colors": [(225, 184, 62), (240, 90, 54), (71, 187, 177), (86, 136, 213)],
    },
}

MFNET_LABELS = ["unlabeled", "road", "sidewalk", "building", "pole", "vegetation", "tree", "car", "person"]
MFNET_COLORS = [
    (35, 45, 52), (86, 136, 213), (71, 187, 177), (155, 118, 91),
    (225, 184, 62), (84, 157, 91), (55, 119, 75), (240, 90, 54), (229, 139, 153),
]


class ThermalSegmenter:
    """Runs thermal inference from grayscale thermal or RGBA RGB-T frames."""

    def __init__(self, weights_path: str | Path = "weights/mfnet.pt") -> None:
        self.model: MFNet | None = None
        weights = Path(weights_path)
        if not weights.is_absolute():
            weights = Path(__file__).resolve().parent.parent / weights
        if weights.exists():
            self.model = MFNet(class_count=len(MFNET_LABELS))
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self.model.eval()

    def classify(self, image_bytes: bytes, profile_name: str, sensitivity: int) -> SegmentationResult:
        source = Image.open(BytesIO(image_bytes))
        if source.mode == "RGBA" and self.model is not None:
            return self._classify_with_model(image_bytes)
        if source.mode in {"L", "I", "F", "I;16"}:
            return self._classify_thermal_only(image_bytes, profile_name, sensitivity)
        if self.model is not None:
            raise ValueError("Thermal input required: upload a grayscale thermal image or an RGBA RGB-T image.")
        raise ValueError("Thermal input required: the RGB demo fallback is disabled.")

    def _classify_with_thresholds(self, image_bytes: bytes, profile_name: str, sensitivity: int) -> SegmentationResult:
        profile = PROFILES.get(profile_name, PROFILES["urban"])
        labels = profile["labels"]
        thresholds = profile["thresholds"]
        colors = profile["colors"]
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        pixels = np.asarray(image)
        intensity = (pixels[:, :, 0] * 0.299 + pixels[:, :, 1] * 0.587 + pixels[:, :, 2] * 0.114) / 255
        adjusted = np.clip(intensity + (sensitivity - 62) / 400, 0, 1)
        class_map = np.full(adjusted.shape, len(labels) - 1, dtype=np.uint8)
        for class_index, threshold in enumerate(thresholds):
            class_map[adjusted >= threshold] = class_index
        mask_pixels = np.zeros((*class_map.shape, 4), dtype=np.uint8)
        counts = []
        for class_index, color in enumerate(colors):
            selected = class_map == class_index
            counts.append(int(selected.sum()))
            mask_pixels[selected, :3] = color
            mask_pixels[selected, 3] = 185
        minimum = int(round(float(intensity.min() * 255)))
        maximum = int(round(float(intensity.max() * 255)))
        confidence = min(98, round(67 + (maximum - minimum) * 0.1))
        return SegmentationResult(
            mask=Image.fromarray(mask_pixels, mode="RGBA"),
            labels=list(labels),
            counts=counts,
            minimum=minimum,
            maximum=maximum,
            confidence=confidence,
            confidence_method="thermal-range-heuristic",
            sensor_contract="rgb-fallback",
        )

    def _classify_thermal_only(self, image_bytes: bytes, profile_name: str, sensitivity: int) -> SegmentationResult:
        thermal_image = Image.open(BytesIO(image_bytes)).convert("L")
        thermal = np.asarray(thermal_image, dtype=np.float32) / 255.0
        profile = PROFILES.get(profile_name, PROFILES["urban"])
        labels = profile["labels"]
        thresholds = profile["thresholds"]
        colors = profile["colors"]
        adjusted = np.clip(thermal + (sensitivity - 62) / 400, 0, 1)
        class_map = np.full(adjusted.shape, len(labels) - 1, dtype=np.uint8)
        for class_index, threshold in enumerate(thresholds):
            class_map[adjusted >= threshold] = class_index
        mask_pixels = np.zeros((*class_map.shape, 4), dtype=np.uint8)
        counts = []
        for class_index, color in enumerate(colors):
            selected = class_map == class_index
            counts.append(int(selected.sum()))
            mask_pixels[selected, :3] = color
            mask_pixels[selected, 3] = 185
        confidence = min(98, round(67 + float((thermal.max() - thermal.min()) * 255) * 0.1))
        return SegmentationResult(
            mask=Image.fromarray(mask_pixels, mode="RGBA"),
            labels=list(labels),
            counts=counts,
            minimum=int(round(float(thermal.min() * 255))),
            maximum=int(round(float(thermal.max() * 255))),
            confidence=confidence,
            confidence_method="thermal-intensity-heuristic",
            sensor_contract="thermal-only-grayscale",
        )

    def _classify_with_model(self, image_bytes: bytes) -> SegmentationResult:
        source = Image.open(BytesIO(image_bytes))
        if source.mode != "RGBA":
            raise ValueError(
                "The trained RGB-T model requires an RGBA PNG: RGB channels plus thermal intensity in alpha."
            )
        image = source.convert("RGBA")
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        input_tensor = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)
            confidence = float(probabilities.amax(dim=1).mean().item())
            class_map = probabilities.argmax(dim=1)[0].numpy().astype(np.uint8)
        mask_pixels = np.zeros((*class_map.shape, 4), dtype=np.uint8)
        counts = []
        for class_index, color in enumerate(MFNET_COLORS):
            selected = class_map == class_index
            counts.append(int(selected.sum()))
            mask_pixels[selected, :3] = color
            mask_pixels[selected, 3] = 185
        thermal = pixels[:, :, 3] * 255
        return SegmentationResult(
            mask=Image.fromarray(mask_pixels, mode="RGBA"),
            labels=MFNET_LABELS,
            counts=counts,
            minimum=int(round(float(thermal.min()))),
            maximum=int(round(float(thermal.max()))),
            confidence=round(confidence * 100),
            confidence_method="mean-pixel softmax probability",
            sensor_contract="rgba-rgb-plus-thermal",
        )


segmenter = ThermalSegmenter()
