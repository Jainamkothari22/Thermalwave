from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .inference import MFNET_LABELS
from .mfnet_dataset import MFNetDataset
from .mfnet_model import MFNet


class TorchMFNetDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, root: str, split: str) -> None:
        self.dataset = MFNetDataset(root, split)  # type: ignore[arg-type]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, label, _ = self.dataset[index]
        return torch.from_numpy(image), torch.from_numpy(label)


def metrics_from_confusion(confusion: np.ndarray) -> dict[str, Any]:
    diagonal = np.diag(confusion).astype(np.float64)
    target_counts = confusion.sum(axis=1)
    prediction_counts = confusion.sum(axis=0)
    unions = target_counts + prediction_counts - diagonal
    ious = np.divide(
        diagonal,
        unions,
        out=np.full(diagonal.shape, np.nan, dtype=np.float64),
        where=unions != 0,
    )
    valid_ious = ious[~np.isnan(ious)]
    foreground_target_count = int(target_counts[1:].sum())
    foreground_correct = int(diagonal[1:].sum())
    total_pixels = int(confusion.sum())
    correct_pixels = int(diagonal.sum())

    return {
        "pixel_accuracy": correct_pixels / total_pixels if total_pixels else None,
        "foreground_pixel_accuracy": (
            foreground_correct / foreground_target_count if foreground_target_count else None
        ),
        "miou_including_unlabeled": float(valid_ious.mean()) if valid_ious.size else None,
        "miou_excluding_unlabeled": (
            float(np.nanmean(ious[1:])) if np.any(~np.isnan(ious[1:])) else None
        ),
        "per_class_iou": {
            name: None if np.isnan(iou) else float(iou)
            for name, iou in zip(MFNET_LABELS, ious)
        },
        "unlabeled_pixel_fraction": (
            int(target_counts[0]) / total_pixels if total_pixels else None
        ),
        "all_unlabeled_baseline_pixel_accuracy": (
            int(target_counts[0]) / total_pixels if total_pixels else None
        ),
        "pixels": total_pixels,
    }


def evaluate(
    data_root: Path,
    weights_path: Path,
    split: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    dataset = TorchMFNetDataset(str(data_root), split)
    if not len(dataset):
        raise ValueError(f"The {split} split is empty: {data_root / (split + '.txt')}")

    model = MFNet(class_count=len(MFNET_LABELS)).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    confusion = torch.zeros(
        (len(MFNET_LABELS), len(MFNET_LABELS)), dtype=torch.int64, device=device
    )
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            if labels.min() < 0 or labels.max() >= len(MFNET_LABELS):
                raise ValueError("Ground-truth labels must be class IDs 0-8.")
            encoded = labels.reshape(-1) * len(MFNET_LABELS) + predictions.reshape(-1)
            confusion += torch.bincount(
                encoded, minlength=len(MFNET_LABELS) ** 2
            ).reshape(len(MFNET_LABELS), len(MFNET_LABELS))

    result = metrics_from_confusion(confusion.cpu().numpy())
    result.update(
        {
            "split": split,
            "images": len(dataset),
            "data_root": str(data_root),
            "weights": str(weights_path),
            "device": str(device),
            "batch_size": batch_size,
            "class_order": MFNET_LABELS,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MFNet-style segmentation on a held-out dataset split."
    )
    parser.add_argument("--data", type=Path, default=Path("data/mfnet"))
    parser.add_argument("--weights", type=Path, default=Path("weights/mfnet.pt"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not args.weights.is_file():
        parser.error(f"Checkpoint not found: {args.weights}")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    print(json.dumps(evaluate(args.data, args.weights, args.split, args.batch_size, device), indent=2))


if __name__ == "__main__":
    main()
