from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image


Split = Literal["train", "val", "test"]


class MFNetDataset:
    """Lightweight loader for paired MFNet RGBA inputs and grayscale masks."""

    def __init__(self, root: str | Path = "data/mfnet", split: Split = "train") -> None:
        self.root = Path(root)
        self.split = split
        split_file = self.root / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Missing split file: {split_file}")
        self.names = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, str]:
        name = self.names[index]
        image = np.asarray(Image.open(self.root / "images" / f"{name}.png"), dtype=np.float32) / 255.0
        label = np.asarray(Image.open(self.root / "labels" / f"{name}.png"), dtype=np.int64)
        if image.shape != (480, 640, 4):
            raise ValueError(f"Expected 480x640x4 input for {name}, got {image.shape}")
        if label.shape != (480, 640):
            raise ValueError(f"Expected 480x640 label for {name}, got {label.shape}")
        return image.transpose(2, 0, 1), label, name


def create_splits(root: str | Path = "data/mfnet", seed: int = 42) -> dict[Split, list[str]]:
    root_path = Path(root)
    image_names = {path.stem for path in (root_path / "images").glob("*.png")}
    label_names = {path.stem for path in (root_path / "labels").glob("*.png")}
    names = sorted(image_names & label_names)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    train_end = round(len(names) * 0.8)
    val_end = round(len(names) * 0.9)
    splits: dict[Split, list[str]] = {
        "train": names[:train_end],
        "val": names[train_end:val_end],
        "test": names[val_end:],
    }
    for split, split_names in splits.items():
        (root_path / f"{split}.txt").write_text("\n".join(split_names) + "\n")
    return splits
