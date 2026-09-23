from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("data/custom")
RAW_IMAGES = ROOT / "raw/images"
RAW_LABELS = ROOT / "raw/labels"
OUTPUT = ROOT / "processed"
TARGET_SIZE = (640, 480)
CLASS_COUNT = 9


def prepare_dataset() -> None:
    OUTPUT_IMAGES = OUTPUT / "images"
    OUTPUT_LABELS = OUTPUT / "labels"
    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)
    image_names = {path.stem for path in RAW_IMAGES.glob("*.png")}
    label_names = {path.stem for path in RAW_LABELS.glob("*.png")}
    paired_names = sorted(image_names & label_names)
    if not paired_names:
        raise FileNotFoundError("Add matching PNG files to data/custom/raw/images and raw/labels first.")

    for name in paired_names:
        source_image = Image.open(RAW_IMAGES / f"{name}.png")
        if source_image.mode != "RGBA":
            raise ValueError(f"{name}: input must be an RGBA PNG containing RGB plus thermal data, found {source_image.mode}")
        image = source_image
        label = Image.open(RAW_LABELS / f"{name}.png").convert("L")
        label_values = set(np.asarray(label).reshape(-1).tolist())
        invalid_values = sorted(value for value in label_values if value >= CLASS_COUNT)
        if invalid_values:
            raise ValueError(f"{name}: label IDs must be 0-{CLASS_COUNT - 1}, found {invalid_values}")
        image.resize(TARGET_SIZE, Image.Resampling.BILINEAR).save(OUTPUT_IMAGES / f"{name}.png")
        label.resize(TARGET_SIZE, Image.Resampling.NEAREST).save(OUTPUT_LABELS / f"{name}.png")

    rng = np.random.default_rng(42)
    rng.shuffle(paired_names)
    train_end = round(len(paired_names) * 0.8)
    val_end = round(len(paired_names) * 0.9)
    splits = {"train": paired_names[:train_end], "val": paired_names[train_end:val_end], "test": paired_names[val_end:]}
    for split, names in splits.items():
        (OUTPUT / f"{split}.txt").write_text("\n".join(names) + "\n")
    print({"paired": len(paired_names), "train": len(splits["train"]), "val": len(splits["val"]), "test": len(splits["test"]), "output": str(OUTPUT)})


if __name__ == "__main__":
    prepare_dataset()
