from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .mfnet_dataset import MFNetDataset
from .mfnet_model import MFNet


class TorchMFNetDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, root: str, split: str, augment: bool = False) -> None:
        self.dataset = MFNetDataset(root, split)  # type: ignore[arg-type]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, label, _ = self.dataset[index]
        image_tensor = torch.from_numpy(image)
        label_tensor = torch.from_numpy(label)
        if self.augment:
            if torch.rand(()) < 0.5:
                image_tensor = torch.flip(image_tensor, dims=(2,))
                label_tensor = torch.flip(label_tensor, dims=(1,))
            rgb_scale = 0.9 + torch.rand(()) * 0.2
            image_tensor[:3] = torch.clamp(image_tensor[:3] * rgb_scale, 0, 1)
            thermal_noise = torch.randn_like(image_tensor[3:4]) * 0.015
            image_tensor[3:4] = torch.clamp(image_tensor[3:4] + thermal_noise, 0, 1)
        return image_tensor, label_tensor


def build_dataset(root: str, split: Literal["train", "val", "test"], extra_root: str | None, augment: bool) -> Dataset[tuple[torch.Tensor, torch.Tensor]]:
    datasets: list[Dataset[tuple[torch.Tensor, torch.Tensor]]] = [TorchMFNetDataset(root, split, augment=augment and split == "train")]
    if extra_root:
        datasets.append(TorchMFNetDataset(extra_root, split, augment=augment and split == "train"))
    return ConcatDataset(datasets) if len(datasets) > 1 else datasets[0]


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            correct += int((predictions == labels).sum())
            total += labels.numel()
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MFNet on the MFNet RGB-T dataset")
    parser.add_argument("--data", default="data/mfnet")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--output", default="weights/mfnet.pt")
    parser.add_argument("--extra-data", default=None, help="Prepared RGB-T dataset to mix with the main dataset")
    parser.add_argument("--augment", action="store_true", help="Apply RGB brightness, thermal noise, and flips to training frames")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(build_dataset(args.data, "train", args.extra_data, args.augment), batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(build_dataset(args.data, "val", args.extra_data, False), batch_size=args.batch_size)
    model = MFNet(class_count=9).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            loss = loss_function(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            running_loss += float(loss)
        accuracy = evaluate(model, validation_loader, device)
        print(f"epoch={epoch + 1} loss={running_loss / len(train_loader):.4f} val_pixel_accuracy={accuracy:.4f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
