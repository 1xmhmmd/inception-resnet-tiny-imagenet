"""Tiny ImageNet dataset and dataloader utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(use_color_jitter: bool = True):
    train_ops = [
        transforms.Pad(4, padding_mode="reflect"),
        transforms.RandomCrop(64),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
    ]
    if use_color_jitter:
        train_ops.append(
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            )
        )
    train_ops.extend(
        [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )
    val_ops = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(train_ops), transforms.Compose(val_ops)


class TinyImageNetValidation(Dataset):
    """Validation dataset using Tiny ImageNet's val_annotations.txt format."""

    def __init__(self, root: str | Path, class_to_idx: dict[str, int], transform=None):
        root = Path(root)
        annotation_file = root / "val_annotations.txt"
        image_dir = root / "images"
        self.transform = transform
        self.samples: list[Tuple[Path, int]] = []

        with annotation_file.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                filename, class_id = parts[0], parts[1]
                if class_id in class_to_idx:
                    self.samples.append((image_dir / filename, class_to_idx[class_id]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int = 128,
    val_batch_size: int = 128,
    num_workers: int = 4,
    use_color_jitter: bool = True,
):
    data_dir = Path(data_dir)
    train_transform, val_transform = build_transforms(use_color_jitter)

    train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_dataset = TinyImageNetValidation(
        data_dir / "val", train_dataset.class_to_idx, transform=val_transform
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_dataset, val_dataset, train_loader, val_loader
