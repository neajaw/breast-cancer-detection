"""Datasets, transforms and data loaders."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_rgb(im):
    return im.convert("RGB")


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    """Augmentations suited to grayscale medical images (ultrasound / mammography / histology).

    Grayscale images are converted to 3 channels so ImageNet-pretrained backbones can be used.
    Augmentations are deliberately mild: aggressive colour or geometric changes can destroy
    diagnostically relevant texture and shape cues.
    """
    to_rgb = transforms.Lambda(_to_rgb)  # module-level fn so workers can pickle it on Windows/macOS
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose([
            to_rgb,
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        to_rgb,
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])


def _image_folder(root: Path, split: str, img_size: int, train: bool) -> datasets.ImageFolder:
    path = root / split
    if not path.is_dir():
        raise FileNotFoundError(
            f"Expected split folder '{path}'. Run scripts/prepare_busi.py (or arrange your data as "
            "<root>/{train,val,test}/<class_name>/*.png)."
        )
    return datasets.ImageFolder(str(path), transform=build_transforms(img_size, train))


def class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights, normalised to mean 1."""
    counts = Counter(targets)
    w = torch.tensor([1.0 / max(counts.get(i, 0), 1) for i in range(num_classes)])
    return w * num_classes / w.sum()


def build_dataloaders(cfg: dict) -> dict:
    d = cfg["data"]
    root = Path(d["root"])
    train_ds = _image_folder(root, "train", d["img_size"], train=True)
    val_ds = _image_folder(root, "val", d["img_size"], train=False)
    test_path = root / "test"
    test_ds = _image_folder(root, "test", d["img_size"], train=False) if test_path.is_dir() else None

    for ds in (val_ds, test_ds):
        if ds is not None and ds.classes != train_ds.classes:
            raise ValueError(f"Class mismatch between splits: {train_ds.classes} vs {ds.classes}")

    num_classes = len(train_ds.classes)
    weights = class_weights(train_ds.targets, num_classes)

    sampler = None
    if d["balance"] == "sampler":
        sample_w = weights[torch.tensor(train_ds.targets)]
        sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    common = {"batch_size": d["batch_size"], "num_workers": d["num_workers"],
              "pin_memory": torch.cuda.is_available()}
    loaders = {
        "train": DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, drop_last=False, **common),
        "val": DataLoader(val_ds, shuffle=False, **common),
        "test": DataLoader(test_ds, shuffle=False, **common) if test_ds else None,
        "classes": train_ds.classes,
        "class_weights": weights if d["balance"] == "weights" else None,
    }
    return loaders
