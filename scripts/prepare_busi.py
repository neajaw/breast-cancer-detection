"""Prepare the BUSI breast-ultrasound dataset into stratified train/val/test folders.

The raw download looks like:
    Dataset_BUSI_with_GT/
        benign/     benign (1).png, benign (1)_mask.png, ...
        malignant/  ...
        normal/     ...

This script drops the segmentation masks and copies images to:
    data/processed/{train,val,test}/{benign,malignant,normal}/

Usage:
    python scripts/prepare_busi.py --raw data/raw/Dataset_BUSI_with_GT --out data/processed
    python scripts/prepare_busi.py --raw ... --binary   # benign+normal vs malignant
"""
from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect(raw: Path, binary: bool) -> dict[str, list[Path]]:
    by_class: dict[str, list[Path]] = defaultdict(list)
    for class_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        label = class_dir.name.lower()
        if binary:
            label = "malignant" if label == "malignant" else "non_malignant"
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() in IMG_EXT and "_mask" not in f.stem:
                by_class[label].append(f)
    if not by_class:
        raise SystemExit(f"No class folders with images found in {raw}")
    return by_class


def split(files: list[Path], val: float, test: float, rng: random.Random):
    files = files[:]
    rng.shuffle(files)
    n = len(files)
    n_test, n_val = round(n * test), round(n * val)
    return {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/processed"), type=Path)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--binary", action="store_true", help="Merge benign+normal into non_malignant")
    a = ap.parse_args()

    if a.out.exists():
        shutil.rmtree(a.out)
    rng = random.Random(a.seed)
    print(f"{'class':<15}{'train':>7}{'val':>7}{'test':>7}")
    for label, files in collect(a.raw, a.binary).items():
        parts = split(files, a.val, a.test, rng)
        for name, fs in parts.items():
            dst = a.out / name / label
            dst.mkdir(parents=True, exist_ok=True)
            for f in fs:
                # prefix with source folder to avoid name clashes when classes are merged
                shutil.copy2(f, dst / f"{f.parent.name}_{f.name}".replace(" ", "_"))
        print(f"{label:<15}{len(parts['train']):>7}{len(parts['val']):>7}{len(parts['test']):>7}")
    print(f"Done -> {a.out}")


if __name__ == "__main__":
    main()
