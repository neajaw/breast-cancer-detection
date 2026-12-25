"""Prepare the BUSI breast-ultrasound dataset into stratified train/val/test folders.

The raw download looks like:
    Dataset_BUSI_with_GT/
        benign/     benign (1).png, benign (1)_mask.png, ...
        malignant/  ...
        normal/     ...

This script drops the segmentation masks, removes duplicate images, and copies the rest to:
    data/processed/{train,val,test}/{benign,malignant,normal}/

BUSI contains many copies of the same image (Pawlowska et al. 2023, doi:10.1016/j.dib.2023.109247). A random split
can put copies in both train and test, which inflates the test scores. Duplicates are found from:
    1. near-identical pixels (difference hash; this misses copies that were cropped or rescaled),
    2. the image pairs with two different labels listed in Table B2 of the paper,
    3. --duplicates-csv: the paper's own list, dataset_comment_list.csv from doi:10.17632/k8t3gnx9h6.1 (recommended).
One image per group is kept. Groups with conflicting labels are dropped completely.

Usage:
    python scripts/prepare_busi.py --raw data/raw/Dataset_BUSI_with_GT --out data/processed \\
        --duplicates-csv dataset_comment_list.csv
    python scripts/prepare_busi.py --raw ... --binary   # benign+normal vs malignant
    python scripts/prepare_busi.py --raw ... --keep-duplicates   # old behaviour, no duplicate removal
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NAME = re.compile(r"(benign|malignant|normal)\s*\((\d+)\)", re.IGNORECASE)

# Same image under two labels (Pawlowska et al. 2023, Table B2), as BUSI file names without the extension.
# The paper numbers all images 1-780: malignant = number - 437, normal = number - 647.
CROSS_LABEL_PAIRS = [
    ("benign (42)", "malignant (51)"), ("benign (85)", "malignant (52)"), ("benign (131)", "malignant (51)"),
    ("benign (164)", "malignant (52)"), ("benign (333)", "malignant (77)"), ("benign (333)", "malignant (78)"),
    ("benign (399)", "malignant (93)"), ("benign (406)", "malignant (94)"), ("benign (433)", "malignant (145)"),
    ("benign (269)", "normal (1)"), ("benign (437)", "normal (34)"),
]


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


def dhash(path: Path, size: int = 16) -> np.ndarray:
    """Difference hash: is each pixel of a small grayscale copy darker than its right-hand neighbour?"""
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def read_duplicates_csv(path: Path) -> list[list[str]]:
    """Read duplicate groups from dataset_comment_list.csv ('&' joins the copies in its Filename column)."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        header = f.readline()
        f.seek(0)
        rows = list(csv.DictReader(f, delimiter=max(",;\t", key=header.count)))
    col = next((c for c in (rows[0] if rows else {}) if c and c.strip().lower() == "filename"), None)
    if col is None:
        raise SystemExit(f"No 'Filename' column found in {path}")
    groups = [[f"{c.lower()} ({int(n)})" for c, n in NAME.findall(r[col] or "")] for r in rows]
    groups = [g for g in groups if len(g) > 1]
    if not groups:
        raise SystemExit(f"No duplicate groups found in {path}; is this dataset_comment_list.csv?")
    return groups


def remove_duplicates(by_class: dict[str, list[Path]], listed: list[list[str]], max_distance: int):
    """Keep one image per duplicate group and none from groups with conflicting labels.

    Returns the cleaned {label: files} and a list of (removed file, reason, group members).
    """
    files = [f for fs in by_class.values() for f in fs]
    labels = [label for label, fs in by_class.items() for _ in fs]
    parent = list(range(len(files)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i: int, j: int) -> None:
        a, b = sorted((find(i), find(j)))
        parent[b] = a

    hashes = np.stack([dhash(f) for f in files])
    for i in range(len(files) - 1):
        for j in np.flatnonzero((hashes[i + 1:] != hashes[i]).sum(1) <= max_distance):
            link(i, i + 1 + int(j))

    index = {f"{m[1].lower()} ({int(m[2])})": i for i, f in enumerate(files) if (m := NAME.fullmatch(f.stem))}
    for group in listed:
        ids = [index[n] for n in group if n in index]
        for i in ids[1:]:
            link(ids[0], i)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(files)):
        groups[find(i)].append(i)

    kept: dict[str, list[Path]] = {label: [] for label in by_class}
    removed = []
    for ids in groups.values():
        members = " & ".join(files[i].name for i in ids)
        if len({labels[i] for i in ids}) > 1:
            removed += [(files[i], "conflicting labels", members) for i in ids]
        else:
            kept[labels[ids[0]]].append(files[ids[0]])
            removed += [(files[i], "duplicate", members) for i in ids[1:]]
    return kept, removed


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
    ap.add_argument("--duplicates-csv", type=Path, help="dataset_comment_list.csv from doi:10.17632/k8t3gnx9h6.1")
    ap.add_argument("--hash-distance", type=int, default=10,
                    help="Images whose 256-bit hashes differ in at most this many bits count as duplicates")
    ap.add_argument("--keep-duplicates", action="store_true", help="Do not remove duplicate images")
    a = ap.parse_args()

    by_class = collect(a.raw, a.binary)
    removed = []
    if not a.keep_duplicates:
        listed = [list(p) for p in CROSS_LABEL_PAIRS]
        if a.duplicates_csv:
            listed += read_duplicates_csv(a.duplicates_csv)
        else:
            print("Note: without --duplicates-csv, cropped or rescaled copies may remain (see the top of this file).")
        total = sum(map(len, by_class.values()))
        by_class, removed = remove_duplicates(by_class, listed, a.hash_distance)
        conflicts = sum(reason == "conflicting labels" for _, reason, _ in removed)
        print(f"Removed {len(removed)} of {total} images: {len(removed) - conflicts} duplicates, "
              f"{conflicts} with conflicting labels")

    if a.out.exists():
        shutil.rmtree(a.out)
    rng = random.Random(a.seed)
    print(f"{'class':<15}{'train':>7}{'val':>7}{'test':>7}")
    for label, files in by_class.items():
        parts = split(files, a.val, a.test, rng)
        for name, fs in parts.items():
            dst = a.out / name / label
            dst.mkdir(parents=True, exist_ok=True)
            for f in fs:
                # prefix with source folder to avoid name clashes when classes are merged
                shutil.copy2(f, dst / f"{f.parent.name}_{f.name}".replace(" ", "_"))
        print(f"{label:<15}{len(parts['train']):>7}{len(parts['val']):>7}{len(parts['test']):>7}")
    if removed:
        with open(a.out / "removed_images.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "reason", "group"])
            w.writerows((f.name, reason, members) for f, reason, members in removed)
    print(f"Done -> {a.out}")


if __name__ == "__main__":
    main()
