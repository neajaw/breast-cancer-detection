"""Predict on one image or a folder of images, optionally saving Grad-CAM overlays.

Usage:
    python -m bcd.predict --checkpoint outputs/busi_efficientnet/best.pt --input path/to/image.png --gradcam
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from .data import build_transforms
from .gradcam import GradCAM, overlay
from .model import gradcam_target_layer
from .utils import get_device, load_checkpoint

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class Predictor:
    def __init__(self, checkpoint: str, device: torch.device | None = None):
        self.device = device or get_device()
        self.model, self.cfg, self.classes = load_checkpoint(checkpoint, self.device)
        self.tf = build_transforms(self.cfg["data"]["img_size"], train=False)
        self.cam = GradCAM(self.model, gradcam_target_layer(self.model, self.cfg["model"]["name"]))

    def __call__(self, image: Image.Image, with_cam: bool = False):
        x = self.tf(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), 1)[0].cpu().tolist()
        result = {c: p for c, p in zip(self.classes, probs, strict=True)}
        if not with_cam:
            return result, None
        heat, _ = self.cam(x)
        return result, overlay(image.resize(x.shape[2:][::-1]), heat)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True, help="Image file or folder")
    ap.add_argument("--gradcam", action="store_true", help="Save Grad-CAM overlays")
    ap.add_argument("--out-dir", default="predictions")
    a = ap.parse_args()

    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    pred = Predictor(a.checkpoint)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in files:
        probs, cam_img = pred(Image.open(f), with_cam=a.gradcam)
        label = max(probs, key=probs.get)
        rows.append({"file": str(f), "prediction": label, **{f"p_{k}": round(v, 4) for k, v in probs.items()}})
        print(f"{f.name}: {label} ({probs[label]:.1%})")
        if cam_img is not None:
            cam_img.save(out / f"{f.stem}_gradcam.png")

    with open(out / "predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} predictions to {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
