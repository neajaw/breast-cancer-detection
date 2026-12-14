"""Evaluate a trained checkpoint on the held-out test split.

Usage:
    python -m bcd.evaluate --checkpoint outputs/busi_efficientnet/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from .data import build_dataloaders
from .metrics import compute_metrics
from .utils import get_device, load_checkpoint, predict_loader


def plot_confusion(cm, classes, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(np.array(cm), display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y, probs, classes, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for i, c in enumerate(classes):
        if len(np.unique(y == i)) < 2:
            continue
        RocCurveDisplay.from_predictions((y == i).astype(int), probs[:, i], name=c, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title("ROC (one-vs-rest, test)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(checkpoint: str, data_root: str | None = None, split: str = "test",
             tta: bool = True, out_dir: str | None = None) -> dict:
    device = get_device()
    model, cfg, classes = load_checkpoint(checkpoint, device)
    if data_root:
        cfg["data"]["root"] = data_root
    loader = build_dataloaders(cfg)[split]
    if loader is None:
        raise FileNotFoundError(f"No '{split}' split found under {cfg['data']['root']}")

    y, p = predict_loader(model, loader, device, tta=tta)
    metrics = compute_metrics(y, p, classes, cfg["data"]["positive_class"])

    out = Path(out_dir or Path(checkpoint).parent)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"metrics_{split}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    plot_confusion(metrics["confusion_matrix"], classes, out / f"confusion_matrix_{split}.png")
    plot_roc(y, p, classes, out / f"roc_{split}.png")

    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))
    print(f"Saved metrics and plots to {out}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--no-tta", action="store_true", help="Disable flip test-time augmentation")
    ap.add_argument("--out-dir")
    a = ap.parse_args()
    evaluate(a.checkpoint, a.data_root, a.split, tta=not a.no_tta, out_dir=a.out_dir)


if __name__ == "__main__":
    main()
