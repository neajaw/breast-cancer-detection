"""Small helpers: seeding, device selection, checkpoint I/O, inference loop."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from .model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path: str | Path, model: torch.nn.Module, cfg: dict, classes: list[str],
                    epoch: int, metrics: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "classes": classes,
                "epoch": epoch, "metrics": metrics}, path)


def load_checkpoint(path: str | Path, device: torch.device | None = None):
    """Rebuild the model from a checkpoint. Returns (model, cfg, classes)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg, classes = ckpt["config"], ckpt["classes"]
    model = build_model(cfg["model"]["name"], len(classes), pretrained=False,
                        dropout=cfg["model"]["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg, classes


@torch.no_grad()
def predict_loader(model: torch.nn.Module, loader, device: torch.device, tta: bool = False):
    """Run inference over a DataLoader. Returns (y_true, probs) as numpy arrays."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        if tta:  # horizontal-flip test-time augmentation
            logits = (logits + model(torch.flip(x, dims=[3]))) / 2
        ps.append(torch.softmax(logits.float(), 1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()
