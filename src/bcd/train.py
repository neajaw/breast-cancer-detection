"""Train a classifier.

Usage:
    python -m bcd.train --config configs/busi_efficientnet.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from .config import load_config
from .data import build_dataloaders
from .metrics import compute_metrics
from .model import build_model
from .utils import get_device, predict_loader, save_checkpoint, seed_everything


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


def train(cfg: dict) -> dict:
    seed_everything(cfg["seed"])
    device = get_device()
    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = build_dataloaders(cfg)
    classes = loaders["classes"]
    print(f"Device: {device} | classes: {classes} | "
          f"train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)}")

    model = build_model(cfg["model"]["name"], len(classes), cfg["model"]["pretrained"],
                        cfg["model"]["dropout"]).to(device)

    cw = loaders["class_weights"]
    criterion = nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None,
                                    label_smoothing=cfg["train"]["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"]["weight_decay"])
    epochs = cfg["train"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    log_path = out_dir / "history.csv"
    fields = ["epoch", "train_loss", "val_auc", "val_balanced_accuracy", "val_sensitivity", "lr", "time_s"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    best_auc, best_epoch, bad_epochs = -math.inf, 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, use_amp)
        y, p = predict_loader(model, loaders["val"], device)
        m = compute_metrics(y, p, classes, cfg["data"]["positive_class"])
        scheduler.step()

        val_auc = m["auc"] if not math.isnan(m["auc"]) else m["balanced_accuracy"]
        row = {"epoch": epoch, "train_loss": round(loss, 4), "val_auc": round(m["auc"], 4),
               "val_balanced_accuracy": round(m["balanced_accuracy"], 4),
               "val_sensitivity": round(m.get("sensitivity", float("nan")), 4),
               "lr": optimizer.param_groups[0]["lr"], "time_s": round(time.time() - t0, 1)}
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        print(f"[{epoch:03d}/{epochs}] loss={loss:.4f} val_auc={m['auc']:.4f} "
              f"bal_acc={m['balanced_accuracy']:.4f} sens={m.get('sensitivity', float('nan')):.3f}")

        if val_auc > best_auc:
            best_auc, best_epoch, bad_epochs = val_auc, epoch, 0
            save_checkpoint(out_dir / "best.pt", model, cfg, classes, epoch, m)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["train"]["patience"]:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

    print(f"Best validation AUC {best_auc:.4f} at epoch {best_epoch}. Checkpoint: {out_dir / 'best.pt'}")
    return {"best_val_auc": best_auc, "best_epoch": best_epoch, "checkpoint": str(out_dir / "best.pt")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/busi_efficientnet.yaml")
    ap.add_argument("--data-root", help="Override data.root")
    ap.add_argument("--epochs", type=int, help="Override train.epochs")
    ap.add_argument("--model", help="Override model.name")
    ap.add_argument("--output-dir", help="Override train.output_dir")
    a = ap.parse_args()

    overrides: dict = {}
    if a.data_root:
        overrides.setdefault("data", {})["root"] = a.data_root
    if a.epochs:
        overrides.setdefault("train", {})["epochs"] = a.epochs
    if a.model:
        overrides.setdefault("model", {})["name"] = a.model
    if a.output_dir:
        overrides.setdefault("train", {})["output_dir"] = a.output_dir
    train(load_config(a.config, overrides))


if __name__ == "__main__":
    main()
