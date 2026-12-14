"""Configuration loading with sensible defaults."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "data": {
        "root": "data/processed",       # contains train/ val/ test/ sub-folders
        "img_size": 224,
        "batch_size": 32,
        "num_workers": 2,
        "positive_class": "malignant",  # class treated as "cancer" for sensitivity/specificity
        "balance": "weights",           # "weights" (class-weighted loss), "sampler", or "none"
    },
    "model": {
        "name": "efficientnet_b0",
        "pretrained": True,
        "dropout": 0.3,
    },
    "train": {
        "epochs": 30,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.05,
        "patience": 7,                  # early stopping on validation AUC
        "amp": True,
        "output_dir": "outputs",
    },
}


def _deep_update(base: dict, new: dict) -> dict:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load a YAML config on top of DEFAULTS, then apply optional overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
    if overrides:
        _deep_update(cfg, overrides)
    return cfg
