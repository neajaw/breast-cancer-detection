"""End-to-end smoke tests on a tiny synthetic dataset (CPU, no pretrained weights, no internet)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from bcd.config import load_config
from bcd.evaluate import evaluate
from bcd.gradcam import GradCAM, overlay
from bcd.metrics import compute_metrics
from bcd.model import SUPPORTED, build_model, gradcam_target_layer
from bcd.predict import Predictor
from bcd.train import train

CLASSES = ["benign", "malignant", "normal"]


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    for split, n in [("train", 6), ("val", 3), ("test", 3)]:
        for ci, c in enumerate(CLASSES):
            d = root / split / c
            d.mkdir(parents=True)
            for i in range(n):
                arr = (rng.random((48, 48)) * 80 + ci * 60).astype(np.uint8)  # grayscale, class-dependent
                Image.fromarray(arr).save(d / f"{c}_{i}.png")
    return root


def _cfg(data_root: Path, out: Path) -> dict:
    return load_config("configs/busi_efficientnet.yaml", {
        "data": {"root": str(data_root), "img_size": 64, "batch_size": 4, "num_workers": 0},
        "model": {"name": "resnet18", "pretrained": False},
        "train": {"epochs": 2, "patience": 5, "output_dir": str(out)},
    })


def test_metrics_perfect_prediction():
    y = np.array([0, 1, 2, 1])
    p = np.eye(3)[y]
    m = compute_metrics(y, p, CLASSES, "malignant")
    assert m["accuracy"] == 1.0 and m["sensitivity"] == 1.0 and m["specificity"] == 1.0
    assert m["auc"] == pytest.approx(1.0)


@pytest.mark.parametrize("name", SUPPORTED)
def test_models_forward_and_gradcam(name):
    model = build_model(name, 3, pretrained=False).eval()
    x = torch.randn(1, 3, 64, 64)
    assert model(x).shape == (1, 3)
    cam = GradCAM(model, gradcam_target_layer(model, name))
    heat, idx = cam(x)
    cam.remove()
    assert heat.shape == (64, 64) and 0 <= idx < 3
    assert heat.min() >= 0 and heat.max() <= 1


def test_train_evaluate_predict(tiny_dataset, tmp_path):
    out = tmp_path / "run"
    result = train(_cfg(tiny_dataset, out))
    ckpt = Path(result["checkpoint"])
    assert ckpt.exists() and (out / "history.csv").exists()

    metrics = evaluate(str(ckpt), split="test")
    assert {"accuracy", "auc", "sensitivity", "specificity"} <= metrics.keys()
    assert json.loads((out / "metrics_test.json").read_text())["accuracy"] == metrics["accuracy"]
    assert (out / "confusion_matrix_test.png").exists() and (out / "roc_test.png").exists()

    pred = Predictor(str(ckpt))
    img = Image.open(next((tiny_dataset / "test" / "malignant").iterdir()))
    probs, cam_img = pred(img, with_cam=True)
    assert set(probs) == set(CLASSES) and abs(sum(probs.values()) - 1) < 1e-5
    assert cam_img.size == (64, 64)


def test_overlay_shapes():
    img = Image.new("L", (100, 80))
    out = overlay(img, np.random.rand(32, 32))
    assert out.size == (100, 80) and out.mode == "RGB"
