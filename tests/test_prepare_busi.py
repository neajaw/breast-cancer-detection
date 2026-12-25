"""Tests for duplicate removal in scripts/prepare_busi.py, on synthetic images."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_busi.py"
spec = importlib.util.spec_from_file_location("prepare_busi", SCRIPT)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def _image(seed: int) -> Image.Image:
    blocks = np.random.default_rng(seed).integers(0, 255, (24, 24), dtype=np.uint8)
    return Image.fromarray(blocks).resize((192, 192), Image.Resampling.BICUBIC)


@pytest.fixture
def raw(tmp_path) -> Path:
    root = tmp_path / "raw"
    for k, label in enumerate(["benign", "malignant", "normal"]):
        (root / label).mkdir(parents=True)
        for i in range(1, 21):
            _image(1000 * k + i).save(root / label / f"{label} ({i}).png")
    _image(0).save(root / "benign" / "benign (1)_mask.png")
    return root


def _run(monkeypatch, raw: Path, out: Path, *args: str) -> set[str]:
    monkeypatch.setattr(sys, "argv", ["prepare_busi.py", "--raw", str(raw), "--out", str(out), *args])
    prep.main()
    names = [p.name.split("_", 1)[1] for p in out.glob("*/*/*.png")]
    assert len(names) == len(set(names))
    return set(names)


def test_distinct_images_are_kept(raw, tmp_path, monkeypatch):
    assert len(_run(monkeypatch, raw, tmp_path / "out")) == 60


def test_near_identical_copy_and_conflicting_label(raw, tmp_path, monkeypatch):
    _image(2).resize((180, 180)).save(raw / "benign" / "benign (3).png")      # copy of benign (2)
    _image(4).save(raw / "malignant" / "malignant (5).png")                   # benign (4) labelled malignant
    names = _run(monkeypatch, raw, tmp_path / "out")
    assert "benign_(2).png" in names and "benign_(3).png" not in names
    assert "benign_(4).png" not in names and "malignant_(5).png" not in names
    assert len(names) == 57
    assert (tmp_path / "out" / "removed_images.csv").read_text().count("\n") == 4
    assert len(_run(monkeypatch, raw, tmp_path / "out", "--keep-duplicates")) == 60


def test_binary_mode_merges_benign_and_normal(raw, tmp_path, monkeypatch):
    _image(4).save(raw / "normal" / "normal (5).png")     # same binary label, so one copy stays
    names = _run(monkeypatch, raw, tmp_path / "out", "--binary")
    assert len(names) == 59


@pytest.mark.parametrize("sep", [",", ";"])
def test_published_list(raw, tmp_path, monkeypatch, sep):
    path = tmp_path / "dataset_comment_list.csv"
    path.write_text(sep.join(["ID", "Filename", "Objection", "Annotation"]) + "\n"
                    + sep.join(["7", "benign (7).png & benign (8).png & benign (9).png", "", "text"]) + "\n"
                    + sep.join(["10", "benign (10).png", "axilla", ""]) + "\n", encoding="utf-8-sig")
    names = _run(monkeypatch, raw, tmp_path / "out", "--duplicates-csv", str(path))
    assert "benign_(7).png" in names and len(names) == 58


def test_wrong_csv_is_rejected(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit):
        prep.read_duplicates_csv(path)


def test_cross_label_pairs_match_the_paper():
    paper = [(42, 488), (85, 489), (131, 488), (164, 489), (333, 514), (333, 515), (399, 530), (406, 531),
             (433, 582), (269, 648), (437, 681)]

    def name(n: int) -> str:
        if n <= 437:
            return f"benign ({n})"
        return f"malignant ({n - 437})" if n <= 647 else f"normal ({n - 647})"

    assert [(name(a), name(b)) for a, b in paper] == prep.CROSS_LABEL_PAIRS
