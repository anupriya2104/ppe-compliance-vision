import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ppe.curves import summarize_curves
from ppe.dataset import (audit_dataset, find_near_duplicates, fingerprint, make_test_split,
                         parse_label_file, report_markdown)

NAMES = ["helmet", "vest", "Person"]


def _img(path: Path, seed: int, size=(64, 48)):
    rng = np.random.default_rng(seed)
    arr = (rng.random((size[1] // 8, size[0] // 8, 3)) * 255).astype("uint8")
    Image.fromarray(arr).resize(size, Image.NEAREST).save(path)


def _dataset(root: Path, n_train=16, n_val=4):
    for split, n in (("train", n_train), ("val", n_val)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            name = f"{split}{i}"
            _img(root / "images" / split / f"{name}.jpg", seed=hash((split, i)) % 10_000)
            cls = 1 if i % 4 == 0 else 0  # vest is the rare class
            (root / "labels" / split / f"{name}.txt").write_text(f"{cls} 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.4 0.8\n")
    return root


def test_parse_label_file_flags_problems(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.1 0.1\n"
                 "0 0.5 0.5 0.1 0.1\n"     # exact duplicate
                 "7 0.5 0.5 0.1 0.1\n"     # class out of range
                 "1 0.5 0.5 0 0.1\n"       # zero width
                 "1 1.2 0.5 0.1 0.1\n"     # outside 0..1
                 "2 0.98 0.5 0.2 0.1\n"    # sticks out of the image
                 "2 0.5 0.5\n"             # wrong field count
                 "x 0.5 0.5 0.1 0.1\n")    # non-numeric
    boxes, issues = parse_label_file(f, 3)
    problems = [i.problem for i in issues]
    assert len(boxes) == 3  # first box, the out-of-range-coordinate box and the protruding box are kept
    for needle in ("duplicate", "out of range", "zero", "outside 0..1", "outside the image", "5 fields", "non-numeric"):
        assert any(needle in p for p in problems), needle


def test_near_duplicates_found_and_distinct_images_not(tmp_path):
    a, b, c = tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "c.jpg"
    _img(a, 1, (200, 150))
    Image.open(a).resize((160, 120)).save(b, quality=60)  # resized + re-encoded copy
    _img(c, 2, (200, 150))
    fps = {p.name: fingerprint(p) for p in (a, b, c)}
    pairs = find_near_duplicates(fps)
    assert [(x, y) for x, y, _ in pairs] == [("a.jpg", "b.jpg")]
    assert pairs[0][2] > 0.95
    cross = find_near_duplicates({"a.jpg": fps["a.jpg"]}, {"b.jpg": fps["b.jpg"], "c.jpg": fps["c.jpg"]})
    assert [(x, y) for x, y, _ in cross] == [("a.jpg", "b.jpg")]


def test_audit_counts(tmp_path):
    root = _dataset(tmp_path / "ds")
    rep = audit_dataset(root, NAMES)
    tr = rep["splits"]["train"]
    assert tr["images"] == 16 and tr["boxes_total"] == 32
    assert tr["instances"] == {"helmet": 12, "vest": 4, "Person": 16}
    assert rep["train_imbalance_ratio_max_over_min"] == pytest.approx(4.0)
    assert "train_vs_val" in rep["near_duplicates"]
    md = report_markdown(rep)
    assert "| helmet | 12 (12) | 3 (3) |" in md


def test_test_split_is_disjoint_stratified_and_excludes(tmp_path):
    root = _dataset(tmp_path / "ds")
    out = tmp_path / "out"
    s = make_test_split(root, out, test_frac=0.25, seed=1, class_names=NAMES, exclude={"train3.jpg"})
    tr = {p.name for p in (out / "images" / "train").iterdir()}
    te = {p.name for p in (out / "images" / "test").iterdir()}
    assert not tr & te
    assert "train3.jpg" not in tr | te
    assert s["train"] + s["test"] == 15 and s["val"] == 4
    # rare class (vest) present in both train and test
    vest_in = lambda d: any((out / "labels" / d / f"{Path(n).stem}.txt").read_text().startswith("1 ")  # noqa: E731
                            for n in (tr if d == "train" else te))
    assert vest_in("train") and vest_in("test")
    assert (out / "data.yaml").read_text().count("test: images/test") == 1
    assert json.loads((out / "split_summary.json").read_text())["excluded_from_train"] == 1
    # deterministic
    s2 = make_test_split(root, tmp_path / "out2", test_frac=0.25, seed=1, exclude={"train3.jpg"})
    assert {p.name for p in (tmp_path / "out2" / "images" / "test").iterdir()} == te and s2 == {**s}


def _curves(val_total):
    n = len(val_total)
    tr = np.linspace(3.0, 1.0, n)
    return pd.DataFrame({
        "epoch": range(1, n + 1),
        **{f"train/{k}": tr / 3 for k in ("box_loss", "cls_loss", "dfl_loss")},
        **{f"val/{k}": np.array(val_total) / 3 for k in ("box_loss", "cls_loss", "dfl_loss")},
        "metrics/mAP50(B)": np.linspace(0.2, 0.6, n),
        "metrics/mAP50-95(B)": np.linspace(0.1, 0.4, n),
    })


def test_curves_detect_overfitting():
    s = summarize_curves(_curves([3.0, 2.5, 2.0, 2.2, 2.4, 2.6]))
    assert s["val_loss_min_epoch"] == 3
    assert s["overfitting_signal"] is True
    assert s["val_loss_rise_pct"] == pytest.approx(30.0)
    assert s["best_epoch_by_map50_95"] == 6


def test_curves_no_overfitting_when_val_keeps_falling():
    s = summarize_curves(_curves([3.0, 2.5, 2.2, 2.0, 1.9, 1.85]))
    assert s["overfitting_signal"] is False
    assert s["val_loss_rise_after_min"] == 0.0


def test_curves_strip_column_whitespace(tmp_path):
    from ppe.curves import load_results
    df = _curves([3, 2, 1])
    df.columns = [f"  {c}" for c in df.columns]
    df.to_csv(tmp_path / "r.csv", index=False)
    assert "epoch" in load_results(tmp_path / "r.csv").columns
