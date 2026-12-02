"""Download construction-ppe, audit it, and build train/val/test splits.

    python scripts/prepare_data.py --out data/ppe

Writes results/dataset_audit.{md,json} and data/ppe/data.yaml.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppe.dataset import DUP_CORR, audit_dataset, make_test_split, report_markdown  # noqa: E402

CLASSES = ["helmet", "gloves", "vest", "boots", "goggles", "Person",
           "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest"]


def locate_dataset(src: str | None) -> Path:
    if src:
        return Path(src)
    from ultralytics.data.utils import check_det_dataset  # downloads on first use
    info = check_det_dataset("construction-ppe.yaml")
    return Path(info["path"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="existing construction-ppe folder (skips download)")
    ap.add_argument("--out", default="data/ppe")
    ap.add_argument("--test-frac", type=float, default=0.125)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()

    src = locate_dataset(a.src)
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    print(f"Auditing {src} ...")
    rep = audit_dataset(src, CLASSES, splits=("train", "val"))
    (res / "dataset_audit.json").write_text(json.dumps(rep, indent=2))
    (res / "dataset_audit.md").write_text(report_markdown(rep))
    print(report_markdown(rep))

    # Drop train images that are true duplicates of a val image so val/test stay unseen.
    leaked = {a_ for a_, _, c in rep["near_duplicates"].get("train_vs_val", []) if c >= DUP_CORR}
    summary = make_test_split(src, Path(a.out), a.test_frac, a.seed, CLASSES, exclude=leaked)
    print("Split:", summary)

    rep2 = audit_dataset(Path(a.out), CLASSES)
    (res / "dataset_audit_after_split.md").write_text(report_markdown(rep2))
    (res / "dataset_audit_after_split.json").write_text(json.dumps(rep2, indent=2))
    print(f"data.yaml -> {Path(a.out) / 'data.yaml'}")


if __name__ == "__main__":
    main()
