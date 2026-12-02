"""Evaluate every finished run on the held-out TEST split and write the results tables.

    python scripts/evaluate.py --data data/ppe/data.yaml --project runs --out results

For each run: precision, recall, mAP50, mAP50-95 overall and per class (test split),
learning-curve summary (best epoch, overfitting signal), confusion matrix and PR curve
plots (saved by Ultralytics under runs/<name>/test/).
Also evaluates the untouched COCO model on the `Person` class only, as a zero-shot baseline.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppe.curves import load_results, plot_curves, summarize_curves  # noqa: E402

ORDER = ["pretrained", "scratch", "frozen", "noaug"]


def val_metrics(model_path: str, data: str, split: str, imgsz: int, device, project: str, name: str,
                classes=None) -> dict:
    from ultralytics import YOLO

    m = YOLO(model_path)
    r = m.val(data=data, split=split, imgsz=imgsz, device=device, project=project, name=name,
              exist_ok=True, plots=True, classes=classes, verbose=False)
    names = r.names
    per_class = {}
    for i, c in enumerate(r.box.ap_class_index):
        per_class[names[int(c)]] = {
            "precision": round(float(r.box.p[i]), 4), "recall": round(float(r.box.r[i]), 4),
            "mAP50": round(float(r.box.ap50[i]), 4), "mAP50-95": round(float(r.box.ap[i]), 4)}
    return {"precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
            "mAP50": round(float(r.box.map50), 4), "mAP50-95": round(float(r.box.map), 4),
            "per_class": per_class, "speed_ms": {k: round(v, 2) for k, v in r.speed.items()}}


def coco_person_baseline(data: str, imgsz: int, device, project: str) -> dict:
    """COCO yolov8n with no fine-tuning, scored on Person boxes only.

    COCO class 0 'person' is remapped to this dataset's Person id by evaluating on a
    temporary copy of the test labels that keeps only Person boxes renamed to id 0.
    """
    import yaml
    from ultralytics import YOLO

    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg["path"])
    pid = [k for k, v in cfg["names"].items() if v == "Person"][0]
    tmp = Path(project) / "_person_only"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "labels" / "test").mkdir(parents=True)
    # Copy (not symlink): Ultralytics resolves symlinks and would then read the ORIGINAL
    # labels next to the real images, where class 0 is `helmet`, not person.
    shutil.copytree(root / "images" / "test", tmp / "images" / "test")
    for lf in (root / "labels" / "test").glob("*.txt"):
        keep = [ln.split(maxsplit=1)[1] for ln in lf.read_text().splitlines()
                if ln.strip() and int(float(ln.split()[0])) == pid]
        (tmp / "labels" / "test" / lf.name).write_text("".join(f"0 {k}\n" for k in keep))
    names = {i: n for i, n in YOLO("yolov8n.pt").names.items()}
    (tmp / "data.yaml").write_text(yaml.safe_dump({"path": str(tmp.resolve()), "train": "images/test",
                                                   "val": "images/test", "test": "images/test", "names": names}))
    r = YOLO("yolov8n.pt").val(data=str(tmp / "data.yaml"), split="test", imgsz=imgsz, device=device,
                               classes=[0], project=project, name="coco_zero_shot", exist_ok=True,
                               plots=False, verbose=False)
    return {"precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
            "mAP50": round(float(r.box.map50), 4), "mAP50-95": round(float(r.box.map), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ppe/data.yaml")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-baseline", action="store_true")
    a = ap.parse_args()
    a.project = str(Path(a.project).resolve())  # see train.py: relative paths get nested

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = [n for n in ORDER if (Path(a.project) / n / "weights" / "best.pt").exists()]
    if not runs:
        sys.exit(f"No finished runs under {a.project}/")
    results, curves = {}, {}
    for n in runs:
        rd = Path(a.project) / n
        df = load_results(rd / "results.csv")
        curves[n] = df
        exp = json.loads((rd / "experiment.json").read_text()) if (rd / "experiment.json").exists() else {}
        test = val_metrics(str(rd / "weights" / "best.pt"), a.data, "test", a.imgsz, a.device, str(rd), "test")
        results[n] = {"experiment": exp, "curves": summarize_curves(df), "test": test}
        print(n, {k: test[k] for k in ("precision", "recall", "mAP50", "mAP50-95")})
    if "pretrained" in runs:
        # Person-class score of the fine-tuned model, for a like-for-like comparison with zero-shot COCO
        results["pretrained"]["test_person_only"] = results["pretrained"]["test"]["per_class"].get("Person")
    if not a.skip_baseline:
        results["coco_zero_shot_person"] = coco_person_baseline(a.data, a.imgsz, a.device, a.project)

    plot_curves(curves, out / "learning_curves.png")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    (out / "summary.md").write_text(summary_markdown(results))
    for n in runs:  # copy the key plots of each run next to the summary
        for f in ("confusion_matrix_normalized.png", "BoxPR_curve.png", "PR_curve.png"):
            src = Path(a.project) / n / "test" / f
            if src.exists():
                shutil.copy2(src, out / f"{n}_{f}")
    print((out / "summary.md").read_text())


def summary_markdown(res: dict) -> str:
    L = ["# Results (held-out test split)", "",
         "| run | init | precision | recall | mAP50 | mAP50-95 | best epoch | val-loss rise after min | train min |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in ORDER:
        if n not in res:
            continue
        t, c, e = res[n]["test"], res[n]["curves"], res[n]["experiment"]
        L.append(f"| {n} | {e.get('weights_init', '')} | {t['precision']:.3f} | {t['recall']:.3f} | {t['mAP50']:.3f} | "
                 f"{t['mAP50-95']:.3f} | {c['best_epoch_by_map50_95']} | {c['val_loss_rise_pct']}% | {e.get('train_minutes', '')} |")
    if "coco_zero_shot_person" in res:
        z = res["coco_zero_shot_person"]
        p = res.get("pretrained", {}).get("test_person_only")
        L += ["", "## Person class: zero-shot COCO vs fine-tuned", "",
              "| model | precision | recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|",
              f"| COCO yolov8n, no fine-tuning | {z['precision']:.3f} | {z['recall']:.3f} | {z['mAP50']:.3f} | {z['mAP50-95']:.3f} |"]
        if p:
            L.append(f"| fine-tuned (pretrained run) | {p['precision']:.3f} | {p['recall']:.3f} | {p['mAP50']:.3f} | {p['mAP50-95']:.3f} |")
    if "pretrained" in res:
        L += ["", "## Per-class (pretrained run, test split)", "",
              "| class | precision | recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
        for c, m in res["pretrained"]["test"]["per_class"].items():
            L.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['mAP50']:.3f} | {m['mAP50-95']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
