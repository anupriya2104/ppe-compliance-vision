"""Training experiments (same data, same epochs, same seed; one thing changes per run).

    pretrained   YOLOv8n initialised from COCO weights, full fine-tune      (main model)
    scratch      same architecture, random init                             (value of transfer learning)
    frozen       COCO weights, first 10 layers (backbone) frozen            (head-only transfer)
    noaug        pretrained, augmentation off (no mosaic/HSV/flip/scale)    (value of augmentation)

    python scripts/train.py --data data/ppe/data.yaml --runs pretrained scratch frozen noaug --epochs 60
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

NO_AUG = dict(mosaic=0.0, mixup=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.0,
              scale=0.0, translate=0.0, degrees=0.0, erasing=0.0, close_mosaic=0)

EXPERIMENTS = {
    "pretrained": dict(weights="yolov8n.pt"),
    "scratch": dict(weights="yolov8n.yaml", pretrained=False),
    "frozen": dict(weights="yolov8n.pt", freeze=10),
    "noaug": dict(weights="yolov8n.pt", **NO_AUG),
}


def run(name: str, data: str, epochs: int, imgsz: int, batch: int, device, project: str,
        seed: int, patience: int, fraction: float, workers: int) -> dict:
    from ultralytics import YOLO

    cfg = dict(EXPERIMENTS[name])
    weights = cfg.pop("weights")
    model = YOLO(weights)
    # Absolute path: with a relative `project`, recent Ultralytics versions nest the run
    # under runs/detect/<project>/<name>, so later scripts would not find the weights.
    project = str(Path(project).resolve())
    t0 = time.time()
    model.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                project=project, name=name, exist_ok=True, seed=seed, deterministic=True,
                patience=patience, fraction=fraction, workers=workers, plots=True, **cfg)
    minutes = (time.time() - t0) / 60
    info = {"run": name, "weights_init": weights, "overrides": cfg, "epochs": epochs,
            "imgsz": imgsz, "batch": batch, "seed": seed, "train_minutes": round(minutes, 2)}
    out = Path(model.trainer.save_dir)
    (out / "experiment.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ppe/data.yaml")
    ap.add_argument("--runs", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--fraction", type=float, default=1.0, help="<1 to train on a subset (smoke tests)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for name in a.runs:
        print(f"\n=== {name} ===")
        print(run(name, a.data, a.epochs, a.imgsz, a.batch, a.device, a.project, a.seed,
                  a.patience, a.fraction, a.workers))


if __name__ == "__main__":
    main()
