"""Edge-deployment benchmark: PyTorch vs ONNX (FP32) on CPU, accuracy and speed.

    python scripts/benchmark.py --model runs/pretrained/weights/best.pt --data data/ppe/data.yaml

For each format and image size: test-split mAP50 / mAP50-95 and CPU latency per image
(Ultralytics' preprocess / inference / postprocess timings), plus model file size.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/ppe/data.yaml")
    ap.add_argument("--imgsz", nargs="+", type=int, default=[640, 416, 320])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    from ultralytics import YOLO

    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sz in a.imgsz:
        onnx_path = YOLO(a.model).export(format="onnx", imgsz=sz, dynamic=False, simplify=True)
        sized = Path(onnx_path).with_name(f"{Path(a.model).stem}_{sz}.onnx")
        os.replace(onnx_path, sized)
        for fmt, path in (("pytorch", a.model), ("onnx", str(sized))):
            r = YOLO(path, task="detect").val(data=a.data, split="test", imgsz=sz, device="cpu", batch=1,
                                              plots=False, verbose=False, project=str(out / "_bench"),
                                              name=f"{fmt}_{sz}", exist_ok=True)
            sp = r.speed
            total = sp["preprocess"] + sp["inference"] + sp["postprocess"]
            rows.append({"format": fmt, "imgsz": sz, "mAP50": round(float(r.box.map50), 4),
                         "mAP50-95": round(float(r.box.map), 4),
                         "inference_ms": round(sp["inference"], 1), "total_ms": round(total, 1),
                         "fps_cpu": round(1000 / total, 1) if total else None,
                         "size_mb": round(Path(path).stat().st_size / 1e6, 2)})
            print(rows[-1])
    import platform
    meta = {"cpu": platform.processor() or platform.machine(), "threads": os.cpu_count()}
    (out / "benchmark.json").write_text(json.dumps({"machine": meta, "rows": rows}, indent=2))
    L = [f"# CPU benchmark ({meta['cpu']}, {meta['threads']} threads, batch 1)", "",
         "| format | imgsz | mAP50 | mAP50-95 | inference ms | total ms | FPS | size MB |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['format']} | {r['imgsz']} | {r['mAP50']:.3f} | {r['mAP50-95']:.3f} | {r['inference_ms']} | "
                 f"{r['total_ms']} | {r['fps_cpu']} | {r['size_mb']} |")
    (out / "benchmark.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
