"""Track workers in a video, count line crossings, and report per-worker PPE compliance.

    python scripts/track_video.py --model runs/pretrained/weights/best.pt --video site.mp4 \
        --line 0.0 0.6 1.0 0.6 --out results/video

--line takes x1 y1 x2 y2 as fractions of frame width/height (default: horizontal line at 60%).
Outputs: annotated.mp4, tracks.csv (per frame/track), workers.csv (per track summary), summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppe.compliance import PERSON, Detection, TrackSmoother, assign_ppe, overall_status  # noqa: E402
from ppe.counting import LineCounter  # noqa: E402
from ppe.geometry import bottom_center  # noqa: E402

COLORS = {"compliant": (0, 180, 0), "violation": (0, 0, 230), "unknown": (0, 200, 230)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="results/video")
    ap.add_argument("--line", nargs=4, type=float, default=[0.0, 0.6, 1.0, 0.6])
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--window", type=int, default=15, help="smoothing window (frames)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.model)
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    p1 = (a.line[0] * W, a.line[1] * H); p2 = (a.line[2] * W, a.line[3] * H)
    counter = LineCounter(p1, p2)
    smoother = TrackSmoother(window=a.window)
    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    per_track: dict[int, Counter] = defaultdict(Counter)
    first_seen, last_seen = {}, {}
    rows = []
    t0 = time.time(); n = 0
    for f, r in enumerate(model.track(a.video, stream=True, persist=True, tracker=a.tracker, conf=a.conf,
                                      imgsz=a.imgsz, device=a.device, verbose=False)):
        if a.max_frames and f >= a.max_frames:
            break
        n += 1
        frame = r.orig_img.copy()
        b = r.boxes
        ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
        dets = [Detection(r.names[int(c)], xyxy, float(cf), tid)
                for c, xyxy, cf, tid in zip(b.cls.tolist(), b.xyxy.tolist(), b.conf.tolist(), ids)]
        for st in assign_ppe(dets):
            if st.track_id is None:
                continue
            tid = st.track_id
            sm = smoother.update(st)
            overall = overall_status(sm.values())
            per_track[tid][overall] += 1
            first_seen.setdefault(tid, f); last_seen[tid] = f
            counter.update(tid, bottom_center(st.box), f)
            rows.append([f, tid, *[round(v, 1) for v in st.box], *[sm[k] for k in sorted(sm)], overall])
            x1, y1, x2, y2 = map(int, st.box)
            col = COLORS[overall]
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            label = f"#{tid} " + " ".join(f"{k}:{v[0].upper()}" for k, v in sorted(sm.items()))
            cv2.putText(frame, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        for d in dets:  # thin boxes for PPE items
            if d.cls != PERSON:
                x1, y1, x2, y2 = map(int, d.box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 1)
        cv2.line(frame, tuple(map(int, p1)), tuple(map(int, p2)), (255, 0, 255), 2)
        cv2.putText(frame, f"in {counter.count_in}  out {counter.count_out}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
        writer.write(frame)
    writer.release()
    elapsed = time.time() - t0

    keys = ["helmet", "vest"]
    with open(out / "tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", *keys, "overall"])
        w.writerows(rows)
    workers = []
    for tid, c in sorted(per_track.items()):
        known = {k: v for k, v in c.items() if k != "unknown"}
        verdict = max(known, key=known.get) if known else "unknown"
        workers.append({"track_id": tid, "first_frame": first_seen[tid], "last_frame": last_seen[tid],
                        "frames": sum(c.values()), "violation_frames": c["violation"],
                        "compliant_frames": c["compliant"], "verdict": verdict})
    with open(out / "workers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(workers[0]) if workers else ["track_id"])
        w.writeheader(); w.writerows(workers)
    summary = {"video": a.video, "frames": n, "fps_processing": round(n / elapsed, 2) if elapsed else None,
               "tracker": a.tracker, "unique_tracks": len(per_track),
               "tracks_min_10_frames": sum(1 for x in workers if x["frames"] >= 10),
               "count_in": counter.count_in, "count_out": counter.count_out,
               "verdicts": dict(Counter(x["verdict"] for x in workers if x["frames"] >= 10)),
               "crossing_events": counter.events}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "crossing_events"}, indent=2))


if __name__ == "__main__":
    main()
