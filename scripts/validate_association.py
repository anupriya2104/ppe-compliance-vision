"""Check the person<->PPE association rule on GROUND-TRUTH labels (no model involved).

If the rule cannot attach labelled helmets/vests to labelled people, compliance results
would be wrong no matter how good the detector is. Reports, per item class:
  - % of item boxes attached to some person
  - % of people whose status is known (ok/violation) vs unknown
  - people with both a positive and a negative box attached (label conflicts)

    python scripts/validate_association.py --data data/ppe/data.yaml --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppe.compliance import DEFAULT_ITEMS, DEFAULT_REGIONS, PERSON, Detection, assign_ppe  # noqa: E402
from ppe.geometry import center, containment  # noqa: E402
from ppe.dataset import label_path_for, list_images  # noqa: E402


def load_gt(img: Path, names: dict) -> list[Detection]:
    with Image.open(img) as im:
        W, H = im.size
    dets = []
    lp = label_path_for(img)
    if lp.exists():
        for ln in lp.read_text().splitlines():
            if ln.strip():
                c, cx, cy, w, h = ln.split()
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                dets.append(Detection(names[int(float(c))], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    return dets


def evaluate(data: str, split: str, min_containment: float = 0.5, regions=DEFAULT_REGIONS) -> dict:
    cfg = yaml.safe_load(Path(data).read_text())
    names = {int(k): v for k, v in cfg["names"].items()}
    root = Path(cfg["path"])
    item_cls = {c: item for item, pair in DEFAULT_ITEMS.items() for c in pair}
    attached, total = Counter(), Counter()
    status = {item: Counter() for item in DEFAULT_ITEMS}
    conflicts = Counter()
    persons = 0
    for img in list_images(root / "images" / split):
        dets = load_gt(img, names)
        people = [d for d in dets if d.cls == PERSON]
        persons += len(people)
        for d in dets:
            if d.cls in item_cls:
                total[d.cls] += 1
                item = item_cls[d.cls]
                lo, hi = regions[item]
                ok = False
                for p in people:
                    h = p.box[3] - p.box[1]
                    rel = (center(d.box)[1] - p.box[1]) / h if h > 0 else -1
                    if lo <= rel <= hi and containment(d.box, p.box) >= min_containment:
                        ok = True
                        break
                attached[d.cls] += ok
        for st in assign_ppe(dets, min_containment=min_containment, regions=regions):
            for item, s in st.items.items():
                status[item][s] += 1
        # conflicts: a person with both pos and neg of the same item (ignoring confidence)
        for item, (pos, neg) in DEFAULT_ITEMS.items():
            for p in people:
                has = {c for c in (pos, neg) for d in dets if d.cls == c and containment(d.box, p.box) >= min_containment}
                if len(has) == 2:
                    conflicts[item] += 1
    return {
        "split": split, "persons": persons, "min_containment": min_containment, "regions": regions,
        "item_boxes_attached_pct": {c: round(100 * attached[c] / total[c], 1) if total[c] else None for c in total},
        "item_boxes_total": dict(total),
        "person_status_pct": {i: {k: round(100 * v / max(1, sum(c.values())), 1) for k, v in c.items()}
                              for i, c in status.items()},
        "persons_with_conflicting_labels": dict(conflicts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ppe/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/association_check.json")
    a = ap.parse_args()
    rep = evaluate(a.data, a.split)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
