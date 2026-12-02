"""Dataset audit and split management for YOLO-format detection datasets.

Layout expected (Ultralytics standard):
    root/images/<split>/*.jpg   root/labels/<split>/*.txt
Each label line: `cls cx cy w h` with coordinates normalised to 0..1.
"""
from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

DUP_CORR = 0.95  # >= this thumbnail correlation: duplicate; 0.85-0.95: same scene, review
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class LabelIssue:
    file: str
    line: int
    problem: str


@dataclass
class SplitStats:
    images: int = 0
    background_images: int = 0
    missing_label_files: int = 0
    instances: Counter = field(default_factory=Counter)
    images_with_class: Counter = field(default_factory=Counter)
    box_area_frac: list = field(default_factory=list)  # w*h (normalised) per box
    issues: list = field(default_factory=list)
    sizes: Counter = field(default_factory=Counter)


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def label_path_for(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def parse_label_file(path: Path, n_classes: int) -> tuple[list[tuple[int, float, float, float, float]], list[LabelIssue]]:
    boxes, issues = [], []
    seen = set()
    for ln, raw in enumerate(path.read_text().splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) != 5:
            issues.append(LabelIssue(path.name, ln, f"expected 5 fields, got {len(parts)}"))
            continue
        try:
            c = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            issues.append(LabelIssue(path.name, ln, "non-numeric value"))
            continue
        if not 0 <= c < n_classes:
            issues.append(LabelIssue(path.name, ln, f"class id {c} out of range"))
            continue
        if w <= 0 or h <= 0:
            issues.append(LabelIssue(path.name, ln, "zero/negative width or height"))
            continue
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and w <= 1.0001 and h <= 1.0001):
            issues.append(LabelIssue(path.name, ln, "coordinates outside 0..1"))
        elif cx - w / 2 < -0.01 or cx + w / 2 > 1.01 or cy - h / 2 < -0.01 or cy + h / 2 > 1.01:
            issues.append(LabelIssue(path.name, ln, "box extends outside the image"))
        key = (c, round(cx, 4), round(cy, 4), round(w, 4), round(h, 4))
        if key in seen:
            issues.append(LabelIssue(path.name, ln, "exact duplicate box"))
            continue
        seen.add(key)
        boxes.append((c, cx, cy, w, h))
    return boxes, issues


def fingerprint(img_path: Path, hash_size: int = 8, thumb_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(64-bit average hash, unit-norm 64x64 grayscale thumbnail) for duplicate search."""
    with Image.open(img_path) as im:
        g = im.convert("L")
        h = np.asarray(g.resize((hash_size, hash_size), Image.BILINEAR), dtype=np.float32)
        t = np.asarray(g.resize((thumb_size, thumb_size), Image.BILINEAR), dtype=np.float32).ravel()
    t = t - t.mean()
    n = np.linalg.norm(t)
    return (h > h.mean()).flatten(), (t / n if n else t)


def find_near_duplicates(
    fps_a: dict[str, tuple[np.ndarray, np.ndarray]],
    fps_b: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    max_hamming: int = 10,
    min_corr: float = 0.85,
) -> list[tuple[str, str, float]]:
    """Two-stage near-duplicate search.

    Stage 1: average-hash Hamming distance <= max_hamming (cheap, high recall, many false
    positives on wide outdoor shots with similar sky/ground layout).
    Stage 2: Pearson correlation of 64x64 grayscale thumbnails >= min_corr (confirms).
    Returns (name_a, name_b, correlation). With one dict, compares it with itself.
    """
    same = fps_b is None
    fps_b = fps_a if same else fps_b
    names_a, names_b = list(fps_a), list(fps_b)
    if not names_a or not names_b:
        return []
    HA = np.stack([fps_a[n][0] for n in names_a]); HB = np.stack([fps_b[n][0] for n in names_b])
    TA = np.stack([fps_a[n][1] for n in names_a]); TB = np.stack([fps_b[n][1] for n in names_b])
    pairs = []
    for i in range(len(names_a)):
        d = (HB != HA[i]).sum(axis=1)
        for j in np.nonzero(d <= max_hamming)[0]:
            if same and j <= i:
                continue
            c = float(TA[i] @ TB[j])
            if c >= min_corr:
                pairs.append((names_a[i], names_b[j], round(c, 4)))
    return sorted(pairs, key=lambda x: -x[2])


def audit_split(img_dir: Path, class_names: list[str], tiny_frac: float = 0.0005) -> tuple[SplitStats, dict]:
    st = SplitStats()
    hashes = {}
    for img in list_images(img_dir):
        st.images += 1
        with Image.open(img) as im:
            st.sizes[im.size] += 1
        hashes[img.name] = fingerprint(img)
        lp = label_path_for(img)
        if not lp.exists():
            st.missing_label_files += 1
            st.background_images += 1
            continue
        boxes, issues = parse_label_file(lp, len(class_names))
        st.issues.extend(issues)
        if not boxes:
            st.background_images += 1
        present = set()
        for c, _, _, w, h in boxes:
            st.instances[class_names[c]] += 1
            st.box_area_frac.append(w * h)
            present.add(class_names[c])
        for c in present:
            st.images_with_class[c] += 1
    return st, hashes


def audit_dataset(root: Path, class_names: list[str], splits=("train", "val", "test")) -> dict:
    root = Path(root)
    report: dict = {"root": str(root), "classes": class_names, "splits": {}}
    all_hashes = {}
    for s in splits:
        d = root / "images" / s
        if not d.exists():
            continue
        st, hashes = audit_split(d, class_names)
        all_hashes[s] = hashes
        areas = np.array(st.box_area_frac) if st.box_area_frac else np.zeros(1)
        report["splits"][s] = {
            "images": st.images,
            "background_images": st.background_images,
            "missing_label_files": st.missing_label_files,
            "instances": {c: st.instances.get(c, 0) for c in class_names},
            "images_with_class": {c: st.images_with_class.get(c, 0) for c in class_names},
            "boxes_total": int(sum(st.instances.values())),
            "box_area_frac_percentiles": {p: float(np.percentile(areas, p)) for p in (5, 25, 50, 75, 95)},
            "tiny_boxes_lt_0.05pct_of_image": int((areas < 0.0005).sum()) if st.box_area_frac else 0,
            "label_issues": [vars(i) for i in st.issues],
            "distinct_image_sizes": len(st.sizes),
            "most_common_sizes": [[list(k), v] for k, v in st.sizes.most_common(5)],
        }
    dup = {}
    for s, h in all_hashes.items():
        dup[f"within_{s}"] = find_near_duplicates(h)
    names = list(all_hashes)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dup[f"{names[i]}_vs_{names[j]}"] = find_near_duplicates(all_hashes[names[i]], all_hashes[names[j]])
    report["near_duplicates"] = {k: [list(p) for p in v] for k, v in dup.items()}
    report["duplicate_threshold_corr"] = DUP_CORR
    tr = report["splits"].get("train")
    if tr and tr["boxes_total"]:
        counts = [v for v in tr["instances"].values()]
        nz = [c for c in counts if c > 0]
        report["train_imbalance_ratio_max_over_min"] = (max(nz) / min(nz)) if nz else None
    return report


def report_markdown(rep: dict) -> str:
    cls = rep["classes"]
    splits = list(rep["splits"])
    lines = ["# Dataset audit", "", f"Root: `{rep['root']}`", ""]
    lines += ["| | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for key in ("images", "background_images", "boxes_total", "tiny_boxes_lt_0.05pct_of_image"):
        lines.append(f"| {key} | " + " | ".join(str(rep["splits"][s][key]) for s in splits) + " |")
    lines.append(f"| label issues | " + " | ".join(str(len(rep["splits"][s]["label_issues"])) for s in splits) + " |")
    lines += ["", "## Instances per class (images containing the class in brackets)", ""]
    lines += ["| class | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for c in cls:
        lines.append(f"| {c} | " + " | ".join(
            f"{rep['splits'][s]['instances'][c]} ({rep['splits'][s]['images_with_class'][c]})" for s in splits) + " |")
    if rep.get("train_imbalance_ratio_max_over_min"):
        lines += ["", f"Train imbalance (most / least frequent class): **{rep['train_imbalance_ratio_max_over_min']:.1f}x**"]
    thr = rep.get("duplicate_threshold_corr", DUP_CORR)
    lines += ["", "## Near-duplicate images", "",
              f"Hash shortlist, then 64x64 thumbnail correlation. >= {thr}: duplicate; 0.85-{thr}: same scene (review by eye).", "",
              "| pair of splits | duplicates | same-scene pairs | top pair (corr) |", "|---|---|---|---|"]
    for k, v in rep["near_duplicates"].items():
        dups = sum(1 for p in v if p[2] >= thr)
        top = f"{v[0][0]} ~ {v[0][1]} ({v[0][2]:.3f})" if v else "-"
        lines.append(f"| {k} | {dups} | {len(v) - dups} | {top} |")
    issues = [(s, i) for s in splits for i in rep["splits"][s]["label_issues"]]
    if issues:
        lines += ["", "## Label issues (first 20)", ""]
        for s, i in issues[:20]:
            lines.append(f"- [{s}] {i['file']}:{i['line']} - {i['problem']}")
    return "\n".join(lines) + "\n"


def make_test_split(root: Path, out: Path, test_frac: float = 0.125, seed: int = 0,
                    class_names: list[str] | None = None, exclude: set[str] | None = None) -> dict:
    """Copy the dataset to `out`, moving `test_frac` of train into a new test split.

    The split is stratified on each image's rarest class so rare classes appear in both
    train and test. Images listed in `exclude` (e.g. train images that duplicate a val
    image) are dropped from train to prevent leakage.
    """
    root, out = Path(root), Path(out)
    exclude = exclude or set()
    train_imgs = [p for p in list_images(root / "images" / "train") if p.name not in exclude]
    freq: Counter = Counter()
    img_classes: dict[Path, set[int]] = {}
    for p in train_imgs:
        lp = label_path_for(p)
        cs = set()
        if lp.exists():
            for line in lp.read_text().split("\n"):
                if line.strip():
                    cs.add(int(float(line.split()[0])))
        img_classes[p] = cs
        freq.update(cs)
    groups = defaultdict(list)
    for p, cs in img_classes.items():
        key = min(cs, key=lambda c: freq[c]) if cs else -1
        groups[key].append(p)
    rng = random.Random(seed)
    test = set()
    for key in sorted(groups):
        g = sorted(groups[key])
        rng.shuffle(g)
        k = round(len(g) * test_frac)
        test.update(g[:k])
    plan = {"train": [p for p in train_imgs if p not in test], "test": sorted(test),
            "val": list_images(root / "images" / "val")}
    for split, imgs in plan.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for p in imgs:
            shutil.copy2(p, out / "images" / split / p.name)
            lp = label_path_for(p)
            if lp.exists():
                shutil.copy2(lp, out / "labels" / split / lp.name)
    summary = {s: len(v) for s, v in plan.items()}
    summary["excluded_from_train"] = len(exclude)
    summary["seed"] = seed
    if class_names:
        yaml_text = (f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                     "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(class_names)))
        (out / "data.yaml").write_text(yaml_text)
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
