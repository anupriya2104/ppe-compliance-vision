# PPE Compliance Monitoring with YOLOv8

![tests](https://github.com/anupriya2104/ppe-compliance-vision/actions/workflows/tests.yml/badge.svg)

Detects construction workers and their safety gear (helmets, vests, gloves, boots, goggles) in CCTV-style images and video, decides per worker whether they are compliant, tracks workers across frames, counts people crossing a line, and exports the model to ONNX for CPU / edge deployment.

The project is built around **evaluating each step honestly**:
- a held-out test split
- controlled training experiments
- learning-curve checks for overfitting
- a model-free check of the compliance logic
- a measured accuracy/speed trade-off for deployment

```
image / video ─► YOLOv8n (fine-tuned) ─► boxes: Person, helmet, no_helmet, vest, no_vest, ...
                                             │
                     ByteTrack (track IDs) ◄─┤
                                             ▼
              assign each PPE box to the worker that contains it (position-checked)
                                             ▼
               per-worker status (ok / violation / unknown), smoothed over 15 frames
                                             ▼
             line-crossing counts · per-worker verdicts · annotated video · CSV logs
```

## What is in the repo

| Part | File | What it does |
|---|---|---|
| Dataset audit | `ppe/dataset.py`, `scripts/prepare_data.py` | Checks the dataset before any training (details below) |
| Training experiments | `scripts/train.py` | Four YOLOv8n runs with the same data, epochs and seed, changing one thing per run (see below) |
| Evaluation | `ppe/curves.py`, `scripts/evaluate.py` | Test-split precision, recall, mAP50 and mAP50-95 per class; confusion matrices; PR curves; learning curves with an overfitting check; a zero-shot COCO baseline |
| Compliance logic | `ppe/compliance.py`, `scripts/validate_association.py` | Assigns PPE boxes to people; the rule is validated on ground-truth labels |
| Tracking & counting | `ppe/counting.py`, `scripts/track_video.py` | ByteTrack IDs, line crossing using the feet point, majority-vote smoothing per worker; outputs annotated video plus `tracks.csv` / `workers.csv` |
| Edge deployment | `scripts/benchmark.py` | ONNX export; PyTorch vs ONNX mAP and CPU latency at 640 / 416 / 320 px |
| Tests | `tests/` | 35 unit tests (geometry, counting edge cases, compliance rules, label parsing, duplicate search, splitting, curve analysis); CI on every push |

The dataset audit covers:
- class balance
- label errors (bad class ids, out-of-image boxes, zero-size and duplicate boxes)
- tiny objects
- duplicate images and train/val leakage
- a stratified held-out test split

The four training experiments are:
- **pretrained**: COCO weights, full fine-tuning
- **scratch**: random init
- **frozen**: COCO weights with the backbone frozen
- **noaug**: COCO weights with augmentation off

## Dataset

[Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (CC BY 4.0): 1,000 images and 12 classes. The classes are `helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest`. The official split is 800 train / 200 val. I hold out 12.5% of train as a **test split**, stratified on each image's rarest class (seed 0), which gives **700 / 200 / 100**. Val is used only during training (checkpoint selection); every number reported below comes from the test split.

### Audit findings (`results/dataset_audit.md`)

- **No label errors**: 0 issues across 14,863 boxes, with no bad class ids, out-of-image boxes or duplicate boxes.
- **Class imbalance of 7.6×**: boots has 2,003 train instances and no_goggle only 265, so expect weaker results on the rare `no_*` classes.
- **Many tiny objects**: about 19% of boxes cover less than 0.05% of the image (mostly boots, helmet / no_helmet and gloves / no_gloves on distant workers). This is the main difficulty for a nano model at 640 px.
- **No leakage**: there are no duplicate images between train and val. The first pass used an 8×8 average hash and flagged 18 train/val pairs. When I inspected them, almost all were different scenes with a similar sky/ground layout, so the search now has two stages:
  - a hash shortlist
  - 64×64 thumbnail correlation, where ≥ 0.95 counts as a duplicate and 0.85–0.95 as the same scene

  It finds 0 duplicates and 1 same-scene pair across train and val: the same fixed gate camera with a different worker.

### Is the compliance rule itself correct? (`scripts/validate_association.py`)

A PPE box counts for a worker if at least 50% of it lies inside the worker's box *and* it sits in the right body region. For a helmet that region is the top 45% of the person box; for a vest it is 10–85% of the height. If both a `helmet` and a `no_helmet` box land on the same worker, the more confident one wins.

To test the rule without any model in the loop, I ran it on the **ground-truth labels** of the val split (481 people):

| | helmet / no_helmet | vest / no_vest |
|---|---|---|
| labelled item boxes attached to a person | 95.6% / 97.2% | 99.7% / 100% |
| people with a known status | 94.6% | 96.7% |
| people with conflicting labels (both + and −) | 5 | 3 |

The rule therefore loses at most about 5% of people before the detector adds its own errors. The 18 helmet / no_helmet boxes it fails to attach split evenly three ways: 6 have no labelled person at all, 6 sit outside the head region, and 6 overlap the person box by less than 50% (5 of these stick out above it).

## Results

> Filled in from the Kaggle run (`notebooks/kaggle_train.ipynb`, T4 GPU, 60 epochs, imgsz 640, seed 0).

### Training experiments: test split, all 12 classes
_TBD after the run (`results/summary.md`)._

### Person class: zero-shot COCO vs fine-tuned
_TBD. COCO's YOLOv8n already detects people well, so this checks whether fine-tuning on 700 images kept or hurt that ability._

### Learning curves and overfitting
_TBD (`results/learning_curves.png`)._

### Edge deployment: ONNX vs PyTorch on CPU
_TBD (`results/benchmark.md`)._

### Video: tracking and counting
_TBD. Compare the automatic line count with a hand count on the same clip._

## Run it

**Full run (free GPU):** open `notebooks/kaggle_train.ipynb` on Kaggle, set GPU and Internet on, then *Run all*. It takes about 2 hours.

**Locally:**
```bash
pip install -r requirements.txt
python scripts/prepare_data.py --out data/ppe                 # download + audit + split
python scripts/train.py --data data/ppe/data.yaml --epochs 60 --device 0
python scripts/evaluate.py --data data/ppe/data.yaml          # test-split tables + plots
python scripts/validate_association.py --data data/ppe/data.yaml
python scripts/benchmark.py --model runs/pretrained/weights/best.pt
python scripts/track_video.py --model runs/pretrained/weights/best.pt --video clip.mp4 --line 0 0.6 1 0.6
pytest -q
```

## Bugs found while building this

- **Line counter double-count.** A unit test showed that a worker stepping *onto* the counting line and back was counted as crossing both ways. Points exactly on the line are now ignored, and a crossing needs a move from one clear side to the other.
- **Zero-shot baseline scored 0.001 mAP50 on people.** That is impossible for a COCO model. The cause was that Ultralytics resolved my symlinked image folder and then read the *original* labels, where class 0 is `helmet`. Copying the images instead of symlinking fixed it, and the baseline now scores around 0.93 mAP50 on Person.

## Limitations

- **Small dataset.** With 1,000 images and a 100-image test split, per-class numbers for rare classes rest on a few dozen boxes, so treat differences of a few mAP points as noise.
- **"unknown" is not "compliant".** A worker with no detected helmet *or* no_helmet is reported as unknown, never as a violation. A real deployment would need a policy for how long a worker can stay unknown.
- **Counting is not tracking accuracy.** Counting accuracy is checked against a hand count on one clip, not against a labelled multi-object-tracking benchmark (MOTA / IDF1). ID switches during occlusion would inflate the count.
- **CPU timings depend on the machine.** The benchmark records the CPU it ran on.

## Licence notes

The dataset is CC BY 4.0 (Ultralytics). Training and inference use the [Ultralytics](https://github.com/ultralytics/ultralytics) package, which is AGPL-3.0.
