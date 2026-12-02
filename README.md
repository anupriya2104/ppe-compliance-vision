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

To test the rule without any model in the loop, I ran it on the **ground-truth labels** of the test split (272 people, `results/association_check.json`):

| | helmet / no_helmet | vest / no_vest |
|---|---|---|
| labelled item boxes attached to a person | 96.2% / 96.4% | 99.1% / 100% |
| people with a known status | 94.1% | 97.1% |
| people with conflicting labels (both + and −) | 9 | 2 |

The rule therefore loses about 3–6% of people before the detector adds its own errors. On the val split, the 18 helmet / no_helmet boxes it failed to attach split evenly three ways: 6 have no labelled person at all, 6 sit outside the head region, and 6 overlap the person box by less than 50% (5 of these stick out above it).

## Results

All numbers come from one run of `notebooks/kaggle_train.ipynb` on a Kaggle T4 GPU: YOLOv8n, 60 epochs, imgsz 640, batch 32, seed 0. Detection metrics are on the **held-out test split** (100 images, 1,614 boxes); val was used only to pick the best checkpoint. Raw outputs are in `results/`.

### Training experiments (test split, all 12 classes)

| run | what changes | precision | recall | mAP50 | mAP50-95 | best epoch | train time |
|---|---|---|---|---|---|---|---|
| **pretrained** | COCO weights, full fine-tune | **0.896** | **0.710** | **0.770** | **0.547** | 56 | 9.6 min |
| frozen | COCO weights, backbone (first 10 layers) frozen | 0.894 | 0.673 | 0.755 | 0.536 | 59 | 8.8 min |
| noaug | COCO weights, augmentation off | 0.825 | 0.666 | 0.700 | 0.480 | 19 | 8.1 min |
| scratch | random init | 0.801 | 0.468 | 0.541 | 0.303 | 59 | 9.2 min |

![learning curves](results/learning_curves.png)

What the experiments show:

- **Transfer learning matters most.** Starting from COCO weights instead of random init raises mAP50-95 from 0.303 to 0.547. The scratch model was still improving at epoch 60, so this gap is for an equal 60-epoch budget. With much longer training the scratch model would narrow it, but on 700 images it is unlikely to close it.
- **Freezing the backbone costs little.** The frozen run is only 1.1 mAP50-95 points behind full fine-tuning and trains about 8% faster. COCO features already transfer well to construction scenes, and most of the gain comes from the detection head.
- **Augmentation is what prevents overfitting.** With augmentation off, validation mAP stops improving at epoch 19. After epoch 23 the validation loss rises (+2.9%) while the training loss keeps falling. The final train/val loss gap is 1.59, against 0.30 for the augmented run. On the test split, the cost is 6.7 mAP50-95 points.

These are single-seed runs on a 100-image test split, so differences of about 1 point (pretrained vs frozen) are within noise. Differences of 7–24 points are not.

### Person class: zero-shot COCO vs fine-tuned

| model | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| COCO YOLOv8n, no fine-tuning | 0.965 | 0.846 | 0.926 | 0.724 |
| fine-tuned (pretrained run) | 0.939 | 0.908 | 0.936 | 0.764 |

COCO's model already detects people well. Fine-tuning kept that ability and improved it a little: recall rose from 0.846 to 0.908 (more partly-hidden workers found) and mAP50-95 from 0.724 to 0.764, at a small cost in precision.

### Per class (pretrained run, test split)

| class | test boxes | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Person | 272 | 0.939 | 0.908 | 0.936 | 0.764 |
| helmet | 160 | 0.964 | 0.869 | 0.934 | 0.750 |
| vest | 211 | 0.978 | 0.847 | 0.899 | 0.693 |
| goggles | 77 | 0.954 | 0.987 | 0.995 | 0.677 |
| boots | 255 | 0.922 | 0.745 | 0.853 | 0.645 |
| no_boots | 75 | 0.915 | 0.716 | 0.816 | 0.606 |
| gloves | 213 | 0.916 | 0.717 | 0.804 | 0.598 |
| forklift | 35 | 0.876 | 0.810 | 0.846 | 0.548 |
| no_vest | 56 | 0.824 | 0.679 | 0.665 | 0.469 |
| no_gloves | 117 | 0.883 | 0.496 | 0.578 | 0.368 |
| no_helmet | 110 | 0.783 | 0.509 | 0.573 | 0.332 |
| no_goggle | 33 | 0.792 | 0.242 | 0.343 | 0.117 |

The **"no_" classes are the weak spot**: no_helmet, no_gloves and no_goggle have recall of about 0.24–0.51. They describe the *absence* of an object, so the model has to recognise a bare head or hand rather than a distinctive item. They are also the rarest classes in training (no_goggle has 232 train boxes against 1,748 for boots). For a compliance system this matters, because these are exactly the violation classes. A missed no_helmet becomes "unknown", not "compliant", which is why the compliance logic keeps those two states separate.

### Edge deployment: ONNX vs PyTorch on CPU

Kaggle CPU (x86_64, 4 threads), batch 1, test split (`results/benchmark.md`):

| format | imgsz | mAP50 | mAP50-95 | latency ms | FPS |
|---|---|---|---|---|---|
| PyTorch | 640 | 0.772 | 0.549 | 60.8 | 16.5 |
| ONNX | 640 | 0.775 | 0.548 | 64.5 | 15.5 |
| PyTorch | 416 | 0.685 | 0.476 | 35.0 | 28.5 |
| ONNX | 416 | 0.691 | 0.479 | 30.9 | 32.4 |
| PyTorch | 320 | 0.607 | 0.403 | 29.8 | 33.6 |
| ONNX | 320 | 0.610 | 0.405 | 20.2 | 49.5 |

- **ONNX export loses no accuracy** (within ±0.003 mAP at every size).
- **ONNX is not automatically faster.** At 640 px it was slightly *slower* on this CPU. At 320 px it was about 1.5× faster (20 vs 30 ms).
- **Shrinking the input is the bigger lever, and it is expensive here.** Going from 640 to 320 px raises speed about 3× but drops mAP50-95 from 0.549 to 0.405, because about 19% of boxes are tiny (boots, gloves, helmets on distant workers). For a real camera I would pick 416 px ONNX (32 FPS, mAP50-95 0.479) and confirm on the target device.
- The ONNX file is larger (12.8 vs 6.5 MB) because the `.pt` checkpoint stores FP16 weights and the ONNX export is FP32.
- For reference, inference on the T4 GPU takes 6.7 ms per image at 640 px.

### Video: tracking and per-worker compliance (a failure case)

Test clip: a 24-second Pexels video ([Everett Bumstead](https://www.pexels.com/video/workers-walking-in-construction-site-5434223/), 577 frames, 1920×1080). A handheld camera follows **two workers from behind; both wear a hard hat and a vest** (checked by eye).

| | ground truth | system output |
|---|---|---|
| workers | 2 | 7 track IDs |
| verdicts | 2 compliant | 2 compliant, 4 violation, 1 unknown |
| line crossings | 0 (the camera moves with the workers) | 0 |

![failure case](results/video_failure_case.jpg)

*Left worker: correct, compliant, one ID for the whole clip. Right worker: wrongly flagged (red box) and given six different IDs over the clip.*

- **Worker 1** (red hard hat, red vest) was handled correctly: **one track ID for all 577 frames**, with helmet and vest "ok" in 572 frames.
- **Worker 2** was handled badly, for two separate reasons:
  1. **False "no helmet".** Their vest was detected correctly in almost every frame. Their **dark grey hard hat, seen from behind and partly covered by the broom they carry**, was repeatedly classified as `no_helmet`. In the training images, helmets are mostly bright colours seen from the front or side, so this is a gap in the training data, not a bug in the compliance logic.
  2. **ID switches.** The same person received **6 track IDs** (3 → 95 → 146 → 229, plus two short ones, 110 and 234), mostly when they overlapped worker 1 or the broom covered them. Each new ID restarts the 15-frame smoothing, which is why short fragments ended up as "violation".

Fixes I would try next:
- add dark and rear-view helmet images to the training set
- a re-identification tracker (BoT-SORT with ReID) to reduce ID switches
- a minimum track length before a verdict is reported

The line-crossing count of 0 is correct but says little, because nobody crosses a fixed line in a moving-camera clip. The counter is checked by unit tests rather than this video.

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
- **Tracking was checked on one short clip, not a benchmark.** It was not scored on a labelled multi-object-tracking benchmark (MOTA / IDF1). On that clip, ID switches during occlusion turned 2 workers into 7 tracks, which would also inflate line counts.
- **One seed, one run.** Small differences between runs (about 1 mAP point) are not significant.
- **CPU timings depend on the machine.** The benchmark records the CPU it ran on.

## Licence notes

The dataset is CC BY 4.0 (Ultralytics). Training and inference use the [Ultralytics](https://github.com/ultralytics/ultralytics) package, which is AGPL-3.0.
