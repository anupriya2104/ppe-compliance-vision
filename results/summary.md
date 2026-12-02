# Results (held-out test split)

| run | init | precision | recall | mAP50 | mAP50-95 | best epoch | val-loss rise after min | train min |
|---|---|---|---|---|---|---|---|---|
| pretrained | yolov8n.pt | 0.896 | 0.710 | 0.770 | 0.547 | 56 | 0.0% | 9.58 |
| scratch | yolov8n.yaml | 0.801 | 0.468 | 0.541 | 0.303 | 59 | 0.11% | 9.17 |
| frozen | yolov8n.pt | 0.894 | 0.673 | 0.755 | 0.536 | 59 | 0.0% | 8.79 |
| noaug | yolov8n.pt | 0.825 | 0.666 | 0.700 | 0.480 | 19 | 2.93% | 8.09 |

## Person class: zero-shot COCO vs fine-tuned

| model | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| COCO yolov8n, no fine-tuning | 0.965 | 0.846 | 0.926 | 0.724 |
| fine-tuned (pretrained run) | 0.939 | 0.908 | 0.936 | 0.764 |

## Per-class (pretrained run, test split)

| class | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| helmet | 0.964 | 0.869 | 0.934 | 0.750 |
| gloves | 0.916 | 0.717 | 0.804 | 0.598 |
| vest | 0.978 | 0.847 | 0.899 | 0.693 |
| boots | 0.922 | 0.745 | 0.853 | 0.645 |
| goggles | 0.954 | 0.987 | 0.995 | 0.677 |
| Person | 0.939 | 0.908 | 0.936 | 0.764 |
| no_helmet | 0.783 | 0.509 | 0.573 | 0.332 |
| no_goggle | 0.792 | 0.242 | 0.343 | 0.117 |
| no_gloves | 0.883 | 0.496 | 0.578 | 0.368 |
| no_boots | 0.915 | 0.716 | 0.816 | 0.606 |
| forklift | 0.876 | 0.810 | 0.846 | 0.548 |
| no_vest | 0.824 | 0.679 | 0.665 | 0.469 |
