# Dataset audit

Root: `/kaggle/working/ppe-compliance-vision/datasets/construction-ppe`

| | train | val |
|---|---|---|
| images | 800 | 200 |
| background_images | 0 | 0 |
| boxes_total | 11902 | 2961 |
| tiny_boxes_lt_0.05pct_of_image | 2313 | 570 |
| label issues | 0 | 0 |

## Instances per class (images containing the class in brackets)

| class | train | val |
|---|---|---|
| helmet | 1282 (613) | 294 (146) |
| gloves | 1548 (546) | 381 (136) |
| vest | 1476 (644) | 340 (157) |
| boots | 2003 (576) | 481 (155) |
| goggles | 612 (437) | 139 (102) |
| Person | 1962 (791) | 481 (200) |
| no_helmet | 634 (337) | 179 (91) |
| no_goggle | 265 (227) | 82 (56) |
| no_gloves | 839 (340) | 203 (94) |
| no_boots | 569 (244) | 178 (71) |
| forklift | 275 (201) | 73 (46) |
| no_vest | 437 (300) | 130 (84) |

Train imbalance (most / least frequent class): **7.6x**

## Near-duplicate images

Hash shortlist, then 64x64 thumbnail correlation. >= 0.95: duplicate; 0.85-0.95: same scene (review by eye).

| pair of splits | duplicates | same-scene pairs | top pair (corr) |
|---|---|---|---|
| within_train | 0 | 1 | source-3978abe9cfed5d8a5faa5a98dfe4b00a.jpg ~ source-efc23273c04e007083114c0f217335f0.jpg (0.871) |
| within_val | 0 | 0 | - |
| train_vs_val | 0 | 1 | source-efc23273c04e007083114c0f217335f0.jpg ~ source-9e10b0409f922546c35b276eb5a5756e.jpg (0.916) |
