# Dataset audit

Root: `data/ppe`

| | train | val | test |
|---|---|---|---|
| images | 700 | 200 | 100 |
| background_images | 0 | 0 | 0 |
| boxes_total | 10288 | 2961 | 1614 |
| tiny_boxes_lt_0.05pct_of_image | 2037 | 570 | 276 |
| label issues | 0 | 0 | 0 |

## Instances per class (images containing the class in brackets)

| class | train | val | test |
|---|---|---|---|
| helmet | 1122 (534) | 294 (146) | 160 (79) |
| gloves | 1335 (473) | 381 (136) | 213 (73) |
| vest | 1265 (558) | 340 (157) | 211 (86) |
| boots | 1748 (510) | 481 (155) | 255 (66) |
| goggles | 535 (383) | 139 (102) | 77 (54) |
| Person | 1690 (692) | 481 (200) | 272 (99) |
| no_helmet | 524 (290) | 179 (91) | 110 (47) |
| no_goggle | 232 (199) | 82 (56) | 33 (28) |
| no_gloves | 722 (298) | 203 (94) | 117 (42) |
| no_boots | 494 (213) | 178 (71) | 75 (31) |
| forklift | 240 (176) | 73 (46) | 35 (25) |
| no_vest | 381 (262) | 130 (84) | 56 (38) |

Train imbalance (most / least frequent class): **7.5x**

## Near-duplicate images

Hash shortlist, then 64x64 thumbnail correlation. >= 0.95: duplicate; 0.85-0.95: same scene (review by eye).

| pair of splits | duplicates | same-scene pairs | top pair (corr) |
|---|---|---|---|
| within_train | 0 | 1 | source-3978abe9cfed5d8a5faa5a98dfe4b00a.jpg ~ source-efc23273c04e007083114c0f217335f0.jpg (0.871) |
| within_val | 0 | 0 | - |
| within_test | 0 | 0 | - |
| train_vs_val | 0 | 1 | source-efc23273c04e007083114c0f217335f0.jpg ~ source-9e10b0409f922546c35b276eb5a5756e.jpg (0.916) |
| train_vs_test | 0 | 0 | - |
| val_vs_test | 0 | 0 | - |
