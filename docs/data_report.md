# Data report — DOVE-CXR Phase 1, Section 0 (exploration)

Date: 2026-11-10. Scope: Section 0 of `DOVE_CXR_PHASE1_IMAGE.md` only. No model or dataset code has been written.
Every number below was measured on this machine unless it is marked as coming from a paper.

## Summary: what differs from the spec's assumptions

1. **The archive is the official MIMIC-CXR train/validate split, stored one row per patient.** Row, study and image counts in the two CSVs equal the published MIMIC-CXR-JPG split sizes. The official test split (293 patients) is absent, as the spec suspected.
2. **About 30% of the patients listed in the CSVs have no images on disk.** 110,814 of 371,951 referenced images are missing. Patients are either complete or entirely absent, never partial.
3. **Images are not raw MIMIC-CXR-JPG.** 99.56% are 512×512, 8-bit, 3-channel JPEGs, and the evidence points to a resize that ignored aspect ratio. The other 0.44% are original-resolution single-channel JPEGs.
4. **`cv2.IMREAD_UNCHANGED` returns (512, 512, 3) here**, so the RGRG recipe in spec §2.2 produces a 3-channel tensor. Read as grayscale instead.
5. **Report text lives in a CSV column**, already reduced to `Findings: … Impression: …`. `text` is the original; `text_augment` is a machine paraphrase. Reports are listed per study in sorted `study_id` order (verified, §1.4).
6. **The RGRG detector loads strictly and its interface matches spec §3.2**, but it marks only about 23 of 29 regions as detected per image here, against 28.8 reported by its authors. Library versions are ruled out as the cause. This is the main open risk (§2.5).
7. No stop condition from the spec was triggered.

Decisions I need from you are listed in §6.

---

## 1. `archive\`

### 1.1 Tree and file counts

```
archive\
├── mimic_cxr_aug_train.csv        235.8 MB
├── mimic_cxr_aug_validate.csv       1.9 MB
└── official_data_iccv_final\
    └── files\
        ├── p10\ … p19\                        10 groups
        │   └── p<subject_id>\                 45,562 patient folders
        │       └── s<study_id>\               157,677 study folders
        │           └── <dicom_id>.jpg         261,137 images
```

| Extension | Files | Size |
|---|---|---|
| `.jpg` | 261,137 | 17.70 GB |
| `.csv` | 2 | 0.24 GB |

No `.txt`, `.dcm`, `.png`, `.json` or split/metadata files exist anywhere in the tree. Images per study folder: 1 (70,812 studies), 2 (71,907), 3 (13,445), 4 or more (1,513, maximum 11).

### 1.2 Image format and bit depth

Three images opened with `cv2.imread(path, cv2.IMREAD_UNCHANGED)`:

| Image | View | dtype | shape | min | max |
|---|---|---|---|---|---|
| `p10/p10000032/s50414267/02aa804e-….jpg` | PA | uint8 | (512, 512, 3) | 0 | 255 |
| `p18/p18469619/s54084043/8a774b9a-….jpg` | AP | uint8 | (512, 512, 3) | 0 | 255 |
| `p13/p13882453/s52622040/3869181b-….jpg` | AP | uint8 | (512, 512, 3) | 0 | 255 |

Header scan of all 261,137 files (no unreadable files):

| Kind | Count | Share | Properties |
|---|---|---|---|
| Resized | 259,989 | 99.56% | 512×512, mode RGB, 8-bit |
| Original resolution | 1,148 | 0.44% | mode L (1 channel), 8-bit, 689 distinct sizes, long side ≥ 1,655 px |

- The three RGB channels are identical in all 1,500 images checked, so the images are grayscale stored as RGB. `cv2.IMREAD_GRAYSCALE` equals channel 0 exactly.
- **`maxval` = 255** for the torchxrayvision path. No 16-bit data exists, so no 16→8-bit conversion is needed for the RGRG path.
- Mean and std of pixel/255 over 300 frontal images are 0.474 and 0.300. RGRG's training statistics are 0.471 and 0.302, so intensity scaling matches.
- Of the 1,148 original-resolution images, 201 are frontal (197 train, 4 validate), 412 lateral, 535 other views. These need the full resize-and-pad path; the rest are already 512×512.

**Aspect ratio (probable squash).** The 512×512 images do not carry the symmetric black bars that aspect-preserving padding of a 2544×3056 original would leave (median combined left+right bar width: 1 px). Circular objects (a round "L" badge and an ECG electrode in one landscape AP image, a marker ring in a portrait PA image) measure about 1.2:1, which equals 3056/2544. I measured these by eye on three objects, so treat "resized to 512×512 ignoring aspect ratio" as probable, not proven. The original dimensions are not recorded anywhere in the archive, so the distortion cannot be undone per image.

Consequence for spec §2.2: `LongestMaxSize(512)` and `PadIfNeeded(512, 512)` are no-ops for 99.56% of images, and the "original (H, W) and pad offsets" are (512, 512) and (0, 0) for them.

### 1.3 CSV files

Both files have the same 10 columns, no nulls, and one row per patient (`subject_id` is unique). All list columns are Python-literal strings and need `ast.literal_eval`.

| Column | Type | Meaning |
|---|---|---|
| `Unnamed: 0.1` | int | Row number within this file |
| `Unnamed: 0` | int | Row number in the frame the file was split from (0…65,378) |
| `subject_id` | int | Patient ID |
| `image` | list[str] | All image paths of the patient, sorted, relative to `official_data_iccv_final\` |
| `view` | list[str] | Unique view tokens of the patient. **Not aligned** with `image` |
| `AP`, `PA`, `Lateral` | list[str] | Subsets of `image` with that view. Disjoint |
| `text` | list[str] | One original report per study |
| `text_augment` | list[str] | One paraphrased report per study |

| | train | validate |
|---|---|---|
| Rows (patients) | 64,586 | 500 |
| Studies (from paths) | 222,758 | 1,808 |
| Images listed | 368,960 | 2,991 |
| AP / PA / Lateral | 143,556 / 94,416 / 81,319 | 1,212 / 747 / 633 |
| In none of the three view lists | 49,669 | 399 |
| `len(text)` = number of studies | all rows | all rows |

Sample rows. Report text is omitted from this document: MIMIC-CXR reports are covered by the PhysioNet data use agreement and must not be redistributed.

| File | `subject_id` | `image` | `view` | `AP` / `PA` / `Lateral` | `text[0]` | `text_augment[0]` |
|---|---|---|---|---|---|---|
| train | 10000032 | 7 paths, 4 studies | `['PA','LATERAL','AP']` | 3 / 2 / 2 | *(omitted)* | *(omitted)* |
| train | 10000764 | 3 paths, 1 study | `['AP','LATERAL']` | 1 / 0 / 2 | *(omitted)* | *(omitted)* |
| train | 10000898 | 5 paths, 2 studies | `['LATERAL','PA']` | 0 / 2 / 3 | *(omitted)* | *(omitted)* |
| validate | 10003502 | 12 paths, 8 studies | `['AP','LATERAL','LL','PA']` | 7 / 1 / 3 | *(omitted)* | *(omitted)* |
| validate | 10013502 | 4 paths, 2 studies | `['PA','LL']` | 0 / 3 / 0 | *(omitted)* | *(omitted)* |
| validate | 10057482 | 2 paths, 1 study | `['LL','nan']` | 0 / 0 / 0 | *(omitted)* | *(omitted)* |

### 1.4 Report text

- **Location:** the `text` column. Element *i* belongs to the patient's *i*-th study in ascending `study_id` order.
- **How the ordering was verified:** the CSV does not state it, so I tested it. In pairs of studies of one patient where one study is a single AP image and the other has two or more images including a lateral, and one report says "portable/single view" while the other says "PA and lateral", the sorted-`study_id` assignment is right in 4,758 of 4,762 pairs (99.92%). Three alternative orderings (first-seen by `dicom_id`, first-seen through the AP/PA/Lateral lists, reverse) score at chance.
- **Sections:** all 224,566 reports match `^Findings:(.*)Impression:(.*)$`. Only those two sections exist; indication, comparison and technique were stripped upstream. Residual upper-case headers appear inside under 1% of reports (for example `FINAL REPORT` in 1,732).

| | train | validate |
|---|---|---|
| Findings empty | 70,389 (31.6%) | 605 (33.5%) |
| Impression empty | 38,497 (17.3%) | 295 (16.3%) |
| Both empty | 10,071 | 82 |
| Median words: full / findings / impression | 52 / 33 / 11 | 52 / 32 / 13 |
| 99th percentile words, full text | 168 | 169 |

- **Augmented text:** `text_augment` differs from `text` in all but 10 reports and contains translation artefacts ("Finds:", "Results:", "nickular turbidities", "view of the breast"). **`text` is the original column.** `text_augment` must never be used for validation or test pairs.
- 24,663 train reports are exact duplicates of another report, which matters for retrieval scoring in Phase 2.

### 1.5 Split information

There is no split file. The split is the file a patient appears in.

| | This archive | Published MIMIC-CXR-JPG split |
|---|---|---|
| train patients / studies / images | 64,586 / 222,758 / 368,960 | 64,586 / 222,758 / 368,960 |
| validate patients / studies / images | 500 / 1,808 / 2,991 | 500 / 1,808 / 2,991 |
| test patients | absent | 293 |

The published figures are quoted from memory of the MIMIC-CXR-JPG documentation. The `Unnamed: 0` index runs to 65,378, so the source frame had 65,379 patients, and 65,379 − 65,086 = 293. No patient or image appears in both files. No test images are on disk: every JPG is referenced by one of the two CSVs.

**Missing data.** Whole patients are absent from disk, spread evenly over p10–p19:

| | train | validate |
|---|---|---|
| Patients in CSV | 64,586 | 500 |
| Patients with images on disk | 45,224 (70.0%) | 338 (67.6%) |
| Patients with no images | 19,362 | 162 |
| Partially present patients or studies | 0 | 0 |
| Images on disk / in CSV | 259,038 / 368,960 | 2,099 / 2,991 |

**Chest ImaGenome overlap:** not computable. The Chest ImaGenome split files are not in the archive, and `rgrg-main` contains only the code that reads them. RGRG trained on Chest ImaGenome's own patient split, so some of our validate images were probably in its training set.

### 1.6 View position

There is no per-image `ViewPosition` column. View is given by membership in the `AP`, `PA` and `Lateral` lists, which are disjoint. **Frontal = `AP` ∪ `PA`.** Images in none of the lists (49,669 in train) carry other tokens such as `LL` (left lateral) or `nan`, and cannot be assigned individually, because `view` is a per-patient set. They are excluded from the frontal index, which loses any frontal image whose view tag was missing.

### 1.7 Projected index size (one frontal image per study, on-disk images only)

| | train | validate |
|---|---|---|
| Studies in CSV | 222,758 | 1,808 |
| Dropped: patient not on disk | 66,371 | 518 |
| Dropped: on disk, no AP/PA image | 6,606 | 38 |
| **Usable image–report pairs** | **149,781** | **1,252** |
| Patients | 44,191 | 330 |
| PA chosen / AP chosen | 59,314 / 90,467 | 449 / 803 |
| Studies with more than one frontal (tie-break needed) | 16,135 | 156 |
| Usable pairs with findings and impression both empty | 6,494 | 46 |

Validate is heavy-tailed: one patient has 95 usable studies, and the ten largest patients hold 29% of the pairs. A by-patient test carve-out from validate will be small and uneven.

Estimated feature-cache size (spec §6) for 151,033 images: 29×1024 fp16 region features, boxes, and 3,840 fp16 GAP values come to about 67.5 KB per image, or about 10.2 GB.

---

## 2. `rgrg-main\`

### 2.1 `src/object_detector/object_detector.py`

- **Constructor:** `ObjectDetector(return_feature_vectors=False)`. It is the only argument. `num_classes` is fixed at 30 (29 regions plus background).
- **Forward:** `forward(images: Tensor, targets: Optional[List[Dict[str, Tensor]]] = None)`, with `images` of shape [B, 1, 512, 512].
- **Return in eval mode with `return_feature_vectors=True`:** the 4-tuple `(losses, detections, top_region_features, class_detected)`. `losses` is `{}` when `targets` is `None`. In train mode it returns the 3-tuple `(losses, top_region_features, class_detected)` and runs without targets.

Shapes measured on real images with B = 2 (and B = 1):

| Output | Shape | dtype | Notes |
|---|---|---|---|
| `detections["top_region_boxes"]` | (B, 29, 4) | float32 | xyxy pixels in the 512×512 padded frame, clipped to [0, 512] |
| `detections["top_scores"]` | (B, 29) | float32 | softmax score in [0, 1]; 0 for undetected classes |
| `top_region_features` | (B, 29, 1024) | float32 | **D_roi = 1024 confirmed** (`roi_heads.dim_reduction = Linear(2048, 1024)`) |
| `class_detected` | (B, 29) | bool | True if the class was the argmax for at least one proposal |

- For a class with `class_detected == False`, the feature row and box row are those of proposal index 0. The RGRG code comments call this an "erroneous region feature" that the full model masks out.
- Features for the same image differ by up to 2.3e-4 between B = 1 and B = 2 on GPU. Any test that compares across batch sizes needs a tolerance looser than 1e-5.

### 2.2 Imports

`object_detector.py` imports `torch`, `torchvision` (`resnet50`, `ResNet50_Weights`, `TwoMLPHead`, `FastRCNNPredictor`, `AnchorGenerator`, `RPNHead`) and three sibling modules: `custom_roi_heads`, `custom_rpn`, `image_list`. The `torchinfo` import is commented out. Importing it with `rgrg-main` on `sys.path` loads only those four `src.object_detector.*` modules and no new third-party package. spacy, evaluate, pycocoevalcap, transformers and nltk are not touched. `src\` has no `__init__.py`, which works as a namespace package.

Side effect: the constructor calls `resnet50(weights=ResNet50_Weights.DEFAULT)`, which downloads 97.8 MB of ImageNet weights to `~/.cache/torch/hub` on first use. The checkpoint then overwrites them.

### 2.3 Checkpoint `rgrg_full_model.pt` (4.49 GB)

- `torch.load(..., weights_only=True)` works on torch 2.11. `weights_only=False` is not needed.
- Top-level keys: `model`, `optimizer`, `scaler`, `current_epoch` (1), `overall_steps_taken` (155,252), `lowest_val_loss` (19.79).
- `model` has 1,662 keys: `object_detector.*` 334, `language_model.*` 1,314, and 7 for each of the two binary classifiers.
- **Strict load of the detector succeeds with zero missing and zero unexpected keys, and no key rename.** The checkpoint already uses `rpn.head.conv.0.0.*`, which is what torchvision 0.26 expects.
- Detector size: 200.4 M parameters (backbone 23.5 M, RPN 39.4 M, RoI heads 137.5 M), 53 BatchNorm2d layers.
- Throughput: about 43 images/s at batch 16 on the RTX 4090 including JPEG decode, 1.9 GB peak GPU memory.

### 2.4 The 29 anatomical regions (`src/dataset/constants.py`, `ANATOMICAL_REGIONS`, indices 0–28)

0 right lung · 1 right upper lung zone · 2 right mid lung zone · 3 right lower lung zone · 4 right hilar structures · 5 right apical zone · 6 right costophrenic angle · 7 right hemidiaphragm · 8 left lung · 9 left upper lung zone · 10 left mid lung zone · 11 left lower lung zone · 12 left hilar structures · 13 left apical zone · 14 left costophrenic angle · 15 left hemidiaphragm · 16 trachea · 17 spine · 18 right clavicle · 19 left clavicle · 20 aortic arch · 21 mediastinum · 22 upper mediastinum · 23 svc · 24 cardiac silhouette · 25 cavoatrial junction · 26 right atrium · 27 carina · 28 abdomen

Importing this file prints a harmless `SyntaxWarning` on Python 3.12.

### 2.5 Detector behaviour on this archive (main open risk)

| Input | n | Mean regions detected / 29 |
|---|---|---|
| Validate frontal, 512×512 as stored | 64 | 23.3 (PA 24.2, AP 22.7) |
| Validate PA / AP, as stored | 96 / 96 | 23.9 / 22.6 |
| Validate lateral, as stored | 16 | 15.7 (mean score 0.38) |
| Original-resolution frontal, exact RGRG recipe | 201 | 22.5 |
| Same 201 images squashed to 512×512 | 201 | 20.7 |
| Same 201 images centre-cropped to square | 201 | 18.6 |
| RGRG authors' test set (their supplementary, Appendix A.2) | — | 28.79 |

- No image out of several hundred had all 29 regions detected.
- Large regions are found in at least 95% of images (both lungs, mediastinum, spine, cardiac silhouette, abdomen). Small ones are not: carina 0–3%, cavoatrial junction about 11%, costophrenic angles about 22%, aortic arch 42%, right atrium 61%, SVC 64%.
- Mechanism: the RPN keeps only 60–133 proposals per image after NMS, and 0.2% of them are smaller than 40 px across.
- Boxes that are detected look anatomically right: the right lung sits on the image-left (mean centre x 146) and the left lung on the image-right (358), and drawn boxes for lungs, spine, trachea and heart are plausible on three AP images.
- **Ruled out:** library versions. An isolated uv environment with torch 1.13.1, torchvision 0.14.1 and albumentations 1.1.0 gives bit-identical `class_detected`, scores and features on 40 images. Also ruled out: fp16 autocast, and CPU versus GPU.
- **Partly responsible:** the squash. On the 201 originals it costs about 1.8 regions. Un-squashing the stored images with a guessed ratio recovers about 1 region.
- **Not explained:** the remaining gap to 28.79. The 201 original-resolution images are atypical leftovers (median height/width 0.71), so they are not a clean replication of the authors' test set. Verifying this needs a few standard MIMIC-CXR-JPG originals.

The lateral result confirms the spec's decision to index frontal views only.

---

## 3. Environment

Everything runs through uv. `uv init` created `pyproject.toml`, `uv.lock` and `.venv\` in the project root. Use `uv sync`, `uv run python …`, `uv run pytest`, and `uv add <pkg>` in place of pip.

| Component | Version |
|---|---|
| uv | 0.13.1 |
| Python | 3.12.3 (project pinned to `>=3.12,<3.13`) |
| torch | 2.11.0+cu128, from the `download.pytorch.org/whl/cu128` index |
| torchvision | 0.26.0+cu128 |
| CUDA / cuDNN | 12.8 / 9.19, `torch.cuda.is_available()` is True |
| GPU | NVIDIA GeForce RTX 4090, 24 GB, driver 610.88 |
| torchxrayvision | 1.5.7 (was missing; added with `uv add`) |
| albumentations | 2.0.8 (RGRG pinned 1.1.0) |
| opencv-python | 5.0.0.93 (`cv2.__version__` 5.0.0) |
| numpy / pandas / scikit-image | 2.5.4 / 3.1.1 / 0.26.0 |
| pytest / matplotlib | 9.2.0 / 3.11.2 |
| pydicom | not installed, not needed |

- The system Python has torch but none of the other packages. It is not used.
- albumentations 2.0.8 runs the RGRG transform chain unchanged on a 2-D uint8 array and gives a (1, 512, 512) float32 tensor in [−1.560, 1.752], which is the expected range for mean 0.471 and std 0.302.
- albumentations pulls in `opencv-python-headless` alongside `opencv-python`. Both are 5.0.0.93, so there is no conflict now.

## 4. torchxrayvision ResNet-50

`xrv.models.ResNet(weights="resnet50-res512-all")`, weights 94.5 MB cached in `~/.torchxrayvision/models_data`.

| Check | Result |
|---|---|
| Inner network path | `.model`, a `torchvision.models.resnet.ResNet`. It is the only child module |
| `conv1` | `Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)`, **1 input channel** |
| Stem | `conv1 → bn1 → relu → maxpool` |
| Stages | `layer1`…`layer4` with 3, 4, 6, 3 Bottleneck blocks |
| Stage outputs for a (2, 1, 512, 512) input | (2, **256**, 128, 128) · (2, **512**, 64, 64) · (2, **1024**, 32, 32) · (2, **2048**, 16, 16) |
| Head | `avgpool`, `fc = Linear(2048, 18)` |
| Input resolution | `input_resolution = 512` |
| Normalization | [−1024, 1024]. `warn_normalization` warns if the input falls outside roughly that range |
| Parameters | 23.54 M, 53 BatchNorm2d layers, all `requires_grad=True` by default |

- `xrv.datasets.normalize(img, maxval, reshape=False)`, `XRayCenterCrop()` and `XRayResizer(size, engine="skimage")` all exist under those names in 1.5.7. `XRayResizer` also accepts `engine="cv2"` (INTER_AREA).
- `forward()` and `features()` call `fix_resolution` and `warn_normalization`. Calling the stages directly, as spec §3.1 requires, skips both checks, so the dataset must guarantee the range and the 512×512 size.
- On four real images the xrv recipe gives a (1, 512, 512) float32 array in exactly [−1024, 1024].
- Two of the 18 outputs, `Lung Lesion` and `Enlarged Cardiomediastinum`, have NaN operating thresholds and always return exactly 0.5. They will crowd the "top 3 pathologies" sanity print of spec §8 test 6 unless excluded.

## 5. Stop conditions from the spec

| Condition | Status |
|---|---|
| Archive has no report text | Not triggered. Text is in the `text` column |
| Images are DICOM-only and pydicom is missing | Not triggered. All images are JPEG |
| RGRG forward signature differs materially from §3.2 | Not triggered. Signature, 4-tuple, 29 regions and D_roi = 1024 match |

## 6. Decisions needed before Section 2

1. **Undetected region rows.** About 6 of the 29 region rows per image belong to undetected classes and hold the feature of an unrelated proposal. The spec says the DOVE forward pass does not mask. Options: keep them as they are (spec as written), or zero them like the 7 padding rows. I recommend zeroing them and logging it in the design decisions, because they are noise the RGRG authors themselves discard.
2. **The RGRG detection gap.** If you have access to a few standard MIMIC-CXR-JPG originals, running them would show whether the gap comes from this archive's images or from the checkpoint.
3. **Squashed images.** Accept the distortion, or obtain MIMIC-CXR-JPG originals. With this archive alone it cannot be fixed.
4. **Test split.** The spec carves test from validate by patient. That leaves about 165 patients and 600 pairs per split, dominated by a few patients. The alternative is to hold out additional train patients for test, which gives a larger and more even test set. I recommend the alternative, with validate kept whole.
5. **Empty reports.** 6,494 train and 46 validate pairs have no findings and no impression. I recommend dropping them when the index is built, and counting them among the dropped studies.
6. **`report_ref` format.** Text is a list cell, not a file. I propose `"<split>:<subject_id>:<k>"`, where `k` is the study's position in sorted `study_id` order, plus the `study_id` column for checking.
7. **Missing 30% of patients.** Confirm this is the intended subset and not an incomplete download.

---

## 7. Section 9 checks (added after the spec gained §9)

Reproduce with `uv run python scripts/section9_checks.py`. The decisions in spec §9 supersede the open questions in §6 above.

### 7.1 D0 — channel check

| | Result |
|---|---|
| Images sampled (seed 42) | 1,000: 998 three-channel, 2 single-channel |
| Max absolute difference between any two channels | **0** |
| Images where `IMREAD_GRAYSCALE` differs from channel 0 | 0 |

The channels are identical, so both preprocessing paths read with `cv2.IMREAD_GRAYSCALE`.

### 7.2 D2 — leakage check: the RGRG object detector is fine-tuned with the language-model loss

**The detector's parameters are trainable in the full-model stage. It is not frozen.**

- `train_full_model.py:573` builds `AdamW(model.parameters(), lr=LR)` over the whole `ReportGenerationModel`. Nothing in `src/full_model`, `src/object_detector` or `src/binary_classifier` sets `requires_grad = False` or freezes the detector. The only frozen weights in the full model are GPT-2's pretrained attention projections in `language_model.py`.
- `train_full_model.py:204–209` sums one loss: 1 × detector losses + 5 × region-selection loss + 5 × abnormality loss + 2 × language-model loss.
- `report_generation_model.py:55–145` passes `top_region_features` to the language model without `.detach()`, so the language-model loss back-propagates into the detector's backbone and `roi_heads.dim_reduction`, which produce the features we use.
- `README_TRAIN_TEST.md` describes stage 3 as "Full model end-to-end (i.e. all 4 modules together)".
- The released checkpoint confirms it. It contains language-model weights, so it is a stage-3 checkpoint, and its saved AdamW state has first-moment estimates for all 175 detector parameter tensors, every one non-zero, at the same step count (4,843 optimizer steps; 155,252 batches with gradient accumulation).

Consequence: RGRG's region features were shaped by report sentences from Chest ImaGenome's training patients. Any of our validate or test patients who are in that training split were seen by the frozen RoI encoder together with their report text. The overlap cannot be counted without the Chest ImaGenome split CSVs, so validate and test retrieval scores may be optimistic. If you supply those CSVs, the test set becomes "our train patients in Chest ImaGenome's test split", as D2 specifies.

### 7.3 D5 — referenced vs present, per top-level folder

| Folder | Patients referenced | Patients present | % | Images referenced | Images present | % | Partial patients |
|---|---|---|---|---|---|---|---|
| p10 | 6,374 | 4,478 | 70.3% | 36,320 | 25,303 | 69.7% | 0 |
| p11 | 6,546 | 4,576 | 69.9% | 38,122 | 26,658 | 69.9% | 0 |
| p12 | 6,497 | 4,608 | 70.9% | 36,796 | 25,991 | 70.6% | 0 |
| p13 | 6,512 | 4,631 | 71.1% | 37,105 | 26,288 | 70.8% | 0 |
| p14 | 6,480 | 4,509 | 69.6% | 36,923 | 25,864 | 70.0% | 0 |
| p15 | 6,555 | 4,572 | 69.7% | 38,413 | 26,806 | 69.8% | 0 |
| p16 | 6,446 | 4,484 | 69.6% | 36,407 | 25,636 | 70.4% | 0 |
| p17 | 6,615 | 4,594 | 69.4% | 37,351 | 26,414 | 70.7% | 0 |
| p18 | 6,516 | 4,553 | 69.9% | 37,541 | 26,399 | 70.3% | 0 |
| p19 | 6,545 | 4,557 | 69.6% | 36,973 | 25,778 | 69.7% | 0 |
| **all** | 65,086 | 45,562 | 70.0% | 371,951 | 261,137 | 70.2% | 0 |

Every folder holds 69–71% of its patients, no patient is partial, and no file on disk is unreferenced. This pattern is a uniform 70% patient-level subset, not a download that stopped part-way (which would leave late folders empty or patients half-present).

### 7.4 D6 — squash experiment (diagnostic only; the pipeline is unchanged)

201 original-resolution frontal images; their median H/W is 0.708 (83 portrait, 118 landscape, 5th–95th percentile 0.60–1.54).

| Variant | Mean regions detected / 29 | Median | Mean detected among the 7 small regions |
|---|---|---|---|
| (a) proper RGRG recipe on the original | 22.50 | 24 | 2.85 |
| (b) squash to 512×512, then recipe | 20.73 | 22 | 1.95 |
| (c) squash, un-squash to the median H/W 0.708, then recipe | 21.97 | 23 | 2.70 |
| (c*) squash, un-squash to each image's true H/W (oracle, extra) | 22.47 | 24 | 2.80 |

The seven small regions are the two costophrenic angles, aortic arch, SVC, cavoatrial junction, right atrium and carina.

- Squashing costs 1.8 regions per image, mostly small ones.
- Un-squashing to the true aspect ratio recovers essentially all of it (22.47 vs 22.50), so the loss comes from the geometry and not from the lost resolution.
- Un-squashing to one median ratio recovers about 70% of it on these 201 images. That figure is optimistic for the 512×512 images in the archive: their true ratios are unknown, and these 201 leftovers are mostly landscape while standard MIMIC PA films are portrait.
- **(c) is not adopted.** The pipeline feeds the stored 512×512 images as they are.

### 7.5 Index built under D2–D4 (`data/index.parquet`)

Built with `uv run python -m dove_cxr.data.build_index`; counters are in `data/index_stats.json`.

**Alignment guard (D4).** A patient is kept only if the number of `text` entries, the number of studies in the CSV and the number of study folders on disk are all equal, with the same study IDs.

| | train CSV | validate CSV |
|---|---|---|
| Patients / studies in CSV | 64,586 / 222,758 | 500 / 1,808 |
| Excluded by the guard: patient has no folder on disk | 19,362 patients, 66,371 pairs | 162 patients, 518 pairs |
| Excluded by the guard: present on disk but counts differ | 0 | 0 |
| Patients / studies passing | 45,224 / 156,387 | 338 / 1,290 |
| Dropped: no AP/PA image in the study | 6,606 | 38 |
| Dropped: findings and impression both empty (D3) | 6,494 | 46 |
| Pairs remaining | 143,287 | 1,206 |

**Splits (D2).** Test is 2% of the train patients that have at least one usable pair (876 of 43,806), drawn with seed 42. Validate and test are capped at 5 studies per patient by seeded sampling.

| Split | Patients | Pairs before cap | Pairs after cap | Patients capped | PA / AP | Not 512×512 |
|---|---|---|---|---|---|---|
| train | 42,930 | 140,253 | 140,253 (not capped) | — | 56,449 / 83,804 | 122 |
| validate | 327 | 1,206 | **731** | 52 | 347 / 384 | 1 |
| test | 876 | 3,034 | **1,918** | 126 | 1,005 / 913 | 2 |

Section coverage of the final pairs: both sections in 82,294 train / 476 validate / 1,251 test; findings only in 18,003 / 72 / 219; impression only in 39,956 / 183 / 448. No patient appears in two splits.

---

## 8. Official MIMIC-CXR-JPG 2.1.0 (PhysioNet): access and subset verification

Date: 2026-12-21 to 2026-12-29. Credentialed PhysioNet access was obtained, with the aim of replacing the Kaggle archive. All figures are aggregates; nothing in this section identifies a patient, study or image.

### 8.1 Access and downloads

| Project | Access | Downloaded so far (git-ignored, under `data/physionet/`) |
|---|---|---|
| MIMIC-CXR-JPG 2.1.0 | granted (HTTP 200) | `mimic-cxr-2.0.0-metadata.csv.gz` (16,546,905 bytes), `mimic-cxr-2.0.0-split.csv.gz` (12,198,758 bytes) |
| MIMIC-CXR 2.1.0 (reports) | granted | nothing yet |
| Chest ImaGenome 1.0.0 | granted | `silver_dataset/splits/` `train.csv`, `valid.csv`, `test.csv`, `images_to_avoid.csv` |

Downloads use `scripts/physionet_fetch.py`. Direct download throughput was measured at 0.22 MiB/s with 4 parallel requests and 0.33 MiB/s with 16, the latter with HTTP 502 errors.

### 8.2 Official metadata (`mimic-cxr-2.0.0-metadata.csv.gz`)

| | Count |
|---|---|
| Images | 377,110 |
| Studies / patients | 227,835 / 65,379 |
| View positions | AP 147,173; PA 96,161; LATERAL 82,853; LL 35,133; missing 15,769; PA LLD 4 |
| Frontal (AP or PA) images | 243,334 |
| Studies with at least one frontal image | 218,139 |
| Median original size (rows × columns) | 3050 × 2544 |
| Official split (images) | train 368,960; validate 2,991; test 5,159 |

The Kaggle archive gave 144,493 usable pairs; the official data has 218,139 studies with a frontal image before report filtering.

### 8.3 Chest ImaGenome split files

| File | Rows (images) | Patients | Columns |
|---|---|---|---|
| `train.csv` | 166,521 | 44,133 | `subject_id, study_id, dicom_id, path, ViewPosition` (+ an unnamed index column) |
| `valid.csv` | 23,953 | 6,274 | same |
| `test.csv` | 47,393 | 12,538 | same |
| `images_to_avoid.csv` | 3,821 | 500 | `subject_id, study_id, dicom_id, path, ViewPosition` |

The files carry `subject_id`, so `python -m dove_cxr.data.splits --source imagenome` can read them without changes.

### 8.4 Subset verification: the same 256 images stored four ways

The 256 images are the validate rows with `eval_keep` drawn by `default_rng(0)` from the Kaggle-built index. Each variant ran through the unchanged `VisualUnit` (frozen xrv ResNet-50, frozen RGRG detector). Reproduce with `uv run python scripts/compare_storage_variants.py`.

| Variant | Regions detected per image (of 29) | Median H × W | MiB per image |
|---|---|---|---|
| A: Kaggle copy (squashed 512×512) | 23.82 (std 2.21, min 13) | 512 × 512 | 0.061 |
| B: official original | 24.69 (std 2.00, min 15) | 2791 × 2544 | 1.696 |
| C: B resized, long side 768, aspect kept, JPEG q95 | 24.71 (std 2.03, min 14) | 768 × 659 | 0.111 |
| D: B resized, long side 1024, aspect kept, JPEG q95 | 24.71 (std 1.97, min 15) | 1024 × 879 | 0.192 |

Detection rate per region, A → B (changes ≥ 0.05): right costophrenic angle 0.27 → 0.52; left costophrenic angle 0.16 → 0.32; cavoatrial junction 0.21 → 0.30; right atrium 0.70 → 0.78; left hilar structures 0.87 → 0.93.

| Agreement with B | Detection mask | Mean cos(V_MR) |
|---|---|---|
| A: Kaggle | 0.9335 | 0.9943 |
| C: long side 768 | 0.9972 | 0.9998 |
| D: long side 1024 | 0.9978 | 0.9990 |

All outputs were finite in every variant.

**Findings**

1. The Phase 1 image unit and the RGRG detector run on official MIMIC-CXR-JPG images without code changes.
2. The Kaggle squash costs about 0.9 detected regions per image on these images, mostly the costophrenic angles.
3. Originals still detect 24.7 regions per image, against 28.79 reported by RGRG's authors. The squash explains only part of the gap in §2.5; the remainder is still unexplained.
4. Resized copies with a long side of 768 px reproduce the originals almost exactly and need about 0.111 MiB per image, about 24 GiB for 218,139 images.

### 8.5 Working-set selection `selection_v1` (`scripts/download_official.py select`, defaults)

| Split | Patients | Studies | PA / AP |
|---|---|---|---|
| train | 22,566 (22,066 drawn from 44,133 Chest ImaGenome train patients + 500 clean) | 77,035 | 30,007 / 47,028 |
| validate | 905 | 2,000 | 932 / 1,068 |
| test | 2,237 | 5,001 | 2,389 / 2,612 |

Checks run on the selection: re-running gives a byte-identical file; no patient is in two splits; no validate/test patient has more than 5 studies; the 10% train selection is a subset of the 50% one, and validate and test are identical across train fractions. Report filtering (studies with neither findings nor impression) happens later, when the index is built, so the final pair counts will be a few percent lower.

A trial download of 16 validate images passed the SHA-256 check; median original size 2974 × 2544, median stored size 768 × 656. Measured throughput stays at about 0.25 MiB/s with 4 parallel requests, so the 84,036 images (about 140 GiB before resizing, about 9 GiB stored) take about 7 days by direct download.
