# Design decisions — DOVE-CXR Phase 1 (image unit)

Paper: Ma, Pan, Bai, "Direction-Oriented Visual-semantic Embedding Model for Remote Sensing Image-text Retrieval", IEEE TGRS 62, 2024 (arXiv:2310.08276v3). No official code is public.

This log lists every place where the paper is silent or where this implementation deviates from it, with what was chosen and why. "Spec" means `DOVE_CXR_PHASE1_IMAGE.md`; D0–D6 are its §9 decisions. Measurements are in `docs/data_report.md`.

## A. Where the paper is silent

| # | Topic | Choice | Why |
| --- | --- | --- | --- |
| A1 | How the MSV encoder turns four feature maps into `M_v ∈ R^{Nm×d}` | Global average pooling per stage, then one trainable `Linear(c_l → d)` per stage (c_l = 256, 512, 1024, 2048) | The paper states only that `M_v` has N_m = 4 rows of width d taken from layer1–4. GAP plus a linear map is the smallest construction that gives that shape. |
| A2 | Architecture of the MLP in Eq. (1) | `Linear(d, d) → ReLU → Linear(d, d)`, applied row-wise | Unspecified. Two layers keep the residual form `MLP(M_v) + M_v` with matching widths. |
| A3 | Weight initialisation | PyTorch defaults | Unspecified. |
| A4 | Scaling and activation in Eq. (19) | Exactly as printed: element-wise sigmoid, no `1/√d` | Eq. (11) scales and uses softmax; Eq. (19) does neither, so nothing was added. At initialisation the pre-sigmoid logits on real images have mean −0.01 and std 0.16 (range −0.45 to +0.59), so there is no saturation at the start. They are exposed as `S_MR_logits` so training can monitor them. |
| A5 | Concatenation axis in Eq. (22) | Token (row) axis, giving N_m + N_r = 40 rows | The paper states `F_MR ∈ R^{(Nm+Nr)×d}`. |
| A6 | IFA head | Linear head `W_L` only, no activation | Table IV: the best configuration is IFA = Linear, IGA = Nonlinear. |
| A7 | Residual terms in Eq. (20)/(21) | The transformed `F'_M`, `F'_R` | As printed. |

## B. Deviations from the paper

| # | Topic | Paper | Here | Why |
| --- | --- | --- | --- | --- |
| B1 | MSV backbone | ResNet-50 pretrained on AID, frozen | torchxrayvision ResNet-50 `resnet50-res512-all`, frozen | Domain change from remote sensing to chest X-ray. On this archive its classifier head separates report-positive from report-negative cases (AUC 0.89 cardiomegaly, 0.96 effusion, 0.58 pneumothorax, crude text labels), which confirms weights and normalisation. |
| B2 | RoI encoder | RoI Transformer, ResNet-50, frozen, N_r = 36 | RGRG object detector (Faster R-CNN, 29 anatomical regions), frozen | A chest-specific region detector with a fixed anatomical order. |
| B3 | Input resolution | 256×256 | 512×512 | Both substitute encoders were trained at 512. N_m = 4 is unaffected. |
| B4 | `R_v` width | `d/2` = 256 | 1024, RGRG's native width; Eq. (2) maps 1024 → 512 directly | The paper's 256 is what its RoI encoder emitted. Flag `roi_half_d_proj` (default False) inserts a trainable `Linear(1024, 256)` so `R_v` has 256 columns. That linear followed by `W_r`, with no nonlinearity between, equals one linear map of rank ≤ 256. |
| B5 | Number of regions | 36 real regions | 29 real rows, zero-padded to 36 | User instruction, to keep N_r = 36. Rows 0–28 follow RGRG's anatomical order; rows 29–35 are zeros. |
| B6 | Undetected regions (D1) | Not applicable | Rows of regions with `class_detected == False` are zeroed before Eq. (2). Flag `zero_undetected_regions` (default True) | For an undetected class RGRG returns the feature of an unrelated proposal, which its own model discards. About 6 of 29 rows per image are affected. Zeroing treats them exactly like padding rows. |
| B7 | Masking | None | None. Zero rows of `R_v` become `b_r` in Eq. (2) and take part in Eq. (17)–(22). All means in Eq. (29) divide by N_m = 4, N_r = 36 or N_m + N_r = 40 | The paper has no masking, and the instruction is to treat the encoder as emitting 36 regions. `region_mask` is returned for analysis only. |
| B8 | Image geometry | Not applicable | The stored 512×512 images are used as they are, although they were probably resized without preserving aspect ratio | Original dimensions are not in the archive. The D6 experiment shows un-squashing helps the detector, but it is not adopted without approval. |

## C. Implementation choices not fixed by the paper or the spec

| # | Topic | Choice | Why |
| --- | --- | --- | --- |
| C1 | Order of the `roi_half_d_proj` projection and the zeroing | Project the 29 raw rows first, then zero undetected rows and pad | Keeps padded and undetected rows of `R_v` exactly zero under both flag settings, so `F_R` equals `b_r` there in both. |
| C2 | `region_mask` | `class_detected` padded with False to 36 when `zero_undetected_regions` is on; True for all 29 real rows when it is off | D1. It marks which rows of `R_v` carry real features. |
| C3 | Extra keys in the forward dict | `S_MR_logits` and `class_detected`, in addition to the keys listed in spec §4 | Logit monitoring (A4), and cached-feature bookkeeping. |
| C4 | Precomputed inputs | `gap_feats` (list of four `B×c_l` tensors) for the MSV branch; raw `roi_feats` (B×29×1024) with `class_detected`, or a finished `R_v`, for the RoI branch | D1 asks for raw features and flags to be cached and the zeroing applied at load time, so the flag can change without recomputing. `VisualUnit(load_encoders=False)` builds the trainable part alone. |
| C5 | Freezing | Both encoders have `requires_grad=False`, run under `torch.no_grad()`, and each wrapper overrides `train()` to force its frozen module back to `eval()` | BatchNorm running statistics must not move. A test confirms all 106 BatchNorm layers are unchanged after a forward pass in train mode. |
| C6 | Checkpoint loading | `torch.load(..., weights_only=True, mmap=True)`, then `strict=True` | The safe loader works on this checkpoint, and memory-mapping avoids reading the 1.4 B language-model weights. The RPN key rename is applied in whichever direction the installed torchvision needs; with torchvision 0.26 none is needed. |
| C7 | Image reading (D0) | `cv2.IMREAD_GRAYSCALE` for both paths, `maxval = 255` | The three channels are identical (max difference 0 on 1,000 images) and all images are 8-bit. |
| C8 | xrv resize step | Skipped when the centre-cropped image is already 512×512; otherwise torchxrayvision's `XRayResizer(512)` with its default engine | Resizing 512 → 512 is the identity, and skipping it avoids a slow scikit-image call on 99.9% of images. |
| C9 | Field of view on non-square images | `x_msv` is centre-cropped (xrv recipe); `x_roi` is padded (RGRG recipe) | Each frozen encoder gets the preprocessing it was trained with. Affects the 125 index images that are not 512×512. |
| C10 | Box coordinates | `region_boxes` are in the 512×512 padded frame. The dataset returns `orig_hw`, `pad_xy` and `scale_xy`, and `boxes_to_original` maps boxes back | For visualisation in original-image pixels. |

## D. Data and split decisions

| # | Topic | Choice | Why |
| --- | --- | --- | --- |
| D-1 | Report-to-study pairing | `text[k]` belongs to the patient's k-th study in ascending `study_id` | The CSV does not state the order. Verified on 4,762 strongly cued study pairs: 99.92% agree. |
| D-2 | Report text source (D4) | `findings` and `impression` parsed from the original `text` column and stored in the index; whitespace collapsed. `text_augment` is never read | `text_augment` is a machine paraphrase with translation artefacts. |
| D-3 | Alignment guard (D4) | A patient is excluded unless #`text` entries = #studies in the CSV = #study folders on disk, with the same study IDs | Excludes 19,362 train and 162 validate patients, all of them absent from disk. No patient present on disk failed it. |
| D-4 | Frontal views only | A study contributes its PA image if it has one, otherwise its AP image; ties go to the first `dicom_id` in sorted order | RGRG was trained on frontal views; on laterals it detects 15.7 regions with mean score 0.38. Images whose view tag is missing cannot be identified as frontal and are left out. |
| D-5 | Empty reports (D3) | Pairs with neither findings nor impression are dropped; pairs with one section are kept, with `has_findings` and `has_impression` columns | 6,494 train and 46 validate pairs dropped. |
| D-6 | Split assignment | A replaceable file, currently `provisional_v1`. See "Splits" below | The current test split is provisional. |
| D-7 | Evaluation cap (D2) | Column `eval_keep`: validate and test keep at most 5 studies per patient, chosen with `default_rng(42)`; always True for train. No rows are removed from the index | Validate 1,206 → 731 pairs, test 3,034 → 1,918. Stops a few heavy patients from dominating retrieval scores. `CXRImageDataset` applies it by default. |
| D-8 | Index format (D4) | `data/index.parquet` holds every usable pair, with `split` and `eval_keep`, plus `data/index_sample.csv` (50 rows). `image_path` is relative to `archive/official_data_iccv_final`. `report_key = "{subject_id}:{study_id}"`. Added `img_h`, `img_w` | The extra size columns let code find the few non-512 images without opening files. |

## Splits

The split is an artifact, separate from the data:

```
data/usable_pairs.parquet      every usable image–report pair; knows nothing about splits
data/splits/<name>.csv         subject_id, split        (one row per patient)
data/splits/<name>.json        method, seed, source files with sha256, per-split counts, creation date
data/index.parquet             usable pairs + split + eval_keep
```

`DataConfig` in `dove_cxr/config.py` names the split in use: `split_source` ("provisional" or "imagenome"), `split_file`, `imagenome_split_dir`. The default is `provisional_v1`. `build_index` refuses to run if `split_source` disagrees with the source recorded in the split's JSON.

### What `provisional_v1` is

| Split | Rule | Patients | Pairs | Pairs with `eval_keep` |
| --- | --- | --- | --- | --- |
| train | official-train patients not drawn for test | 42,930 | 140,253 | 140,253 |
| validate | official MIMIC-CXR validate patients, kept whole | 327 | 1,206 | 731 |
| test | 2% of the 43,806 official-train patients that have at least one usable pair: `numpy.random.default_rng(42).choice` over the ascending `subject_id` array, 876 patients | 876 | 3,034 | 1,918 |

It reproduces the split the index had before the split became a file: the same 876 test patients, and the `eval_keep` rows are identical to the old index in every column.

### Why it is provisional

The RGRG object detector, our frozen RoI encoder, was fine-tuned end-to-end with RGRG's language-model loss (data report §7.2). Its region features were therefore shaped by report text from the patients in Chest ImaGenome's training split. RGRG used Chest ImaGenome's own patient split, not the official MIMIC-CXR split, so some of our test patients (and validate patients) may be patients RGRG trained on. We do not have Chest ImaGenome access, so the overlap cannot be measured. This is accepted for now.

Any code that prints or saves metrics must call `warn_if_provisional(split_source)` or `annotate_results(results, split_source)` from `dove_cxr/data/splits.py`. With a provisional split they emit, and store under `split_warning`:

> PROVISIONAL SPLIT: test patients may overlap RGRG detector training data; scores may be optimistic.

### Switching to the Chest ImaGenome split

1. Get Chest ImaGenome from PhysioNet (credentialed access) and locate `silver_dataset/splits/`. Put `train.csv`, `valid.csv` and `test.csv` in one directory. Those are the three files RGRG reads.
2. Each file must have a `subject_id` column, a `dicom_id` column, or both. Column names are not guessed: if the files use other names, the loader stops and lists the columns it found, and you pass the real names with `--subject-col` or `--dicom-col`. (RGRG reads these files by position, so their header names are not recorded in this repository.)
3. Create the split file:
   `uv run python -m dove_cxr.data.splits --source imagenome --imagenome-dir <dir> --name imagenome_v1`
   It prints how many of our patients are absent from Chest ImaGenome (they go to train), and stops without writing anything if a patient would land in two splits.
4. In `DataConfig`, set `split_source = "imagenome"`, `split_file = data/splits/imagenome_v1.csv` and `imagenome_split_dir = <dir>`.
5. Rebuild the index: `uv run python -m dove_cxr.data.build_index`. The usable pairs are reused; only `split` and `eval_keep` change.
6. Run `uv run pytest`. `test_provisional_reproduces_the_pre_refactor_assignment` still checks `provisional_v1.csv`, which stays on disk; `test_index_matches_the_pre_refactor_index` compares the index with the provisional counts and must be updated to the new counts.
7. Retrain and re-evaluate. Models selected on the provisional validate split are not comparable with the new one.

With the ImaGenome split, test holds patients RGRG never trained on, and the provisional warning is no longer printed. Cached frozen features (spec §6) are per image and stay valid.

## E. Known risks carried into Phase 2

1. **Possible leakage through the RoI encoder.** RGRG's detector was fine-tuned end-to-end with the language-model loss on Chest ImaGenome's training patients (data report §7.2). Our validate and test patients may overlap with them, and the overlap cannot be counted without the Chest ImaGenome split files. The current split is labelled `provisional_v1` for this reason (see "Splits").
2. **RGRG detects about 23 of 29 regions per image here**, against 28.79 reported by its authors. Library versions are ruled out; the squash explains about 1.8 regions; the rest is unexplained.
3. **Squashed images** distort anatomy by roughly ±20% along one axis for both encoders.
4. **The archive holds 70% of the patients** in the CSVs, uniformly across folders.

## F. Not done in Phase 1

- Spec §6 (feature caching) is optional and is not implemented. The forward pass already accepts cached features (C4).
- Nothing from the text side (GloVe/BiGRU, DTGA, IGA, loss) is implemented. `VisualUnit.forward` exposes `F_R`, `V_R`, `V_M` and `V_MR`, which is everything Phase 2 needs from the image side.

## G. Dataset migration to official MIMIC-CXR-JPG (in progress)

Evidence for every item is in `docs/data_report.md` §8.

| # | Topic | Decision | Status | Why |
|---|---|---|---|---|
| G1 | Image source | Replace the Kaggle repackaging with official MIMIC-CXR-JPG 2.1.0; reports from MIMIC-CXR 2.1.0 | Decided, not implemented | Removes the squash, the 30% missing patients and the missing official test split. The Kaggle archive has been deleted locally |
| G2 | Verification before migration | Same 256 validate images, four storage variants, unchanged model | Done | The image unit and RGRG work on official images; originals detect 0.9 more regions per image |
| G3 | Storage format | Resized copies with aspect ratio kept, not originals | Decided | Originals need about 360 GiB; both frozen encoders resize to 512 anyway |
| G4 | Resize size | Long side 768 px, `INTER_AREA`, JPEG quality 95; never upscaled | Decided | Detection-mask agreement 0.9972 and mean cos(V_MR) 0.9998 with the originals at 0.111 MiB per image (about 24 GiB in total). Long side 1024 agrees no better and is 73% larger |
| G5 | Split | Chest ImaGenome split (`--source imagenome`) | Decided, not implemented | RGRG's detector was trained on Chest ImaGenome's train split only, so this split keeps RoI-encoder leakage out of validate and test and retires `provisional_v1` |
| G6 | `images_to_avoid.csv` (500 patients, 2,408 frontal studies) | Add these patients to train | Decided | They are in none of Chest ImaGenome's train/valid/test files (verified), so RGRG never trained on them and they carry no RoI-encoder leakage |
| G7 | Data pipeline | Add an official-format reader to `build_index.py` (metadata CSV, per-study report files with section extraction) and point `Paths.image_root` to the new images | Approved, not implemented | `build_index.py` parses the Kaggle CSV format. Model files stay unchanged |
| G8 | Download route | Not decided | Open | Direct PhysioNet download runs at about 0.2–0.3 MiB/s (about 17 days for the originals). Cloud access through PhysioNet's Google Cloud or AWS options is to be checked |
| G9 | Working-set size | Train: 50% of Chest ImaGenome train patients (seeded permutation, seed 42) plus the 500 clean patients, all their studies. Validate: 2,000 studies; test: 5,000 studies; at most 5 studies per patient | Decided | 50% is the "reasonable" tier (about 77,000 train studies). The permutation is fixed, so 10%, 25% and 100% tiers are nested and validate/test do not change. Full train (about 151,600 studies) follows if a learning curve shows gains. Selection: `scripts/download_official.py select`; counts in `docs/data_report.md` §8.5 |
| G10 | Image per study | One frontal image (PA or AP) from the official metadata: PA first, then AP, ties to the smallest `dicom_id` | Decided | Same rule as the Kaggle pipeline (D-4). Frontal views are taken from the official metadata for all patients; Chest ImaGenome files only assign patients to splits |
| G11 | Download integrity | Every image is checked against MIMIC-CXR-JPG's `SHA256SUMS.txt` before it is resized; original and stored sizes are logged in `data/physionet/images_768_manifest.csv` | Decided | The original is not kept, so the check must happen before resizing. The manifest keeps the original geometry for mapping RGRG boxes back |
| G12 | Extra files | `mimic-cxr-reports.zip` (MIMIC-CXR 2.1.0, 141.9 MB) and `mimic-cxr-2.0.0-chexpert.csv.gz` (2.1 MB) | Decided | Reports are the text side. CheXpert labels are for Phase 3 analysis and false-negative masking only, never a model input |
