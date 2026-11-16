# DOVE → Chest X-ray: Phase 1 (Image Unit) — Implementation Spec for Claude Code

Paper: Ma, Pan, Bai, "Direction-Oriented Visual-semantic Embedding Model for Remote Sensing
Image-text Retrieval" (DOVE), IEEE TGRS vol. 62, 2024 (arXiv:2310.08276v3).
A copy of the paper should sit next to this file (`docs/dove_paper.pdf`). Read Sec. III-A, III-C(1) and Fig. 2/4
before coding. **No official code is public**, so wherever the paper is silent, use the default given
here and log it (see §7).

Goal of Phase 1: build the **image-processing unit** of DOVE for MIMIC-CXR: data index, image
preprocessing, MSV encoder, RoI encoder (RGRG), Eq. (1)–(2), IFA Eq. (17)–(22), and the visual pooling of
Eq. (29). The text side (GloVe/BiGRU, DTGA, IGA, loss) is **Phase 2 — do not implement it now**, but expose
the tensors it will need (§5).

Working directory (Windows, PowerShell): `C:\Users\user6\RGMITR`, expected to contain
`archive\` (MIMIC-CXR), `rgrg-main\` (RGRG repo) and `rgrg_full_model.pt` (RGRG checkpoint). Verify this
before anything else.

---

## 0. Step zero — explore before writing model code

Do this first and write the findings to `docs/data_report.md`:

1. **`archive\` structure.** Walk the tree (depth ≥ 4 plus a count of files per extension). Identify:
   - the image format (JPG / PNG / DICOM) and the bit depth (open 3 images, print dtype, shape, min, max);
   - every CSV/metadata file, with its columns and 3 sample rows;
   - where the report text lives (per-study `.txt`? a CSV column?) and which sections exist (FINDINGS / IMPRESSION);
   - split information (official `mimic-cxr-2.0.0-split.csv`, or something else);
   - view-position information (`ViewPosition` in `mimic-cxr-2.0.0-metadata.csv`, or equivalent).
   Do **not** assume the standard PhysioNet layout; this may be a Kaggle repackaging.
2. **`rgrg-main\` structure.** Open `src/object_detector/object_detector.py` and list:
   - the constructor arguments (expect `return_feature_vectors`);
   - the exact `forward` signature and return tuple in eval mode;
   - the shapes of `detections["top_region_boxes"]`, `detections["top_scores"]`, `top_region_features`, `class_detected`;
   - the imports this file pulls in (we want to import **only** the object detector, not `full_model`, so we avoid spacy, evaluate, pycocoevalcap and similar dependencies).
   Also find the ordered list of 29 anatomical regions (expected in `src/dataset/constants.py`).
3. **Environment.** Report the Python, torch, torchvision, CUDA/GPU, torchxrayvision, albumentations and opencv versions. If torchxrayvision is missing, install it with `python -m pip install torchxrayvision`.
4. **torchxrayvision ResNet-50.** Load `xrv.models.ResNet(weights="resnet50-res512-all")`, print the module tree, and confirm:
   - the attribute path to the inner torchvision ResNet (expected `.model`);
   - that `conv1` takes 1 input channel;
   - the stage names `layer1`..`layer4` and their output channels (expect 256/512/1024/2048);
   - the expected input resolution (512) and normalization range ([-1024, 1024]).

Stop and ask the user only if: the archive has no report text, images are DICOM-only and pydicom isn't
available, or the RGRG forward signature differs materially from §3.2. Otherwise continue.

---

## 1. Notation and fixed hyper-parameters (paper Sec. III-A, IV-B)

| Symbol | Meaning | Value |
|---|---|---|
| B | batch size | paper: 100 (training phase later) |
| d | embedding size | **512** (Sec. IV-B, Table V best) |
| N_m | number of multiscale visual vectors (layer1..layer4) | **4** |
| N_r | number of regional vectors | **36** (paper value; RGRG gives 29 → zero-pad to 36) |
| D_roi | native RGRG region-feature dim | **1024** (verify in step 0) |
| c_l | ResNet-50 stage channels | 256, 512, 1024, 2048 |

**Frozen:** the MSV backbone ResNet-50 (Sec. IV-B "We froze the pretrained ResNet") and the entire RoI encoder
(Fig. 2, snowflake icon). Frozen modules must stay in `eval()` mode (BatchNorm running stats fixed) even when
the parent module's `.train()` is called. Override `train()` so this holds.

**Trainable in Phase 1:** the per-stage MSV projections, MLP of Eq. (1), W_r/b_r of Eq. (2), and the IFA
linears W_M, W_R, W_L of Eq. (17), (18), (22).

---

## 2. Data index + dual preprocessing

### 2.1 Index — `dove_cxr/data/build_index.py` → `data/index.csv`
One row per image, with these columns: `image_path, subject_id, study_id, dicom_id, view_position, split, report_ref`.
- Keep **frontal views only (PA, AP)**. RGRG's detector was trained on frontal images only, and lateral views would give garbage boxes.
- Simplest retrieval pairing (used later): **one frontal image per study ↔ that study's report**. If a study has several frontal images, keep one deterministically: prefer PA, then the first `dicom_id` in sorted order. Record how many studies were dropped and why.
- Splits: use the official MIMIC-CXR split if present. Note for the report: RGRG was trained on Chest ImaGenome splits of MIMIC-CXR. If the Chest ImaGenome split file is available, report how many of our test images fall in RGRG's train set. Don't filter; just report the count.
- `report_ref` = a path or key to the report text. Do not parse the text in Phase 1.
- **Observed layout (user's machine):** `archive\official_data_iccv_final\`, `archive\mimic_cxr_aug_train.csv` and `archive\mimic_cxr_aug_validate.csv`. This looks like a Kaggle repackaging with only train and validate CSVs and **no test split**. If step 0 confirms this:
  - carve a held-out **test** set from `validate` by **patient (`subject_id`)**, so that no patient appears in two splits, using a fixed seed;
  - report the resulting split sizes;
  - if the CSVs contain augmented/paraphrased report columns ("aug"), record which column holds the original report. Augmented text must never be used for validation or test pairs.

### 2.2 Dataset — `dove_cxr/data/image_dataset.py`
The two frozen encoders were trained with **different** preprocessing, so each image yields **two tensors**:

| Output | For | Recipe (must match the encoder's training) |
|---|---|---|
| `x_msv` (1, 512, 512) | torchxrayvision ResNet-50 | read grayscale → `xrv.datasets.normalize(img, maxval)` to [-1024, 1024] → `XRayCenterCrop` → `XRayResizer(512)` (check the torchxrayvision README for current API names) |
| `x_roi` (1, 512, 512) | RGRG object detector | `cv2.imread(path, cv2.IMREAD_UNCHANGED)` → `A.LongestMaxSize(512, INTER_AREA)` → `A.PadIfNeeded(512, 512, BORDER_CONSTANT)` → `A.Normalize(mean=0.471, std=0.302)` → `ToTensorV2()` (copied from RGRG's `generate_reports_for_images.py`) |

- `maxval` = 255 for 8-bit images and 65535 for 16-bit. Determine this from step 0; don't hard-code it blindly. RGRG's `A.Normalize` assumes `max_pixel_value=255`, so convert 16-bit input to 8-bit before the RGRG path.
- Also return the `dicom_id`, plus the original (H, W) and the pad offsets, so RGRG boxes can be mapped back for visualization.
- Windows: put DataLoader code under `if __name__ == "__main__":` and start with `num_workers=0`.

---

## 3. Encoders

### 3.1 MSV encoder — `dove_cxr/models/msv_encoder.py` (paper Sec. III-A(1))
The paper's MSV encoder is a ResNet-50 pretrained on AID, taking features from layer1–4, with N_m = 4. We substitute
**torchxrayvision ResNet-50 (`resnet50-res512-all`)**, frozen.

```
stem   = conv1 → bn1 → relu → maxpool          (from the xrv inner torchvision ResNet)
f_l    = layer_l(...)                            l = 1..4,  f_l ∈ R^{B×c_l×H_l×W_l}
v_l    = Linear_l( GAP(f_l) )                    v_l ∈ R^{B×d}       [PAPER-UNSPECIFIED: GAP + per-stage Linear(c_l→d)]
M_v    = stack(v_1..v_4, dim=1)                  M_v ∈ R^{B×N_m×d}   (paper: M_v = [v_1..v_Nm]^T ∈ R^{Nm×d})
```
- Call the stages directly. Do **not** call the xrv model's `forward`, which returns pathology logits.
- Run the backbone under `torch.no_grad()`. Gradients flow only into `Linear_l`.

### 3.2 RoI encoder — `dove_cxr/models/roi_encoder.py` (paper Sec. III-A(1))
The paper uses an RoI Transformer with a ResNet-50 backbone, frozen, producing N_r = 36 regions. We substitute the **RGRG object detector**, frozen.

Loading (from RGRG's own inference script):
```python
ckpt = torch.load("rgrg_full_model.pt", map_location="cpu")   # weights_only=False may be needed on torch ≥ 2.6
sd = ckpt["model"]
# torch-version key rename (from RGRG's generate_reports_for_images.py) — apply whichever direction is needed:
#   "object_detector.rpn.head.conv.0.0.weight/bias" <-> "object_detector.rpn.head.conv.weight/bias"
det_sd = {k[len("object_detector."):]: v for k, v in sd.items() if k.startswith("object_detector.")}
detector = ObjectDetector(return_feature_vectors=True)
detector.load_state_dict(det_sd, strict=True)   # strict=True: must load with zero missing/unexpected keys
detector.eval(); detector.requires_grad_(False)
```
- Add `rgrg-main` to `sys.path` and import only `src.object_detector.object_detector`.
- Forward in eval mode under `torch.no_grad()`. Take `top_region_features` (expected shape **B×29×D_roi**, D_roi = 1024, to be verified) and the boxes.
- **Padding to N_r = 36** (the user's instruction, to match the paper's N_r): `R_v = cat([feats, zeros(B, 7, D_roi)], dim=1)` gives R_v ∈ R^{B×36×D_roi}. Rows 0–28 follow RGRG's fixed anatomical order; rows 29–35 are zero padding.
- Also return `region_mask` (B×36 bool; True for the 29 real rows), `region_boxes` (B×29×4, in 512-padded coordinates) and `class_detected` (B×29). These are for analysis and visualization only. **The forward pass of DOVE does not mask**: the paper has no masking, so padded rows take part in every equation like any other region.

**Dimension note (decision logged in §7):** the paper has R_v ∈ R^{Nr×d/2} (256-d), because that is what their RoI encoder emitted. RGRG emits 1024-d. Default: Eq. (2) maps the native D_roi → d directly (W_r ∈ R^{1024×512}). Provide config flag `roi_half_d_proj: bool = False`. If True, insert a trainable `Linear(D_roi, d/2)` before Eq. (2), so that R_v has exactly d/2 = 256 columns as in the paper. Note in code comments that two stacked linears without a nonlinearity are a rank-≤256 version of one linear.

---

## 4. Visual equations — `dove_cxr/models/visual_unit.py`

Every line implementing an equation carries a comment of the form `# Eq. (n): <formula>  shape: ...`.
Batched everywhere: matrix products are `torch.bmm` / `@` over the batch dimension. No equation mixes samples on the image side.

### Eq. (1) — multiscale visual features
```
F_M = MLP(M_v) + M_v                              F_M ∈ R^{B×N_m×d}
MLP = Linear(d,d) → ReLU → Linear(d,d)            [PAPER-UNSPECIFIED architecture; row-wise]
```

### Eq. (2) — regional visual features
```
F_R = R_v W_r + b_r                               F_R ∈ R^{B×N_r×d},  W_r: Linear(D_roi → d)
```
(The padded zero rows of R_v become b_r here. That is expected and correct.)

### IFA — Intra-modal Fusion Attention (Sec. III-C(1), Fig. 4a), Eq. (17)–(22)
```
Eq.(17)  F'_M  = F_M W_M + b_M                     B×N_m×d      Linear(d,d)
Eq.(18)  F'_R  = F_R W_R + b_R                     B×N_r×d      Linear(d,d)
Eq.(19)  S_MR  = σ( F'_M F'_R^T )                  B×N_m×N_r    σ = element-wise SIGMOID
Eq.(20)  F_R⊕M = S_MR F'_R + F'_M                  B×N_m×d
Eq.(21)  F_M⊕R = S_MR^T F'_M + F'_R                B×N_r×d
Eq.(22)  F_MR  = Concat(F_R⊕M, F_M⊕R) W_L + b_L    B×(N_m+N_r)×d = B×40×d
```
Faithfulness traps (do NOT "improve" these):
- Eq. (19) uses **sigmoid, not softmax**, and **no 1/√d scaling**, unlike Eq. (11). Implement it exactly as written. Do log the mean and std of the pre-sigmoid logits in the smoke test, because saturation is worth knowing about.
- Concat in Eq. (22) is along the **token/row axis** (dim=1). That is why the output has N_m+N_r rows. W_L is Linear(d, d).
- IFA uses a **linear head** (Table IV: best config is IFA = Linear, IGA = Nonlinear). No MLP or activation after W_L.
- The residuals in Eq. (20)/(21) add the *transformed* F'_M / F'_R, not the raw F_M / F_R.
- With a batch dimension, S_MR^T in Eq. (21) is `S_MR.transpose(1, 2)` (B×N_r×N_m). Never use `.T` or `.t()` on a 3-D tensor: `.T` reverses all dims and mixes the batch axis into the matrix.

### Eq. (29) — visual embeddings (mean over rows)
```
V_M  = (1/N_m) Σ_i F_M[i]          B×d    (global visual-semantic constraint branch, Eq. 31)
V_MR = (1/(N_m+N_r)) Σ_i F_MR[i]   B×d    (final visual embedding, Eq. 31)
V_R  = (1/N_r) Σ_i F_R[i]          B×d    (= E_R of Eq. 23; also used in Fig. 10 distance analysis)
```
Means include the 7 padded rows (N_r = 36 in the denominator), because the instruction is to treat the encoder as emitting 36 regions.

### forward() returns a dict
`M_v, F_M, R_v, F_R, F_M_prime, F_R_prime, S_MR, F_RplusM, F_MplusR, F_MR, V_M, V_MR, V_R, region_mask, region_boxes`.
Accept either raw images (`x_msv`, `x_roi`) **or** precomputed frozen features (`gap_feats` list / `R_v`), so caching (§6) plugs in without code changes.

---

## 5. Interface reserved for Phase 2 (do not implement now)
IGA (Eq. 23–28) consumes **F_R** (B×N_r×d) via E_R = mean_rows(F_R) = V_R, and the word-level text features F_G
from DTGA (Eq. 16). Then Eq. (31): L_total = L(V_MR, T_RG) + λ_g·L(V_M, T_G), with λ_g = 10, margin α = 0.2, bidirectional
triplet loss with cosine similarity (Eq. 30). Make sure `visual_unit.forward` exposes F_R, V_R, V_M and V_MR. That is all Phase 2 needs from the image side.

---

## 6. Optional (after tests pass): feature caching
Both encoders are frozen, so their outputs are deterministic. `scripts/cache_frozen_features.py` writes per image:
- the RGRG `top_region_features` (29×1024, fp16) plus boxes;
- the 4 GAP'd ResNet stage vectors (256 + 512 + 1024 + 2048 floats, fp16).

Pad to 36 at load time, not on disk. Report the estimated disk usage before running on the full dataset.

---

## 7. Design-decision log — `docs/design_decisions.md`
List every place where the paper is silent or where we deviate, with what was chosen and why. At minimum:
1. MSV vectors: GAP + per-stage Linear(c_l → d).
2. MLP of Eq. (1): 2-layer, ReLU.
3. R_v dim 1024 vs paper's d/2 = 256 (`roi_half_d_proj` flag).
4. Zero-padding 29 → 36, no masking, means over 36.
5. Input resolution 512 (paper: 256 for RS images; N_m = 4 is unaffected).
6. Backbone substitution: AID ResNet-50 → torchxrayvision ResNet-50; RoI Transformer → RGRG detector.
7. Weight init: PyTorch defaults (paper unspecified).

---

## 8. Tests — `tests/` (pytest), all must pass before Phase 1 is "done"
1. **Shapes:** with B = 2 random inputs, every tensor in the forward dict has the shape listed in §4.
2. **Equation fidelity:** a deliberately naive reference implementation (Python loop over the batch, explicit `W @ x + b` with the module's own weights, explicit `torch.sigmoid`, explicit row means) must match `visual_unit` outputs with `torch.allclose(atol=1e-5)` for F_M, F_R, S_MR, F_R⊕M, F_M⊕R, F_MR, V_M, V_MR, V_R.
3. **Padding:** R_v[:, 29:] == 0, and F_R[:, 29:] equals b_r broadcast.
4. **Freezing:** no backbone or detector parameter has `requires_grad`. After `model.train()`, both frozen modules report `.training == False`. Print the trainable parameter count, broken down per module.
5. **Checkpoint load:** RGRG detector loads with `strict=True`, with zero missing or unexpected keys.
6. **Sanity on real data (4 images from the index):**
   - run the xrv classifier head once and print its top 3 pathologies (checks weights and normalization);
   - draw RGRG's 29 boxes, with region names, on 3 images mapped back to original coordinates, and save them to `outputs/rgrg_boxes_*.png`. The boxes must look anatomically plausible: the lungs should be in the right places.
7. **Gradient flow:** a dummy loss on V_MR.sum() + V_M.sum() gives non-None gradients for every trainable parameter.

Deliverable summary at the end: the files created, the test results, a few lines from `docs/data_report.md`, the design-decision log, and the box-visualization images.

---

## 9. Post-exploration decisions (from `docs/data_report.md`; these override §2–§4 where they conflict)

**D0 — Image reading.** Images are 3-channel JPEGs. On 1,000 images, check that all 3 channels are identical and report the max absolute difference. If they are identical, read with `cv2.IMREAD_GRAYSCALE` for both paths. If not, stop and report.

**D1 — Undetected RGRG regions are zeroed.** For j < 29, if `class_detected[b, j] == False`, set `R_v[b, j] = 0` before Eq. (2), so they are treated exactly like the 7 padding rows. Config flag: `zero_undetected_regions: bool = True`.
- `region_mask` = `class_detected` padded with `False` up to 36.
- Cache the raw features and `class_detected` (§6), and apply the zeroing at load time, so the flag can be flipped without recomputing.
- The DOVE equations still do not mask anything.
- Log this in `design_decisions.md`.

**D2 — Splits.**
- `validate` (official) is kept whole and used for model selection.
- **Leakage check first:** read `rgrg-main/src/full_model/train_full_model.py` and the training README. Report whether the object detector's parameters are trainable (fine-tuned with the language-model loss) in the full-model stage, or frozen.
- **Test set:** hold out **2% of train patients** at the `subject_id` level, with seed 42. This should give about 3,000 pairs. If the user later supplies Chest ImaGenome split CSVs, replace this with: test = our train patients that are in Chest ImaGenome's *test* split, which RGRG never trained on.
- **Validate and test only:** cap at 5 studies per patient, chosen by seeded random sampling (seed 42). Report counts before and after the cap. Train is not capped.

**D3 — Empty reports.** Drop pairs where both findings and impression are empty. Keep pairs that have only one section. Add the boolean columns `has_findings` and `has_impression`.

**D4 — Index stores the text directly; there is no `report_ref` indirection.**
- Columns: `findings`, `impression` (parsed from the original `text` column, **never** `text_augment`) and `report_key = f"{subject_id}:{study_id}"`.
- **Alignment guard:** for each patient, the number of report entries in `text` must equal the number of studies for that patient in the CSV and on disk. If they differ, exclude the patient. Report how many patients and pairs were excluded.
- Store the index as `data/index.parquet`, plus a small `index_sample.csv` (50 rows) for eyeballing.

**D5 — Missing-data diagnostic.** Do not block on this. Tabulate referenced vs present patients and images per top-level folder (`p10` … `p19`) and add the table to `data_report.md`.

**D6 — Squash experiment (diagnostic only; do not change the pipeline).** On the 201 original-resolution frontal images, compare the mean number of detected regions under three preprocessing variants:
- (a) the proper RGRG recipe;
- (b) squash to 512×512, then the recipe;
- (c) squash to 512×512, then *un-squash* to the median H/W aspect ratio of those 201 originals, then the recipe.

Report all three. Do **not** adopt (c) for the pipeline without the user's approval.
