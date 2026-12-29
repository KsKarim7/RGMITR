# RGMITR — DOVE for chest X-ray image–report retrieval

This project adapts **DOVE** (Direction-Oriented Visual-semantic Embedding; Ma, Pan, Bai, IEEE TGRS vol. 62, 2024, [arXiv:2310.08276](https://arxiv.org/abs/2310.08276)) from remote-sensing image–text retrieval to **chest X-rays and radiology reports** on MIMIC-CXR. The region branch uses the object detector of **RGRG** (Tanida et al., CVPR 2023), hence the name: region-guided MIMIC image–text retrieval.

The paper has no public code, so the model is reimplemented from the equations.

**This README is the entry point for anyone picking the project up, human or coding agent.** It is kept up to date with every change. Read it first, then the documents listed under [Where to read more](#where-to-read-more).

## Status

| Phase | Scope | State |
| --- | --- | --- |
| Section 0 | Data and environment exploration | Done. Findings in `docs/data_report.md` |
| Phase 1 | Image unit: index, dual preprocessing, MSV encoder, RoI encoder, Eq. (1)–(2), IFA Eq. (17)–(22), pooling Eq. (29) | Done. 43 tests passed on the Kaggle data (2026-12-21). Also verified on official MIMIC-CXR-JPG images (`docs/data_report.md` §8) |
| Split artifact | Train/validate/test as a replaceable file | Done. Current split is `provisional_v1`; to be replaced by the Chest ImaGenome split (`docs/design_decisions.md` G5) |
| Dataset migration | Replace the Kaggle archive with official MIMIC-CXR-JPG 2.1.0 + MIMIC-CXR 2.1.0 reports | **In progress.** Access granted and subset verified; full download and the official-format reader in `build_index.py` not started. See `docs/design_decisions.md` §G |
| Feature caching | Spec §6: cache frozen-encoder outputs | **Not started**. Required by Phase 2. The forward pass already accepts cached features |
| Phase 2 | Text side, spec v2 `DOVE_CXR_PHASE2_TEXT.md` (BioWordVec 200-d + BiGRU, gated attention, DTGA, IGA, ROAM). Loss and training moved to Phase 3 | **Step 2A started**: BioWordVec file downloaded; no code yet. It replaces the earlier GloVe plan |

Nothing has been trained yet. There are no retrieval results.

> **Local data state (2026-12-29):** the Kaggle `archive/` has been deleted while the migration is in progress. `data/` is still the Kaggle-built index, so tests that read real images fail until `data/` is rebuilt from the official images.

## What is not in this repository

These are required to run the project but are deliberately not committed (see `.gitignore`). Place them in the project root exactly as named.

| Path | What it is | Why it is not here | How to get it |
| --- | --- | --- | --- |
| `archive/` | MIMIC-CXR images and reports: `archive/official_data_iccv_final/files/p10…p19/…` plus `archive/mimic_cxr_aug_train.csv` and `archive/mimic_cxr_aug_validate.csv` | MIMIC-CXR is under the PhysioNet credentialed data use agreement and must not be redistributed | A Kaggle repackaging of MIMIC-CXR-JPG. Its layout is documented in `docs/data_report.md` §1. Being replaced by the official PhysioNet release (see Status) |
| `data/physionet/`, `data/physionet_subset/` | Official metadata, split and Chest ImaGenome split CSVs; the 256-image verification subset | Restricted data | `scripts/physionet_fetch.py` (credentials in `~/.physionet_netrc`, never committed) |
| `data/` | Everything built from the archive: usable pairs, split file, index | Derived from restricted data; fully reproducible | Commands under [Build the data](#build-the-data) |
| `outputs/` | RGRG box visualisations on real X-rays | Patient images | Written by the test suite |
| `rgrg-main/` | RGRG source code | Third-party code (MIT) | Download [github.com/ttanida/rgrg](https://github.com/ttanida/rgrg) and unpack it as `rgrg-main/` |
| `rgrg_full_model.pt` | RGRG full-model checkpoint, 4.49 GB | Size; third-party weights | Link in the "Model checkpoint" section of RGRG's README |
| The DOVE paper PDF | | Copyright | [arXiv:2310.08276](https://arxiv.org/abs/2310.08276) |

The torchxrayvision weights (94.5 MB) and an ImageNet ResNet-50 that RGRG's constructor requests (97.8 MB) download automatically on first use.

## Setup

Everything goes through **[uv](https://docs.astral.sh/uv/)**. Do not use `pip` or a bare `python`.

```
uv sync                 # creates .venv from pyproject.toml and uv.lock
uv run pytest           # runs the test suite
uv add <package>        # adds a dependency
```

Developed and tested on Windows 11 with an NVIDIA RTX 4090.

| Component | Version |
| --- | --- |
| Python | 3.12 (`>=3.12,<3.13`) |
| torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128, from the PyTorch CUDA 12.8 wheel index configured in `pyproject.toml` |
| torchxrayvision | 1.5.7 |
| albumentations / opencv-python | 2.0.8 / 5.0.0.93 |
| numpy / pandas / pyarrow | 2.5.4 / 3.1.1 / 26.0.1 |

On a machine without CUDA 12.8, change the index in `pyproject.toml` before `uv sync`.

## Get the official data (MIMIC-CXR-JPG, in progress)

Needs credentialed PhysioNet access to MIMIC-CXR-JPG 2.1.0, MIMIC-CXR 2.1.0 and Chest ImaGenome 1.0.0, and a file `~/.physionet_netrc` containing `machine physionet.org login <username> password <password>` (never commit it).

```
uv run python scripts/physionet_fetch.py access          # all three projects should return HTTP 200
uv run python scripts/physionet_fetch.py meta            # metadata + official split CSVs
uv run python scripts/physionet_fetch.py imagenome       # Chest ImaGenome split CSVs
uv run python scripts/download_official.py select        # selection_v1: 50% of train + 500 clean patients, 2,000 validate, 5,000 test
uv run python scripts/download_official.py extras        # reports zip + CheXpert labels
uv run python scripts/download_official.py download      # resumable; validate and test first; about 7 days by direct download
uv run python scripts/download_official.py status
```

Images are stored resized (long side 768 px) under `data/physionet/images_768/`. The official-format reader in `build_index.py` that turns them into the index is not written yet (`docs/design_decisions.md` G7).

## Build the data

Run these once, in order, after `archive/` is in place.

```
uv run python -m dove_cxr.data.splits --source provisional --name provisional_v1 --rebuild-pairs
uv run python -m dove_cxr.data.build_index
```

| Step | Output | Content |
| --- | --- | --- |
| Usable pairs (first command, `--rebuild-pairs`) | `data/usable_pairs.parquet` | One frontal image per study with its report. Knows nothing about splits |
| Split (first command) | `data/splits/provisional_v1.csv` and `.json` | `subject_id, split`, one row per patient, plus how it was made |
| Index (second command) | `data/index.parquet`, `data/index_sample.csv`, `data/index_stats.json` | Usable pairs + `split` + `eval_keep` |

The provisional split is deterministic (seed 42). A test checks it against stored fingerprints, so a rebuilt split is byte-for-byte the assignment this project has used so far.

Expected result:

| Split | Patients | Pairs | Pairs with `eval_keep` |
| --- | --- | --- | --- |
| train | 42,930 | 140,253 | 140,253 |
| validate | 327 | 1,206 | 731 |
| test | 876 | 3,034 | 1,918 |

`eval_keep` caps validate and test at 5 studies per patient (seeded). `CXRImageDataset` applies it by default.

### Index columns

`image_path` (relative to `archive/official_data_iccv_final`), `subject_id`, `study_id`, `dicom_id`, `view_position` (PA or AP), `split`, `eval_keep`, `findings`, `impression`, `has_findings`, `has_impression`, `report_key` (`"{subject_id}:{study_id}"`), `img_h`, `img_w`.

How a pair becomes usable:

1. The patient passes the alignment guard: number of report entries = number of studies in the CSV = number of study folders on disk.
2. The study has a frontal image on disk. PA is preferred, then AP; ties go to the first `dicom_id`.
3. The report has findings or impression. Text comes from the original `text` column. **`text_augment` is a machine paraphrase and is never read.**

## The split is provisional

`provisional_v1`: validate is the official MIMIC-CXR validate split; test is 2% of the train patients (876), seed 42; train is the rest.

It is provisional because the RGRG detector, used here as a frozen encoder, was fine-tuned end-to-end with RGRG's language-model loss on Chest ImaGenome's training patients. Our test and validate patients may overlap with those patients, and this cannot be measured without the Chest ImaGenome split files, which the project does not have.

**Rule:** any code that prints or saves metrics must call `warn_if_provisional(split_source)` or `annotate_results(results, split_source)` from `dove_cxr/data/splits.py`. With a provisional split they emit:

> PROVISIONAL SPLIT: test patients may overlap RGRG detector training data; scores may be optimistic.

Switching to the Chest ImaGenome split is a file swap. The exact steps are in `docs/design_decisions.md`, section "Splits". In short:

```
uv run python -m dove_cxr.data.splits --source imagenome --imagenome-dir <dir with train.csv, valid.csv, test.csv> --name imagenome_v1
# then set split_source / split_file / imagenome_split_dir in DataConfig (dove_cxr/config.py) and rebuild the index
```

## What Phase 1 implements

One image goes through two frozen encoders, then through DOVE's trainable visual equations.

```
image ──► x_msv (xrv recipe)  ──► torchxrayvision ResNet-50, frozen ──► GAP of layer1..4 ──► Linear_l ──► M_v  B×4×512
      └─► x_roi (RGRG recipe) ──► RGRG object detector, frozen ──► 29 region vectors ──► zero undetected, pad to 36 ──► R_v  B×36×1024

Eq. (1)   F_M = MLP(M_v) + M_v                    B×4×512
Eq. (2)   F_R = R_v W_r + b_r                     B×36×512
Eq. (17)  F'_M = F_M W_M + b_M
Eq. (18)  F'_R = F_R W_R + b_R
Eq. (19)  S_MR = sigmoid(F'_M F'_R^T)             B×4×36     sigmoid, no 1/sqrt(d) scaling, as printed
Eq. (20)  F_R⊕M = S_MR F'_R + F'_M                B×4×512
Eq. (21)  F_M⊕R = S_MR^T F'_M + F'_R              B×36×512
Eq. (22)  F_MR = Concat(F_R⊕M, F_M⊕R) W_L + b_L   B×40×512   concatenated over rows
Eq. (29)  V_M, V_MR, V_R = row means of F_M, F_MR, F_R       B×512 each
```

| | |
| --- | --- |
| Embedding size d | 512 |
| N_m (multiscale vectors) | 4 |
| N_r (region vectors) | 36: 29 from RGRG in its fixed anatomical order, 7 zero rows |
| Trainable parameters | 3,806,208: stage projections 1,968,128, MLP 525,312, `W_r` 524,800, IFA 787,968 |
| Frozen parameters | 23,538,642 (xrv ResNet-50) and 200,412,022 (RGRG detector) |

Substitutions relative to the paper: the AID-pretrained ResNet-50 is replaced by torchxrayvision's `resnet50-res512-all`; the RoI Transformer is replaced by the RGRG detector; input is 512×512, not 256×256.

Minimal use:

```python
import torch
from dove_cxr.config import Paths, VisualConfig
from dove_cxr.data.image_dataset import CXRImageDataset
from dove_cxr.models.visual_unit import VisualUnit

paths = Paths()
ds = CXRImageDataset(paths.index, paths.image_root, split="validate")
batch = torch.utils.data.default_collate([ds[i] for i in range(4)])

unit = VisualUnit(VisualConfig()).cuda()            # loads both frozen encoders
out = unit(x_msv=batch["x_msv"].cuda(), x_roi=batch["x_roi"].cuda())
out["V_MR"]   # B×512, final visual embedding
out["V_M"]    # B×512, used by the global visual-semantic constraint in Phase 2
```

`VisualUnit(cfg, load_encoders=False)` builds only the trainable part and takes precomputed features: `unit(gap_feats=..., roi_feats=..., class_detected=...)`.

The forward dict holds `M_v, F_M, R_v, F_R, F_M_prime, F_R_prime, S_MR, S_MR_logits, F_RplusM, F_MplusR, F_MR, V_M, V_MR, V_R, region_mask, region_boxes, class_detected`.

## Repository layout

```
DOVE_CXR_PHASE1_IMAGE.md      the implementation spec; §9 overrides earlier sections where they conflict
DOVE_CXR_PHASE2_TEXT.md       the Phase 2 (v2) text-side spec: BioWordVec, BiGRU, gated attention, DTGA, IGA, ROAM
pyproject.toml, uv.lock       environment
dove_cxr/
  config.py                   Paths, DataConfig (split), VisualConfig (model), the 29 region names
  data/
    build_index.py            archive -> usable pairs; usable pairs + split file -> index
    splits.py                 split sources, eval cap, split files, provisional-split warning helpers
    image_dataset.py          dual preprocessing, box geometry, CXRImageDataset
  models/
    msv_encoder.py            frozen torchxrayvision ResNet-50 + trainable per-stage projections
    roi_encoder.py            frozen RGRG detector, strict checkpoint load, zero-padding to 36
    visual_unit.py            Eq. (1), (2), (17)–(22), (29)
  viz.py                      draws RGRG boxes in original-image coordinates
scripts/section9_checks.py    diagnostics behind docs/data_report.md §7
scripts/physionet_fetch.py    credentialed PhysioNet downloads (metadata, Chest ImaGenome splits, verification subset)
scripts/compare_storage_variants.py  image unit + RGRG on Kaggle vs official vs resized copies (data_report §8)
scripts/download_official.py  select the leakage-free working set and download it resized to 768 px (resumable)
tests/                        43 tests
docs/
  data_report.md              what the archive, the RGRG repo and the environment actually contain
  design_decisions.md         every choice where the paper is silent or the project deviates, and the split
```

## Tests

```
uv run pytest            # 43 tests, about 15 s on a GPU
uv run pytest -s         # also prints parameter counts, xrv pathologies, detections, logit statistics
```

| File | Covers |
| --- | --- |
| `test_visual_unit.py` | Shapes; every equation against a deliberately naive loop-based reference (tolerance 1e-5); padding and zeroed rows; gradient flow |
| `test_encoders.py` | Frozen modules have no trainable parameters and stay in eval mode; BatchNorm statistics do not move; the RGRG checkpoint loads with `strict=True` |
| `test_real_data.py` | On real images: xrv classifier output, RGRG boxes are anatomically plausible, box images written to `outputs/` |
| `test_dataset.py` | Both preprocessing paths, mapping boxes back to original pixels, index invariants |
| `test_splits.py` | Patient-level disjointness in both split modes, the provisional split reproduces the stored fingerprints, the Chest ImaGenome loader on a synthetic directory |

Tests that need the checkpoint or the index skip themselves when those files are missing. `test_splits.py` and `test_visual_unit.py` mostly run without any data.

## Facts about the data that shaped the design

All measured on the archive; details and numbers are in `docs/data_report.md`.

- The two CSVs are the official MIMIC-CXR train and validate splits, one row per patient with list-valued columns. The official test split is absent.
- About 30% of the patients in the CSVs have no images on disk, uniformly across folders. Patients are complete or absent, never partial.
- Images are 512×512, 8-bit JPEGs with three identical channels, read as grayscale. 0.44% are original-resolution single-channel images.
- The 512×512 images were probably produced by a resize that ignored aspect ratio.
- Report text is in the `text` column as `Findings: … Impression: …`; entry *k* belongs to the patient's *k*-th study in ascending `study_id` (verified on 4,762 study pairs, 99.92%).
- There is no per-image view column. Frontal means membership in the `AP` or `PA` list.

## Known risks

1. **Possible leakage through the RoI encoder**, described under [The split is provisional](#the-split-is-provisional).
2. **RGRG detects about 23 of 29 regions per image here**, against 28.79 reported by its authors. Small regions are the ones missed (carina almost never, costophrenic angles about 22% of the time). Library versions are ruled out. Undetected rows are zeroed (`zero_undetected_regions=True`).
3. **Squashed images.** On 201 original-resolution images, squashing costs the detector 1.8 regions per image, and restoring the true aspect ratio recovers it. The pipeline feeds the stored images unchanged; un-squashing is not adopted.
4. **The archive holds 70% of the patients** the CSVs reference.

## What to do next

In rough order:

1. **Phase 2, the text side.** Paper Sec. III-A(2), III-B, III-C(2), III-D:
   - GloVe 300-d embeddings and a bidirectional GRU, Eq. (3)–(5);
   - gated self-attention and DTGA, Eq. (6)–(16);
   - IGA, Eq. (23)–(28). It consumes `F_R` through `E_R = V_R`, already exposed by `VisualUnit.forward`;
   - bidirectional triplet loss with cosine similarity, Eq. (30), and the total loss `L(V_MR, T_RG) + λ_g · L(V_M, T_G)`, Eq. (31);
   - paper hyper-parameters: λ_g = 10, margin 0.2, Adam, learning rate 2e-4 decayed by 0.7 every 20 epochs, 50 epochs, batch 100, 2 attention heads in the gated self-attention.
   - Open choice: which report section is the retrieval text. Findings are missing in about a third of reports; the index has `has_findings` and `has_impression`.
2. **Feature caching** (spec §6). Cache per image the raw 29×1024 RGRG features with `class_detected` and boxes, and the four GAP vectors, in fp16; apply zeroing and padding at load time. Estimated size: about 67.5 KB per image, about 9.8 GB for 144,493 images.
3. **Evaluation code** (R@1/5/10 and mR in both directions). It must call the provisional-split warning helper.
4. **Chest ImaGenome split**, when access is available.
5. **Open questions for the project owner:** whether to un-squash images; whether standard MIMIC-CXR-JPG originals can be obtained to explain the RGRG detection gap.

## Conventions

These apply to every contributor, including coding agents.

- **uv only** for the environment and for running code.
- **Keep this README current.** When behaviour, commands, counts or status change, update the README in the same change. Record design choices in `docs/design_decisions.md`.
- **Never commit restricted data**: images, report text, the index, usable pairs, split lists, box images. `.gitignore` covers the standard paths; do not paste report text into documents or tests.
- **Commit authorship.** Commits carry the repository owner's identity only. Do not add `Co-Authored-By` trailers or tool-attribution lines to commits or pull requests.
- **Equation fidelity.** Every line that implements a paper equation carries a comment with its equation number and shapes. Do not "improve" the equations: Eq. (19) is a sigmoid with no scaling; nothing is masked; means divide by 4, 36 and 40.
- **Frozen encoders stay frozen**: `requires_grad=False`, `torch.no_grad()`, and `eval()` even after `model.train()`.
- **Never use `text_augment`.**
- **Do not change the model when changing the split**, and the reverse. The split is a file.
- **Tests must pass** before a change is considered done: `uv run pytest`.
- On Windows, DataLoader code sits under `if __name__ == "__main__":`; start with `num_workers=0`.

## Where to read more

| Document | Read it for |
| --- | --- |
| `DOVE_CXR_PHASE1_IMAGE.md` | The Phase 1 specification, equation by equation. §9 holds the post-exploration decisions |
| `docs/data_report.md` | The archive layout, CSV columns, image properties, RGRG interface, environment, and the Section 9 checks (leakage, missing data, squash experiment) |
| `docs/design_decisions.md` | Each decision with its reason, the split section, known risks, what Phase 1 left out |
| [arXiv:2310.08276](https://arxiv.org/abs/2310.08276) | The DOVE paper. Sec. III-A, III-C(1), Fig. 2 and Fig. 4 cover Phase 1 |
| [github.com/ttanida/rgrg](https://github.com/ttanida/rgrg) | RGRG code and checkpoint |

## Licence and data use

No licence has been chosen for this code yet. MIMIC-CXR access requires PhysioNet credentialing and acceptance of its data use agreement; this repository contains no MIMIC-CXR data.
