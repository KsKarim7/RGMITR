"""Section 9 diagnostics (D0, D2 optimizer evidence, D5, D6). Diagnostic only: nothing here is used by the pipeline.

Run:  uv run python scripts/section9_checks.py
"""
from __future__ import annotations

import ast
import collections
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive"
IMG_ROOT = ARCHIVE / "official_data_iccv_final"
RGRG_ROOT = ROOT / "rgrg-main"
CKPT = ROOT / "rgrg_full_model.pt"
LIST_COLS = ["image", "AP", "PA", "Lateral"]


def load_csvs() -> dict[str, pd.DataFrame]:
    out = {}
    for name in ["train", "validate"]:
        df = pd.read_csv(ARCHIVE / f"mimic_cxr_aug_{name}.csv", usecols=["subject_id"] + LIST_COLS)
        for c in LIST_COLS:
            df[c] = df[c].apply(ast.literal_eval)
        out[name] = df
    return out


def walk_disk() -> set[str]:
    present = set()
    for dirpath, _, files in os.walk(IMG_ROOT):
        rel = os.path.relpath(dirpath, IMG_ROOT).replace("\\", "/")
        present.update(f"{rel}/{f}" for f in files if f.endswith(".jpg"))
    return present


def check_d0(present: set[str]) -> None:
    print("\n=== D0: channel check on 1,000 images ===")
    rng = random.Random(42)
    sample = rng.sample(sorted(present), 1000)
    max_diff, n3, n1, gray_neq = 0, 0, 0, 0
    for p in sample:
        raw = cv2.imread(str(IMG_ROOT / p), cv2.IMREAD_UNCHANGED)
        gray = cv2.imread(str(IMG_ROOT / p), cv2.IMREAD_GRAYSCALE)
        if raw.ndim == 2:
            n1 += 1
            gray_neq += int(not np.array_equal(raw, gray))
            continue
        n3 += 1
        a = raw.astype(np.int16)
        d = max(np.abs(a[..., 0] - a[..., 1]).max(), np.abs(a[..., 1] - a[..., 2]).max(), np.abs(a[..., 0] - a[..., 2]).max())
        max_diff = max(max_diff, int(d))
        gray_neq += int(not np.array_equal(raw[..., 0], gray))
    print(f"3-channel images: {n3} | single-channel images: {n1}")
    print(f"max |channel_i - channel_j| over all 3-channel images: {max_diff}")
    print(f"images where IMREAD_GRAYSCALE != channel 0 (or != the single channel): {gray_neq}")
    print("verdict:", "channels identical -> read with cv2.IMREAD_GRAYSCALE" if max_diff == 0 and gray_neq == 0 else "CHANNELS DIFFER -> STOP")


def check_d2_optimizer() -> None:
    print("\n=== D2: was the object detector being optimised when the released checkpoint was saved? ===")
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)
    sd, opt = ckpt["model"], ckpt["optimizer"]
    buffers = ("running_mean", "running_var", "num_batches_tracked")
    # nn.Module.parameters() order == state_dict order without buffers; object_detector is the first child.
    param_keys = [k for k in sd if not k.endswith(buffers)]
    n_det = sum(k.startswith("object_detector.") for k in param_keys)
    groups = opt["param_groups"]
    n_opt = sum(len(g["params"]) for g in groups)
    state = opt["state"]
    det_keys = [k for k in param_keys if k.startswith("object_detector.")]
    shapes_match = all(i in state and tuple(state[i]["exp_avg"].shape) == tuple(sd[k].shape) for i, k in enumerate(det_keys))
    print(f"optimizer slots 0..{n_det - 1} have the detector parameters' shapes, in order: {shapes_match}")
    det_with_state = [i for i in range(n_det) if i in state]
    nonzero = sum(float(state[i]["exp_avg"].abs().sum()) > 0 for i in det_with_state)
    print(f"parameter tensors in model: {len(param_keys)} | of which object_detector: {n_det} (first in parameter order)")
    print(f"tensors registered in the saved AdamW optimizer: {n_opt} | lr {groups[0]['lr']:.2e}")
    print(f"detector tensors with AdamW state: {len(det_with_state)}/{n_det} | with non-zero first-moment (exp_avg): {nonzero}")
    steps = sorted({int(state[i]["step"]) for i in det_with_state})
    print(f"AdamW step counter on detector tensors: min {steps[0]} max {steps[-1]} | checkpoint overall_steps_taken {ckpt['overall_steps_taken']}")
    print(f"checkpoint contains language_model weights: {any(k.startswith('language_model.') for k in sd)} (=> saved from stage 3, PRETRAIN_WITHOUT_LM_MODEL=False)")


def check_d5(dfs: dict[str, pd.DataFrame], present: set[str]) -> None:
    print("\n=== D5: referenced vs present, per top-level folder ===")
    rows = collections.defaultdict(lambda: collections.Counter())
    for df in dfs.values():
        for r in df.itertuples():
            g = r.image[0].split("/")[1]
            have = sum(p in present for p in r.image)
            c = rows[g]
            c["pat_ref"] += 1
            c["pat_present"] += have > 0
            c["pat_partial"] += 0 < have < len(r.image)
            c["img_ref"] += len(r.image)
            c["img_present"] += have
    print("| Folder | Patients referenced | Patients present | % | Images referenced | Images present | % | Partial patients |")
    print("|---|---|---|---|---|---|---|---|")
    tot = collections.Counter()
    for g in sorted(rows):
        c = rows[g]
        tot.update(c)
        print(f"| {g} | {c['pat_ref']:,} | {c['pat_present']:,} | {c['pat_present'] / c['pat_ref']:.1%} | {c['img_ref']:,} | {c['img_present']:,} | {c['img_present'] / c['img_ref']:.1%} | {c['pat_partial']} |")
    print(f"| **all** | {tot['pat_ref']:,} | {tot['pat_present']:,} | {tot['pat_present'] / tot['pat_ref']:.1%} | {tot['img_ref']:,} | {tot['img_present']:,} | {tot['img_present'] / tot['img_ref']:.1%} | {tot['pat_partial']} |")
    referenced = {p for df in dfs.values() for L in df.image for p in L}
    print(f"files on disk not referenced by any CSV: {len(present - referenced)}")


def check_d6(dfs: dict[str, pd.DataFrame], present: set[str]) -> None:
    print("\n=== D6: squash experiment on the original-resolution frontal images ===")
    frontal = sorted({p for df in dfs.values() for col in ("AP", "PA") for L in df[col] for p in L} & present)

    def size(p):
        with Image.open(IMG_ROOT / p) as im:
            return p, im.size  # (W, H)

    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(size, frontal, chunksize=2000))
    big = [(p, w, h) for p, (w, h) in sizes if (w, h) != (512, 512)]
    ratios = np.array([h / w for _, w, h in big])
    med = float(np.median(ratios))
    print(f"frontal images on disk: {len(frontal):,} | original-resolution (not 512x512): {len(big)}")
    print(f"H/W of those originals: median {med:.4f} | p5 {np.percentile(ratios, 5):.3f} | p95 {np.percentile(ratios, 95):.3f} | portrait {int((ratios > 1).sum())} | landscape {int((ratios < 1).sum())}")

    sys.path.insert(0, str(RGRG_ROOT))
    import warnings

    warnings.filterwarnings("ignore", category=SyntaxWarning)
    from src.object_detector.object_detector import ObjectDetector

    sd = torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)["model"]
    det = ObjectDetector(return_feature_vectors=True)
    det.load_state_dict({k[len("object_detector."):]: v for k, v in sd.items() if k.startswith("object_detector.")}, strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det.eval().requires_grad_(False).to(dev)
    recipe = A.Compose([
        A.LongestMaxSize(max_size=512, interpolation=cv2.INTER_AREA),
        A.PadIfNeeded(min_height=512, min_width=512, border_mode=cv2.BORDER_CONSTANT),
        A.Normalize(mean=0.471, std=0.302),
        ToTensorV2(),
    ])

    def squash(a):
        return cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA)

    def unsquash(a, hw):  # 512x512 -> canvas with H/W == hw, long side 512
        w, h = (512, round(512 * hw)) if hw <= 1 else (round(512 / hw), 512)
        return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)

    originals = [cv2.imread(str(IMG_ROOT / p), cv2.IMREAD_GRAYSCALE) for p, _, _ in big]
    variants = {
        "(a) proper RGRG recipe on the original": originals,
        "(b) squash to 512x512, then recipe": [squash(a) for a in originals],
        f"(c) squash, un-squash to median H/W {med:.3f}, then recipe": [unsquash(squash(a), med) for a in originals],
        "(c*) squash, un-squash to each image's TRUE H/W (oracle), then recipe": [unsquash(squash(a), a.shape[0] / a.shape[1]) for a in originals],
    }
    small = [6, 14, 20, 23, 25, 26, 27]  # CP angles, aortic arch, svc, cavoatrial junction, right atrium, carina
    print("| Variant | n | Mean regions detected / 29 | Median | Mean over the 7 small regions (of 7) |")
    print("|---|---|---|---|---|")
    for name, arrs in variants.items():
        det_all = []
        for i in range(0, len(arrs), 16):
            x = torch.stack([recipe(image=a)["image"] for a in arrs[i:i + 16]]).to(dev)
            with torch.no_grad():
                _, _, _, class_detected = det(x)
            det_all.append(class_detected.float().cpu())
        c = torch.cat(det_all)
        print(f"| {name} | {len(arrs)} | {c.sum(1).mean():.2f} | {c.sum(1).median():.0f} | {c[:, small].sum(1).mean():.2f} |")


if __name__ == "__main__":
    dfs = load_csvs()
    present = walk_disk()
    print(f"jpg files on disk: {len(present):,}")
    check_d0(present)
    check_d2_optimizer()
    check_d5(dfs, present)
    check_d6(dfs, present)
