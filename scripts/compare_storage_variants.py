"""Run the unchanged Phase 1 image unit (xrv MSV encoder + RGRG RoI encoder + DOVE visual equations) on the same
validate images stored four ways, to check the official MIMIC-CXR-JPG images and choose a storage size.

  A kaggle     data/physionet_subset/kaggle     the Kaggle copy (squashed 512x512), kept for this comparison
  B original   data/physionet_subset/original   official MIMIC-CXR-JPG 2.1.0, original size
  C long768    B resized with INTER_AREA so the long side is 768 px, aspect ratio kept, JPEG quality 95
  D long1024   the same with a long side of 1024 px

Prerequisites: scripts/physionet_fetch.py subset-list and subset; rgrg-main/ and rgrg_full_model.pt; the Kaggle
copies of the same images in data/physionet_subset/kaggle (same relative paths).
Prints aggregates only (no IDs, paths or report text). Results are recorded in docs/data_report.md §8.

    uv run python scripts/compare_storage_variants.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dove_cxr.config import ANATOMICAL_REGIONS, Paths, VisualConfig  # noqa: E402
from dove_cxr.data.image_dataset import CXRImageDataset  # noqa: E402
from dove_cxr.models.visual_unit import VisualUnit  # noqa: E402

SUB = ROOT / "data" / "physionet_subset"
BATCH = 16


def make_resized(long_side: int) -> Path:
    src, dst = SUB / "original", SUB / f"long{long_side}"
    for f in src.rglob("*.jpg"):
        out = dst / f.relative_to(src)
        if out.is_file():
            continue
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        s = long_side / max(h, w)
        r = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else g
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), r, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dst


def run(unit: VisualUnit, rows: pd.DataFrame, root: Path):
    ds = CXRImageDataset(rows, root, eval_keep_only=False)
    det, v_mr, hw = [], [], []
    with torch.no_grad():
        for s in range(0, len(ds), BATCH):
            b = torch.utils.data.default_collate([ds[i] for i in range(s, min(s + BATCH, len(ds)))])
            o = unit(x_msv=b["x_msv"].cuda(), x_roi=b["x_roi"].cuda())
            assert all(torch.isfinite(o[k]).all() for k in ("V_M", "V_R", "V_MR", "F_MR")), "non-finite output"
            det.append(o["class_detected"].cpu())
            v_mr.append(o["V_MR"].float().cpu())
            hw.append(b["orig_hw"])
    return torch.cat(det).float(), torch.cat(v_mr), torch.cat(hw)


def main() -> None:
    rels = [l.strip() for l in (SUB / "subset_paths.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = pd.read_parquet(Paths().index).set_index("image_path").loc[rels].reset_index()
    have = [(SUB / "original" / r).is_file() and (SUB / "kaggle" / r).is_file() for r in rels]
    print(f"subset images: {len(rels)}, available in both copies: {sum(have)}")
    rows = rows[have].reset_index(drop=True)

    variants = {"A kaggle": SUB / "kaggle", "B original": SUB / "original",
                "C long768": make_resized(768), "D long1024": make_resized(1024)}
    unit = VisualUnit(VisualConfig()).cuda().eval()
    res = {}
    for name, root in variants.items():
        t = time.time()
        res[name] = run(unit, rows, root)
        det, _, hw = res[name]
        n = det.sum(1)
        mib = sum((root / r).stat().st_size for r in rows.image_path) / 2**20
        print(f"{name:11s} regions/img mean {n.mean():.2f} std {n.std():.2f} min {int(n.min())} | "
              f"median HxW {int(hw[:, 0].median())}x{int(hw[:, 1].median())} | {mib / len(rows):.3f} MiB/img | {time.time() - t:.0f}s")

    print("\nper-region detection rate (A -> B), changes >= 0.05:")
    a, b = res["A kaggle"][0].mean(0), res["B original"][0].mean(0)
    for j in (b - a).abs().argsort(descending=True).tolist():
        if abs(b[j] - a[j]) >= 0.05:
            print(f"    {ANATOMICAL_REGIONS[j]:28s} {a[j]:.2f} -> {b[j]:.2f}")

    print("\nagreement with B (original):")
    for name in ("A kaggle", "C long768", "D long1024"):
        d = res[name][0]
        cos = torch.nn.functional.cosine_similarity(res[name][1], res["B original"][1]).mean()
        print(f"    {name:11s} detection-mask agreement {(d == res['B original'][0]).float().mean():.4f} | mean cos(V_MR) {cos:.4f}")


if __name__ == "__main__":
    main()
