"""Spec §8 test 6: sanity on real images from the index (xrv classifier head, RGRG boxes, IFA logit statistics)."""
from __future__ import annotations

import math

import pytest
import torch

from dove_cxr.config import ANATOMICAL_REGIONS
from dove_cxr.data.image_dataset import CXRImageDataset, boxes_to_original, load_gray
from dove_cxr.viz import draw_region_boxes


@pytest.fixture(scope="module")
def real_batch(index, paths, device, full_unit):
    """4 images: 3 random validate images (seeded) and 1 original-resolution image, so box mapping is exercised."""
    index = index[index.eval_keep]
    val = index[index.split == "validate"]
    square = val[(val.img_h == 512) & (val.img_w == 512)].sample(n=3, random_state=0)
    big = index[(index.img_h != 512) | (index.img_w != 512)].sort_values("dicom_id").head(1)
    rows = pytest.importorskip("pandas").concat([square, big]).reset_index(drop=True)
    ds = CXRImageDataset(rows, paths.image_root)
    batch = torch.utils.data.default_collate([ds[i] for i in range(len(ds))])
    full_unit.eval()
    with torch.no_grad():
        out = full_unit(x_msv=batch["x_msv"].to(device), x_roi=batch["x_roi"].to(device))
    return rows, batch, out


def test_6_xrv_classifier_head(real_batch, full_unit, device):
    rows, batch, _ = real_batch
    x = batch["x_msv"].to(device)
    assert -1024.01 <= float(x.min()) and float(x.max()) <= 1024.01 and float(x.max() - x.min()) > 1500   # normalisation is right
    scores = full_unit.msv.classify(x).cpu()
    assert scores.shape == (4, 18) and torch.isfinite(scores).all()
    targets = full_unit.msv.xrv_model.targets
    # 'Lung Lesion' and 'Enlarged Cardiomediastinum' have no trained output in these weights (NaN threshold -> constant 0.5).
    trained = [i for i, t in enumerate(full_unit.msv.xrv_model.op_threshs.tolist()) if not math.isnan(t)]
    assert len(trained) == 16
    print("\n[test 6] xrv top-3 pathologies (16 trained outputs):")
    for i, row in rows.iterrows():
        top = sorted(((float(scores[i, j]), targets[j]) for j in trained), reverse=True)[:3]
        print(f"    {row.dicom_id[:8]} {row.view_position} {row.img_w}x{row.img_h}: " + ", ".join(f"{n} {s:.2f}" for s, n in top))
        print(f"        impression: {(row.impression or row.findings)[:140]}")
    assert float(scores[:, trained].std()) > 0.01          # outputs depend on the image


def test_6_rgrg_boxes_are_anatomically_plausible(real_batch, paths):
    rows, batch, out = real_batch
    boxes = boxes_to_original(out["region_boxes"].cpu(), batch["pad_xy"], batch["scale_xy"], batch["orig_hw"])
    det = out["class_detected"].cpu()
    name = {n: i for i, n in enumerate(ANATOMICAL_REGIONS)}
    print("\n[test 6] RGRG detections:")
    saved = []
    for i, row in rows.iterrows():
        h, w = batch["orig_hw"][i].tolist()
        b = boxes[i]
        n_det = int(det[i].sum())
        print(f"    {row.dicom_id[:8]} {row.view_position} {w}x{h}: {n_det}/29 regions detected; not detected: "
              + (", ".join(ANATOMICAL_REGIONS[j] for j in range(29) if not det[i, j]) or "none"))
        assert n_det >= 15, "a frontal image should have most regions detected"
        assert (b[:, 0] >= 0).all() and (b[:, 1] >= 0).all() and (b[:, 2] <= w).all() and (b[:, 3] <= h).all()
        cx = (b[:, 0] + b[:, 2]) / 2
        cy = (b[:, 1] + b[:, 3]) / 2
        rl, ll, sp, heart, abd = name["right lung"], name["left lung"], name["spine"], name["cardiac silhouette"], name["abdomen"]
        for j in (rl, ll, sp):
            assert det[i, j], f"{ANATOMICAL_REGIONS[j]} not detected"
        # radiographic convention: the patient's right lung is on the image's left
        assert cx[rl] < cx[sp] < cx[ll], "lungs are not on the expected sides of the spine"
        assert (b[rl, 2] - b[rl, 0]) > 0.15 * w and (b[ll, 2] - b[ll, 0]) > 0.15 * w
        if det[i, name["right upper lung zone"]] and det[i, name["right lower lung zone"]]:
            assert cy[name["right upper lung zone"]] < cy[name["right lower lung zone"]]
        if det[i, heart] and det[i, abd]:
            assert cy[heart] < cy[abd]
        if i != 0:   # 3 images are drawn: two 512x512 and the original-resolution one
            gray = load_gray(paths.image_root / row.image_path)
            assert gray.shape == (h, w)
            path = draw_region_boxes(
                gray, b.numpy(), det[i].numpy(), paths.outputs / f"rgrg_boxes_{len(saved) + 1}_{row.dicom_id[:8]}.png",
                title=f"{row.dicom_id}  |  {row.view_position}, {w}x{h} px  |  {n_det}/29 regions detected  |  boxes in original-image pixels",
            )
            saved.append(path)
    assert len(saved) == 3 and all(p.exists() and p.stat().st_size > 20_000 for p in saved)
    print("    saved: " + ", ".join(p.name for p in saved))


def test_6_ifa_logit_saturation_is_logged(real_batch):
    """Eq. (19) has no 1/sqrt(d) scaling, so the pre-sigmoid logits can saturate. Not an error; worth knowing."""
    _, _, out = real_batch
    logits, s = out["S_MR_logits"].float().cpu(), out["S_MR"].float().cpu()
    sat = float(((s < 0.01) | (s > 0.99)).float().mean())
    print(f"\n[test 6] Eq. (19) pre-sigmoid logits at initialisation: mean {float(logits.mean()):+.3f}, std {float(logits.std()):.3f}, "
          f"min {float(logits.min()):+.2f}, max {float(logits.max()):+.2f}; share of S_MR entries beyond 0.01/0.99: {sat:.1%}")
    assert torch.isfinite(logits).all() and torch.isfinite(out["V_MR"]).all()
    # padded + undetected rows of R_v are zero, so their F_R rows equal b_r and their S_MR columns are identical
    mask = out["region_mask"][0].cpu()
    cols = s[0][:, ~mask]
    assert cols.shape[1] >= 7 and torch.allclose(cols, cols[:, :1].expand_as(cols), atol=1e-6)
