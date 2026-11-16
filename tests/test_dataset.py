"""Dual preprocessing and box geometry (spec §2.2, D0) and index invariants (D2-D4)."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch

from dove_cxr.data.image_dataset import (
    RGRG_MEAN, RGRG_STD, CXRImageDataset, boxes_to_original, load_gray, preprocess_msv, preprocess_roi,
)


def _write_image(tmp_path, h, w, channels=3, name="img.png"):
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / name), np.repeat(gray[..., None], channels, axis=2) if channels == 3 else gray)
    return gray


def test_three_identical_channels_are_read_as_one(tmp_path):
    gray = _write_image(tmp_path, 512, 512, channels=3)
    assert np.array_equal(load_gray(tmp_path / "img.png"), gray)


def test_512_square_image_passes_through_unresized(tmp_path):
    gray = _write_image(tmp_path, 512, 512)
    x_msv = preprocess_msv(gray)
    x_roi, geom = preprocess_roi(gray)
    assert x_msv.shape == x_roi.shape == (1, 512, 512) and x_msv.dtype == x_roi.dtype == torch.float32
    assert torch.allclose(x_msv[0], torch.from_numpy(gray / 255.0 * 2048.0 - 1024.0).float(), atol=1e-3)   # xrv: [-1024, 1024]
    assert torch.allclose(x_roi[0], torch.from_numpy((gray / 255.0 - RGRG_MEAN) / RGRG_STD).float(), atol=1e-5)
    assert geom["pad_xy"].tolist() == [0, 0] and geom["orig_hw"].tolist() == [512, 512]
    assert torch.allclose(geom["scale_xy"], torch.ones(2))


def test_non_square_image_is_cropped_for_msv_and_padded_for_roi(tmp_path):
    h, w = 900, 600                                    # portrait
    gray = _write_image(tmp_path, h, w)
    x_msv = preprocess_msv(gray)
    assert x_msv.shape == (1, 512, 512) and -1024 <= float(x_msv.min()) and float(x_msv.max()) <= 1024

    x_roi, geom = preprocess_roi(gray)
    left, top = geom["pad_xy"].tolist()
    rw, rh = round(w * 512 / h), 512
    assert x_roi.shape == (1, 512, 512) and (left, top) == ((512 - rw) // 2, 0)
    pad_value = (0.0 - RGRG_MEAN) / RGRG_STD           # padding is added before normalisation, so pad pixels are black
    assert torch.allclose(x_roi[0, :, :left], torch.full((512, left), pad_value), atol=1e-5)
    assert torch.allclose(x_roi[0, :, left + rw:], torch.full((512, 512 - left - rw), pad_value), atol=1e-5)
    assert float(x_roi[0, :, left:left + rw].std()) > 0.1

    # a box covering exactly the image content maps back to the full original image
    content = torch.tensor([[float(left), float(top), float(left + rw), float(top + rh)]])
    back = boxes_to_original(content, geom["pad_xy"], geom["scale_xy"], geom["orig_hw"])
    assert torch.allclose(back, torch.tensor([[0.0, 0.0, float(w), float(h)]]), atol=1.0)
    # and a box in the padding is clipped to the image
    outside = boxes_to_original(torch.tensor([[0.0, 0.0, 10.0, 10.0]]), geom["pad_xy"], geom["scale_xy"], geom["orig_hw"])
    assert outside[0, 0] == 0 and outside[0, 2] == 0


def test_index_invariants(index):
    cols = {"image_path", "subject_id", "study_id", "dicom_id", "view_position", "split", "findings", "impression",
            "has_findings", "has_impression", "report_key", "img_h", "img_w", "eval_keep"}
    assert cols <= set(index.columns)
    assert set(index.split) == {"train", "validate", "test"}
    assert set(index.view_position) <= {"PA", "AP"}                                   # frontal only
    assert index.report_key.is_unique                                                 # one image per study
    assert (index.report_key == index.subject_id.astype(str) + ":" + index.study_id.astype(str)).all()
    assert (index.has_findings | index.has_impression).all()                          # D3
    assert (index.has_findings == (index.findings.str.len() > 0)).all()
    assert (index.has_impression == (index.impression.str.len() > 0)).all()
    patients = {s: set(g.subject_id) for s, g in index.groupby("split")}
    assert not (patients["train"] & patients["validate"]) and not (patients["train"] & patients["test"]) and not (patients["validate"] & patients["test"])
    assert index.loc[index.split == "train", "eval_keep"].all()                       # train is never capped
    for split in ("validate", "test"):                                                # D2 cap, expressed as eval_keep
        g = index[index.split == split]
        per_patient = g.groupby("subject_id").eval_keep.agg(["size", "sum"])
        assert (per_patient["sum"] == per_patient["size"].clip(upper=5)).all()        # exactly min(n, 5) kept per patient


def test_dataset_item(index, paths):
    ds = CXRImageDataset(index, paths.image_root, split="validate")
    assert len(ds) == int((index.eval_keep & (index.split == "validate")).sum())      # capped by default
    assert len(CXRImageDataset(index, paths.image_root, split="validate", eval_keep_only=False)) == int((index.split == "validate").sum())
    item = ds[0]
    assert item["x_msv"].shape == item["x_roi"].shape == (1, 512, 512)
    assert isinstance(item["dicom_id"], str) and item["orig_hw"].shape == (2,) and item["pad_xy"].shape == (2,)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=3, num_workers=0)))
    assert batch["x_msv"].shape == (3, 1, 512, 512) and batch["pad_xy"].shape == (3, 2) and len(batch["dicom_id"]) == 3
