"""Image dataset with dual preprocessing (spec §2.2 + §9 D0).

The two frozen encoders were trained with different preprocessing, so every image yields two tensors:
  x_msv (1, 512, 512): torchxrayvision recipe  -> [-1024, 1024], centre crop, resize to 512
  x_roi (1, 512, 512): RGRG recipe             -> longest side 512, zero pad to 512x512, normalise (0.471, 0.302)

D0: the archive's JPEGs have 3 identical channels, so both paths read with cv2.IMREAD_GRAYSCALE.
All images are 8-bit, so maxval = 255 and no 16->8 bit conversion is needed.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")   # albumentations otherwise calls out to the network on import

import albumentations as A  # noqa: E402
import cv2
import numpy as np
import pandas as pd
import torch
import torchxrayvision as xrv
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

IMAGE_SIZE = 512
MAXVAL = 255                      # 8-bit JPEGs (data_report §1.2)
RGRG_MEAN, RGRG_STD = 0.471, 0.302  # rgrg-main/src/full_model/generate_reports_for_images.py

_xrv_center_crop = xrv.datasets.XRayCenterCrop()
_xrv_resize = xrv.datasets.XRayResizer(IMAGE_SIZE)
# RGRG's val/test transform, split in two so the resized size (needed for the pad offsets) is observable.
_rgrg_resize = A.LongestMaxSize(max_size=IMAGE_SIZE, interpolation=cv2.INTER_AREA)
_rgrg_pad_norm = A.Compose([
    A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=cv2.BORDER_CONSTANT),
    A.Normalize(mean=RGRG_MEAN, std=RGRG_STD),
    ToTensorV2(),
])


def load_gray(path: str | Path) -> np.ndarray:
    """Read an image as 2-D uint8 (D0)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if img.dtype != np.uint8:
        raise ValueError(f"expected 8-bit image, got {img.dtype}: {path}")
    return img


def preprocess_msv(gray: np.ndarray) -> torch.Tensor:
    """torchxrayvision recipe -> float32 (1, 512, 512) in [-1024, 1024]."""
    x = xrv.datasets.normalize(gray, MAXVAL)[None]            # (1, H, W)
    x = _xrv_center_crop(x)                                    # square crop on the long side
    if x.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):                # resizing 512 -> 512 is the identity, so skip it
        x = _xrv_resize(x)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def preprocess_roi(gray: np.ndarray) -> tuple[torch.Tensor, dict]:
    """RGRG recipe -> float32 (1, 512, 512), plus the geometry needed to map boxes back to the original image."""
    h, w = gray.shape
    resized = _rgrg_resize(image=gray)["image"]
    rh, rw = resized.shape
    x = _rgrg_pad_norm(image=resized)["image"]
    # albumentations centres the image: pad_before = floor(diff / 2)
    geom = {
        "orig_hw": torch.tensor([h, w], dtype=torch.int64),
        "pad_xy": torch.tensor([(IMAGE_SIZE - rw) // 2, (IMAGE_SIZE - rh) // 2], dtype=torch.int64),  # (left, top)
        "scale_xy": torch.tensor([rw / w, rh / h], dtype=torch.float32),
    }
    return x, geom


def boxes_to_original(boxes: torch.Tensor, pad_xy: torch.Tensor, scale_xy: torch.Tensor, orig_hw: torch.Tensor) -> torch.Tensor:
    """Map xyxy boxes from the 512x512 padded frame back to original-image pixels. boxes: (..., 4); geometry: (..., 2)."""
    pad = torch.cat([pad_xy, pad_xy], dim=-1).to(boxes.dtype)
    scale = torch.cat([scale_xy, scale_xy], dim=-1).to(boxes.dtype)
    while pad.dim() < boxes.dim():
        pad, scale, orig_hw = pad.unsqueeze(-2), scale.unsqueeze(-2), orig_hw.unsqueeze(-2)
    out = (boxes - pad) / scale
    limit = torch.stack([orig_hw[..., 1], orig_hw[..., 0], orig_hw[..., 1], orig_hw[..., 0]], dim=-1).to(boxes.dtype)
    return torch.minimum(out.clamp(min=0), limit)


class CXRImageDataset(Dataset):
    """One item per index row. Returns both encoder inputs plus what is needed to map RGRG boxes back."""

    def __init__(self, index: pd.DataFrame | str | Path, image_root: str | Path, split: str | None = None, eval_keep_only: bool = True):
        """`eval_keep_only`: drop validate/test rows beyond the 5-studies-per-patient cap (train rows are never dropped)."""
        df = pd.read_parquet(index) if not isinstance(index, pd.DataFrame) else index
        if split is not None:
            df = df[df.split == split]
        if eval_keep_only and "eval_keep" in df.columns:
            df = df[df.eval_keep]
        self.index = df.reset_index(drop=True)
        self.image_root = Path(image_root)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        row = self.index.iloc[i]
        gray = load_gray(self.image_root / row.image_path)
        x_roi, geom = preprocess_roi(gray)
        return {
            "x_msv": preprocess_msv(gray),
            "x_roi": x_roi,
            "dicom_id": row.dicom_id,
            "report_key": row.report_key,
            **geom,
        }


if __name__ == "__main__":   # Windows: DataLoader code must sit under the main guard
    from torch.utils.data import DataLoader

    from dove_cxr.config import Paths

    paths = Paths()
    ds = CXRImageDataset(paths.index, paths.image_root, split="validate")
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)))
    for k, v in batch.items():
        print(k, tuple(v.shape) if torch.is_tensor(v) else v)
    print("x_msv range", float(batch["x_msv"].min()), float(batch["x_msv"].max()))
    print("x_roi range", float(batch["x_roi"].min()), float(batch["x_roi"].max()))
