"""RoI encoder, paper Sec. III-A(1).

Paper: RoI Transformer with a ResNet-50 backbone, frozen, N_r = 36 regions.
Here:  the RGRG object detector (Faster R-CNN, 29 anatomical regions), frozen. It emits 29 region
       vectors of dim D_roi = 1024; `pad_regions` zero-pads them to N_r = 36.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import torch
import torch.nn as nn

N_RGRG = 29
_RPN_RENAMES = (
    ("rpn.head.conv.0.0.weight", "rpn.head.conv.weight"),
    ("rpn.head.conv.0.0.bias", "rpn.head.conv.bias"),
)


def load_rgrg_detector(rgrg_root: str | Path, ckpt_path: str | Path) -> nn.Module:
    """Build RGRG's ObjectDetector and load it strictly from the full-model checkpoint.

    Only `src.object_detector.*` is imported, so spacy / evaluate / pycocoevalcap are never needed.
    """
    rgrg_root = str(Path(rgrg_root).resolve())
    if rgrg_root not in sys.path:
        sys.path.insert(0, rgrg_root)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        from src.object_detector.object_detector import ObjectDetector

    # The checkpoint holds only tensors and plain containers, so the safe loader works (data_report §2.3).
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    prefix = "object_detector."
    det_sd = {k[len(prefix):]: v for k, v in ckpt["model"].items() if k.startswith(prefix)}

    detector = ObjectDetector(return_feature_vectors=True)
    # torchvision renamed the RPN head conv between versions; apply whichever direction this install needs.
    expected = set(detector.state_dict())
    for a, b in _RPN_RENAMES:
        for src, dst in ((a, b), (b, a)):
            if src in det_sd and src not in expected and dst in expected:
                det_sd[dst] = det_sd.pop(src)
    result = detector.load_state_dict(det_sd, strict=True)   # strict: zero missing / unexpected keys or it raises
    detector.load_result = result
    detector.requires_grad_(False)
    detector.eval()
    return detector


def pad_regions(
    roi_feats: torch.Tensor,
    class_detected: torch.Tensor | None,
    n_r: int = 36,
    zero_undetected: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 29, D) region features -> R_v (B, n_r, D) and region_mask (B, n_r).

    Rows 0..28 follow RGRG's fixed anatomical order; rows 29..n_r-1 are zero padding.
    D1: with `zero_undetected`, rows of regions the detector did not detect are zeroed, so they are treated
    exactly like the padding rows. `region_mask` is for analysis only; the DOVE equations never mask.
    """
    b, n, d = roi_feats.shape
    if n > n_r:
        raise ValueError(f"got {n} regions, more than n_r = {n_r}")
    real = torch.ones(b, n, dtype=torch.bool, device=roi_feats.device)
    if zero_undetected:
        if class_detected is None:
            raise ValueError("zero_undetected=True needs class_detected")
        real = class_detected.to(device=roi_feats.device, dtype=torch.bool)
        roi_feats = roi_feats * real.unsqueeze(-1).to(roi_feats.dtype)          # D1: undetected rows -> 0
    R_v = torch.cat([roi_feats, roi_feats.new_zeros(b, n_r - n, d)], dim=1)     # R_v: (B, N_r, D), zero-padded
    region_mask = torch.cat([real, real.new_zeros(b, n_r - n)], dim=1)          # (B, N_r) bool
    return R_v, region_mask


class RoIEncoder(nn.Module):
    """Frozen RGRG detector. forward(x_roi) -> raw 29-region features, boxes, detection flags, scores."""

    def __init__(self, rgrg_root: str | Path, ckpt_path: str | Path):
        super().__init__()
        self.detector = load_rgrg_detector(rgrg_root, ckpt_path)

    def train(self, mode: bool = True) -> "RoIEncoder":
        super().train(mode)
        self.detector.eval()               # frozen: always eval (BatchNorm stats fixed, inference outputs)
        return self

    @torch.no_grad()
    def forward(self, x_roi: torch.Tensor) -> dict[str, torch.Tensor]:
        """x_roi (B, 1, 512, 512), RGRG-normalised.

        Returns roi_feats (B, 29, 1024), region_boxes (B, 29, 4) xyxy in the 512-padded frame,
        class_detected (B, 29) bool, region_scores (B, 29).
        """
        if x_roi.dim() != 4 or x_roi.shape[1] != 1:
            raise ValueError(f"x_roi must be (B, 1, H, W), got {tuple(x_roi.shape)}")
        _losses, detections, top_region_features, class_detected = self.detector(x_roi)
        return {
            "roi_feats": top_region_features,
            "region_boxes": detections["top_region_boxes"],
            "class_detected": class_detected,
            "region_scores": detections["top_scores"],
        }
