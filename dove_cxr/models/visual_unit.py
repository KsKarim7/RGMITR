"""DOVE image unit: Eq. (1)-(2), IFA Eq. (17)-(22), visual pooling Eq. (29). Paper Sec. III-A(1), III-C(1), III-D.

Everything is batched; no equation mixes samples. The text side (DTGA, IGA, loss) is Phase 2 and is not here.
Shapes use B = batch, N_m = 4, N_r = 36, d = 512, D = R_v column count (1024, or 256 with roi_half_d_proj).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from dove_cxr.config import VisualConfig
from dove_cxr.models.msv_encoder import MSVEncoder
from dove_cxr.models.roi_encoder import RoIEncoder, pad_regions


class IFA(nn.Module):
    """Intra-modal Fusion Attention, Sec. III-C(1), Fig. 4(a). Linear head (Table IV best: IFA = Linear)."""

    def __init__(self, d: int):
        super().__init__()
        self.W_M = nn.Linear(d, d)
        self.W_R = nn.Linear(d, d)
        self.W_L = nn.Linear(d, d)

    def forward(self, F_M: torch.Tensor, F_R: torch.Tensor) -> dict[str, torch.Tensor]:
        F_M_prime = self.W_M(F_M)                                     # Eq. (17): F'_M = F_M W_M + b_M          shape: B×N_m×d
        F_R_prime = self.W_R(F_R)                                     # Eq. (18): F'_R = F_R W_R + b_R          shape: B×N_r×d
        S_MR_logits = F_M_prime @ F_R_prime.transpose(1, 2)           # Eq. (19), inner product F'_M F'_R^T     shape: B×N_m×N_r  (no 1/sqrt(d) scaling)
        S_MR = torch.sigmoid(S_MR_logits)                             # Eq. (19): S_MR = σ(F'_M F'_R^T)         shape: B×N_m×N_r  (element-wise sigmoid, not softmax)
        F_RplusM = S_MR @ F_R_prime + F_M_prime                       # Eq. (20): F_R⊕M = S_MR F'_R + F'_M      shape: B×N_m×d
        F_MplusR = S_MR.transpose(1, 2) @ F_M_prime + F_R_prime       # Eq. (21): F_M⊕R = S_MR^T F'_M + F'_R    shape: B×N_r×d
        F_MR = self.W_L(torch.cat([F_RplusM, F_MplusR], dim=1))       # Eq. (22): F_MR = Concat(F_R⊕M, F_M⊕R) W_L + b_L   shape: B×(N_m+N_r)×d  (concat over rows)
        return {
            "F_M_prime": F_M_prime, "F_R_prime": F_R_prime, "S_MR_logits": S_MR_logits, "S_MR": S_MR,
            "F_RplusM": F_RplusM, "F_MplusR": F_MplusR, "F_MR": F_MR,
        }


class VisualUnit(nn.Module):
    """Frozen MSV + RoI encoders, then the trainable DOVE visual equations.

    forward accepts raw images (`x_msv`, `x_roi`) or precomputed frozen features
    (`gap_feats`; `roi_feats` + `class_detected`, or a ready `R_v`), so feature caching plugs in unchanged.
    """

    def __init__(self, cfg: VisualConfig | None = None, load_encoders: bool = True):
        super().__init__()
        self.cfg = cfg = cfg or VisualConfig()
        d = cfg.d
        self.msv = MSVEncoder(d, cfg.stage_channels, cfg.xrv_weights, load_backbone=load_encoders)
        self.roi = RoIEncoder(cfg.paths.rgrg_root, cfg.paths.rgrg_ckpt) if load_encoders else None
        # Optional: project RGRG's 1024-d rows to d/2 so R_v has the paper's column count. Two stacked linears
        # with no nonlinearity between them (this one, then W_r) equal ONE linear of rank <= d/2 = 256.
        self.roi_half_proj = nn.Linear(cfg.d_roi, d // 2) if cfg.roi_half_d_proj else None
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))   # MLP of Eq. (1) [PAPER-UNSPECIFIED: 2 layers, ReLU]
        self.fc_r = nn.Linear(cfg.r_v_dim, d)                                    # W_r, b_r of Eq. (2)
        self.ifa = IFA(d)

    # ----- frozen-feature plumbing (no paper equations here) -----
    def build_R_v(self, roi_feats: torch.Tensor, class_detected: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw RGRG features (B, 29, D_roi) -> R_v (B, N_r, D) and region_mask (B, N_r)."""
        if self.roi_half_proj is not None:
            roi_feats = self.roi_half_proj(roi_feats)                 # (B, 29, d/2); undetected rows are zeroed AFTER this
        return pad_regions(roi_feats, class_detected, self.cfg.n_r, self.cfg.zero_undetected_regions)

    def forward(
        self,
        x_msv: torch.Tensor | None = None,
        x_roi: torch.Tensor | None = None,
        gap_feats: Sequence[torch.Tensor] | None = None,
        roi_feats: torch.Tensor | None = None,
        class_detected: torch.Tensor | None = None,
        region_boxes: torch.Tensor | None = None,
        R_v: torch.Tensor | None = None,
        region_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        # MSV branch: M_v = [v_1 .. v_Nm]^T                                                          shape: B×N_m×d
        if gap_feats is None:
            if x_msv is None:
                raise ValueError("provide x_msv or gap_feats")
            gap_feats = self.msv.extract_gap(x_msv)
        M_v = self.msv.project(gap_feats)

        # RoI branch: R_v = [u_1 .. u_Nr]^T                                                          shape: B×N_r×D
        if R_v is None:
            if roi_feats is None:
                if x_roi is None or self.roi is None:
                    raise ValueError("provide x_roi (with encoders loaded), roi_feats, or R_v")
                enc = self.roi(x_roi)
                roi_feats, class_detected, region_boxes = enc["roi_feats"], enc["class_detected"], enc["region_boxes"]
            R_v, region_mask = self.build_R_v(roi_feats, class_detected)

        F_M = self.mlp(M_v) + M_v                                     # Eq. (1): F_M = MLP(M_v) + M_v           shape: B×N_m×d
        F_R = self.fc_r(R_v)                                          # Eq. (2): F_R = R_v W_r + b_r            shape: B×N_r×d  (zero rows of R_v become b_r)

        ifa = self.ifa(F_M, F_R)                                      # Eq. (17)-(22)
        F_MR = ifa["F_MR"]

        V_M = F_M.mean(dim=1)                                         # Eq. (29): V_M  = (1/N_m) Σ_i F_M[i]             shape: B×d
        V_MR = F_MR.mean(dim=1)                                       # Eq. (29): V_MR = (1/(N_m+N_r)) Σ_i F_MR[i]      shape: B×d
        V_R = F_R.mean(dim=1)                                         # Eq. (29)/(23): V_R = E_R = (1/N_r) Σ_i F_R[i]   shape: B×d  (N_r = 36 in the denominator)

        return {
            "M_v": M_v, "F_M": F_M, "R_v": R_v, "F_R": F_R,
            "F_M_prime": ifa["F_M_prime"], "F_R_prime": ifa["F_R_prime"],
            "S_MR": ifa["S_MR"], "S_MR_logits": ifa["S_MR_logits"],
            "F_RplusM": ifa["F_RplusM"], "F_MplusR": ifa["F_MplusR"], "F_MR": F_MR,
            "V_M": V_M, "V_MR": V_MR, "V_R": V_R,
            "region_mask": region_mask, "region_boxes": region_boxes, "class_detected": class_detected,
        }

    # ----- bookkeeping -----
    def trainable_parameter_counts(self) -> dict[str, int]:
        counts = {}
        for name, module in self.named_children():
            children = module.named_children() if name == "msv" else [("", module)]
            for sub, m in children:
                n = sum(p.numel() for p in m.parameters() if p.requires_grad)
                if n:
                    counts[f"{name}.{sub}" if sub else name] = n
        return counts

    def frozen_parameter_counts(self) -> dict[str, int]:
        return {
            name: sum(p.numel() for p in m.parameters() if not p.requires_grad)
            for name, m in (("msv.xrv_model", self.msv.xrv_model), ("roi.detector", getattr(self.roi, "detector", None)))
            if m is not None
        }
