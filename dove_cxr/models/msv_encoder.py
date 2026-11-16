"""MSV (multiscale visual) encoder, paper Sec. III-A(1).

Paper: ResNet-50 pretrained on AID, features from layer1..layer4, N_m = 4, backbone frozen.
Here:  torchxrayvision ResNet-50 (`resnet50-res512-all`), frozen. One vector per stage:
       v_l = Linear_l(GAP(f_l))   [PAPER-UNSPECIFIED: GAP + per-stage Linear(c_l -> d)]
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torchxrayvision as xrv


class MSVEncoder(nn.Module):
    def __init__(
        self,
        d: int = 512,
        stage_channels: Sequence[int] = (256, 512, 1024, 2048),
        weights: str = "resnet50-res512-all",
        load_backbone: bool = True,
    ):
        super().__init__()
        self.d = d
        self.stage_channels = tuple(stage_channels)
        # Frozen torchxrayvision model. `load_backbone=False` gives the trainable projections only (cached-feature training).
        self.xrv_model = xrv.models.ResNet(weights=weights) if load_backbone else None
        if self.xrv_model is not None:
            self.xrv_model.requires_grad_(False)
            self.xrv_model.eval()
        # Trainable: Linear_l, one per stage.
        self.proj = nn.ModuleList([nn.Linear(c, d) for c in self.stage_channels])

    @property
    def backbone(self) -> nn.Module:
        """The inner torchvision ResNet."""
        if self.xrv_model is None:
            raise RuntimeError("MSVEncoder was built with load_backbone=False; pass gap_feats instead of images")
        return self.xrv_model.model

    def train(self, mode: bool = True) -> "MSVEncoder":
        super().train(mode)
        if self.xrv_model is not None:      # frozen: BatchNorm running stats must never update
            self.xrv_model.eval()
        return self

    @torch.no_grad()
    def extract_gap(self, x_msv: torch.Tensor) -> list[torch.Tensor]:
        """x_msv (B, 1, 512, 512) in [-1024, 1024] -> [GAP(f_1), ..., GAP(f_4)], shapes (B, c_l). Frozen, no gradients."""
        if x_msv.dim() != 4 or x_msv.shape[1] != 1:
            raise ValueError(f"x_msv must be (B, 1, H, W), got {tuple(x_msv.shape)}")
        net = self.backbone
        # The stages are called directly; the xrv model's own forward returns pathology logits.
        h = net.maxpool(net.relu(net.bn1(net.conv1(x_msv))))           # stem
        gap_feats = []
        for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
            h = stage(h)                                               # f_l: (B, c_l, H_l, W_l)
            gap_feats.append(h.mean(dim=(2, 3)))                       # GAP(f_l): (B, c_l)
        return gap_feats

    def project(self, gap_feats: Sequence[torch.Tensor]) -> torch.Tensor:
        """[GAP(f_l)] -> M_v = [v_1 .. v_Nm]^T, shape (B, N_m, d). Gradients flow into Linear_l only."""
        if len(gap_feats) != len(self.proj):
            raise ValueError(f"expected {len(self.proj)} stage vectors, got {len(gap_feats)}")
        v = [lin(g) for lin, g in zip(self.proj, gap_feats)]           # v_l = Linear_l(GAP(f_l)): (B, d)
        return torch.stack(v, dim=1)                                   # M_v: (B, N_m, d)

    def forward(self, x_msv: torch.Tensor | None = None, gap_feats: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
        if gap_feats is None:
            gap_feats = self.extract_gap(x_msv)
        return self.project(gap_feats)

    @torch.no_grad()
    def classify(self, x_msv: torch.Tensor) -> torch.Tensor:
        """Pathology scores from the xrv classifier head (sanity checks only). Shape (B, 18)."""
        if self.xrv_model is None:
            raise RuntimeError("MSVEncoder was built with load_backbone=False")
        return self.xrv_model(x_msv)
