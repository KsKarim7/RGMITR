"""Spec §8 tests 1 (shapes), 2 (equation fidelity), 3 (padding, plus D1 zeroing), 7 (gradient flow)."""
from __future__ import annotations

import pytest
import torch

from dove_cxr.config import VisualConfig
from dove_cxr.models.visual_unit import VisualUnit
from tests.conftest import random_features

B, N_M, N_R, N_RGRG, D = 2, 4, 36, 29, 512


def expected_shapes(batch: int, r_dim: int = 1024) -> dict[str, tuple]:
    return {
        "M_v": (batch, N_M, D), "F_M": (batch, N_M, D),
        "R_v": (batch, N_R, r_dim), "F_R": (batch, N_R, D),
        "F_M_prime": (batch, N_M, D), "F_R_prime": (batch, N_R, D),
        "S_MR": (batch, N_M, N_R), "S_MR_logits": (batch, N_M, N_R),
        "F_RplusM": (batch, N_M, D), "F_MplusR": (batch, N_R, D),
        "F_MR": (batch, N_M + N_R, D),
        "V_M": (batch, D), "V_MR": (batch, D), "V_R": (batch, D),
        "region_mask": (batch, N_R), "region_boxes": (batch, N_RGRG, 4), "class_detected": (batch, N_RGRG),
    }


# ---------------------------------------------------------------- test 1: shapes
def test_1_shapes_from_raw_images(full_unit, device):
    """B = 2 random images through the real frozen encoders."""
    torch.manual_seed(0)
    x_msv = torch.empty(B, 1, 512, 512, device=device).uniform_(-1024, 1024)
    x_roi = torch.randn(B, 1, 512, 512, device=device)
    out = full_unit(x_msv=x_msv, x_roi=x_roi)
    exp = expected_shapes(B)
    assert set(out) == set(exp)
    for k, shape in exp.items():
        assert tuple(out[k].shape) == shape, f"{k}: {tuple(out[k].shape)} != {shape}"
    assert out["region_mask"].dtype == torch.bool and out["class_detected"].dtype == torch.bool


@pytest.mark.parametrize("half", [False, True])
def test_1_shapes_from_precomputed_features(half):
    cfg = VisualConfig(roi_half_d_proj=half)
    unit = VisualUnit(cfg, load_encoders=False)
    gap, roi, det = random_features(cfg, B)
    out = unit(gap_feats=gap, roi_feats=roi, class_detected=det)
    exp = expected_shapes(B, r_dim=256 if half else 1024)
    for k, shape in exp.items():
        if k == "region_boxes":
            assert out[k] is None          # no detector ran, so there are no boxes
            continue
        assert tuple(out[k].shape) == shape, f"{k}: {tuple(out[k].shape)} != {shape}"


# ---------------------------------------------------------------- test 2: equation fidelity
def naive_reference(unit: VisualUnit, gap_feats, roi_feats, class_detected) -> dict[str, torch.Tensor]:
    """Deliberately naive: Python loop over the batch, explicit W @ x + b with the module's own weights,
    explicit torch.sigmoid, explicit row means. Shares no code path with VisualUnit.forward."""
    def lin(layer, x):                      # x: 1-D vector
        return layer.weight @ x + layer.bias

    batch = roi_feats.shape[0]
    keys = ["F_M", "F_R", "S_MR", "F_RplusM", "F_MplusR", "F_MR", "V_M", "V_MR", "V_R"]
    out = {k: [] for k in keys}
    for b in range(batch):
        # M_v: one row per ResNet stage
        M_v = [lin(unit.msv.proj[l], gap_feats[l][b]) for l in range(N_M)]
        # R_v: 29 RGRG rows (undetected ones zeroed, D1) + 7 zero rows
        R_v = []
        for j in range(N_R):
            if j < N_RGRG and bool(class_detected[b, j]):
                R_v.append(roi_feats[b, j])
            else:
                R_v.append(torch.zeros_like(roi_feats[b, 0]))
        # Eq. (1): F_M = MLP(M_v) + M_v, row by row
        F_M = [lin(unit.mlp[2], torch.relu(lin(unit.mlp[0], m))) + m for m in M_v]
        # Eq. (2): F_R = R_v W_r + b_r, row by row
        F_R = [lin(unit.fc_r, u) for u in R_v]
        # Eq. (17), (18)
        Fp_M = [lin(unit.ifa.W_M, f) for f in F_M]
        Fp_R = [lin(unit.ifa.W_R, f) for f in F_R]
        # Eq. (19): S_MR[i, j] = sigmoid(F'_M[i] . F'_R[j])
        S = torch.stack([torch.stack([torch.sigmoid(torch.dot(Fp_M[i], Fp_R[j])) for j in range(N_R)]) for i in range(N_M)])
        # Eq. (20): F_R⊕M[i] = Σ_j S[i, j] F'_R[j] + F'_M[i]
        F_RpM = [sum(S[i, j] * Fp_R[j] for j in range(N_R)) + Fp_M[i] for i in range(N_M)]
        # Eq. (21): F_M⊕R[j] = Σ_i S[i, j] F'_M[i] + F'_R[j]
        F_MpR = [sum(S[i, j] * Fp_M[i] for i in range(N_M)) + Fp_R[j] for j in range(N_R)]
        # Eq. (22): rows of F_R⊕M followed by rows of F_M⊕R, each through W_L
        F_MR = [lin(unit.ifa.W_L, row) for row in F_RpM + F_MpR]
        # Eq. (29): explicit row means
        V_M = sum(F_M) / N_M
        V_MR = sum(F_MR) / (N_M + N_R)
        V_R = sum(F_R) / N_R
        for k, v in zip(keys, [torch.stack(F_M), torch.stack(F_R), S, torch.stack(F_RpM), torch.stack(F_MpR), torch.stack(F_MR), V_M, V_MR, V_R]):
            out[k].append(v)
    return {k: torch.stack(v) for k, v in out.items()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_2_equation_fidelity(light_unit, dtype):
    unit = light_unit.to(dtype)
    gap, roi, det = random_features(unit.cfg, batch=3, seed=1, dtype=dtype)
    with torch.no_grad():
        out = unit(gap_feats=gap, roi_feats=roi, class_detected=det)
        ref = naive_reference(unit, gap, roi, det)
    worst = {}
    for k, r in ref.items():
        worst[k] = float((out[k] - r).abs().max())
        assert torch.allclose(out[k], r, atol=1e-5), f"{k}: max abs diff {worst[k]:.3e}"
    print(f"\n[test 2] {str(dtype).split('.')[-1]} max |module - naive reference|: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))


# ---------------------------------------------------------------- test 3: padding (+ D1)
def test_3_padding_rows(light_unit):
    gap, roi, det = random_features(light_unit.cfg, B)
    out = light_unit(gap_feats=gap, roi_feats=roi, class_detected=det)
    b_r = light_unit.fc_r.bias
    assert torch.equal(out["R_v"][:, N_RGRG:], torch.zeros(B, N_R - N_RGRG, 1024))
    assert torch.equal(out["F_R"][:, N_RGRG:], b_r.expand(B, N_R - N_RGRG, D))
    assert not out["region_mask"][:, N_RGRG:].any()


def test_3_d1_undetected_rows_are_zeroed_like_padding(light_unit):
    gap, roi, det = random_features(light_unit.cfg, B)
    out = light_unit(gap_feats=gap, roi_feats=roi, class_detected=det)
    und = ~det
    assert und.any() and det.any()
    assert (out["R_v"][:, :N_RGRG][und] == 0).all()
    assert torch.equal(out["R_v"][:, :N_RGRG][det], roi[det])                      # detected rows are untouched
    assert torch.equal(out["F_R"][:, :N_RGRG][und], light_unit.fc_r.bias.expand(int(und.sum()), D))
    assert torch.equal(out["region_mask"][:, :N_RGRG], det)                        # region_mask = class_detected padded with False


def test_3_d1_flag_off_keeps_undetected_rows():
    cfg = VisualConfig(zero_undetected_regions=False)
    unit = VisualUnit(cfg, load_encoders=False)
    gap, roi, det = random_features(cfg, B)
    out = unit(gap_feats=gap, roi_feats=roi, class_detected=det)
    assert torch.equal(out["R_v"][:, :N_RGRG], roi)
    assert out["region_mask"][:, :N_RGRG].all() and not out["region_mask"][:, N_RGRG:].any()
    assert torch.equal(out["R_v"][:, N_RGRG:], torch.zeros(B, N_R - N_RGRG, 1024))


def test_3_half_d_projection_keeps_padding_exactly_zero():
    cfg = VisualConfig(roi_half_d_proj=True)
    unit = VisualUnit(cfg, load_encoders=False)
    gap, roi, det = random_features(cfg, B)
    out = unit(gap_feats=gap, roi_feats=roi, class_detected=det)
    assert out["R_v"].shape == (B, N_R, 256)
    assert (out["R_v"][:, N_RGRG:] == 0).all() and (out["R_v"][:, :N_RGRG][~det] == 0).all()
    assert torch.equal(out["F_R"][:, N_RGRG:], unit.fc_r.bias.expand(B, N_R - N_RGRG, D))


def test_precomputed_R_v_matches_raw_feature_path(light_unit):
    """The cache path (ready-made R_v) and the raw-feature path give the same result."""
    gap, roi, det = random_features(light_unit.cfg, B)
    a = light_unit(gap_feats=gap, roi_feats=roi, class_detected=det)
    b = light_unit(gap_feats=gap, R_v=a["R_v"], region_mask=a["region_mask"])
    for k in ("F_M", "F_R", "F_MR", "V_M", "V_MR", "V_R"):
        assert torch.equal(a[k], b[k])


# ---------------------------------------------------------------- test 7: gradient flow
@pytest.mark.parametrize("half", [False, True])
def test_7_gradient_flow_precomputed(half):
    cfg = VisualConfig(roi_half_d_proj=half)
    unit = VisualUnit(cfg, load_encoders=False)
    gap, roi, det = random_features(cfg, B)
    out = unit(gap_feats=gap, roi_feats=roi, class_detected=det)
    (out["V_MR"].sum() + out["V_M"].sum()).backward()
    trainable = [(n, p) for n, p in unit.named_parameters() if p.requires_grad]
    assert trainable
    for n, p in trainable:
        assert p.grad is not None, f"no gradient for {n}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {n}"


def test_7_gradient_flow_from_raw_images(full_unit, device):
    full_unit.train()
    full_unit.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    x_msv = torch.empty(B, 1, 512, 512, device=device).uniform_(-1024, 1024)
    x_roi = torch.randn(B, 1, 512, 512, device=device)
    out = full_unit(x_msv=x_msv, x_roi=x_roi)
    (out["V_MR"].sum() + out["V_M"].sum()).backward()
    for n, p in full_unit.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"no gradient for {n}"
        else:
            assert p.grad is None, f"frozen parameter {n} received a gradient"
    full_unit.zero_grad(set_to_none=True)
