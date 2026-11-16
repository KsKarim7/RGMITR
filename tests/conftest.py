from __future__ import annotations

import pandas as pd
import pytest
import torch

from dove_cxr.config import Paths, VisualConfig
from dove_cxr.models.visual_unit import VisualUnit

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="session")
def device() -> str:
    return DEVICE


@pytest.fixture(scope="session")
def paths() -> Paths:
    return Paths()


@pytest.fixture()
def light_unit() -> VisualUnit:
    """Trainable part only (no frozen encoders); fed with precomputed features. CPU."""
    torch.manual_seed(0)
    return VisualUnit(VisualConfig(), load_encoders=False)


@pytest.fixture(scope="session")
def full_unit(paths) -> VisualUnit:
    """The real thing: xrv ResNet-50 + RGRG detector loaded from the checkpoint."""
    if not paths.rgrg_ckpt.exists():
        pytest.skip(f"RGRG checkpoint not found: {paths.rgrg_ckpt}")
    torch.manual_seed(0)
    return VisualUnit(VisualConfig(), load_encoders=True).to(DEVICE)


@pytest.fixture(scope="session")
def index(paths) -> pd.DataFrame:
    if not paths.index.exists():
        pytest.skip("data/index.parquet missing; run `uv run python -m dove_cxr.data.build_index`")
    return pd.read_parquet(paths.index)


def random_features(cfg: VisualConfig, batch: int, seed: int = 0, dtype=torch.float32):
    """Random stand-ins for the frozen encoders' outputs: 4 GAP vectors, 29 region vectors, detection flags."""
    g = torch.Generator().manual_seed(seed)
    gap_feats = [torch.randn(batch, c, generator=g, dtype=dtype) for c in cfg.stage_channels]
    roi_feats = torch.randn(batch, cfg.n_rgrg, cfg.d_roi, generator=g, dtype=dtype)
    class_detected = torch.rand(batch, cfg.n_rgrg, generator=g) > 0.25
    class_detected[:, 0] = True
    class_detected[:, 1] = False        # guarantee both kinds of row in every sample
    return gap_feats, roi_feats, class_detected
