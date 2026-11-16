"""Configuration for the DOVE-CXR image unit (Phase 1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# RGRG's fixed anatomical order (rgrg-main/src/dataset/constants.py, ANATOMICAL_REGIONS, indices 0..28).
ANATOMICAL_REGIONS: tuple[str, ...] = (
    "right lung", "right upper lung zone", "right mid lung zone", "right lower lung zone",
    "right hilar structures", "right apical zone", "right costophrenic angle", "right hemidiaphragm",
    "left lung", "left upper lung zone", "left mid lung zone", "left lower lung zone",
    "left hilar structures", "left apical zone", "left costophrenic angle", "left hemidiaphragm",
    "trachea", "spine", "right clavicle", "left clavicle", "aortic arch", "mediastinum",
    "upper mediastinum", "svc", "cardiac silhouette", "cavoatrial junction", "right atrium",
    "carina", "abdomen",
)


@dataclass
class Paths:
    project_root: Path = PROJECT_ROOT
    archive: Path = PROJECT_ROOT / "archive"
    image_root: Path = PROJECT_ROOT / "archive" / "official_data_iccv_final"  # index image_path is relative to this
    rgrg_root: Path = PROJECT_ROOT / "rgrg-main"
    rgrg_ckpt: Path = PROJECT_ROOT / "rgrg_full_model.pt"
    usable_pairs: Path = PROJECT_ROOT / "data" / "usable_pairs.parquet"   # split-agnostic image-report pairs
    usable_pairs_stats: Path = PROJECT_ROOT / "data" / "usable_pairs_stats.json"
    splits_dir: Path = PROJECT_ROOT / "data" / "splits"
    index: Path = PROJECT_ROOT / "data" / "index.parquet"
    index_sample: Path = PROJECT_ROOT / "data" / "index_sample.csv"
    index_stats: Path = PROJECT_ROOT / "data" / "index_stats.json"
    outputs: Path = PROJECT_ROOT / "outputs"


@dataclass
class DataConfig:
    """Which split the index is built with. The split is a file, so it can be replaced without touching the pairs.

    To switch to Chest ImaGenome: see "Splits" in docs/design_decisions.md.
    """
    split_source: str = "provisional"                                              # "provisional" | "imagenome"
    split_file: Path = PROJECT_ROOT / "data" / "splits" / "provisional_v1.csv"     # subject_id, split
    imagenome_split_dir: Path | None = None                                        # dir with train.csv, valid.csv, test.csv
    seed: int = 42
    test_fraction: float = 0.02      # provisional only: share of train patients held out as test
    eval_study_cap: int = 5          # validate/test: studies per patient with eval_keep == True

    def __post_init__(self):
        if self.split_source not in ("provisional", "imagenome"):
            raise ValueError(f"split_source must be 'provisional' or 'imagenome', got {self.split_source!r}")


@dataclass
class VisualConfig:
    d: int = 512                      # embedding size (paper Sec. IV-B)
    n_m: int = 4                      # N_m: multiscale vectors, layer1..layer4
    n_r: int = 36                     # N_r: regional vectors (paper value)
    n_rgrg: int = 29                  # regions RGRG actually emits; rows 29..35 are zero padding
    d_roi: int = 1024                 # native RGRG region-feature dim
    stage_channels: tuple[int, ...] = (256, 512, 1024, 2048)
    image_size: int = 512
    xrv_weights: str = "resnet50-res512-all"
    roi_half_d_proj: bool = False     # True: trainable Linear(D_roi, d/2) so R_v has d/2 columns as in the paper
    zero_undetected_regions: bool = True  # D1: rows of undetected RGRG regions are zeroed like the padding rows
    paths: Paths = field(default_factory=Paths)

    @property
    def r_v_dim(self) -> int:
        return self.d // 2 if self.roi_half_d_proj else self.d_roi
