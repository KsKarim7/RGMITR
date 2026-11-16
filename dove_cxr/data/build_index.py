"""Build data/index.parquet from (usable pairs) + (split file). Spec §2.1 and §9 D2-D4.

    usable pairs  data/usable_pairs.parquet   one frontal image per study with its report; knows nothing about splits
    split file    data/splits/<name>.csv      subject_id, split (see dove_cxr/data/splits.py)
    index         data/index.parquet          every usable pair + `split` + `eval_keep`

Run:
    uv run python -m dove_cxr.data.splits            # once, to create the split file named in DataConfig
    uv run python -m dove_cxr.data.build_index       # add --rebuild-pairs after the archive changes

The report text comes from the ORIGINAL `text` column only. `text_augment` (machine paraphrase) is never read.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from dove_cxr.config import DataConfig, Paths
from dove_cxr.data.splits import SPLITS, apply_eval_cap, load_split, split_counts, validate_split, warn_if_provisional

REPORT_RE = re.compile(r"^Findings:(.*?)Impression:(.*)$", re.S)
CSV_COLUMNS = ["subject_id", "image", "AP", "PA", "text"]   # deliberately excludes text_augment
OFFICIAL_SPLITS = ("train", "validate")                     # the two CSVs in the archive
PAIR_COLUMNS = [
    "image_path", "subject_id", "study_id", "dicom_id", "view_position", "official_split",
    "findings", "impression", "has_findings", "has_impression", "report_key", "img_h", "img_w",
]
INDEX_COLUMNS = [
    "image_path", "subject_id", "study_id", "dicom_id", "view_position", "split", "eval_keep",
    "findings", "impression", "has_findings", "has_impression", "report_key", "img_h", "img_w",
]


# --------------------------------------------------------------------------------------------- usable pairs
def scan_disk(image_root) -> dict[str, dict[str, set[str]]]:
    """{patient_folder: {study_folder: {jpg filenames}}} for everything under image_root/files."""
    disk: dict[str, dict[str, set[str]]] = {}
    files_root = os.path.join(image_root, "files")
    for group in sorted(os.listdir(files_root)):
        for patient in os.scandir(os.path.join(files_root, group)):
            if not patient.is_dir():
                continue
            studies = {}
            for study in os.scandir(patient.path):
                if study.is_dir():
                    studies[study.name] = {f for f in os.listdir(study.path) if f.endswith(".jpg")}
            disk[patient.name] = studies
    return disk


def parse_report(text: str) -> tuple[str, str] | None:
    m = REPORT_RE.match(text)
    if m is None:
        return None
    return " ".join(m.group(1).split()), " ".join(m.group(2).split())


def collect_pairs(csv_path, source: str, disk, stats: collections.Counter) -> list[dict]:
    df = pd.read_csv(csv_path, usecols=CSV_COLUMNS)
    rows = []
    for r in df.itertuples(index=False):
        images, ap, pa, texts = (ast.literal_eval(x) for x in (r.image, r.AP, r.PA, r.text))
        by_study: dict[str, list[str]] = collections.defaultdict(list)
        for p in images:
            by_study[p.split("/")[3]].append(p)
        studies = sorted(by_study)                      # text[k] <-> k-th study in ascending study_id (data_report §1.4)
        stats[f"{source}/patients_in_csv"] += 1
        stats[f"{source}/studies_in_csv"] += len(studies)

        # D4 alignment guard: #text entries == #studies in the CSV == #study folders on disk (same study ids).
        disk_studies = disk.get(f"p{r.subject_id}")
        if disk_studies is None:
            stats[f"{source}/guard_excluded_patients_absent_from_disk"] += 1
            stats[f"{source}/guard_excluded_pairs_absent_from_disk"] += len(studies)
            continue
        if not (len(texts) == len(studies) == len(disk_studies) and set(studies) == set(disk_studies)):
            stats[f"{source}/guard_excluded_patients_count_mismatch"] += 1
            stats[f"{source}/guard_excluded_pairs_count_mismatch"] += len(studies)
            continue
        stats[f"{source}/patients_passing_guard"] += 1
        stats[f"{source}/studies_passing_guard"] += len(studies)

        view = {p: "PA" for p in pa} | {p: "AP" for p in ap}
        for k, study in enumerate(studies):
            on_disk = disk_studies[study]
            frontal = [p for p in by_study[study] if p in view and p.rsplit("/", 1)[1] in on_disk]
            if not frontal:
                stats[f"{source}/dropped_no_frontal_image"] += 1
                continue
            stats[f"{source}/studies_with_multiple_frontals"] += len(frontal) > 1
            # deterministic pick: prefer PA, then the first dicom_id in sorted order
            chosen = min(frontal, key=lambda p: (view[p] != "PA", p.rsplit("/", 1)[1]))
            parsed = parse_report(texts[k])
            if parsed is None:
                stats[f"{source}/dropped_unparseable_report"] += 1
                continue
            findings, impression = parsed
            if not findings and not impression:          # D3
                stats[f"{source}/dropped_empty_report"] += 1
                continue
            study_id = int(study[1:])
            rows.append({
                "image_path": chosen, "subject_id": int(r.subject_id), "study_id": study_id,
                "dicom_id": chosen.rsplit("/", 1)[1][:-4], "view_position": view[chosen], "official_split": source,
                "findings": findings, "impression": impression,
                "has_findings": bool(findings), "has_impression": bool(impression),
                "report_key": f"{int(r.subject_id)}:{study_id}",
            })
    stats[f"{source}/usable_pairs"] = len(rows)
    return rows


def add_image_sizes(pairs: pd.DataFrame, image_root) -> pd.DataFrame:
    def size(rel):
        with Image.open(os.path.join(image_root, rel)) as im:
            return im.size  # (W, H)

    with ThreadPoolExecutor(16) as ex:
        sizes = list(ex.map(size, pairs.image_path, chunksize=2000))
    pairs["img_w"] = np.array([s[0] for s in sizes], dtype=np.int32)
    pairs["img_h"] = np.array([s[1] for s in sizes], dtype=np.int32)
    return pairs


def build_usable_pairs(paths: Paths) -> tuple[pd.DataFrame, dict]:
    """Scan the archive and write data/usable_pairs.parquet. Split-agnostic: `official_split` only records the source CSV."""
    stats: collections.Counter = collections.Counter()
    disk = scan_disk(paths.image_root)
    rows = []
    for source in OFFICIAL_SPLITS:
        rows += collect_pairs(paths.archive / f"mimic_cxr_aug_{source}.csv", source, disk, stats)
    pairs = add_image_sizes(pd.DataFrame(rows), paths.image_root)[PAIR_COLUMNS]
    pairs = pairs.sort_values(["subject_id", "study_id"]).reset_index(drop=True)
    assert pairs.report_key.is_unique and pairs.dicom_id.is_unique
    assert (pairs.has_findings | pairs.has_impression).all()
    counters = dict(sorted(stats.items()))
    paths.usable_pairs.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(paths.usable_pairs, index=False)
    paths.usable_pairs_stats.write_text(json.dumps(counters, indent=2))
    return pairs, counters


def load_or_build_usable_pairs(paths: Paths, rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not paths.usable_pairs.is_file():
        return build_usable_pairs(paths)[0]
    return pd.read_parquet(paths.usable_pairs)


def all_dicom_to_subject(paths: Paths, pairs: pd.DataFrame) -> pd.Series:
    """dicom_id -> subject_id for EVERY image (all views) of the patients in `pairs`, from the archive CSVs.

    Used to map an image-level split file to patients even when it lists an image we did not pick for the index.
    """
    ours = set(pairs.subject_id.unique())
    mapping: dict[str, int] = {}
    for source in OFFICIAL_SPLITS:
        df = pd.read_csv(paths.archive / f"mimic_cxr_aug_{source}.csv", usecols=["subject_id", "image"])
        for r in df[df.subject_id.isin(ours)].itertuples(index=False):
            for p in ast.literal_eval(r.image):
                mapping[p.rsplit("/", 1)[1][:-4]] = int(r.subject_id)
    return pd.Series(mapping, name="subject_id")


# --------------------------------------------------------------------------------------------- index
def make_index(pairs: pd.DataFrame, split_df: pd.DataFrame, cap: int = 5, seed: int = 42) -> pd.DataFrame:
    """(usable pairs) + (split assignment) -> index with `split` and `eval_keep`. Keeps every usable pair."""
    validate_split(split_df, pairs)
    index = pairs.merge(split_df, on="subject_id", how="left", validate="many_to_one")
    assert index.split.notna().all()
    index = apply_eval_cap(index, cap=cap, seed=seed)[INDEX_COLUMNS]

    # invariants
    assert len(index) == len(pairs) and index.report_key.is_unique
    assert index.loc[index.split == "train", "eval_keep"].all()
    patients = {s: set(index.loc[index.split == s, "subject_id"]) for s in SPLITS}
    assert not (patients["train"] & patients["validate"]) and not (patients["train"] & patients["test"]) and not (patients["validate"] & patients["test"])
    kept = index[index.eval_keep & (index.split != "train")]
    assert kept.empty or kept.groupby("subject_id").size().max() <= cap
    return index


def build_index(paths: Paths | None = None, data_cfg: DataConfig | None = None, rebuild_pairs: bool = False) -> tuple[pd.DataFrame, dict]:
    paths, data_cfg = paths or Paths(), data_cfg or DataConfig()
    pairs = load_or_build_usable_pairs(paths, rebuild=rebuild_pairs)
    split_df, split_meta = load_split(data_cfg.split_file, expected_source=data_cfg.split_source)
    index = make_index(pairs, split_df, cap=data_cfg.eval_study_cap, seed=data_cfg.seed)

    final = split_counts(index)
    for s in SPLITS:
        g = index[index.split == s]
        final[s] |= {
            "PA": int((g.view_position == "PA").sum()), "AP": int((g.view_position == "AP").sum()),
            "findings_only": int((g.has_findings & ~g.has_impression).sum()),
            "impression_only": int((~g.has_findings & g.has_impression).sum()),
            "both_sections": int((g.has_findings & g.has_impression).sum()),
            "not_512x512": int(((g.img_h != 512) | (g.img_w != 512)).sum()),
        }
    summary = {
        "split_source": data_cfg.split_source, "split_file": str(data_cfg.split_file),
        "split_name": split_meta.get("name"), "split_created": split_meta.get("created"),
        "split_warning": split_meta.get("warning"),
        "seed": data_cfg.seed, "eval_study_cap": data_cfg.eval_study_cap,
        "usable_pairs": int(len(pairs)),
        "final": final,
        "usable_pair_counters": json.loads(paths.usable_pairs_stats.read_text()) if paths.usable_pairs_stats.is_file() else {},
    }
    paths.index.parent.mkdir(parents=True, exist_ok=True)
    index.to_parquet(paths.index, index=False)
    index.sample(n=50, random_state=data_cfg.seed).sort_values(["split", "subject_id", "study_id"]).to_csv(paths.index_sample, index=False)
    paths.index_stats.write_text(json.dumps(summary, indent=2))
    return index, summary


if __name__ == "__main__":
    defaults = DataConfig()
    ap = argparse.ArgumentParser(description="Build data/index.parquet from the usable pairs and a split file.")
    ap.add_argument("--split-source", choices=["provisional", "imagenome"], default=defaults.split_source)
    ap.add_argument("--split-file", default=str(defaults.split_file))
    ap.add_argument("--rebuild-pairs", action="store_true", help="rescan the archive instead of using data/usable_pairs.parquet")
    args = ap.parse_args()
    from pathlib import Path

    cfg = DataConfig(split_source=args.split_source, split_file=Path(args.split_file))
    _, summary = build_index(data_cfg=cfg, rebuild_pairs=args.rebuild_pairs)
    print(json.dumps({k: v for k, v in summary.items() if k != "usable_pair_counters"}, indent=2))
    warn_if_provisional(cfg.split_source)
