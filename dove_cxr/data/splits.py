"""Train/validate/test split as a replaceable artifact.

A split is a CSV with one row per patient (`subject_id`, `split`) plus a JSON sidecar that records how it was made.
The index is built from (usable pairs) + (split file), so swapping the split never touches the pairs.

Sources
-------
"provisional"  validate = official MIMIC-CXR validate patients; test = 2% of the train patients that have at least
               one usable pair (seed 42); train = the rest. PROVISIONAL: the test patients may overlap the data the
               RGRG detector was trained on (docs/data_report.md §7.2).
"imagenome"    train/validate/test taken from Chest ImaGenome's split CSVs (the split RGRG was trained with), so the
               test patients are ones RGRG never saw.

Make a split file:
    uv run python -m dove_cxr.data.splits --source provisional --name provisional_v1
    uv run python -m dove_cxr.data.splits --source imagenome --imagenome-dir <dir> --name imagenome_v1
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

SPLITS = ("train", "validate", "test")
SEED = 42
TEST_FRACTION = 0.02
EVAL_STUDY_CAP = 5
PROVISIONAL_WARNING = "PROVISIONAL SPLIT: test patients may overlap RGRG detector training data; scores may be optimistic."
# Chest ImaGenome file name -> our split name. These three file names are the ones RGRG reads
# (rgrg-main/src/dataset/create_dataset.py: silver_dataset/splits/{train,valid,test}.csv).
IMAGENOME_FILES = {"train.csv": "train", "valid.csv": "validate", "test.csv": "test"}


# --------------------------------------------------------------------------------------------- assignment
def assign_splits(pairs_df: pd.DataFrame, source: str, **kwargs) -> pd.DataFrame:
    """Assign every patient in `pairs_df` to exactly one split.

    Returns DataFrame[subject_id, split], one row per patient, sorted by subject_id.
    `.attrs["report"]` holds a dict describing what happened (counts, parameters, source files).
    """
    if source == "provisional":
        out = _assign_provisional(pairs_df, **kwargs)
    elif source == "imagenome":
        out = _assign_imagenome(pairs_df, **kwargs)
    else:
        raise ValueError(f"unknown split source {source!r}; expected 'provisional' or 'imagenome'")
    report = out.attrs.get("report", {})
    out = out.astype({"subject_id": "int64", "split": str})      # same dtypes as a split file read back from disk
    out.attrs["report"] = report
    validate_split(out, pairs_df)
    return out


def _assign_provisional(pairs_df: pd.DataFrame, seed: int = SEED, test_fraction: float = TEST_FRACTION) -> pd.DataFrame:
    if "official_split" not in pairs_df.columns:
        raise ValueError("source='provisional' needs an 'official_split' column (train / validate) in pairs_df")
    official = pairs_df.groupby("subject_id").official_split.agg(lambda s: sorted(set(s)))
    mixed = official[official.str.len() > 1]
    if len(mixed):
        raise ValueError(f"{len(mixed)} patients are in more than one official split, e.g. {mixed.index[:5].tolist()}")
    official = official.str[0]
    unknown = sorted(set(official) - {"train", "validate"})
    if unknown:
        raise ValueError(f"unexpected official_split values: {unknown}")

    train_patients = np.sort(official.index[official == "train"].to_numpy())     # patients with >= 1 usable pair
    n_test = round(test_fraction * len(train_patients))
    test_patients = np.random.default_rng(seed).choice(train_patients, size=n_test, replace=False)

    split = official.copy()
    split[split.index.isin(test_patients)] = "test"
    out = split.rename("split").rename_axis("subject_id").reset_index().sort_values("subject_id").reset_index(drop=True)
    out.attrs["report"] = {
        "source": "provisional",
        "method": (
            "validate = official MIMIC-CXR validate patients; test = round(test_fraction * N) of the N official-train "
            "patients that have >= 1 usable pair, drawn without replacement by numpy.random.default_rng(seed).choice "
            "over the ascending subject_id array; train = the remaining official-train patients"
        ),
        "seed": seed, "test_fraction": test_fraction,
        "official_train_patients_with_usable_pairs": int(len(train_patients)),
        "test_patients_drawn": int(n_test),
        "provisional": True, "warning": PROVISIONAL_WARNING,
    }
    return out


def _read_imagenome_csv(path: Path, subject_col: str, dicom_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    has_subject, has_dicom = subject_col in df.columns, dicom_col in df.columns
    if not has_subject and not has_dicom:
        raise ValueError(
            f"{path}: found neither a '{subject_col}' nor a '{dicom_col}' column, so its rows cannot be mapped to patients. "
            f"Columns in the file: {list(df.columns)}. Column names are not guessed; if the patient or image id is stored "
            f"under another name, pass subject_col=... or dicom_col=... (CLI: --subject-col / --dicom-col)."
        )
    out = pd.DataFrame(index=df.index)
    if has_subject:
        numeric = pd.to_numeric(df[subject_col], errors="coerce")
        if numeric.isna().any():
            bad = df.loc[numeric.isna(), subject_col].head(3).tolist()
            raise ValueError(f"{path}: column '{subject_col}' has values that are not integer patient ids, e.g. {bad}")
        out["subject_id"] = numeric.astype("int64")
    if has_dicom:
        out["dicom_id"] = df[dicom_col].astype(str).str.strip()
    return out


def _assign_imagenome(
    pairs_df: pd.DataFrame,
    split_dir: str | Path | None = None,
    dicom_to_subject: Mapping[str, int] | pd.Series | None = None,
    subject_col: str = "subject_id",
    dicom_col: str = "dicom_id",
) -> pd.DataFrame:
    """Assign splits from a directory holding Chest ImaGenome's train.csv / valid.csv / test.csv.

    Each file must have a `subject_id` or a `dicom_id` column (or both). `subject_id` is used when present;
    otherwise rows are mapped through `dicom_to_subject` (default: the dicom_id -> subject_id pairs in pairs_df).
    Usable patients that appear in none of the three files go to train.
    """
    if split_dir is None:
        raise ValueError("source='imagenome' needs split_dir=<directory with train.csv, valid.csv, test.csv>")
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Chest ImaGenome split directory not found: {split_dir}")
    missing = [f for f in IMAGENOME_FILES if not (split_dir / f).is_file()]
    if missing:
        present = sorted(p.name for p in split_dir.iterdir())
        raise FileNotFoundError(f"{split_dir}: missing {missing}. Expected {list(IMAGENOME_FILES)}; the directory contains {present}.")
    if dicom_to_subject is None:
        dicom_to_subject = pairs_df.set_index("dicom_id").subject_id
    dicom_to_subject = pd.Series(dicom_to_subject)

    members: dict[str, set[int]] = {}
    files_report = {}
    for fname, split in IMAGENOME_FILES.items():
        path = split_dir / fname
        rows = _read_imagenome_csv(path, subject_col, dicom_col)
        info = {"path": str(path), "sha256": _sha256(path), "rows": int(len(rows)), "mapped_by": None, "rows_not_mapped": 0}
        if "dicom_id" in rows:
            via_dicom = rows.dicom_id.map(dicom_to_subject)
        if "subject_id" in rows:
            info["mapped_by"] = subject_col
            subjects = rows.subject_id
            if "dicom_id" in rows:                       # both columns: they must agree wherever we know the image
                known = via_dicom.notna()
                clash = known & (via_dicom != subjects)
                if clash.any():
                    ex = rows[clash].head(3).to_dict("records")
                    raise ValueError(f"{path}: {int(clash.sum())} rows whose '{dicom_col}' belongs to a different patient than their '{subject_col}', e.g. {ex}")
        else:
            info["mapped_by"] = dicom_col
            info["rows_not_mapped"] = int(via_dicom.isna().sum())     # images of patients we do not have
            subjects = via_dicom.dropna().astype("int64")
        members[split] = set(subjects.tolist())
        info["patients"] = len(members[split])
        files_report[fname] = info

    # A patient in more than one ImaGenome split would leak across our splits: stop.
    seen: dict[int, list[str]] = {}
    for split in SPLITS:
        for s in members[split]:
            seen.setdefault(s, []).append(split)
    conflicts = {s: v for s, v in seen.items() if len(v) > 1}
    if conflicts:
        ex = {k: conflicts[k] for k in sorted(conflicts)[:10]}
        raise ValueError(f"{len(conflicts)} patients would land in more than one split (first 10: {ex}). No split was written.")

    assignment = {s: split for split in SPLITS for s in members[split]}
    ours = np.sort(pairs_df.subject_id.unique())
    split = pd.Series([assignment.get(int(s), "train") for s in ours], index=ours)
    absent = int(sum(int(s) not in assignment for s in ours))
    out = pd.DataFrame({"subject_id": ours, "split": split.to_numpy()})
    out.attrs["report"] = {
        "source": "imagenome",
        "method": (
            "train/validate/test taken from Chest ImaGenome's train.csv/valid.csv/test.csv at patient level; "
            "usable patients absent from all three files are assigned to train"
        ),
        "split_dir": str(split_dir), "files": files_report,
        "our_patients": int(len(ours)),
        "our_patients_absent_from_imagenome_assigned_to_train": absent,
        "imagenome_patients_not_among_ours": int(len(set(assignment) - set(ours.tolist()))),
        "provisional": False,
    }
    return out


def validate_split(split_df: pd.DataFrame, pairs_df: pd.DataFrame | None = None) -> None:
    """One row per patient (=> patient-level disjointness), known split names, and full coverage of the pairs."""
    if list(split_df.columns) != ["subject_id", "split"]:
        raise ValueError(f"split file must have exactly the columns ['subject_id', 'split'], got {list(split_df.columns)}")
    dup = split_df.subject_id[split_df.subject_id.duplicated()]
    if len(dup):
        raise ValueError(f"{dup.nunique()} patients appear in more than one row / split, e.g. {dup.unique()[:10].tolist()}")
    bad = sorted(set(split_df.split) - set(SPLITS))
    if bad:
        raise ValueError(f"unknown split names {bad}; expected {list(SPLITS)}")
    if pairs_df is not None:
        uncovered = set(pairs_df.subject_id.unique()) - set(split_df.subject_id)
        if uncovered:
            raise ValueError(f"{len(uncovered)} patients with usable pairs are not in the split, e.g. {sorted(uncovered)[:10]}")


# --------------------------------------------------------------------------------------------- evaluation cap
def apply_eval_cap(index: pd.DataFrame, cap: int = EVAL_STUDY_CAP, seed: int = SEED) -> pd.DataFrame:
    """Add `eval_keep`: validate and test keep at most `cap` studies per patient (seeded sample). Always True for train.

    Rows are sorted by (subject_id, study_id) first; one generator is consumed over validate, then test,
    patient by patient in ascending subject_id. No rows are removed.
    """
    index = index.sort_values(["subject_id", "study_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    keep = np.ones(len(index), dtype=bool)
    for split in ("validate", "test"):
        sub = index[index.split == split]
        rows_all = sub.index.to_numpy()
        for _, idx in sub.groupby("subject_id").indices.items():
            if len(idx) > cap:
                rows = rows_all[idx]
                keep[rng.choice(rows, size=len(rows) - cap, replace=False)] = False
    index["eval_keep"] = keep
    return index


def split_counts(index: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per-split patients, pairs, and pairs kept for evaluation. `index` needs split, subject_id, eval_keep."""
    out = {}
    for s in SPLITS:
        g = index[index.split == s]
        out[s] = {
            "patients": int(g.subject_id.nunique()), "pairs": int(len(g)),
            "pairs_eval_keep": int(g.eval_keep.sum()),
            "patients_capped": int((~g.eval_keep).groupby(g.subject_id).any().sum()),
        }
    return out


# --------------------------------------------------------------------------------------------- files
def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_split(split_df: pd.DataFrame, csv_path: str | Path, pairs_df: pd.DataFrame, source_files: list[str | Path] = ()) -> dict:
    """Write <name>.csv (subject_id, split) and <name>.json (method, seed, source files, counts, creation date)."""
    csv_path = Path(csv_path)
    validate_split(split_df, pairs_df)
    capped = apply_eval_cap(pairs_df.merge(split_df, on="subject_id", how="left", validate="many_to_one"))
    meta = {
        "name": csv_path.stem,
        "created": dt.date.today().isoformat(),
        **split_df.attrs.get("report", {}),
        "eval_study_cap": EVAL_STUDY_CAP, "eval_cap_seed": SEED,
        "counts": split_counts(capped),
        "source_files": [{"path": str(p), "sha256": _sha256(p)} for p in source_files],
        "usable_pair_definition": (
            "one frontal (PA preferred, else AP) image per study, on disk, patient passes the alignment guard, "
            "report has findings or impression; see dove_cxr/data/build_index.py"
        ),
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    split_df[["subject_id", "split"]].to_csv(csv_path, index=False)
    csv_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


def load_split(csv_path: str | Path, expected_source: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Read a split file and its sidecar. Fails if the file is missing or was made by a different source than expected."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"split file not found: {csv_path}. Create it with "
            f"`uv run python -m dove_cxr.data.splits --source <provisional|imagenome> --name {csv_path.stem}`."
        )
    split_df = pd.read_csv(csv_path, dtype={"subject_id": "int64", "split": str})
    validate_split(split_df)
    side = csv_path.with_suffix(".json")
    meta = json.loads(side.read_text()) if side.is_file() else {}
    if expected_source is not None and meta.get("source") != expected_source:
        raise ValueError(
            f"config says split_source={expected_source!r}, but {csv_path.name} was made with source={meta.get('source')!r}. "
            f"Set split_source and split_file consistently."
        )
    return split_df, meta


# --------------------------------------------------------------------------------------------- evaluation helper
def provisional_split_warning(split_source: str) -> str | None:
    """The warning text if the split is provisional, else None."""
    return PROVISIONAL_WARNING if split_source == "provisional" else None


def warn_if_provisional(split_source: str, stream=None) -> str | None:
    """Call this wherever metrics or evaluation results are printed. Prints the warning for a provisional split."""
    msg = provisional_split_warning(split_source)
    if msg is not None:
        print(f"WARNING: {msg}", file=stream if stream is not None else sys.stderr, flush=True)
    return msg


def annotate_results(results: dict, split_source: str, split_file: str | Path | None = None) -> dict:
    """Call this before saving metrics: records the split used and, for a provisional split, the warning."""
    out = dict(results)
    out["split_source"] = split_source
    if split_file is not None:
        out["split_file"] = str(split_file)
    msg = warn_if_provisional(split_source)
    if msg is not None:
        out["split_warning"] = msg
    return out


# --------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> dict:
    from dove_cxr.config import DataConfig, Paths
    from dove_cxr.data.build_index import all_dicom_to_subject, load_or_build_usable_pairs

    cfg = DataConfig()
    ap = argparse.ArgumentParser(description="Create a split file (subject_id, split) and its JSON sidecar.")
    ap.add_argument("--source", choices=["provisional", "imagenome"], default=cfg.split_source)
    ap.add_argument("--name", default=None, help="output name under data/splits (default: provisional_v1 / imagenome_v1)")
    ap.add_argument("--imagenome-dir", default=cfg.imagenome_split_dir, help="directory with train.csv, valid.csv, test.csv")
    ap.add_argument("--subject-col", default="subject_id")
    ap.add_argument("--dicom-col", default="dicom_id")
    ap.add_argument("--rebuild-pairs", action="store_true", help="recompute data/usable_pairs.parquet from the archive")
    args = ap.parse_args(argv)

    paths = Paths()
    pairs = load_or_build_usable_pairs(paths, rebuild=args.rebuild_pairs)
    csvs = [paths.archive / "mimic_cxr_aug_train.csv", paths.archive / "mimic_cxr_aug_validate.csv"]
    if args.source == "provisional":
        split_df = assign_splits(pairs, "provisional", seed=cfg.seed, test_fraction=cfg.test_fraction)
        sources = csvs
    else:
        split_df = assign_splits(
            pairs, "imagenome", split_dir=args.imagenome_dir, dicom_to_subject=all_dicom_to_subject(paths, pairs),
            subject_col=args.subject_col, dicom_col=args.dicom_col,
        )
        sources = csvs + [Path(args.imagenome_dir) / f for f in IMAGENOME_FILES]
    out = paths.splits_dir / f"{args.name or args.source + '_v1'}.csv"
    meta = save_split(split_df, out, pairs, sources)
    print(json.dumps(meta, indent=2))
    print(f"wrote {out} and {out.with_suffix('.json')}")
    warn_if_provisional(args.source)
    return meta


if __name__ == "__main__":
    main()
