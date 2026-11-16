"""Split artifact: provisional and Chest ImaGenome sources, eval cap, split files, provisional warning."""
from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from dove_cxr.config import DataConfig
from dove_cxr.data.build_index import INDEX_COLUMNS, PAIR_COLUMNS, make_index
from dove_cxr.data.splits import (
    PROVISIONAL_WARNING, SPLITS, annotate_results, apply_eval_cap, assign_splits, load_split,
    provisional_split_warning, save_split, split_counts, validate_split, warn_if_provisional,
)

# Fingerprints of the split in the index as it was BEFORE the split became a file (2% of train patients, seed 42).
# sha256 over the newline-joined, string-sorted ids.
REFERENCE = {
    "train_patients": (42_930, "dde45e48ba53129bffe585991bf4ac68d2ea03c23de265631e5864810b9743db"),
    "validate_patients": (327, "4a24ea4c3344065f26864568da1fe36bf6933e1b0570e7e7f136512609942626"),
    "test_patients": (876, "422cd823891bd5a7ed488a66d41a898ac29e4f4eed3ed5c165c0d7c88fc74cd1"),
    "kept_pairs": (142_902, "1d3bf32b55d158104535b26aaef491ea88c7d7681eaa1c1a4d2daaecc52c31d4"),   # "report_key,split" of capped rows
}
EXPECTED_COUNTS = {   # split: (pairs, pairs with eval_keep)
    "train": (140_253, 140_253), "validate": (1_206, 731), "test": (3_034, 1_918),
}


def _sha(items) -> str:
    return hashlib.sha256("\n".join(sorted(str(x) for x in items)).encode()).hexdigest()


def synthetic_pairs(n_train: int = 50, n_validate: int = 10) -> pd.DataFrame:
    """Tiny stand-in for data/usable_pairs.parquet: patient i has 1 + (i mod 9) studies, one image per study."""
    rows = []
    for i in range(n_train + n_validate):
        subject = 10_000_000 + i
        official = "train" if i < n_train else "validate"
        for k in range(1 + i % 9):
            study = 50_000_000 + i * 100 + k
            dicom = f"d{subject}-{k}"
            rows.append({
                "image_path": f"files/p10/p{subject}/s{study}/{dicom}.jpg", "subject_id": subject, "study_id": study,
                "dicom_id": dicom, "view_position": "PA", "official_split": official,
                "findings": "f", "impression": "", "has_findings": True, "has_impression": False,
                "report_key": f"{subject}:{study}", "img_h": 512, "img_w": 512,
            })
    return pd.DataFrame(rows)[PAIR_COLUMNS]


def assert_patient_disjoint(index: pd.DataFrame) -> None:
    patients = {s: set(index.loc[index.split == s, "subject_id"]) for s in SPLITS}
    assert not (patients["train"] & patients["validate"])
    assert not (patients["train"] & patients["test"])
    assert not (patients["validate"] & patients["test"])
    assert set().union(*patients.values()) == set(index.subject_id)


def write_imagenome_dir(tmp_path, train, valid, test, name="imagenome"):
    """train/valid/test: DataFrames written as train.csv / valid.csv / test.csv."""
    d = tmp_path / name
    d.mkdir()
    for fname, df in (("train.csv", train), ("valid.csv", valid), ("test.csv", test)):
        df.to_csv(d / fname, index=False)
    return d


# ============================================================================================ provisional
def test_provisional_synthetic_is_disjoint_and_follows_the_rule():
    pairs = synthetic_pairs()
    split = assign_splits(pairs, "provisional", seed=42, test_fraction=0.2)
    assert list(split.columns) == ["subject_id", "split"] and split.subject_id.is_unique
    by = split.set_index("subject_id").split
    official = pairs.groupby("subject_id").official_split.first()
    assert set(by[by == "validate"].index) == set(official[official == "validate"].index)      # validate = official validate
    assert (by == "test").sum() == round(0.2 * 50)                                               # 20% of the 50 train patients
    assert set(by[by == "test"].index) <= set(official[official == "train"].index)               # test comes out of train only
    assert_patient_disjoint(make_index(pairs, split))
    again = assign_splits(pairs, "provisional", seed=42, test_fraction=0.2)
    assert split.equals(again)                                                                   # deterministic
    other = assign_splits(pairs, "provisional", seed=7, test_fraction=0.2)
    assert not split.equals(other)                                                               # and seed-dependent
    assert split.attrs["report"]["provisional"] is True


def test_provisional_reproduces_the_pre_refactor_assignment(paths):
    """The same 876 test patients (and train/validate patients) come out as before the split became a file."""
    if not paths.usable_pairs.is_file():
        pytest.skip("data/usable_pairs.parquet missing; run `uv run python -m dove_cxr.data.splits --rebuild-pairs`")
    pairs = pd.read_parquet(paths.usable_pairs)
    split = assign_splits(pairs, "provisional", seed=42, test_fraction=0.02)
    for s in SPLITS:
        ids = split.loc[split.split == s, "subject_id"]
        n, sha = REFERENCE[f"{s}_patients"]
        assert len(ids) == n and _sha(ids) == sha, f"{s} patients changed"
    # and the saved artifact is exactly this assignment
    saved, meta = load_split(DataConfig().split_file, expected_source="provisional")
    assert saved.sort_values("subject_id").reset_index(drop=True).equals(split)
    assert meta["name"] == "provisional_v1" and meta["seed"] == 42 and meta["test_fraction"] == 0.02 and meta["provisional"] is True
    assert {s: (meta["counts"][s]["pairs"], meta["counts"][s]["pairs_eval_keep"]) for s in SPLITS} == EXPECTED_COUNTS
    assert meta["created"] and len(meta["source_files"]) == 2


def test_index_matches_the_pre_refactor_index(index):
    """Index = usable pairs + split file. Counts and the capped rows equal the old index exactly."""
    assert list(index.columns) == INDEX_COLUMNS
    counts = split_counts(index)
    assert {s: (counts[s]["pairs"], counts[s]["pairs_eval_keep"]) for s in SPLITS} == EXPECTED_COUNTS
    kept = index[index.eval_keep]
    n, sha = REFERENCE["kept_pairs"]
    assert len(kept) == n and _sha(kept.report_key + "," + kept.split) == sha
    assert_patient_disjoint(index)


# ============================================================================================ imagenome
def test_imagenome_by_subject_id(tmp_path):
    pairs = synthetic_pairs()
    subjects = np.sort(pairs.subject_id.unique())
    d = write_imagenome_dir(
        tmp_path,
        train=pd.DataFrame({"subject_id": np.r_[subjects[:40], [99_999_999]]}),        # one patient we do not have
        valid=pd.DataFrame({"subject_id": subjects[40:45]}),
        test=pd.DataFrame({"subject_id": np.repeat(subjects[45:52], 2)}),               # image-level file: patients repeat
    )
    split = assign_splits(pairs, "imagenome", split_dir=d)
    by = split.set_index("subject_id").split
    assert (by[subjects[:40]] == "train").all()
    assert (by[subjects[40:45]] == "validate").all()                                    # ImaGenome "valid" -> our "validate"
    assert (by[subjects[45:52]] == "test").all()
    assert (by[subjects[52:]] == "train").all()                                         # absent from ImaGenome -> train
    rep = split.attrs["report"]
    assert rep["our_patients_absent_from_imagenome_assigned_to_train"] == len(subjects) - 52 == 8
    assert rep["imagenome_patients_not_among_ours"] == 1 and rep["provisional"] is False
    assert rep["files"]["valid.csv"]["mapped_by"] == "subject_id"
    assert_patient_disjoint(make_index(pairs, split))


def test_imagenome_by_dicom_id_only(tmp_path):
    pairs = synthetic_pairs()
    first = pairs.groupby("subject_id").dicom_id.first()                                # one image per patient
    subjects = first.index.to_numpy()
    d = write_imagenome_dir(
        tmp_path,
        train=pd.DataFrame({"dicom_id": list(first.iloc[:30]) + ["unknown-image"]}),
        valid=pd.DataFrame({"dicom_id": first.iloc[30:36].to_numpy()}),
        test=pd.DataFrame({"dicom_id": first.iloc[36:44].to_numpy()}),
    )
    split = assign_splits(pairs, "imagenome", split_dir=d)
    by = split.set_index("subject_id").split
    assert (by[subjects[30:36]] == "validate").all() and (by[subjects[36:44]] == "test").all()
    assert (by[subjects[:30]] == "train").all() and (by[subjects[44:]] == "train").all()
    rep = split.attrs["report"]
    assert rep["files"]["train.csv"]["mapped_by"] == "dicom_id" and rep["files"]["train.csv"]["rows_not_mapped"] == 1
    assert rep["our_patients_absent_from_imagenome_assigned_to_train"] == len(subjects) - 44
    assert_patient_disjoint(make_index(pairs, split))


def test_imagenome_dicom_mapping_can_use_images_outside_the_index(tmp_path):
    """ImaGenome may list an image we did not pick for the study; a full dicom->patient map still resolves it."""
    pairs = synthetic_pairs()
    s = int(pairs.subject_id.iloc[0])
    empty = pd.DataFrame({"dicom_id": pd.Series([], dtype=str)})
    d = write_imagenome_dir(tmp_path, train=empty, valid=empty, test=pd.DataFrame({"dicom_id": ["lateral-of-first-patient"]}))
    without = assign_splits(pairs, "imagenome", split_dir=d).set_index("subject_id").split
    assert without[s] == "train"                                                         # unknown image -> patient counted as absent
    full_map = pd.concat([pairs.set_index("dicom_id").subject_id, pd.Series({"lateral-of-first-patient": s})])
    with_map = assign_splits(pairs, "imagenome", split_dir=d, dicom_to_subject=full_map).set_index("subject_id").split
    assert with_map[s] == "test"


def test_imagenome_explicit_column_names(tmp_path):
    pairs = synthetic_pairs()
    subjects = np.sort(pairs.subject_id.unique())
    mk = lambda ids: pd.DataFrame({"patient": ids})
    d = write_imagenome_dir(tmp_path, train=mk(subjects[:5]), valid=mk(subjects[5:8]), test=mk(subjects[8:12]))
    with pytest.raises(ValueError, match="neither a 'subject_id' nor a 'dicom_id' column"):
        assign_splits(pairs, "imagenome", split_dir=d)                                   # names are never guessed
    split = assign_splits(pairs, "imagenome", split_dir=d, subject_col="patient")       # but can be named explicitly
    assert (split.set_index("subject_id").split[subjects[8:12]] == "test").all()


def test_imagenome_fails_loudly_without_id_columns(tmp_path):
    pairs = synthetic_pairs()
    junk = pd.DataFrame({"Unnamed: 0": [0, 1], "path": ["files/a.dcm", "files/b.dcm"], "ViewPosition": ["PA", "AP"]})
    d = write_imagenome_dir(tmp_path, train=junk, valid=junk, test=junk)
    with pytest.raises(ValueError) as e:
        assign_splits(pairs, "imagenome", split_dir=d)
    msg = str(e.value)
    assert "train.csv" in msg and "neither a 'subject_id' nor a 'dicom_id' column" in msg
    assert "['Unnamed: 0', 'path', 'ViewPosition']" in msg and "not guessed" in msg


def test_imagenome_stops_when_a_patient_is_in_two_splits(tmp_path):
    pairs = synthetic_pairs()
    subjects = np.sort(pairs.subject_id.unique())
    d = write_imagenome_dir(
        tmp_path,
        train=pd.DataFrame({"subject_id": subjects[:10]}),
        valid=pd.DataFrame({"subject_id": subjects[10:15]}),
        test=pd.DataFrame({"subject_id": np.r_[subjects[15:20], subjects[3]]}),          # patient 3 is also in train
    )
    with pytest.raises(ValueError, match=r"1 patients would land in more than one split") as e:
        assign_splits(pairs, "imagenome", split_dir=d)
    assert str(int(subjects[3])) in str(e.value) and "No split was written" in str(e.value)


def test_imagenome_rejects_disagreeing_dicom_and_subject_columns(tmp_path):
    pairs = synthetic_pairs()
    a, b = pairs.iloc[0], pairs[pairs.subject_id != pairs.subject_id.iloc[0]].iloc[0]
    bad = pd.DataFrame({"subject_id": [int(b.subject_id)], "dicom_id": [a.dicom_id]})      # image of patient a, labelled b
    empty = pd.DataFrame({"subject_id": pd.Series([], dtype="int64")})
    d = write_imagenome_dir(tmp_path, train=bad, valid=empty, test=empty)
    with pytest.raises(ValueError, match="belongs to a different patient"):
        assign_splits(pairs, "imagenome", split_dir=d)


def test_imagenome_missing_files_and_bad_inputs(tmp_path):
    pairs = synthetic_pairs()
    d = tmp_path / "partial"
    d.mkdir()
    pd.DataFrame({"subject_id": [1]}).to_csv(d / "train.csv", index=False)
    with pytest.raises(FileNotFoundError, match=r"missing \['valid.csv', 'test.csv'\]"):
        assign_splits(pairs, "imagenome", split_dir=d)
    with pytest.raises(FileNotFoundError, match="split directory not found"):
        assign_splits(pairs, "imagenome", split_dir=tmp_path / "nope")
    with pytest.raises(ValueError, match="needs split_dir"):
        assign_splits(pairs, "imagenome")
    with pytest.raises(ValueError, match="unknown split source"):
        assign_splits(pairs, "official")
    ok = pd.DataFrame({"subject_id": pd.Series([], dtype="int64")})
    d2 = write_imagenome_dir(tmp_path, train=pd.DataFrame({"subject_id": ["p10000000"]}), valid=ok, test=ok, name="strings")
    with pytest.raises(ValueError, match="not integer patient ids"):
        assign_splits(pairs, "imagenome", split_dir=d2)


# ============================================================================================ eval cap, files, config
@pytest.mark.parametrize("source", ["provisional", "imagenome"])
def test_index_is_patient_disjoint_and_capped_in_both_modes(tmp_path, source):
    pairs = synthetic_pairs()
    if source == "provisional":
        split = assign_splits(pairs, "provisional", test_fraction=0.2)
    else:
        subjects = np.sort(pairs.subject_id.unique())
        mk = lambda ids: pd.DataFrame({"subject_id": ids})
        split = assign_splits(pairs, "imagenome", split_dir=write_imagenome_dir(tmp_path, mk(subjects[:35]), mk(subjects[35:45]), mk(subjects[45:58])))
    index = make_index(pairs, split)
    assert_patient_disjoint(index)
    assert len(index) == len(pairs) and list(index.columns) == INDEX_COLUMNS                # every usable pair is kept
    assert index.loc[index.split == "train", "eval_keep"].all()
    for s in ("validate", "test"):
        g = index[index.split == s]
        per_patient = g.groupby("subject_id").eval_keep.agg(["size", "sum"])
        assert (per_patient["sum"] == per_patient["size"].clip(upper=5)).all()
        assert (per_patient["size"] > 5).any()                                               # the fixture does exercise the cap
    assert make_index(pairs, split).equals(index)                                            # seeded: same rows kept every time


def test_eval_cap_keeps_all_rows_and_never_touches_train():
    pairs = synthetic_pairs()
    df = pairs.assign(split="train")
    capped = apply_eval_cap(df)
    assert len(capped) == len(df) and capped.eval_keep.all()


def test_split_file_round_trip_and_source_guard(tmp_path):
    pairs = synthetic_pairs()
    split = assign_splits(pairs, "provisional", test_fraction=0.2)
    src = tmp_path / "source.csv"
    src.write_text("x\n")
    meta = save_split(split, tmp_path / "splits" / "toy_v1.csv", pairs, [src])
    loaded, side = load_split(tmp_path / "splits" / "toy_v1.csv", expected_source="provisional")
    assert loaded.equals(split) and list(loaded.columns) == ["subject_id", "split"]
    assert side == json.loads((tmp_path / "splits" / "toy_v1.json").read_text()) == meta
    for key in ("name", "created", "method", "seed", "source_files", "counts"):
        assert key in side
    assert side["source_files"][0]["sha256"] and set(side["counts"]) == set(SPLITS)
    assert sum(side["counts"][s]["pairs"] for s in SPLITS) == len(pairs)
    with pytest.raises(ValueError, match="split_source='imagenome'.*source='provisional'"):
        load_split(tmp_path / "splits" / "toy_v1.csv", expected_source="imagenome")          # config and file must agree
    with pytest.raises(FileNotFoundError, match="dove_cxr.data.splits"):
        load_split(tmp_path / "splits" / "absent.csv")


def test_validate_split_rejects_bad_assignments():
    pairs = synthetic_pairs()
    s = int(pairs.subject_id.iloc[0])
    with pytest.raises(ValueError, match="more than one row / split"):
        validate_split(pd.DataFrame({"subject_id": [s, s], "split": ["train", "test"]}))
    with pytest.raises(ValueError, match="unknown split names"):
        validate_split(pd.DataFrame({"subject_id": [s], "split": ["dev"]}))
    with pytest.raises(ValueError, match="not in the split"):
        make_index(pairs, pd.DataFrame({"subject_id": [s], "split": ["train"]}))             # must cover every usable patient


def test_config_defaults_to_provisional_v1():
    cfg = DataConfig()
    assert cfg.split_source == "provisional" and cfg.split_file.name == "provisional_v1.csv" and cfg.imagenome_split_dir is None
    with pytest.raises(ValueError, match="split_source"):
        DataConfig(split_source="random")


def test_provisional_warning_helper():
    expected = "PROVISIONAL SPLIT: test patients may overlap RGRG detector training data; scores may be optimistic."
    assert PROVISIONAL_WARNING == expected
    assert provisional_split_warning("provisional") == expected and provisional_split_warning("imagenome") is None
    buf = io.StringIO()
    assert warn_if_provisional("provisional", stream=buf) == expected and expected in buf.getvalue()
    buf = io.StringIO()
    assert warn_if_provisional("imagenome", stream=buf) is None and buf.getvalue() == ""
    res = annotate_results({"R@1": 0.1}, "provisional", "data/splits/provisional_v1.csv")
    assert res["split_warning"] == expected and res["split_source"] == "provisional" and res["R@1"] == 0.1
    assert "split_warning" not in annotate_results({"R@1": 0.1}, "imagenome")
