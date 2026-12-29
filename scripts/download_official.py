"""Select and download the official MIMIC-CXR-JPG 2.1.0 working set (docs/design_decisions.md §G).

Selection (`select`)
  * Split by patient from Chest ImaGenome's silver_dataset/splits (train.csv / valid.csv / test.csv). RGRG's detector
    was trained on Chest ImaGenome's train split only, so validate and test hold patients it never saw.
  * The 500 patients in images_to_avoid.csv belong to none of RGRG's splits; they go to train.
  * Images: frontal views (ViewPosition PA or AP) from the official metadata, one per study:
    PA preferred, then AP, ties to the smallest dicom_id.
  * train:    the first round(train_fraction * N) ImaGenome-train patients in a seeded permutation (seed), all their
              studies, plus the 500 clean patients. The permutation is fixed, so a larger fraction is a superset.
  * validate / test: patients in a seeded permutation (seed + 1 / seed + 2), at most 5 studies per patient chosen
              by seeded sampling, until the study target is reached.
  Writes data/physionet/selection_v1.csv (restricted, git-ignored) and data/physionet/selection_v1.json (counts).

Download (`download`)
  Each image is fetched into memory, checked against the official SHA256SUMS.txt, resized with INTER_AREA so its
  long side is `long_side` px (aspect ratio kept; never upscaled), and written as JPEG quality 95 under
  data/physionet/images_<long_side>/<files/pXX/p<subject>/s<study>/<dicom>.jpg>. The original is not stored.
  Resumable: finished images are skipped. Original and stored sizes go to images_<long_side>_manifest.csv,
  failures to download_failures.csv (both under data/physionet/).

Other commands
  `extras`  mimic-cxr-reports.zip (MIMIC-CXR 2.1.0) and mimic-cxr-2.0.0-chexpert.csv.gz -> data/physionet/
  `status`  counts of selected / downloaded / failed images

Prerequisites: `scripts/physionet_fetch.py meta` and `imagenome`, and ~/.physionet_netrc (see physionet_fetch.py).
Output is aggregate counts only: no IDs, paths or report text.

    uv run python scripts/download_official.py select                 # defaults: 50% of train, 2,000 / 5,000
    uv run python scripts/download_official.py download --limit 20    # small trial
    uv run python scripts/download_official.py download               # everything selected (resumable)
    uv run python scripts/download_official.py extras
    uv run python scripts/download_official.py status
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from physionet_fetch import BASE, JPG, ROOT, _auth_header  # noqa: E402

import urllib.error  # noqa: E402
import urllib.request  # noqa: E402

PHYS = ROOT / "data" / "physionet"
META = PHYS / "meta" / "mimic-cxr-2.0.0-metadata.csv.gz"
SPLITS_DIR = PHYS / "imagenome_splits"
SELECTION = PHYS / "selection_v1.csv"
SELECTION_JSON = PHYS / "selection_v1.json"
SHA_FILE = PHYS / "meta" / "SHA256SUMS.txt"
FAILURES = PHYS / "download_failures.csv"
IMAGENOME_FILES = {"train": "train.csv", "validate": "valid.csv", "test": "test.csv"}
EVAL_CAP = 5


# ------------------------------------------------------------------------------------------------ selection
def frontal_one_per_study(meta: pd.DataFrame) -> pd.DataFrame:
    fr = meta[meta.ViewPosition.isin(["PA", "AP"])].copy()
    fr["view_rank"] = (fr.ViewPosition != "PA").astype(int)
    fr = fr.sort_values(["study_id", "view_rank", "dicom_id"]).drop_duplicates("study_id")
    fr["rel_path"] = [f"files/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg" for s, st, d in zip(fr.subject_id, fr.study_id, fr.dicom_id)]
    return fr[["subject_id", "study_id", "dicom_id", "ViewPosition", "rel_path"]].rename(columns={"ViewPosition": "view_position"})


def select(train_fraction: float, val_studies: int, test_studies: int, seed: int) -> None:
    meta = pd.read_csv(META)
    studies = frontal_one_per_study(meta)
    members = {k: set(pd.read_csv(SPLITS_DIR / f).subject_id) for k, f in IMAGENOME_FILES.items()}
    clean = set(pd.read_csv(SPLITS_DIR / "images_to_avoid.csv").subject_id)
    for a in members:                                   # patient-level disjointness, including the clean patients
        for b in members:
            if a < b and members[a] & members[b]:
                raise ValueError(f"Chest ImaGenome splits {a} and {b} share patients")
        if members[a] & clean:
            raise ValueError(f"images_to_avoid patients appear in the {a} split")

    by_patient = studies.groupby("subject_id")
    chosen = []

    # train: seeded patient permutation, first fraction of it, all studies; plus the clean patients
    train_pool = np.array(sorted(members["train"] & set(studies.subject_id)))
    order = np.random.default_rng(seed).permutation(train_pool)
    n_train = round(train_fraction * len(order))
    train_patients = set(order[:n_train].tolist()) | (clean & set(studies.subject_id))
    chosen.append(studies[studies.subject_id.isin(train_patients)].assign(split="train"))

    # validate / test: seeded patient order, at most EVAL_CAP studies per patient, until the target is reached
    for split, target, offset in (("validate", val_studies, 1), ("test", test_studies, 2)):
        rng = np.random.default_rng(seed + offset)
        pool = rng.permutation(np.array(sorted(members[split] & set(studies.subject_id))))
        parts, total = [], 0
        for s in pool:
            g = by_patient.get_group(s)
            if len(g) > EVAL_CAP:
                g = g.iloc[np.sort(rng.choice(len(g), EVAL_CAP, replace=False))]
            parts.append(g)
            total += len(g)
            if total >= target:
                break
        chosen.append(pd.concat(parts).assign(split=split))

    sel = pd.concat(chosen).sort_values(["split", "subject_id", "study_id"]).reset_index(drop=True)
    assert sel.groupby("subject_id").split.nunique().max() == 1, "a patient landed in two splits"
    assert sel.study_id.is_unique
    PHYS.mkdir(parents=True, exist_ok=True)
    sel.to_csv(SELECTION, index=False)

    counts = {k: {"patients": int(g.subject_id.nunique()), "studies": int(len(g)),
                  "PA": int((g.view_position == "PA").sum()), "AP": int((g.view_position == "AP").sum())}
              for k, g in sel.groupby("split")}
    info = {
        "name": "selection_v1", "created": dt.date.today().isoformat(), "seed": seed,
        "train_fraction": train_fraction, "val_target_studies": val_studies, "test_target_studies": test_studies,
        "eval_cap_studies_per_patient": EVAL_CAP,
        "train_rule": "first round(train_fraction*N) Chest ImaGenome train patients in default_rng(seed).permutation, all studies; plus images_to_avoid patients",
        "eval_rule": "Chest ImaGenome valid/test patients in default_rng(seed+1/seed+2).permutation, <= 5 studies per patient, until the target is reached",
        "image_rule": "one frontal image per study from mimic-cxr-2.0.0-metadata: PA before AP, then smallest dicom_id",
        "imagenome_train_patients_available": int(len(train_pool)), "train_patients_drawn": int(n_train),
        "clean_patients_added_to_train": int(len(clean & set(studies.subject_id))),
        "counts": counts,
    }
    SELECTION_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")
    for k in ("train", "validate", "test"):
        print(f"{k:9s} patients {counts[k]['patients']:6d}  studies {counts[k]['studies']:7d}  PA {counts[k]['PA']:6d}  AP {counts[k]['AP']:6d}")
    print(f"total studies {len(sel)}  (train patients drawn {n_train} of {len(train_pool)}, +{info['clean_patients_added_to_train']} clean)")


# ------------------------------------------------------------------------------------------------ download
def _get_bytes(url: str, tries: int = 4) -> tuple[str, bytes | None]:
    err = "error"
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"Authorization": _auth_header(), "User-Agent": "Wget/1.21"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return str(r.status), r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return str(e.code), None
            err = str(e.code)
        except Exception as e:  # transient network failure
            err = type(e).__name__
        time.sleep(3 * (attempt + 1))
    return err, None


def _load_sha256() -> dict[str, str]:
    if not SHA_FILE.is_file():
        code, body = _get_bytes(f"{JPG}/SHA256SUMS.txt")
        if body is None:
            raise RuntimeError(f"could not download SHA256SUMS.txt (HTTP {code})")
        SHA_FILE.parent.mkdir(parents=True, exist_ok=True)
        SHA_FILE.write_bytes(body)
    sums = {}
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].endswith(".jpg"):
            sums[parts[1].lstrip("*")] = parts[0]
    return sums


def _resize_and_save(data: bytes, out: Path, long_side: int) -> tuple[int, int, int, int]:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("undecodable JPEG")
    h, w = img.shape
    s = long_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("JPEG encode failed")
    tmp.write_bytes(enc.tobytes())
    tmp.replace(out)
    return h, w, img.shape[0], img.shape[1]


def download(long_side: int, threads: int, limit: int | None, splits: list[str]) -> None:
    sel = pd.read_csv(SELECTION)
    sel = sel[sel.split.isin(splits)]
    # validate and test first (small, needed for every experiment), then train
    sel = sel.assign(_o=sel.split.map({"validate": 0, "test": 1, "train": 2})).sort_values(["_o", "subject_id", "study_id"])
    img_root = PHYS / f"images_{long_side}"
    manifest = PHYS / f"images_{long_side}_manifest.csv"
    todo = [r for r in sel.rel_path if not (img_root / r).is_file()]
    if limit is not None:
        todo = todo[:limit]
    print(f"selected {len(sel)}, already on disk {len(sel) - len([r for r in sel.rel_path if not (img_root / r).is_file()])}, to fetch now {len(todo)}")
    if not todo:
        return
    sums = _load_sha256()
    lock = threading.Lock()
    new_manifest = not manifest.is_file()
    mf = open(manifest, "a", newline="", encoding="utf-8")
    mw = csv.writer(mf)
    if new_manifest:
        mw.writerow(["rel_path", "orig_h", "orig_w", "stored_h", "stored_w", "bytes_downloaded"])
    new_fail = not FAILURES.is_file()
    ff = open(FAILURES, "a", newline="", encoding="utf-8")
    fw = csv.writer(ff)
    if new_fail:
        fw.writerow(["rel_path", "reason", "time"])
    stats = {"ok": 0, "fail": 0, "bytes": 0}
    t0 = time.time()

    def one(rel: str) -> None:
        code, data = _get_bytes(f"{JPG}/{rel}")
        reason = None
        if data is None:
            reason = f"http_{code}"
        elif rel in sums and hashlib.sha256(data).hexdigest() != sums[rel]:
            reason = "sha256_mismatch"
        elif rel not in sums:
            reason = "not_in_sha256sums"
        if reason is None:
            try:
                dims = _resize_and_save(data, img_root / rel, long_side)
            except Exception as e:
                reason = f"decode_{type(e).__name__}"
        with lock:
            if reason is None:
                mw.writerow([rel, *dims, len(data)])
                stats["ok"] += 1
                stats["bytes"] += len(data)
            else:
                fw.writerow([rel, reason, dt.datetime.now().isoformat(timespec="seconds")])
                stats["fail"] += 1
            done = stats["ok"] + stats["fail"]
            if done % 200 == 0 or done == len(todo):
                mf.flush(); ff.flush()
                el = time.time() - t0
                rate = stats["bytes"] / 2**20 / max(el, 1e-9)
                eta_h = (len(todo) - done) * el / done / 3600
                print(f"  {done}/{len(todo)}  ok {stats['ok']}  failed {stats['fail']}  {rate:.2f} MiB/s  ETA {eta_h:.1f} h", flush=True)

    try:
        with cf.ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, todo))
    finally:
        mf.close(); ff.close()
    print(f"done: ok {stats['ok']}, failed {stats['fail']}, downloaded {stats['bytes'] / 2**30:.2f} GiB in {(time.time() - t0) / 3600:.2f} h")


def extras() -> None:
    for url, name in ((f"{BASE}/mimic-cxr/2.1.0/mimic-cxr-reports.zip", "mimic-cxr-reports.zip"),
                      (f"{JPG}/mimic-cxr-2.0.0-chexpert.csv.gz", "mimic-cxr-2.0.0-chexpert.csv.gz")):
        out = PHYS / "meta" / name
        if out.is_file():
            print(f"{name}: already present, {out.stat().st_size} bytes")
            continue
        code, data = _get_bytes(url)
        if data is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        print(f"{name}: HTTP {code}, {out.stat().st_size if out.is_file() else 0} bytes")


def status(long_side: int) -> None:
    sel = pd.read_csv(SELECTION)
    img_root = PHYS / f"images_{long_side}"
    have = sel.rel_path.map(lambda r: (img_root / r).is_file())
    fails = pd.read_csv(FAILURES) if FAILURES.is_file() else pd.DataFrame(columns=["rel_path", "reason"])
    unresolved = {}
    if len(fails):
        still_missing = np.array([not (img_root / r).is_file() for r in fails.rel_path], dtype=bool)
        unresolved = fails[still_missing].drop_duplicates("rel_path").reason.value_counts().to_dict()
    for k in ("validate", "test", "train"):
        g = have[sel.split == k]
        print(f"{k:9s} selected {len(g):7d}  on disk {int(g.sum()):7d}")
    size = sum(p.stat().st_size for p in img_root.rglob("*.jpg")) / 2**30 if img_root.is_dir() else 0
    print(f"stored size {size:.2f} GiB; unresolved failures {sum(unresolved.values())} {unresolved}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["select", "download", "extras", "status"])
    ap.add_argument("--train-fraction", type=float, default=0.5)
    ap.add_argument("--val-studies", type=int, default=2000)
    ap.add_argument("--test-studies", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--long-side", type=int, default=768)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="download at most this many images (for a trial)")
    ap.add_argument("--splits", nargs="+", default=["validate", "test", "train"])
    a = ap.parse_args()
    if a.command == "select":
        select(a.train_fraction, a.val_studies, a.test_studies, a.seed)
    elif a.command == "download":
        download(a.long_side, a.threads, a.limit, a.splits)
    elif a.command == "extras":
        extras()
    else:
        status(a.long_side)


if __name__ == "__main__":
    main()
