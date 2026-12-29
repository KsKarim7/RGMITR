"""Download MIMIC-CXR-JPG / Chest ImaGenome files from PhysioNet (credentialed access).

Credentials are read from a netrc-style file, by default ~/.physionet_netrc (override with PHYSIONET_NETRC):
    machine physionet.org login <username> password <password>
The file is read token by token, because curl's netrc parser mis-reads passwords containing '#'.
Nothing printed by this script contains credentials, file names, patient/study/dicom IDs or report text:
only HTTP status codes and counts. Everything is written under the git-ignored data/ directory.

Usage (from the repository root):
    uv run python scripts/physionet_fetch.py access        # HTTP status of the three projects
    uv run python scripts/physionet_fetch.py meta          # MIMIC-CXR-JPG metadata + split CSVs -> data/physionet/meta/
    uv run python scripts/physionet_fetch.py imagenome     # Chest ImaGenome split CSVs -> data/physionet/imagenome_splits/
    uv run python scripts/physionet_fetch.py subset-list   # 256 validate images from the Kaggle-built index -> data/physionet_subset/subset_paths.txt
    uv run python scripts/physionet_fetch.py subset        # those images at original size -> data/physionet_subset/original/

Measured throughput (2026-12-21): about 0.22 MiB/s with 4 parallel requests; 16 requests gave 0.33 MiB/s and
HTTP 502 errors. Direct download is therefore only practical for small subsets.
"""
from __future__ import annotations

import base64
import collections
import concurrent.futures as cf
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NETRC = Path(os.environ.get("PHYSIONET_NETRC", Path.home() / ".physionet_netrc"))
BASE = "https://physionet.org/files"
JPG = f"{BASE}/mimic-cxr-jpg/2.1.0"
IMAGENOME_SPLITS = f"{BASE}/chest-imagenome/1.0.0/silver_dataset/splits"
SUBSET_DIR = ROOT / "data" / "physionet_subset"
SUBSET_SIZE, SUBSET_SEED = 256, 0
THREADS = 4


def _auth_header() -> str:
    tokens = NETRC.read_text(encoding="utf-8").split()
    kv = dict(zip(tokens[::2], tokens[1::2]))
    return "Basic " + base64.b64encode(f"{kv['login']}:{kv['password']}".encode()).decode()


def fetch(url: str, out: Path | None = None, tries: int = 3) -> str:
    """Return the HTTP status code as a string; write the body to `out` (atomically) if given."""
    err = "error"
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"Authorization": _auth_header(), "User-Agent": "Wget/1.21"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if out is not None:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    tmp = out.with_name(out.name + ".part")
                    with open(tmp, "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                    tmp.replace(out)
                return str(r.status)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return str(e.code)
            err = str(e.code)
        except Exception as e:  # transient network failure: retry
            err = type(e).__name__
        time.sleep(2 * (attempt + 1))
    return err


def access() -> None:
    for name, url in [("mimic-cxr-jpg 2.1.0", f"{JPG}/"), ("mimic-cxr 2.1.0", f"{BASE}/mimic-cxr/2.1.0/"),
                      ("chest-imagenome 1.0.0", f"{BASE}/chest-imagenome/1.0.0/")]:
        print(f"{name}: HTTP {fetch(url)}")


def _download_files(base_url: str, names: list[str], dest: Path) -> None:
    for name in names:
        code = fetch(f"{base_url}/{name}", dest / name)
        size = (dest / name).stat().st_size if (dest / name).exists() else 0
        print(f"{name}: HTTP {code}, {size} bytes")


def meta() -> None:
    _download_files(JPG, ["mimic-cxr-2.0.0-metadata.csv.gz", "mimic-cxr-2.0.0-split.csv.gz"], ROOT / "data" / "physionet" / "meta")


def imagenome() -> None:
    _download_files(IMAGENOME_SPLITS, ["train.csv", "valid.csv", "test.csv", "images_to_avoid.csv"],
                    ROOT / "data" / "physionet" / "imagenome_splits")


def subset_list() -> None:
    """The validate images used for the storage-variant check: SUBSET_SIZE rows of the eval_keep validate split,
    drawn with numpy default_rng(SUBSET_SEED) from the Kaggle-built data/index.parquet."""
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(ROOT / "data" / "index.parquet")
    df = df[(df.split == "validate") & df.eval_keep].reset_index(drop=True)
    idx = np.random.default_rng(SUBSET_SEED).choice(len(df), size=SUBSET_SIZE, replace=False)
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    (SUBSET_DIR / "subset_paths.txt").write_text("\n".join(df.image_path.iloc[idx]) + "\n", encoding="utf-8")
    print(f"wrote {SUBSET_SIZE} paths")


def subset() -> None:
    rels = [l.strip() for l in (SUBSET_DIR / "subset_paths.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    out_root = SUBSET_DIR / "original"
    todo = [r for r in rels if not (out_root / r).is_file() or (out_root / r).stat().st_size == 0]
    with cf.ThreadPoolExecutor(THREADS) as ex:
        codes = collections.Counter(ex.map(lambda r: fetch(f"{JPG}/{r}", out_root / r), todo))
    sizes = [(out_root / r).stat().st_size for r in rels if (out_root / r).is_file()]
    print(f"requested {len(todo)} of {len(rels)}; status codes {dict(codes)}; on disk {len(sizes)} files, {sum(sizes) / 2**20:.1f} MiB")


COMMANDS = {"access": access, "meta": meta, "imagenome": imagenome, "subset-list": subset_list, "subset": subset}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: physionet_fetch.py {{{'|'.join(COMMANDS)}}}")
    COMMANDS[sys.argv[1]]()
