#!/usr/bin/env python3
"""Download the MicroscopyGPT C2DB STEM dataset from Hugging Face.

Fetches  knc6/microscopygpt-c2db-stem  (public, not gated):
    data/train-00000-of-00001.parquet  ->  data/train.parquet   (3,155 samples, ~113 MB)
    data/test-00000-of-00001.parquet   ->  data/test.parquet    (  352 samples,  ~13 MB)

Uses only the Python standard library (urllib), verifies each file against its
published SHA-256 (Git LFS oid), and skips files that are already present and valid.
"""
import hashlib
import os
import shutil
import sys
import urllib.request

REPO = "knc6/microscopygpt-c2db-stem"
REVISION = "main"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

FILES = {
    # local name: (remote name, sha256, size in bytes)
    "train.parquet": ("train-00000-of-00001.parquet",
                      "f42c8853b99fac8c1d114baa1621f220171a6e4ee7967cf0b0ce5538df2cdddd", 112712527),
    "test.parquet": ("test-00000-of-00001.parquet",
                     "201cf7642223d581acd99882147585457aa400621c59621974984029f003ea5d", 12572244),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "microscopygpt-stem-full-structure/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, dest)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for local, (remote, digest, size) in FILES.items():
        dest = os.path.join(DATA_DIR, local)
        if os.path.exists(dest) and sha256(dest) == digest:
            print(f"[download_data] data/{local} already present and verified (sha256 ok)")
            continue
        url = f"{BASE}/{remote}"
        print(f"[download_data] downloading {url} -> data/{local}", flush=True)
        download(url, dest)
        got = sha256(dest)
        if got != digest or os.path.getsize(dest) != size:
            os.remove(dest)
            sys.exit(f"[download_data] ERROR: checksum/size mismatch for {local}: got {got}")
        print(f"[download_data] data/{local} downloaded and verified ({size} bytes, sha256 ok)")


if __name__ == "__main__":
    main()
