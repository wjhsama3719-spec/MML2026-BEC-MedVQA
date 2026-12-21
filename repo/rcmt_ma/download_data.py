"""Download the datasets missing from the local cache.

Provenance
----------
* VQA-RAD official test split: HF mirror ``flaviagiammarino/vqa-rad`` (test parquet, 451 rows).
* PathVQA test shard: HF mirror ``flaviagiammarino/path-vqa`` (three test parquets, 6,719 rows).

The public VQA-RAD JSON (2,248 questions) and SLAKE (test/train/validation + images + KG.zip)
were already available locally and were moved from D:\\mml3\\data to D:\\MML大作业\\data.

The downloads go to ``data/downloads``.  The extraction into normalized
``data/vqarad_official`` and ``data/pathvqa`` folders is done by
``data/vqarad_official.py`` and ``data/pathvqa.py``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]  # D:\MML大作业
DOWNLOADS = BASE / "data" / "downloads"

FILES = {
    "vqarad_test.parquet": "https://hf-mirror.com/datasets/flaviagiammarino/vqa-rad/resolve/main/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet",
    "pathvqa_test_0.parquet": "https://hf-mirror.com/datasets/flaviagiammarino/path-vqa/resolve/main/data/test-00000-of-00003-e9adadb4799f44d3.parquet",
    "pathvqa_test_1.parquet": "https://hf-mirror.com/datasets/flaviagiammarino/path-vqa/resolve/main/data/test-00001-of-00003-7ea98873fc919813.parquet",
    "pathvqa_test_2.parquet": "https://hf-mirror.com/datasets/flaviagiammarino/path-vqa/resolve/main/data/test-00002-of-00003-1628308435019820.parquet",
    "vqarad_README.md": "https://hf-mirror.com/datasets/flaviagiammarino/vqa-rad/resolve/main/README.md",
    "pathvqa_README.md": "https://hf-mirror.com/datasets/flaviagiammarino/path-vqa/resolve/main/README.md",
}

EXPECTED_SIZE = {
    "vqarad_test.parquet": 10312735,
    "pathvqa_test_0.parquet": 41249416,
    "pathvqa_test_1.parquet": 45340847,
    "pathvqa_test_2.parquet": 69806564,
}


def download(name: str, url: str, dest_dir: Path, retries: int = 5) -> None:
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 100:
        exp = EXPECTED_SIZE.get(name)
        if exp is None or dest.stat().st_size == exp:
            print(f"[skip] {name} exists ({dest.stat().st_size} bytes)", flush=True)
            return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                status = getattr(r, "status", 200)
                if have and status != 206:
                    have = 0
                    part.write_bytes(b"")
                total = r.headers.get("Content-Length")
                total = int(total) + have if total else None
                print(f"[get] {name} status={status} from={have} total={total}", flush=True)
                t0 = time.time()
                last = t0
                with open(part, "ab") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        now = time.time()
                        if now - last > 15:
                            print(f"   {name}: {have/1e6:.1f} MB ({have/max(1e-9,now-t0)/1e6:.2f} MB/s)", flush=True)
                            last = now
            size = part.stat().st_size
            exp = EXPECTED_SIZE.get(name)
            if exp is not None and size != exp:
                raise IOError(f"size mismatch for {name}: got {size}, expected {exp}")
            os.replace(part, dest)
            print(f"[ok] {name} -> {dest} ({size} bytes) in {time.time()-t0:.1f}s", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[retry {attempt}/{retries}] {name}: {type(e).__name__}: {e}", flush=True)
            time.sleep(2 * attempt)
    raise SystemExit(f"Failed to download {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    args = ap.parse_args()
    dest_dir = Path(args.base) / "data" / "downloads"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        download(name, url, dest_dir)
    print("ALL DOWNLOADS DONE")


if __name__ == "__main__":
    main()
