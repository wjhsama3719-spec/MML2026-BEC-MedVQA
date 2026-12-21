"""Crash recovery: re-download binary assets that were zero-filled after the
2026-12-18 unexpected shutdowns (storage lost non-resident file data).

Only the assets needed for the main BEC reproduction are fetched:

  models/llava-med-v1.5/model-0000{1..4}-of-00004.safetensors
  models/llava-med-v1.5/tokenizer.model (restored from ASCII temp copy)
  models/mmedpo_checkpoints/..._{slake,vqa-rad}_mmedpo/adapter_model.safetensors
  data/slake/KG.zip, data/downloads/slake_imgs.zip
  data/downloads/{vqarad_test,pathvqa_test_0,pathvqa_test_1,pathvqa_test_2}.parquet

Multi-threaded HTTP Range downloader (16 threads), resumable via .done state,
with per-chunk length validation and fsync before atomic rename.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(r"D:\MML大作业")
HFM = "https://hf-mirror.com"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
CHUNK = 4 * 1024 * 1024

FILES = [
    # (url, dest relative to BASE, expected size)
    (f"{HFM}/datasets/BoKelvin/SLAKE/resolve/main/KG.zip", "data/slake/KG.zip", 81671),
    (f"{HFM}/datasets/BoKelvin/SLAKE/resolve/main/imgs.zip", "data/downloads/slake_imgs.zip", 212343373),
    (f"{HFM}/datasets/flaviagiammarino/vqa-rad/resolve/main/data/test-00000-of-00001-e5bc3d208bb4deeb.parquet",
     "data/downloads/vqarad_test.parquet", 10312735),
    (f"{HFM}/datasets/flaviagiammarino/path-vqa/resolve/main/data/test-00000-of-00003-e9adadb4799f44d3.parquet",
     "data/downloads/pathvqa_test_0.parquet", 41249416),
    (f"{HFM}/datasets/flaviagiammarino/path-vqa/resolve/main/data/test-00001-of-00003-7ea98873fc919813.parquet",
     "data/downloads/pathvqa_test_1.parquet", 45340847),
    (f"{HFM}/datasets/flaviagiammarino/path-vqa/resolve/main/data/test-00002-of-00003-1628308435019820.parquet",
     "data/downloads/pathvqa_test_2.parquet", 69806564),
    (f"{HFM}/microsoft/llava-med-v1.5-mistral-7b/resolve/main/model-00004-of-00004.safetensors",
     "models/llava-med-v1.5/model-00004-of-00004.safetensors", 262144128),
    (f"{HFM}/microsoft/llava-med-v1.5-mistral-7b/resolve/main/model-00003-of-00004.safetensors",
     "models/llava-med-v1.5/model-00003-of-00004.safetensors", 4927408360),
    (f"{HFM}/microsoft/llava-med-v1.5-mistral-7b/resolve/main/model-00002-of-00004.safetensors",
     "models/llava-med-v1.5/model-00002-of-00004.safetensors", 4999819336),
    (f"{HFM}/microsoft/llava-med-v1.5-mistral-7b/resolve/main/model-00001-of-00004.safetensors",
     "models/llava-med-v1.5/model-00001-of-00004.safetensors", 4943162336),
    (f"{HFM}/zky11235/mmedpo_checkpoints/resolve/main/llava-med-1.5_slake_mmedpo/adapter_model.safetensors",
     "models/mmedpo_checkpoints/llava-med-1.5_slake_mmedpo/adapter_model.safetensors", 708925520),
    (f"{HFM}/zky11235/mmedpo_checkpoints/resolve/main/llava-med-1.5_vqa-rad_mmedpo/adapter_model.safetensors",
     "models/mmedpo_checkpoints/llava-med-1.5_vqa-rad_mmedpo/adapter_model.safetensors", 708925520),
    (f"{HFM}/zky11235/mmedpo_checkpoints/resolve/main/llava-med-1.5_slake_mmedpo/non_lora_trainables.bin",
     "models/mmedpo_checkpoints/llava-med-1.5_slake_mmedpo/non_lora_trainables.bin", 912),
    (f"{HFM}/zky11235/mmedpo_checkpoints/resolve/main/llava-med-1.5_vqa-rad_mmedpo/non_lora_trainables.bin",
     "models/mmedpo_checkpoints/llava-med-1.5_vqa-rad_mmedpo/non_lora_trainables.bin", 912),
]


def file_is_good(p: Path, expected: int) -> bool:
    try:
        return p.exists() and p.stat().st_size == expected and expected > 0 and b"\x00" not in p.read_bytes()[:4096]
    except Exception:
        return False


def download(url: str, dest: Path, size: int, threads: int = 16, chunk: int = CHUNK) -> bool:
    if file_is_good(dest, size):
        print(f"[skip] {dest.name} already good ({size})", flush=True)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    state = Path(str(part) + ".done")
    if not part.exists() or part.stat().st_size != size:
        with open(part, "wb") as f:
            f.truncate(size)
        if state.exists():
            state.unlink()
    done = set()
    if state.exists():
        try:
            done = {int(x) for x in state.read_text().split() if x.strip()}
        except Exception:
            done = set()
    nchunks = math.ceil(size / chunk)
    todo = [i for i in range(nchunks) if i not in done]
    print(f"[get] {dest.name}: {size/1e6:.1f} MB, chunks={nchunks}, done={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        # all chunks done: finalize below
        pass
    t0 = time.time()
    bytes_done = len(done) * chunk
    fh = open(part, "r+b", buffering=0)
    wlock = threading.Lock()
    slock = threading.Lock()
    stop = threading.Event()

    def fetch(i):
        if stop.is_set():
            raise RuntimeError("cancelled")
        start = i * chunk
        end = min(size, (i + 1) * chunk) - 1
        last_err = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)} != {end-start+1}")
                with wlock:
                    fh.seek(start)
                    fh.write(data)
                with slock:
                    with open(state, "a") as sf:
                        sf.write(str(i) + "\n")
                return i, len(data)
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(1 + attempt)
        raise RuntimeError(f"chunk {i} failed: {last_err}")

    next_report = time.time() + 20
    n_ok = 0
    try:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futs = [ex.submit(fetch, i) for i in todo]
            for fut in as_completed(futs):
                i, n = fut.result()
                bytes_done += n
                n_ok += 1
                now = time.time()
                if now >= next_report or n_ok == len(todo):
                    el = now - t0
                    print(f"   {dest.name}: {bytes_done/1e6:.1f}/{size/1e6:.1f} MB  "
                          f"{bytes_done/max(1e-9,el)/1e6:.2f} MB/s  done={len(done)+n_ok}/{nchunks}", flush=True)
                    next_report = now + 20
    except Exception as e:
        stop.set()
        print(f"[error] {dest.name}: {type(e).__name__}: {e}", flush=True)
        fh.close()
        raise
    fh.flush()
    os.fsync(fh.fileno())
    fh.close()
    actual = part.stat().st_size
    if actual != size:
        raise IOError(f"size mismatch {actual} != {size}")
    os.replace(part, dest)
    try:
        state.unlink()
    except Exception:
        pass
    print(f"[ok] {dest.name} ({size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return True


def restore_tokenizer():
    """We copied the tokenizer files to an ASCII temp dir before the crash."""
    src = Path(os.environ.get("TEMP", r"C:\Users\Lenovo\AppData\Local\Temp")) / "bec_tokenizer" / "tokenizer.model"
    dst = BASE / "models" / "llava-med-v1.5" / "tokenizer.model"
    if src.exists() and src.stat().st_size == 493443 and dst.stat().st_size != 493443:
        shutil.copyfile(src, dst)
        print(f"[copy] tokenizer.model restored from {src}", flush=True)
    elif src.exists() and src.stat().st_size == 493443 and b"\x00" in dst.read_bytes()[:4096]:
        shutil.copyfile(src, dst)
        print("[copy] tokenizer.model restored (overwrote zero file)", flush=True)
    else:
        print("[tokenizer] src=", src.exists(), src.stat().st_size if src.exists() else None,
              "dst=", dst.exists(), dst.stat().st_size if dst.exists() else None, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--only", default=None, help="substring filter on dest name")
    ap.add_argument("--skip-tokenizer", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    restore_tokenizer()
    for url, rel, size in FILES:
        if args.only and args.only not in rel:
            continue
        dest = BASE / rel
        try:
            download(url, dest, size, threads=args.threads)
        except Exception as e:  # keep going: a later asset may still succeed
            print(f"[FAILED] {rel}: {type(e).__name__}: {e}", flush=True)
    print(f"[recovery] finished in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
