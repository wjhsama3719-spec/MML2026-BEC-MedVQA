"""Offline auto-runner: wait until Stage 09 finishes, then run ALL remaining stages.

Designed for the case where the network / agent connection goes away:
  * watches logs/autopilot_status.json for 09_sc_slake_base
  * if the Stage-09 autopilot process disappeared without writing a status,
    restarts `autopilot --only 09_sc_slake_base` (per-record resume)
  * after 09 is recorded, runs `autopilot --from 10` which continues
    10_sc_slake_mmedpo, 11_conflict_groups_slake (re-run is ~2s), 12 ... 27
    sequentially, skipping stages already done and continuing past failures.

Logs: logs/watcher_after_09.log
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\MML大作业")
REPO = ROOT / "repo"
LOG = ROOT / "logs" / "watcher_after_09.log"
STATUS = ROOT / "logs" / "autopilot_status.json"
STAGE09 = "09_sc_slake_base"


def log(msg: str):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg + "\n")
        f.flush()


def env():
    e = os.environ.copy()
    e["PYTHONUTF8"] = "1"
    e["PYTHONIOENCODING"] = "utf-8"
    e["HF_HUB_OFFLINE"] = "1"
    e["TRANSFORMERS_OFFLINE"] = "1"
    e["HF_DATASETS_OFFLINE"] = "1"
    e["TOKENIZERS_PARALLELISM"] = "false"
    e["MML_BASE"] = str(ROOT)
    e["PYTHONPATH"] = str(REPO) + os.pathsep + e.get("PYTHONPATH", "")
    e.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return e


def load_status():
    try:
        return json.loads(STATUS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def stage09_alive():
    try:
        import psutil
        for p in psutil.process_iter(["cmdline"]):
            try:
                cl = " ".join(p.info.get("cmdline") or [])
                if "rcmt_ma.autopilot" in cl and "09_sc_slake_base" in cl:
                    return True
            except Exception:
                pass
    except Exception:
        # fallback: tasklist text
        try:
            out = subprocess.check_output(["tasklist", "/FO", "CSV", "/NH"], text=True, errors="ignore")
            return "python.exe" in out.lower() and len(out) > 0  # coarse; avoid restart loop
        except Exception:
            return False
    return False


def main():
    log("watcher started pid=%s" % os.getpid())
    while True:
        st = load_status()
        if STAGE09 in st:
            log("stage09 status present: %s" % st[STAGE09])
            break
        if not stage09_alive():
            log("no 09 autopilot process and no status -> resume autopilot --only 09")
            subprocess.run([sys.executable, "-m", "rcmt_ma.autopilot", "--only", STAGE09],
                           cwd=str(REPO), env=env())
            st = load_status()
            if STAGE09 in st:
                log("stage09 finished after resume: %s" % st[STAGE09])
                break
            log("resume attempt returned but no 09 status; will retry after 10s")
            time.sleep(10)
        else:
            time.sleep(5)
    # let the stage09 autopilot process finish its final writes
    for _ in range(60):
        if not stage09_alive():
            break
        time.sleep(2)
    log("launching autopilot --from 10")
    p = subprocess.run([sys.executable, "-m", "rcmt_ma.autopilot", "--from", "10"],
                       cwd=str(REPO), env=env())
    log("autopilot --from 10 returned rc=%s" % p.returncode)
    st = load_status()
    bad = {k: v for k, v in st.items() if v.get("status") != "done"}
    log("final status summary: done=%d failed_or_missing=%d %s" % (len(st) - len(bad), len(bad), list(bad)))
    log("watcher exiting")


if __name__ == "__main__":
    main()
