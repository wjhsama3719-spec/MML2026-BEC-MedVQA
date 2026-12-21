"""Error-tolerant orchestrator for the whole BEC reproduction.

Each stage runs in its own subprocess (fresh CUDA context), its stdout/stderr
go to logs/stage_<name>.log, and a failure is recorded in
logs/autopilot_status.json WITHOUT stopping the remaining stages.  Re-running
autopilot skips stages that previously finished with exit code 0, and retries
failed / unfinished ones.  Use ``--force`` to rerun everything.

Run through run_all.bat, or directly:
    .venv\\Scripts\\python.exe -m rcmt_ma.autopilot
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # D:\MML大作业
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
STATUS = LOGS / "autopilot_status.json"

# (stage name, args after -m)  -- run in order
STAGES: list[tuple[str, list[str]]] = [
    ("01_vqarad_official", ["rcmt_ma.data.vqarad_official"]),
    ("02_pathvqa", ["rcmt_ma.data.pathvqa"]),
    ("03_slake_kg", ["rcmt_ma.data.slake_kg"]),
    ("04_quality", ["rcmt_ma.data.vqa_quality"]),
    ("05_eval_slake_base", ["rcmt_ma.run_full_eval", "--arm", "base"]),
    ("06_eval_slake_mmedpo", ["rcmt_ma.run_full_eval", "--arm", "mmedpo"]),
    ("07_logprob_slake_base", ["rcmt_ma.score_logprob", "--dataset", "slake", "--arm", "base"]),
    ("08_logprob_slake_mmedpo", ["rcmt_ma.score_logprob", "--dataset", "slake", "--arm", "mmedpo"]),
    ("09_sc_slake_base", ["rcmt_ma.self_consistency", "--dataset", "slake", "--arm", "base", "--k", "5"]),
    ("10_sc_slake_mmedpo", ["rcmt_ma.self_consistency", "--dataset", "slake", "--arm", "mmedpo", "--k", "5"]),
    ("11_conflict_groups_slake", ["rcmt_ma.data.conflict_dual", "--dataset", "slake"]),
    ("12_calibrate_slake", ["rcmt_ma.calibrate", "--dataset", "slake"]),
    ("13_stats_report", ["rcmt_ma.stats_tests", "--report"]),
    ("14_plots_prelim", ["rcmt_ma.plots"]),
    ("15_eval_vqarad_base", ["rcmt_ma.eval_official", "--arm", "base"]),
    ("16_eval_vqarad_mmedpo", ["rcmt_ma.eval_official", "--arm", "mmedpo"]),
    ("17_logprob_vqarad_base", ["rcmt_ma.score_logprob", "--dataset", "vqarad_official", "--arm", "base"]),
    ("18_logprob_vqarad_mmedpo", ["rcmt_ma.score_logprob", "--dataset", "vqarad_official", "--arm", "mmedpo"]),
    ("19_eval_pathvqa_base", ["rcmt_ma.eval_pathvqa"]),
    ("20_logprob_pathvqa_base", ["rcmt_ma.score_logprob", "--dataset", "pathvqa", "--arm", "base"]),
    ("21_calibrate_vqarad", ["rcmt_ma.calibrate", "--dataset", "vqarad_official"]),
    ("22_calibrate_pathvqa", ["rcmt_ma.calibrate", "--dataset", "pathvqa"]),
    ("23_transfer", ["rcmt_ma.transfer"]),
    ("24_robustness", ["rcmt_ma.robustness"]),
    ("25_exp_extra", ["rcmt_ma.exp_extra", "--part", "all"]),
    ("26_stats_report_final", ["rcmt_ma.stats_tests", "--report"]),
    ("27_plots_final", ["rcmt_ma.plots"]),
]


def _load_status() -> dict:
    if STATUS.exists():
        try:
            return json.loads(STATUS.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_status(st: dict):
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, STATUS)


def _env() -> dict:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env.setdefault("MML_BASE", str(ROOT))
    repo = str(ROOT / "repo")
    env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH", "")
    # reduce CUDA fragmentation on the 8GB card
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="from_stage", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dummy", action="store_true")
    args = ap.parse_args()
    if args.list:
        for n, a in STAGES:
            print(n, " ".join(a))
        return

    st = _load_status()
    env = _env()
    python = sys.executable
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[autopilot] start {started} python={python}", flush=True)
    print(f"[autopilot] root={ROOT}", flush=True)

    reached = args.from_stage is None
    for name, modargs in STAGES:
        if args.only and name != args.only and name != f"{int(name[:2]):02d}" and not name.startswith(args.only):
            continue
        if not reached:
            if name == args.from_stage or name.startswith(args.from_stage):
                reached = True
            else:
                continue
        prev = st.get(name, {})
        if prev.get("status") == "done" and not args.force:
            print(f"[autopilot] SKIP {name} (already done)", flush=True)
            continue
        logfile = LOGS / f"stage_{name}.log"
        t0 = time.time()
        print(f"[autopilot] >>> {name}: {' '.join(modargs)}", flush=True)
        cmd = [python, "-m"] + modargs
        try:
            with open(logfile, "ab") as lf:
                lf.write(f"\n===== {name} START {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode("utf-8"))
                lf.flush()
                p = subprocess.run(cmd, cwd=str(ROOT / "repo"), env=env, stdout=lf,
                                   stderr=subprocess.STDOUT, timeout=None)
                rc = int(p.returncode)
                lf.write(f"\n===== {name} END rc={rc} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode("utf-8"))
        except Exception as e:  # noqa: BLE001
            rc = -999
            with open(logfile, "ab") as lf:
                lf.write(f"\n[autopilot] exception: {type(e).__name__}: {e}\n".encode("utf-8"))
        dt = time.time() - t0
        st[name] = {"status": "done" if rc == 0 else "failed", "rc": rc,
                    "seconds": round(dt, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        _save_status(st)
        print(f"[autopilot] <<< {name} rc={rc} status={st[name]['status']} ({dt:.1f}s)", flush=True)
        # NEVER stop on failure: continue to the next stage.
    print(f"[autopilot] finished {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    bad = {k: v for k, v in st.items() if v.get("status") != "done"}
    print(f"[autopilot] not-done stages ({len(bad)}): {list(bad)}", flush=True)


if __name__ == "__main__":
    main()
