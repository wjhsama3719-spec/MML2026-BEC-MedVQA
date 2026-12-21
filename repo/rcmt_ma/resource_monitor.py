"""Lightweight unattended resource logger for crash diagnosis.

Appends one line every few seconds to logs/gpu_monitor.csv with GPU temperature,
power draw, utilisation, memory, clocks, battery/AC state, CPU/RAM usage.
It is intentionally independent from the experiment process.
"""
from __future__ import annotations

import os
import subprocess
import time

OUT = os.environ.get("MONITOR_OUT", r"D:\MML大作业\logs\gpu_monitor.csv")
INTERVAL = float(os.environ.get("MONITOR_INTERVAL", "5"))
FIELDS = ["ts", "gpu_ts", "gpu_temp_c", "gpu_power_w", "gpu_util_pct", "gpu_mem_used_mib",
          "gpu_mem_total_mib", "gpu_clock_mhz", "battery_pct", "ac_power", "cpu_pct",
          "ram_pct", "ram_used_gb"]


def read_gpu():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total,clocks.sm",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            return parts
    except Exception:
        pass
    return ["", "", "", "", "", "", ""]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT) or os.path.getsize(OUT) == 0
    f = open(OUT, "a", encoding="utf-8", newline="")
    if new:
        f.write(",".join(FIELDS) + "\n")
        f.flush()
    try:
        import psutil
    except Exception:
        psutil = None
    while True:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        g = read_gpu()
        bp, ac = "", ""
        if psutil is not None:
            try:
                b = psutil.sensors_battery()
                if b is not None:
                    bp = f"{b.percent:.0f}"
                    ac = "1" if b.power_plugged else "0"
            except Exception:
                pass
            try:
                cpu = f"{psutil.cpu_percent(interval=None):.0f}"
                vm = psutil.virtual_memory()
                rp = f"{vm.percent:.1f}"
                rug = f"{vm.used / 1e9:.2f}"
            except Exception:
                cpu = rp = rug = ""
        else:
            cpu = rp = rug = ""
        row = [ts] + g + [bp, ac, cpu, rp, rug]
        try:
            f.write(",".join(str(x) for x in row) + "\n")
            f.flush()
        except Exception:
            pass
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
