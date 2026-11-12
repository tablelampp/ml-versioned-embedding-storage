"""Result folders, CSV/JSON writers and the environment record shared by all experiments."""
import csv
import json
import os
import platform
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "Experimental_Results", "raw")
PROCESSED = os.path.join(ROOT, "Experimental_Results", "processed")
FIGURES = os.path.join(ROOT, "Experimental_Results", "figures")
SCRATCH = os.environ.get("G33_SCRATCH", os.path.join(ROOT, "Source_Code", "_scratch"))
for _d in (RAW, PROCESSED, FIGURES, SCRATCH):
    os.makedirs(_d, exist_ok=True)


# Writes a list of dicts as CSV; the first row's keys are the header unless fieldnames is given
def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if not rows:
        raise ValueError("no rows to write to " + path)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("wrote", os.path.relpath(path, ROOT), "(%d rows)" % len(rows))


# Writes an object as indented JSON with sorted keys
def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    print("wrote", os.path.relpath(path, ROOT))


# Collects Python/NumPy versions, platform, CPU and memory for the *_environment.json files
def environment():
    import numpy
    info = {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    # CPU model and memory come from /proc, which only Linux has
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as f:
            info["mem_total_kb"] = int(f.readline().split()[1])
    except OSError:
        pass
    return info
