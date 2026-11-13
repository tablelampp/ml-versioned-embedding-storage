"""Fills the measured numbers into the report text and writes Final_Report/report.tex.

Every <<key>> in part*.tex.in is replaced by that key's value in
Experimental_Results/processed/key_numbers.json; a missing key is an error, so the report cannot
quote a number that was not measured. Also writes Documentation/RESULTS_TRACEABILITY.md.

Usage: python3 build.py, then compile Final_Report/report.tex with pdflatex and bibtex.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KEY = json.load(open(os.path.join(ROOT, "Experimental_Results", "processed", "key_numbers.json")))
# Summary tables behind each key prefix, for the traceability table
SOURCES = {"exp1": "exp1_deletion_summary.csv, exp1_rows_per_user_summary.csv", "exp2": "exp2_metadata_summary.csv",
           "exp3": "exp3_sparse_delta_summary.csv", "exp4": "exp4_*.csv", "exp5": "exp5_*.csv", "zoo": "Datasets/model_zoo_manifest.csv"}


# Formats a key's value for LaTeX: thousands separators, short floats, escaped underscores
def fmt(v):
    if isinstance(v, bool):
        raise ValueError
    if isinstance(v, int):
        return "{:,}".format(v)
    if isinstance(v, float):
        if v == int(v) and abs(v) >= 100:
            return "{:,}".format(int(v))
        return repr(v) if abs(v) < 1e-3 and v != 0 else ("%s" % v)
    return str(v).replace("_", "\\_") if "\\" not in str(v) else str(v)


# Replaces one <<key>> and counts its use; unknown keys are collected and reported together
def sub(m):
    k = m.group(1)
    if k not in KEY:
        missing.add(k)
        return "??"
    used.setdefault(k, 0)
    used[k] += 1
    return fmt(KEY[k])


text = "".join(open(os.path.join(HERE, p)).read() for p in ("part1.tex.in", "part2.tex.in", "part3.tex.in"))
used, missing = {}, set()
out = re.sub(r"<<([^<>]+)>>", sub, text)
if missing:
    sys.exit("missing keys: " + ", ".join(sorted(missing)))
open(os.path.join(ROOT, "Final_Report", "report.tex"), "w").write(out)
print("wrote report.tex: %d values used %d times" % (len(used), sum(used.values())))

# Writes the traceability table: every key the report uses, its value and its source tables
lines = ["# Where every number in the report comes from", "",
         "Every measured value in `Final_Report/report.tex` is filled in from `Experimental_Results/processed/key_numbers.json`, "
         "which `Source_Code/plots/make_figures.py` writes from the summary tables in `Experimental_Results/processed/` "
         "(medians, or the stated statistic, over the raw runs in `Experimental_Results/raw/`).", "",
         "Chain: raw CSV (one row per run) -> processed CSV (summary) -> key_numbers.json -> report.", "",
         "Published values (e.g. 52 ms, 1.2 ms, 1.38x, 8.4 bits) are quoted from the papers directly in the report text; "
         "we did not measure them, so they are not listed here.", "",
         "Each entry below is a key in key_numbers.json, its value as printed in the report, and how often the report uses it."]
for prefix, source in SOURCES.items():
    keys = [k for k in sorted(used) if k.split("_")[0] == prefix]
    if keys:
        lines += ["", "## %s (from %s)" % (prefix, source), ""]
        for k in keys:
            value = fmt(KEY[k]).replace("\\_", "_").replace("\\times", "x")
            lines.append("- `%s` = %s (%s)" % (k, value, "used once" if used[k] == 1 else "used %d times" % used[k]))
lines.append("")
open(os.path.join(ROOT, "Documentation", "RESULTS_TRACEABILITY.md"), "w").write("\n".join(lines))
print("wrote RESULTS_TRACEABILITY.md")
