"""Turns the raw measurements into the report's summary tables, key numbers and figures.

Reads raw/*.csv; writes processed/*.csv (medians over repetitions), processed/key_numbers.json
(every number the report and slides quote) and figures/*.pdf, *.png.

Usage: python3 make_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import util

RAW, OUT, FIG = util.RAW, util.PROCESSED, util.FIGURES
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dddcd8"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 220, "pdf.fonttype": 3, "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})
# Every number the report quotes, filled in by the experiment functions below
KEY = {}


# Reads one raw CSV
def raw(name):
    return pd.read_csv(os.path.join(RAW, name))


# Saves a figure as PDF and PNG and closes it
def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight")
    plt.close(fig)
    print("figure", name)


# Writes a summary table to processed/
def table(df, name):
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    print("table ", name, "(%d rows)" % len(df))


# Returns the p-th percentile of a series
def q(s, p):
    return float(np.percentile(s, p))


# Returns the legend label for a page size in bytes
def kib(b):
    return {4096: "4 KiB pages", 65536: "64 KiB pages", 1048576: "1 MiB pages"}[b]


# Experiment 1: summarises the deletion runs, draws the reduction-factor figures and records key numbers
def exp1():
    d = raw("exp1_deletion_runs.csv")
    g = d.groupby(["page_target_bytes", "pattern", "fraction"]).agg(
        rows_deleted=("rows_deleted", "median"), pages_touched=("pages_touched", "median"),
        pages_total=("pages_total", "first"),
        data_reduction_median=("data_reduction_factor", "median"),
        data_reduction_min=("data_reduction_factor", "min"), data_reduction_max=("data_reduction_factor", "max"),
        total_reduction_median=("total_reduction_factor", "median"),
        footer_bytes=("inplace_footer_bytes_written", "first"), data_bytes_total=("data_bytes_total", "first"),
        file_bytes=("file_bytes", "first"),
        bytes_hashed_incremental=("bytes_hashed_incremental", "median"), bytes_hashed_full=("bytes_hashed_full", "first"),
        orphan_dictionary_entries=("orphan_dictionary_entries", "median"),
        seconds_inplace=("seconds_inplace", "median"), seconds_full_rewrite=("seconds_full_rewrite", "median"),
        repetitions=("rep", "count")).reset_index()
    table(g, "exp1_deletion_summary")
    # Reduction factor against deleted share, one panel per page size
    names = {"scattered": "random rows", "by_user": "whole users (about 50 rows each)", "one_range": "one block of rows"}
    colors = {"scattered": ORANGE, "by_user": BLUE, "one_range": AQUA}
    marks = {"scattered": "s", "by_user": "o", "one_range": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
    for ax, pb in zip(axes, sorted(g.page_target_bytes.unique())):
        fr = np.array(sorted(g.fraction.unique()))
        ax.plot(100 * fr, 1 / fr, color=MUTED, lw=1, ls="--", label="ideal: 1 / deleted share")
        for pat in ("one_range", "by_user", "scattered"):
            s = g[(g.page_target_bytes == pb) & (g.pattern == pat)].sort_values("fraction")
            ax.plot(100 * s.fraction, s.data_reduction_median, color=colors[pat], marker=marks[pat],
                    mec="white", mew=1, label=names[pat])
            ax.fill_between(100 * s.fraction, s.data_reduction_min, s.data_reduction_max, color=colors[pat], alpha=0.15, lw=0)
        ax.plot([2], [50], marker="*", ms=11, color=INK, ls="none", label="published: up to 50x at 2%")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.1, 0.5, 1, 2, 5, 10], ["0.1", "0.5", "1", "2", "5", "10"])
        ax.set_yticks([1, 10, 100, 1000], ["1x", "10x", "100x", "1000x"])
        ax.set_title(kib(pb))
        ax.set_xlabel("rows deleted (%)")
        ax.minorticks_off()
    axes[0].set_ylabel("less data rewritten than\na full rewrite (factor)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    save(fig, "fig_exp1_deletion")

    # Returns one summary value for (page size, pattern, fraction)
    def cell(pb, pat, f, col="data_reduction_median"):
        return float(g[(g.page_target_bytes == pb) & (g.pattern == pat) & (g.fraction == f)][col].iloc[0])
    for pb, tag in ((4096, "4k"), (65536, "64k"), (1048576, "1m")):
        for pat in ("one_range", "by_user", "scattered"):
            KEY["exp1_%s_%s_2pct_data_reduction" % (tag, pat)] = round(cell(pb, pat, 0.02), 1)
            KEY["exp1_%s_%s_2pct_total_reduction" % (tag, pat)] = round(cell(pb, pat, 0.02, "total_reduction_median"), 1)
    KEY["exp1_4k_one_range_01pct_data_reduction"] = round(cell(4096, "one_range", 0.001), 0)
    KEY["exp1_4k_by_user_01pct_data_reduction"] = round(cell(4096, "by_user", 0.001), 1)
    KEY["exp1_file_megabytes"] = round(float(g.file_bytes.iloc[0]) / 1e6, 1)
    KEY["exp1_footer_megabytes_4k"] = round(cell(4096, "one_range", 0.02, "footer_bytes") / 1e6, 2)
    KEY["exp1_orphan_handles_by_user_2pct"] = int(cell(4096, "by_user", 0.02, "orphan_dictionary_entries"))
    KEY["exp1_hash_incremental_megabytes_4k_one_range_2pct"] = round(cell(4096, "one_range", 0.02, "bytes_hashed_incremental") / 1e6, 2)
    KEY["exp1_hash_full_megabytes"] = round(cell(4096, "one_range", 0.02, "bytes_hashed_full") / 1e6, 1)
    KEY["exp1_seconds_inplace_4k_one_range_2pct"] = round(cell(4096, "one_range", 0.02, "seconds_inplace"), 2)
    KEY["exp1_seconds_full_4k_one_range_2pct"] = round(cell(4096, "one_range", 0.02, "seconds_full_rewrite"), 2)
    KEY["exp1_pages_touched_4k_by_user_2pct"] = "%d of %d" % (cell(4096, "by_user", 0.02, "pages_touched"), cell(4096, "by_user", 0.02, "pages_total"))
    KEY["exp1_pages_touched_4k_one_range_2pct"] = "%d of %d" % (cell(4096, "one_range", 0.02, "pages_touched"), cell(4096, "one_range", 0.02, "pages_total"))
    KEY["exp1_pages_touched_4k_scattered_2pct"] = "%d of %d" % (cell(4096, "scattered", 0.02, "pages_touched"), cell(4096, "scattered", 0.02, "pages_total"))

    # Rows-per-user sweep: whole-user deletes of 2% as users get larger
    s = raw("exp1_rows_per_user_sweep.csv")
    gs = s.groupby(["mean_rows_per_user", "page_target_bytes"]).agg(
        users=("users", "first"), actual_fraction=("actual_fraction", "median"),
        data_reduction_median=("data_reduction_factor", "median"), data_reduction_min=("data_reduction_factor", "min"),
        data_reduction_max=("data_reduction_factor", "max"), repetitions=("rep", "count")).reset_index()
    table(gs, "exp1_rows_per_user_summary")
    # Leaves out 100,000 rows per user: with only 41 users, a 2% target cannot be hit
    plotted = gs[gs.mean_rows_per_user <= 10_000]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for pb, c, m in ((4096, BLUE, "o"), (65536, ORANGE, "s"), (1048576, AQUA, "^")):
        t = plotted[plotted.page_target_bytes == pb]
        ax.plot(t.mean_rows_per_user, t.data_reduction_median, color=c, marker=m, mec="white", mew=1, label=kib(pb))
        ax.fill_between(t.mean_rows_per_user, t.data_reduction_min, t.data_reduction_max, color=c, alpha=0.15, lw=0)
    ax.axhline(50, color=MUTED, lw=1, ls="--")
    ax.text(11, 54, "ideal for 2%: 50x", color=MUTED, fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50], ["1x", "2x", "5x", "10x", "20x", "50x"])
    ax.set_ylim(0.9, 80)
    ax.minorticks_off()
    ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    ax.set_xlabel("average rows per user")
    ax.set_ylabel("less data rewritten (factor)")
    ax.set_title("Deleting 2% of rows, whole users at a time")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "fig_exp1_rows_per_user")
    for r in plotted.itertuples():
        KEY["exp1_sweep_%d_rows_%s" % (r.mean_rows_per_user, {4096: "4k", 65536: "64k", 1048576: "1m"}[r.page_target_bytes])] = round(r.data_reduction_median, 1)


# Experiment 2: summarises the footer timings, draws both panels and records key numbers
def exp2():
    d = raw("exp2_metadata_runs.csv")
    g = d.groupby(["format", "columns", "row_groups", "statistics"]).agg(
        footer_bytes=("footer_bytes", "first"), ms_total_median=("ms_total", "median"),
        ms_total_p25=("ms_total", lambda s: q(s, 25)), ms_total_p75=("ms_total", lambda s: q(s, 75)),
        ms_read_median=("ms_read_footer", "median"), ms_parse_median=("ms_parse", "median"),
        ms_lookup_median=("ms_lookup", "median"), runs=("run", "count")).reset_index()
    table(g, "exp2_metadata_summary")
    # (a) lookup time for both footers with one row group; (b) what drives the Parquet parse time
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    main = g[(g.row_groups == 1) & (g.statistics == True)]
    for fmt, c, m, lab in (("parquet", ORANGE, "s", "Parquet footer (hyparquet reader)"), ("flat", BLUE, "o", "flat footer (ours)")):
        t = main[main.format == fmt].sort_values("columns")
        ax.plot(t["columns"], t.ms_total_median, color=c, marker=m, mec="white", mew=1, label=lab)
        ax.fill_between(t["columns"], t.ms_total_p25, t.ms_total_p75, color=c, alpha=0.2, lw=0)
    ax.plot([10000], [52], marker="*", ms=11, color=INK, ls="none", label="published: Parquet 52 ms")
    ax.plot([10000], [1.2], marker="P", ms=8, color=INK, ls="none", label="published: Bullion 1.2 ms")
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xlabel("columns in the file")
    ax.set_ylabel("time to locate one column (ms)")
    ax.set_title("(a) Time, one row group")
    ax.set_xticks([1000, 5000, 10000, 15000, 20000], ["1,000", "5,000", "10,000", "15,000", "20,000"])
    ha, la = ax.get_legend_handles_labels()
    ax = axes[1]
    for (rg, st), ls, lab in (((1, True), "-", "1 row group, with statistics"), ((4, True), "--", "4 row groups, with statistics"),
                              ((1, False), ":", "1 row group, no statistics")):
        t = g[(g.format == "parquet") & (g.row_groups == rg) & (g.statistics == st)].sort_values("columns")
        ax.plot(t["columns"], t.ms_parse_median, color=ORANGE, ls=ls, marker="s", mec="white", mew=1, label=lab)
    ax.set_xlabel("columns in the file")
    ax.set_ylabel("Parquet footer parse time (ms)")
    ax.set_title("(b) Parse time by footer layout")
    ax.set_xticks([1000, 5000, 10000, 15000, 20000], ["1,000", "5,000", "10,000", "15,000", "20,000"])
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_ylim(0, None)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(ha, la, loc="lower left", ncol=2, bbox_to_anchor=(0.04, -0.03), fontsize=7.5)
    save(fig, "fig_exp2_metadata")

    # Returns one summary value for (format, columns, row groups, statistics)
    def cell(fmt, n, col, rg=1, st=True):
        return float(g[(g.format == fmt) & (g["columns"] == n) & (g.row_groups == rg) & (g.statistics == st)][col].iloc[0])
    for n in (1000, 10000, 20000):
        KEY["exp2_parquet_ms_%d" % n] = round(cell("parquet", n, "ms_total_median"), 1)
        KEY["exp2_flat_ms_%d" % n] = round(cell("flat", n, "ms_total_median"), 3)
        KEY["exp2_parquet_footer_kb_%d" % n] = round(cell("parquet", n, "footer_bytes") / 1e3)
        KEY["exp2_flat_footer_kb_%d" % n] = round(cell("flat", n, "footer_bytes") / 1e3)
    KEY["exp2_parquet_ms_10000_4rg"] = round(cell("parquet", 10000, "ms_total_median", rg=4), 1)
    KEY["exp2_parquet_ms_10000_nostats"] = round(cell("parquet", 10000, "ms_total_median", st=False), 1)
    KEY["exp2_flat_ms_10000_4rg"] = round(cell("flat", 10000, "ms_total_median", rg=4), 3)
    KEY["exp2_flat_ms_20000_4rg"] = round(cell("flat", 20000, "ms_total_median", rg=4), 3)
    KEY["exp2_speedup_10000"] = round(cell("parquet", 10000, "ms_total_median") / cell("flat", 10000, "ms_total_median"))
    KEY["exp2_parquet_growth_1000_to_20000"] = round(cell("parquet", 20000, "ms_total_median") / cell("parquet", 1000, "ms_total_median"), 1)
    KEY["exp2_flat_growth_1000_to_20000"] = round(cell("flat", 20000, "ms_total_median") / cell("flat", 1000, "ms_total_median"), 1)
    KEY["exp2_flat_read_share_20000"] = round(cell("flat", 20000, "ms_read_median") / cell("flat", 20000, "ms_total_median"), 2)


# Experiment 3: summarises the list encodings, draws ratios and the extra gain over ZSTD, records key numbers
def exp3():
    d = raw("exp3_sparse_delta_runs.csv")
    g = d.groupby(["sweep", "list_length", "new_ids_per_row", "method"]).agg(
        rows=("rows", "first"), bytes_per_row_median=("bytes_per_row", "median"),
        ratio_median=("ratio_vs_plain", "median"), ratio_min=("ratio_vs_plain", "min"),
        ratio_max=("ratio_vs_plain", "max"), repetitions=("rep", "count")).reset_index()
    table(g, "exp3_sparse_delta_summary")
    # Returns one summary value for (list length, new ids per row, method)
    def cell(L, new, mth, col="ratio_median"):
        return float(g[(g.list_length == L) & (g.new_ids_per_row == new) & (g.method == mth)][col].iloc[0])
    for new in (0.25, 1, 4, 16, 64, 256):
        tag = str(new).replace(".", "p")
        for mth in ("plain_zstd", "bullion_delta", "bullion_delta_zstd", "dict_bitpack_zstd"):
            KEY["exp3_L256_new%s_%s" % (tag, mth)] = round(cell(256, new, mth), 1)
        KEY["exp3_L256_new%s_gain" % tag] = round(cell(256, new, "plain_zstd", "bytes_per_row_median") / cell(256, new, "bullion_delta_zstd", "bytes_per_row_median"), 2)
    for L in (16, 64, 1024):
        KEY["exp3_L%d_new1_gain" % L] = round(cell(L, 1, "plain_zstd", "bytes_per_row_median") / cell(L, 1, "bullion_delta_zstd", "bytes_per_row_median"), 2)
        KEY["exp3_L%d_new1_delta_zstd" % L] = round(cell(L, 1, "bullion_delta_zstd"), 1)
    KEY["exp3_L256_new1_bytes_per_row_plain"] = round(cell(256, 1, "plain", "bytes_per_row_median"))
    KEY["exp3_L256_new1_bytes_per_row_delta_zstd"] = round(cell(256, 1, "bullion_delta_zstd", "bytes_per_row_median"), 1)
    KEY["exp3_L256_new1_bytes_per_row_plain_zstd"] = round(cell(256, 1, "plain_zstd", "bytes_per_row_median"), 1)


# Experiment 4: summarises every NeurStore result, draws its figures and records key numbers
def exp4():
    # Compression ratio of the whole collection by method and collection size
    sc = raw("exp4_storage_scaling.csv")
    g = sc.groupby(["models", "method"]).agg(bytes_median=("bytes", "median"), ratio_median=("compression_ratio", "median"),
                                             ratio_min=("compression_ratio", "min"), ratio_max=("compression_ratio", "max"),
                                             orders=("order_seed", "count")).reset_index()
    table(g, "exp4_storage_scaling_summary")
    full = g[g.models == g.models.max()].set_index("method")
    KEY["exp4_models"] = int(g.models.max())
    KEY["exp4_raw_megabytes"] = round(float(full.loc["raw float32", "bytes_median"]) / 1e6, 1)
    for mth, tag in (("ZSTD", "zstd"), ("ELF-style", "elf"), ("uniform quantization", "uniform"), ("NeurStore (re-impl.)", "neurstore")):
        KEY["exp4_ratio_%s" % tag] = round(float(full.loc[mth, "ratio_median"]), 2)
    KEY["exp4_neurstore_megabytes"] = round(float(full.loc["NeurStore (re-impl.)", "bytes_median"]) / 1e6, 1)
    KEY["exp4_neurstore_vs_elf_space"] = round(float(full.loc["NeurStore (re-impl.)", "bytes_median"] / full.loc["ELF-style", "bytes_median"]), 2)
    for n in sorted(g.models.unique()):
        KEY["exp4_ratio_neurstore_%d_models" % n] = round(float(g[(g.models == n) & (g.method == "NeurStore (re-impl.)")].ratio_median.iloc[0]), 2)

    # Ratio against the share of related models
    share = raw("exp4_related_share.csv")
    gs = share.groupby("target_share_related").agg(actual_share=("actual_share_related", "median"),
                                                   neurstore=("ratio_neurstore", "median"), neurstore_min=("ratio_neurstore", "min"),
                                                   neurstore_max=("ratio_neurstore", "max"), elf_style=("ratio_elf_style", "median"),
                                                   zstd=("ratio_zstd", "median"), repetitions=("rep", "count")).reset_index()
    table(gs, "exp4_related_share_summary")
    for r in gs.itertuples():
        KEY["exp4_share_%d_neurstore" % round(100 * r.target_share_related)] = round(r.neurstore, 2)

    # (a) published vs reproduced ratios; (b) effect of related models
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    labels = ["ZSTD", "ELF", "NeurStore"]
    pub = [1.10, 1.32, 1.38]
    ours = [KEY["exp4_ratio_zstd"], KEY["exp4_ratio_elf"], KEY["exp4_ratio_neurstore"]]
    x = np.arange(3)
    ax.bar(x - 0.17, np.array(pub) - 1, bottom=1, width=0.3, color=MUTED, label="published (800 models, 361 GB)")
    ax.bar(x + 0.17, np.array(ours) - 1, bottom=1, width=0.3, color=BLUE, label="reproduced (144 small models, re-implementation)")
    for xi, (p, o) in enumerate(zip(pub, ours)):
        ax.text(xi - 0.17, p + 0.015, "%.2f" % p, ha="center", fontsize=7.5)
        ax.text(xi + 0.17, o + 0.015, "%.2f" % o, ha="center", fontsize=7.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(1.0, 1.95)
    ax.set_ylabel("compression ratio (1.0 = no saving)")
    ax.set_title("(a) Whole collection")
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[1]
    ax.plot(100 * gs.actual_share, gs.neurstore, color=BLUE, marker="o", mec="white", mew=1, label="NeurStore (re-impl.)")
    ax.fill_between(100 * gs.actual_share, gs.neurstore_min, gs.neurstore_max, color=BLUE, alpha=0.15, lw=0)
    ax.plot(100 * gs.actual_share, gs.elf_style, color=AQUA, marker="^", mec="white", mew=1, label="ELF-style")
    ax.plot(100 * gs.actual_share, gs.zstd, color=ORANGE, marker="s", mec="white", mew=1, label="ZSTD")
    ax.axhline(1.38, color=MUTED, lw=1, ls="--")
    ax.text(101, 1.385, "published\nNeurStore 1.38", color=MUTED, fontsize=7, va="bottom", ha="right")
    ax.set_xlabel("models that belong to a fine-tuning family (%)")
    ax.set_ylabel("compression ratio")
    ax.set_title("(b) Effect of related models")
    ax.set_ylim(1.0, 1.95)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.tight_layout()
    save(fig, "fig_exp4_ratio")

    # Per-model ratios by fine-tuning kind
    pm = raw("exp4_per_model.csv")
    kinds = pm.groupby("kind").agg(models=("model_id", "count"), ratio_neurstore_median=("ratio_neurstore", "median"),
                                   ratio_neurstore_min=("ratio_neurstore", "min"), ratio_neurstore_max=("ratio_neurstore", "max"),
                                   mean_delta_bits=("mean_delta_bits", "mean"), max_delta_range=("max_delta_range", "max"),
                                   ratio_elf_style=("ratio_elf_style", "median"), ratio_zstd=("ratio_zstd", "median")).reset_index()
    table(kinds, "exp4_per_model_by_kind")
    for r in kinds.itertuples():
        KEY["exp4_kind_%s_ratio" % r.kind.replace(" ", "_")] = round(r.ratio_neurstore_median, 2)
        KEY["exp4_kind_%s_bits" % r.kind.replace(" ", "_")] = round(r.mean_delta_bits, 1)
    KEY["exp4_per_model_share_above_1p4"] = round(float((pm.ratio_neurstore > 1.4).mean()), 2)
    KEY["exp4_per_model_max_ratio"] = round(float(pm.ratio_neurstore.max()), 2)
    KEY["exp4_per_model_min_ratio"] = round(float(pm.ratio_neurstore.min()), 2)
    KEY["exp4_per_model_elf_max"] = round(float(pm.ratio_elf_style.max()), 3)

    # Exact copy of a stored model
    dup = raw("exp4_duplicate_model.csv")
    table(dup, "exp4_duplicate_model")
    KEY["exp4_duplicate_bits_per_weight_min"] = round(float(dup.copy_bits_per_weight.min()), 1)
    KEY["exp4_duplicate_bits_per_weight_max"] = round(float(dup.copy_bits_per_weight.max()), 1)
    KEY["exp4_duplicate_ratio_mean"] = round(float(dup.copy_ratio.mean()), 2)

    # Similarity threshold sweep: where the bytes go and the resulting ratio
    tau = raw("exp4_tau_sweep.csv")
    table(tau, "exp4_tau_sweep")
    a = tau[tau.subset == "all models"].sort_values("tau")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    x = np.arange(len(a))
    ax.bar(x, a.delta_bytes / 1e6, width=0.62, color=BLUE, label="quantized deltas")
    ax.bar(x, a.index_bytes / 1e6, width=0.62, bottom=a.delta_bytes / 1e6 + 0.6, color=ORANGE, label="base tensors (index)")
    ax.set_xticks(x, ["%g" % t for t in a.tau], rotation=45, ha="right")
    ax.set_xlabel("similarity threshold")
    ax.set_ylabel("stored size (MB)")
    ax.set_title("(a) Stored size by component")
    ax.legend(fontsize=7.5, loc="lower left", facecolor="white", framealpha=0.9, frameon=True, edgecolor="none")
    ax = axes[1]
    for sub, c, m in (("all models", BLUE, "o"), ("families only", AQUA, "^")):
        t = tau[tau.subset == sub].sort_values("tau")
        ax.plot(np.arange(len(t)), t.compression_ratio, color=c, marker=m, mec="white", mew=1, label=sub)
    ax.axvline(list(a.tau).index(0.16), color=MUTED, lw=1, ls="--")
    ax.text(list(a.tau).index(0.16) + 0.15, 1.385, "paper's best: 0.16", ha="left", fontsize=7, color=MUTED)
    ax.set_xticks(x, ["%g" % t for t in a.tau], rotation=45, ha="right")
    ax.set_xlabel("similarity threshold")
    ax.set_ylabel("compression ratio")
    ax.set_title("(b) Compression ratio")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_exp4_tau")
    best = a.loc[a.compression_ratio.idxmax()]
    KEY["exp4_tau_best"] = float(best.tau)
    KEY["exp4_tau_best_ratio"] = round(float(best.compression_ratio), 2)
    for t in (0.0025, 0.01, 0.08, 0.16, 0.64, 1.28, 2.56):
        r = a[a.tau == t].iloc[0]
        KEY["exp4_tau_%g_ratio" % t] = round(float(r.compression_ratio), 2)
        KEY["exp4_tau_%g_bases" % t] = int(r.base_tensors)

    # Tolerance sweep: accuracy change and storage
    tol = raw("exp4_tolerance_sweep.csv")
    gt = tol.groupby("tolerance").agg(models=("model_id", "count"), stored_megabytes=("stored_bytes", lambda s: s.sum() / 1e6),
                                      raw_megabytes=("raw_bytes", lambda s: s.sum() / 1e6),
                                      mean_abs_accuracy_change=("abs_accuracy_change", "mean"),
                                      max_abs_accuracy_change=("abs_accuracy_change", "max"),
                                      models_with_changed_predictions=("predictions_changed", lambda s: int((s > 0).sum())),
                                      mean_predictions_changed=("predictions_changed", "mean")).reset_index()
    gt["compression_ratio"] = gt.raw_megabytes / gt.stored_megabytes
    table(gt, "exp4_tolerance_summary")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    xs = np.arange(len(gt))
    lab = ["6e-8" if t < 1e-7 else ("%g" % t) for t in gt.tolerance]
    ax = axes[0]
    ax.plot(xs, 100 * gt.mean_abs_accuracy_change, color=BLUE, marker="o", mec="white", mew=1, label="average over 144 models")
    ax.plot(xs, 100 * gt.max_abs_accuracy_change, color=ORANGE, marker="s", mec="white", mew=1, label="worst model")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_yticks([0, 0.01, 0.1, 1, 10, 100], ["0", "0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_xticks(xs, lab, rotation=45, ha="right")
    ax.set_xlabel("precision tolerance")
    ax.set_ylabel("absolute accuracy change (points)")
    ax.set_title("(a) Accuracy")
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[1]
    ax.plot(xs, gt.compression_ratio, color=BLUE, marker="o", mec="white", mew=1)
    ax.set_xticks(xs, lab, rotation=45, ha="right")
    ax.set_xlabel("precision tolerance")
    ax.set_ylabel("compression ratio")
    ax.set_ylim(0, None)
    ax.set_title("(b) Compression ratio")
    fig.tight_layout()
    save(fig, "fig_exp4_tolerance")
    for r in gt.itertuples():
        tag = "p0" if r.tolerance < 1e-7 else ("%g" % r.tolerance)
        KEY["exp4_tol_%s_ratio" % tag] = round(r.compression_ratio, 2)
        KEY["exp4_tol_%s_mean_acc_change_points" % tag] = round(100 * r.mean_abs_accuracy_change, 3)
        KEY["exp4_tol_%s_max_acc_change_points" % tag] = round(100 * r.max_abs_accuracy_change, 2)
        KEY["exp4_tol_%s_models_changed" % tag] = int(r.models_with_changed_predictions)

    # Flexible loading: bits skipped per tensor and accuracy change per model
    fl = raw("exp4_flexible_loading.csv")
    bits = raw("exp4_flexible_bits.csv")
    KEY["exp4_flex_mean_saved_bits_per_tensor"] = round(float(bits.saved_bits.mean()), 1)
    KEY["exp4_flex_mean_saved_bits_weighted"] = round(float((bits.saved_bits * bits["values"]).sum() / bits["values"].sum()), 1)
    KEY["exp4_flex_mean_stored_bits_weighted"] = round(float((bits.stored_bits * bits["values"]).sum() / bits["values"].sum()), 1)
    KEY["exp4_flex_tensors_saving_zero"] = round(float((bits.saved_bits == 0).mean()), 3)
    KEY["exp4_flex_models_within_1pct"] = "%d of %d" % ((fl.abs_accuracy_change_flexible <= 0.01).sum(), len(fl))
    KEY["exp4_flex_models_unchanged_accuracy"] = "%d of %d" % ((fl.abs_accuracy_change_flexible == 0).sum(), len(fl))
    KEY["exp4_flex_models_changed_prediction"] = int((fl.predictions_changed_flexible > 0).sum())
    KEY["exp4_flex_max_acc_change_points"] = round(100 * float(fl.abs_accuracy_change_flexible.max()), 2)
    KEY["exp4_flex_mean_acc_change_points"] = round(100 * float(fl.abs_accuracy_change_flexible.mean()), 3)
    KEY["exp4_flex_max_weight_deviation"] = float("%.2g" % fl.max_weight_deviation_flexible.max())
    KEY["exp4_full_models_changed_accuracy"] = int((fl.abs_accuracy_change_full > 0).sum())
    table(pd.DataFrame([{k: v for k, v in KEY.items() if k.startswith("exp4_flex") or k.startswith("exp4_full")}]), "exp4_flexible_loading_summary")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    cnt = bits.groupby("saved_bits")["tensor"].count()
    ax.bar(cnt.index, 100 * cnt.values / cnt.sum(), width=0.6, color=BLUE)
    ax.axvline(bits.saved_bits.mean(), color=INK, lw=1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.text(bits.saved_bits.mean() - 0.2, ax.get_ylim()[1] * 0.93, "average %.1f" % bits.saved_bits.mean(), fontsize=7.5, ha="right")
    ax.set_xticks(range(0, int(bits.saved_bits.max()) + 1, 2))
    ax.set_xlabel("bits not loaded per weight")
    ax.set_ylabel("tensors (%)")
    ax.set_title("(a) Bits saved by 8-bit loading")
    ax = axes[1]
    ch = 100 * fl.abs_accuracy_change_flexible
    edges = [-0.001, 0.0001, 0.2, 0.4, 0.6, 0.8, 1.0]
    labs = ["0", "0.19", "0.37", "0.56", "0.74", "0.93"]
    cntc = np.histogram(ch, bins=edges)[0]
    ax.bar(range(len(cntc)), cntc, width=0.6, color=BLUE)
    for i, v in enumerate(cntc):
        ax.text(i, v + 1, str(int(v)), ha="center", fontsize=7.5)
    ax.set_xticks(range(len(cntc)), labs)
    ax.set_xlabel("absolute accuracy change (points)")
    ax.set_ylabel("models")
    ax.set_title("(b) Accuracy change with 8-bit loading")
    fig.tight_layout()
    save(fig, "fig_exp4_flexible")

    # Largest error over the tolerance for the three quantization formulas
    eb = raw("exp4_error_bound.csv")
    ge = eb.groupby(["quantizer", "nbit"]).agg(max_error_over_tolerance=("max_error_over_tolerance", "max"),
                                               tensors=("tensors", "sum"), values_not_fitting=("values_not_fitting_in_nbit", "sum")).reset_index()
    table(ge, "exp4_error_bound_by_bit_width")
    gq = eb.groupby(["quantizer", "tolerance"]).agg(max_error_over_tolerance=("max_error_over_tolerance", "max"),
                                                    values_not_fitting=("values_not_fitting_in_nbit", "sum")).reset_index()
    table(gq, "exp4_error_bound_by_tolerance")
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    for qn, c, m, lab in (("paper_floor", ORANGE, "s", "paper, as printed (floor)"), ("code", BLUE, "o", "released code"),
                          ("paper_round", AQUA, "^", "paper with rounding")):
        t = ge[ge.quantizer == qn].sort_values("nbit")
        ax.plot(t.nbit, t.max_error_over_tolerance, color=c, marker=m, mec="white", mew=1, label=lab, ls="-" if qn != "paper_round" else "--")
    ax.axhline(1, color=INK, lw=1)
    ax.text(21.3, 1.08, "promised bound", fontsize=7.5, ha="right")
    ax.set_xticks(range(1, int(ge.nbit.max()) + 1, 2))
    ax.set_xlabel("bits per value chosen for the delta")
    ax.set_ylabel("largest error / tolerance")
    ax.set_title("Largest error relative to the tolerance")
    ax.set_ylim(0, 3.0)
    ax.legend(fontsize=7.5, loc="lower left", ncol=1)
    fig.tight_layout()
    save(fig, "fig_exp4_error_bound")
    for qn in ("code", "paper_floor", "paper_round"):
        KEY["exp4_err_%s_max" % qn] = round(float(ge[ge.quantizer == qn].max_error_over_tolerance.max()), 2)
        p0 = gq[(gq.quantizer == qn) & (gq.tolerance < 1e-7)]
        KEY["exp4_err_%s_at_default" % qn] = round(float(p0.max_error_over_tolerance.iloc[0]), 3)
        KEY["exp4_overflow_%s" % qn] = int(ge[ge.quantizer == qn].values_not_fitting.sum())
    code_8bit_or_more = ge[(ge.quantizer == "code") & (ge.nbit >= 8)]
    KEY["exp4_err_code_max_at_8_bits_or_more"] = round(float(code_8bit_or_more.max_error_over_tolerance.max()), 3)

    # The paper's threshold rule against the released code's random rule
    rc = raw("exp4_rule_comparison.csv")
    table(rc, "exp4_rule_comparison")
    code = rc[rc.rule == "code"]
    KEY["exp4_rule_code_ratio_min"] = round(float(code.compression_ratio.min()), 2)
    KEY["exp4_rule_code_ratio_max"] = round(float(code.compression_ratio.max()), 2)
    KEY["exp4_rule_code_bases_min"] = int(code.base_tensors.min())
    KEY["exp4_rule_code_bases_max"] = int(code.base_tensors.max())
    KEY["exp4_rule_paper_bases"] = int(rc[rc.rule == "paper"].base_tensors.iloc[0])

    # Agreement between the authors' classes and our re-implementation
    with open(os.path.join(RAW, "exp4_crosscheck_summary.json")) as f:
        cc = json.load(f)
    rows = []
    for k in ("2^-24", "1e-5", "1e-3"):
        rows.append(dict(tolerance=k, **cc[k]))
        KEY["exp4_cross_%s_authors_err" % k] = round(cc[k]["authors_max_error_over_tolerance"], 2)
    table(pd.DataFrame(rows), "exp4_crosscheck_summary")
    KEY["exp4_cross_tensors"] = cc["2^-24"]["tensors"]
    KEY["exp4_cross_same_decisions"] = min(cc[k]["same_new_base_decision"] for k in ("2^-24", "1e-5", "1e-3"))
    KEY["exp4_cross_same_bit_width"] = min(cc[k]["same_bit_width"] for k in ("2^-24", "1e-5", "1e-3"))
    KEY["exp4_cross_same_bytes"] = min(cc[k]["same_packet_bytes"] for k in ("2^-24", "1e-5", "1e-3"))
    KEY["exp4_cross_base_tensors"] = cc["2^-24"]["authors_base_tensors"]
    KEY["exp4_cross_throughput_min"] = round(min(cc[k]["authors_throughput_MB_per_s"] for k in ("2^-24", "1e-5", "1e-3")))
    KEY["exp4_cross_throughput_max"] = round(max(cc[k]["authors_throughput_MB_per_s"] for k in ("2^-24", "1e-5", "1e-3")))

    # Size and accuracy of the model collection
    man = pd.read_csv(os.path.join(util.ROOT, "Datasets", "model_zoo_manifest.csv"))
    KEY["zoo_models"] = len(man)
    KEY["zoo_singletons"] = int((man.role == "singleton").sum())
    KEY["zoo_bases"] = int((man.role == "base").sum())
    KEY["zoo_variants"] = int((man.role == "variant").sum())
    KEY["zoo_mean_accuracy"] = round(100 * float(man.test_accuracy.mean()), 1)
    KEY["zoo_min_accuracy"] = round(100 * float(man.test_accuracy.min()), 1)
    KEY["zoo_parameters_millions"] = round(float(man.parameters.sum()) / 1e6, 1)


# Experiment 5: summarises the extension's results, draws its figures and records key numbers
def exp5():
    d = raw("exp5_retrained_embeddings.csv")
    dr = raw("exp5_drift_of_regimes.csv")
    gd = dr.groupby("regime").agg(relative_change_median=("relative_change", "median"),
                                  max_abs_change_median=("max_abs_change", "median"),
                                  value_range_median=("value_range", "median")).reset_index()
    table(gd, "exp5_change_between_versions")
    g = d.groupby(["regime", "target", "matching", "method"]).agg(
        tolerance=("tolerance", "median"), bits_median=("bits_per_value", "median"),
        bits_p25=("bits_per_value", lambda s: q(s, 25)), bits_p75=("bits_per_value", lambda s: q(s, 75)),
        max_error=("max_error", "max"), rmse=("rmse", "median"), recall_at_10=("recall_at_10", "mean"),
        recall_min=("recall_at_10", "min"), measurements=("seed", "count")).reset_index()
    table(g, "exp5_retrained_embeddings_summary")
    order = ["light", "medium", "heavy", "retrain"]
    for r in gd.itertuples():
        KEY["exp5_%s_relative_change" % r.regime] = round(r.relative_change_median, 3)
        KEY["exp5_%s_max_abs_change" % r.regime] = round(r.max_abs_change_median, 3)

    # Returns one summary value for (regime, target format, tolerance matching, method)
    def cell(reg, target, matching, method, col="bits_median"):
        t = g[(g.regime == reg) & (g.target == target) & (g.matching == matching) & (g.method == method)]
        return float(t[col].iloc[0])
    # One row per (regime, format) with every number the report's main table needs
    rec = []
    for reg in order:
        for target in ("FP16", "BF16", "FP8"):
            row = {"regime": reg, "target": target, "fixed_bits": {"FP16": 16, "BF16": 16, "FP8": 8}[target],
                   "fixed_zstd_bits": cell(reg, target, "same max error", target + " + ZSTD"),
                   "fixed_max_error": cell(reg, target, "same max error", target, "max_error"),
                   "fixed_rmse": cell(reg, target, "same max error", target, "rmse"),
                   "fixed_recall": cell(reg, target, "same max error", target, "recall_at_10")}
            for matching, tag in (("same max error", "maxerr"), ("same RMS error", "rms")):
                row["tolerance_%s" % tag] = cell(reg, target, matching, "DQ (ours)", "tolerance")
                for mth, mt in (("UQ", "uq"), ("UQ + ZSTD", "uq_zstd"), ("DQ (ours)", "dq"), ("DQ (ours) + ZSTD", "dq_zstd")):
                    row["%s_bits_%s" % (mt, tag)] = cell(reg, target, matching, mth)
                row["dq_recall_%s" % tag] = cell(reg, target, matching, "DQ (ours)", "recall_at_10")
                row["dq_rmse_%s" % tag] = cell(reg, target, matching, "DQ (ours)", "rmse")
                row["dq_max_error_%s" % tag] = cell(reg, target, matching, "DQ (ours)", "max_error")
                row["uq_recall_%s" % tag] = cell(reg, target, matching, "UQ", "recall_at_10")
            rec.append(row)
    rec = pd.DataFrame(rec)
    table(rec, "exp5_main_table")
    for r in rec.itertuples():
        p = "exp5_%s_%s_" % (r.regime, r.target)
        KEY[p + "fixed_zstd_bits"] = round(r.fixed_zstd_bits, 1)
        KEY[p + "fixed_recall"] = round(r.fixed_recall, 4)
        KEY[p + "fixed_max_error"] = float("%.2g" % r.fixed_max_error)
        KEY[p + "fixed_rmse"] = float("%.2g" % r.fixed_rmse)
        for tag in ("maxerr", "rms"):
            KEY[p + "uq_bits_" + tag] = round(getattr(r, "uq_bits_" + tag), 1)
            KEY[p + "uq_zstd_bits_" + tag] = round(getattr(r, "uq_zstd_bits_" + tag), 1)
            KEY[p + "dq_bits_" + tag] = round(getattr(r, "dq_bits_" + tag), 1)
            KEY[p + "dq_zstd_bits_" + tag] = round(getattr(r, "dq_zstd_bits_" + tag), 1)
            KEY[p + "dq_recall_" + tag] = round(getattr(r, "dq_recall_" + tag), 4)
            KEY[p + "dq_rmse_" + tag] = float("%.2g" % getattr(r, "dq_rmse_" + tag))
            KEY[p + "tolerance_" + tag] = float("%.2g" % getattr(r, "tolerance_" + tag))
    KEY["exp5_items"] = int(d["items"].iloc[0])
    KEY["exp5_dim"] = int(d["dim"].iloc[0])

    # Controlled change sweep
    sw = raw("exp5_change_sweep.csv")
    gs = sw.groupby(["relative_change_target", "target"]).agg(
        relative_change=("relative_change", "median"), tolerance=("tolerance", "median"), bits_fixed=("bits_fixed", "first"),
        bits_fixed_zstd=("bits_fixed_zstd", "median"), bits_uq=("bits_uq", "median"), bits_uq_zstd=("bits_uq_zstd", "median"),
        bits_dq=("bits_dq", "median"), bits_dq_zstd=("bits_dq_zstd", "median"), seeds=("seed", "count")).reset_index()
    table(gs, "exp5_change_sweep_summary")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))
    for ax, target in zip(axes, ("FP16", "BF16", "FP8")):
        t = gs[gs.target == target].sort_values("relative_change")
        ax.plot(100 * t.relative_change, t.bits_fixed, color=INK, lw=1, label="fixed format")
        ax.plot(100 * t.relative_change, t.bits_uq_zstd, color=YELLOW, marker="D", mec="white", mew=1, label="no delta (UQ) + ZSTD")
        ax.plot(100 * t.relative_change, t.bits_dq, color=AQUA, marker="^", mec="white", mew=1, label="delta (DQ, ours)")
        ax.plot(100 * t.relative_change, t.bits_dq_zstd, color=BLUE, marker="o", mec="white", mew=1, label="delta (DQ, ours) + ZSTD")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_title("as accurate as " + target)
        ax.set_xlabel("relative change between versions (%)")
    axes[0].set_ylabel("bits per stored value")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_exp5_change_sweep")
    for r in gs.itertuples():
        p = "exp5_sweep_%s_%g_" % (r.target, r.relative_change_target)
        KEY[p + "dq"] = round(r.bits_dq, 1)
        KEY[p + "dq_zstd"] = round(r.bits_dq_zstd, 1)
        KEY[p + "uq"] = round(r.bits_uq, 1)
        KEY[p + "uq_zstd"] = round(r.bits_uq_zstd, 1)
    # Records the smallest change at which DQ no longer beats UQ
    for target in ("FP16", "BF16", "FP8"):
        t = gs[gs.target == target].sort_values("relative_change_target")
        worse = t[t.bits_dq_zstd >= t.bits_uq_zstd - 0.05]
        KEY["exp5_sweep_%s_no_gain_from_change" % target] = float(worse.relative_change_target.min()) if len(worse) else None

    # Completely replaced items
    rp = raw("exp5_replaced_items.csv")
    gr = rp.groupby(["changed_fraction", "layout", "page_rows"]).agg(bits_dq=("bits_dq", "median"), bits_dq_zstd=("bits_dq_zstd", "median"),
                                                                    seeds=("seed", "count")).reset_index()
    table(gr, "exp5_replaced_items_summary")
    for r in gr.itertuples():
        if r.page_rows in (64, 1024):
            p = "exp5_replaced_%g_%s_%d_" % (r.changed_fraction, r.layout, r.page_rows)
            KEY[p + "dq"] = round(r.bits_dq, 1)
            KEY[p + "dq_zstd"] = round(r.bits_dq_zstd, 1)

    # Version chains: average storage and cost of the worst read by keyframe interval
    ch = raw("exp5_version_chains.csv")
    table(ch, "exp5_version_chains")
    for r in ch.itertuples():
        p = "exp5_chain_%s_%s_" % (r.regime, r.keyframe_interval)
        KEY[p + "mean_bits"] = round(r.mean_bits_per_value, 1)
        KEY[p + "mean_bits_zstd"] = round(r.mean_bits_per_value_zstd, 1)
        KEY[p + "read_bits_worst"] = round(r.bits_read_for_longest_chain_zstd, 1)
        KEY[p + "longest_chain"] = int(r.longest_chain)
        KEY[p + "decode_ms"] = round(1000 * r.decode_seconds_longest_chain)
    KEY["exp5_chain_fp16_decode_ms"] = round(1000 * float(ch.decode_seconds_fp16.median()), 1)


# Adds numbers the report states in another form (percentages, ranges, LaTeX-formatted values)
def derived():
    if "exp4_per_model_share_above_1p4" in KEY:
        KEY["exp4_per_model_share_above_1p4_pct"] = round(100 * KEY["exp4_per_model_share_above_1p4"])
        tol = pd.read_csv(os.path.join(OUT, "exp4_tolerance_summary.csv")).sort_values("tolerance")
        ratio_default = float(tol.compression_ratio.iloc[0])
        ratio_1e5 = float(tol[np.isclose(tol.tolerance, 1e-5)].compression_ratio.iloc[0])
        KEY["exp4_tol_1e-05_vs_default_pct"] = round(100 * (1 - ratio_default / ratio_1e5))
        m, e = ("%.1e" % KEY["exp4_flex_max_weight_deviation"]).split("e")
        KEY["exp4_flex_max_weight_deviation_tex"] = "%s \\times 10^{%d}" % (m, int(e))
    if "exp3_L256_new1_gain" in KEY:
        gains = [KEY["exp3_L256_new%s_gain" % t] for t in ("0p25", "1", "4", "16", "64")]
        KEY["exp3_gain_min_pct"] = round(100 * (min(gains) - 1))
        KEY["exp3_gain_max_pct"] = round(100 * (max(gains) - 1))
    if "exp5_light_relative_change" in KEY:
        for reg in ("light", "medium", "heavy", "retrain"):
            v = 100 * KEY["exp5_%s_relative_change" % reg]
            KEY["exp5_%s_relative_change_pct" % reg] = round(v) if v >= 10 else round(v, 1)
    if "exp2_flat_ms_10000" in KEY:
        metadata = pd.read_csv(os.path.join(OUT, "exp2_metadata_summary.csv"))
        KEY["exp2_flat_ms_max_1rg"] = round(float(metadata[(metadata.format == "flat") & (metadata.row_groups == 1)].ms_total_median.max()), 2)
        KEY["exp2_flat_ms_max_all"] = round(float(metadata[metadata.format == "flat"].ms_total_median.max()), 2)
        KEY["exp2_flat_lookup_us_max"] = round(1000 * float(metadata[metadata.format == "flat"].ms_lookup_median.max()))
        KEY["exp2_flat_read_share_20000_pct"] = round(100 * KEY["exp2_flat_read_share_20000"])
        KEY["exp2_parquet_parse_share_10000"] = round(100 * float(
            metadata[(metadata.format == "parquet") & (metadata["columns"] == 10000) & (metadata.row_groups == 1) & (metadata.statistics == True)]
            .eval("ms_parse_median / ms_total_median").iloc[0]))
    if "exp5_light_FP16_dq_zstd_bits_rms" in KEY:
        for reg in ("light", "medium", "heavy", "retrain"):
            for tgt, bits in (("FP16", 16), ("BF16", 16), ("FP8", 8)):
                p = "exp5_%s_%s_" % (reg, tgt)
                best = min(KEY[p + "dq_zstd_bits_rms"], KEY[p + "uq_zstd_bits_rms"])
                KEY[p + "dq_saving_vs_fixed_pct"] = round(100 * (1 - KEY[p + "dq_zstd_bits_rms"] / bits))
                KEY[p + "dq_saving_vs_fixed_zstd_pct"] = round(100 * (1 - KEY[p + "dq_zstd_bits_rms"] / KEY[p + "fixed_zstd_bits"]))
                KEY[p + "dq_saving_vs_uq_pct"] = round(100 * (1 - KEY[p + "dq_zstd_bits_rms"] / KEY[p + "uq_zstd_bits_rms"]))
                KEY[p + "fixed_recall_pct"] = round(100 * KEY[p + "fixed_recall"], 1)
                KEY[p + "dq_recall_rms_pct"] = round(100 * KEY[p + "dq_recall_rms"], 1)
                KEY[p + "dq_recall_maxerr_pct"] = round(100 * KEY[p + "dq_recall_maxerr"], 1)
                KEY[p + "best_bits_rms"] = best


# Runs each experiment's summary, skipping any whose raw files are missing, then writes key_numbers.json
if __name__ == "__main__":
    for fn in (exp1, exp2, exp3, exp4, exp5):
        try:
            fn()
        except FileNotFoundError as e:
            print("skipped %s: missing %s" % (fn.__name__, e.filename))
    derived()
    util.write_json(os.path.join(OUT, "key_numbers.json"), KEY)
