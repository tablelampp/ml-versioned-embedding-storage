"""Draws the explanatory diagrams (in-place deletion, NeurStore's save path, our versioned
deltas) used in both the report and the slides. No measurements.

Usage: python3 make_diagrams.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import util

# Colours of the slide template; the report and the slides use the same diagram files
INK = "#172b36"
BLUE, ORANGE, AQUA = "#092f53", "#b9563d", "#4f806b"
MUTED, LIGHT, LIGHT_EDGE, PALE = "#4a5f75", "#d7dde0", "#a9b2bc", "#f1f4f6"
PALE_BLUE, PALE_ORANGE, PALE_AQUA, WHITE = "#d3dce7", "#f2ddd6", "#dce8e1", "#f7f7f5"
TEXT_SCALE = 1.1
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 3, "savefig.dpi": 220, "text.color": INK,
                     "font.family": ["Liberation Sans", "DejaVu Sans"]})


# Draws a rounded box with centred text
def box(ax, x, y, w, h, text, fc=None, ec=None, fs=8.5, bold=False, color=None, lw=0.8):
    fc, ec, color = fc or PALE, ec or MUTED, color or INK
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal")


# Draws an arrow from a to b, optionally curved
def arrow(ax, a, b, color=None, lw=1.2, rad=0.0):
    color = color or MUTED
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color, lw=lw,
                                 connectionstyle="arc3,rad=%g" % rad, shrinkA=1, shrinkB=1))


# Saves the figure as PDF (report) and transparent PNG (slides), with text enlarged for the smaller slide display
def save(fig, name):
    for t in fig.findobj(matplotlib.text.Text):
        t.set_fontsize(t.get_fontsize() * TEXT_SCALE)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(util.FIGURES, "fig_diagram_" + name + "." + ext), bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("diagram fig_diagram_" + name)


# Draws full rewrite vs in-place deletion: four columns of six pages, one deleted row hitting a page in each
def deletion():
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.set_xlim(0, 14.8)
    ax.set_ylim(-0.5, 6.1)
    ax.axis("off")
    cols = ["user id", "ad id", "clicks", "price"]
    # The deleted row lands in page 2 of every column
    hit = {(0, 2), (1, 2), (2, 2), (3, 2)}
    for panel, (x0, title) in enumerate(((0.1, "Full rewrite (Parquet today)"), (7.7, "In-place deletion (Bullion)"))):
        ax.text(x0, 5.75, title, fontsize=9.5, fontweight="bold")
        for r, name in enumerate(cols):
            y = 4.6 - r * 0.8
            ax.text(x0, y + 0.3, name, fontsize=8, va="center", color=MUTED)
            for p in range(6):
                x = x0 + 1.5 + p * 0.85
                rewritten = panel == 0 or (r, p) in hit
                ax.add_patch(Rectangle((x, y), 0.78, 0.6, fc=PALE_ORANGE if rewritten else LIGHT,
                                       ec=ORANGE if rewritten else LIGHT_EDGE, lw=0.9))
                if (r, p) in hit:
                    ax.add_patch(Rectangle((x + 0.33, y + 0.06), 0.12, 0.48, fc=INK, ec="none"))
        ax.add_patch(Rectangle((x0 + 1.5, 1.25), 6 * 0.85 - 0.07, 0.6, fc=PALE_ORANGE, ec=ORANGE, lw=0.9))
        ax.text(x0 + 1.5 + (6 * 0.85 - 0.07) / 2, 1.55,
                "written again" if panel == 0 else "deletion vector + checksums updated",
                ha="center", va="center", fontsize=7.2)
        ax.text(x0, 1.55, "footer", fontsize=8, va="center", color=MUTED)
    ax.text(0.1, 0.6, "Every page is read and written again.", fontsize=8.5, color=INK)
    ax.text(7.7, 0.6, "Only pages that hold the deleted row are rewritten.", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((0.1, -0.33), 0.34, 0.3, fc=PALE_ORANGE, ec=ORANGE, lw=0.9))
    ax.text(0.6, -0.18, "rewritten", fontsize=7.8, va="center")
    ax.add_patch(Rectangle((2.6, -0.33), 0.34, 0.3, fc=LIGHT, ec=LIGHT_EDGE, lw=0.9))
    ax.text(3.1, -0.18, "untouched", fontsize=7.8, va="center")
    ax.add_patch(Rectangle((5.3, -0.33), 0.1, 0.3, fc=INK, ec="none"))
    ax.text(5.6, -0.18, "a value of the deleted row (one page in every column)", fontsize=7.8, va="center")
    save(fig, "deletion")


# Draws NeurStore's save path for one tensor: nearest base, threshold test, delta or new base
def neurstore():
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    fs = 7.6
    ax.text(0.1, 6.4, "Saving a model in NeurStore: every tensor goes through these steps",
            fontsize=9.5, fontweight="bold")
    box(ax, 0.1, 2.75, 1.9, 1.1, "tensor $t$\n(32-bit floats)", fc=WHITE, fs=fs)
    box(ax, 2.6, 2.6, 2.7, 1.4, "find the nearest\nstored base tensor\n(HNSW index)", fc=PALE_BLUE, ec=BLUE, fs=fs)
    box(ax, 5.9, 2.6, 2.7, 1.4, "delta = $t$ $-$ base\nIs the range of the\ndelta within $\\tau$?", fc=PALE_BLUE, ec=BLUE, fs=fs)
    arrow(ax, (2.0, 3.3), (2.6, 3.3))
    arrow(ax, (5.3, 3.3), (5.9, 3.3))
    box(ax, 9.3, 4.7, 2.6, 1.0, "keep that base", fc=PALE_AQUA, ec=AQUA, fs=fs)
    box(ax, 9.3, 0.9, 2.6, 1.5, "store $t$ in 8 bits as\na new base tensor;\ndelta = $t$ $-$ (8-bit $t$)", fc=PALE_ORANGE, ec=ORANGE, fs=fs)
    arrow(ax, (8.6, 3.7), (9.3, 5.0))
    arrow(ax, (8.6, 2.9), (9.3, 1.9))
    ax.text(8.55, 4.6, "yes", fontsize=8, color=MUTED, ha="right")
    ax.text(8.55, 2.0, "no", fontsize=8, color=MUTED, ha="right")
    box(ax, 12.4, 2.5, 2.3, 1.6, "store the delta\nwith just enough\nbits for error\nwithin $p$", fc=PALE_BLUE, ec=BLUE, fs=fs)
    arrow(ax, (11.9, 5.0), (13.0, 4.1))
    arrow(ax, (11.9, 1.9), (13.0, 2.5))
    ax.text(0.1, 0.2, "Loading: tensor = base (8 bits) + delta. Flexible loading reads only the top 8 bits of each delta.",
            fontsize=8.3, color=INK)
    save(fig, "neurstore")


# Draws our chain of embedding versions: a full copy every 4 versions and deltas in between
def extension():
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    ax.text(0.1, 5.4, "Our extension: versions of one embedding column", fontsize=9.5, fontweight="bold")
    xs = [0.1 + i * 1.84 for i in range(8)]
    for i, x in enumerate(xs):
        key = i % 4 == 0
        box(ax, x, 3.3, 1.5, 1.2, "version %d\n%s" % (i, "full copy" if key else "delta"),
            fc=PALE_ORANGE if key else PALE_BLUE, ec=ORANGE if key else BLUE, fs=7.8)
        ax.text(x + 0.75, 2.9, "more bits" if key else "fewer bits", ha="center", fontsize=7.3, color=MUTED)
        if i and not key:
            arrow(ax, (x, 3.9), (x - 0.34, 3.9), color=BLUE)
    ax.text(0.1, 2.0, "A delta stores (new value $-$ previous value as a reader will decode it), rounded to steps of $2p$,",
            fontsize=8.3)
    ax.text(0.1, 1.45, "so every version stays within $p$ of the true value however long the chain is.", fontsize=8.3)
    ax.text(0.1, 0.6, "Reading version 6 = full copy 4 + delta 5 + delta 6. A full copy every few versions keeps reads short.",
            fontsize=8.3)
    save(fig, "extension")


# Draws every diagram
if __name__ == "__main__":
    deletion()
    neurstore()
    extension()
