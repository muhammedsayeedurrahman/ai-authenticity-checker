"""Figures specific to the CIIC incubation deck.

Reuses the palette and transparent-canvas convention of make_pitch_figures.py.
The confusion matrix is *reconstructed* from the four reported CorefakeNet
metrics (accuracy 82.5%, precision 87.5%, recall 75.9%, F1 81.3 on 332
samples); those four numbers pin the matrix to TP=126, FN=40, FP=18, TN=148
with a 166/166 class split. Replace it with the committed eval output once
that file exists - the caption on the slide says so.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "pitch" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#0E042D"
CREAM = "#FFF6ED"
MUTED = "#A79EC4"
TEAL = "#4FD1C5"
VIOLET = "#8B6CFF"
CYAN = "#4CC9F0"
MAGENTA = "#FF4D9D"
AMBER = "#FFB020"
GRID = "#2A2145"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "text.color": CREAM,
    "axes.labelcolor": CREAM,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": GRID,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.facecolor": "none",
})


def _save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.12,
                transparent=True)
    plt.close(fig)
    print("wrote", name)


def _box(ax, x, y, w, h, text, colour, fs=9.5, bold=False, alpha=0.2, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor=colour, alpha=alpha,
                                edgecolor=colour, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=CREAM,
                fontweight="bold" if bold else "normal", linespacing=1.45)


def _arrow(ax, x1, y1, x2, y2, colour=MUTED):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.5,
                                shrinkA=0, shrinkB=0))


def corefakenet_architecture():
    """One shared backbone, five forensic heads, attention fusion."""
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    _box(ax, 0.15, 1.55, 1.35, 1.2, "Input\n380 × 380", CYAN, fs=10, bold=True)
    _arrow(ax, 1.55, 2.15, 2.05, 2.15)
    _box(ax, 2.1, 1.25, 1.9, 1.8, "EfficientNet-B4\nshared backbone\n\n19.4M params\n(whole model)",
         VIOLET, fs=9.5, bold=True, alpha=0.24)

    heads = [
        ("Texture head", "skin / hair / seams", 3.55),
        ("Frequency head", "FFT on 24×24 mid-level features", 2.85),
        ("Artifact head", "depthwise Laplacian", 2.15),
        ("ViT-style head", "global structure", 1.45),
        ("DINO-style head", "self-supervised semantics", 0.75),
    ]
    for name, sub, y in heads:
        _arrow(ax, 4.05, 2.15, 4.55, y + 0.25)
        _box(ax, 4.6, y, 2.3, 0.5, "", TEAL, alpha=0.18)
        ax.text(4.72, y + 0.33, name, fontsize=9.5, color=CREAM, fontweight="bold", va="center")
        ax.text(4.72, y + 0.13, sub, fontsize=7.8, color=MUTED, va="center")
        _arrow(ax, 6.95, y + 0.25, 7.45, 2.15)

    _box(ax, 7.5, 1.3, 1.25, 1.7, "Attention\nfusion\n+ learnable\ntemperature", AMBER, fs=9, bold=True, alpha=0.22)
    _arrow(ax, 8.8, 2.15, 9.15, 2.15)
    _box(ax, 9.15, 1.45, 0.8, 1.4, "Trust\nscore\n+ conf.", TEAL, fs=9, bold=True, alpha=0.3)

    ax.text(5.0, 4.12, "CorefakeNet — five detectors' worth of evidence in one forward pass",
            ha="center", fontsize=11, fontweight="bold", color=CREAM)
    ax.text(5.0, 0.22, "Multi-task loss: per-head BCE + fusion BCE + KL diversity + confidence regulariser.  "
                       "Measured: 564 ms/image on CPU, 4.9× faster than the 7-model ensemble.",
            ha="center", fontsize=8.5, color=MUTED, style="italic")
    _save(fig, "fig_corefakenet_arch.png")


def confusion_matrix():
    """Reconstructed from the reported metrics; see module docstring."""
    tp, fn, fp, tn = 126, 40, 18, 148
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    cells = [[tn, fp], [fn, tp]]
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    colours = [[TEAL, MAGENTA], [AMBER, TEAL]]
    for r in range(2):
        for c in range(2):
            v = cells[r][c]
            alpha = 0.18 + 0.55 * (v / 148)
            ax.add_patch(FancyBboxPatch((c, 1 - r), 0.96, 0.96,
                                        boxstyle="round,pad=0,rounding_size=0.04",
                                        facecolor=colours[r][c], alpha=alpha,
                                        edgecolor=colours[r][c], lw=1.5))
            ax.text(c + 0.48, 1 - r + 0.58, str(v), ha="center", va="center",
                    fontsize=26, fontweight="bold", color=CREAM)
            ax.text(c + 0.48, 1 - r + 0.26, labels[r][c], ha="center", va="center",
                    fontsize=8.5, color=CREAM)
    ax.set_xlim(-0.05, 2.0)
    ax.set_ylim(-0.05, 2.0)
    ax.set_xticks([0.48, 1.48])
    ax.set_xticklabels(["Predicted real", "Predicted fake"], fontsize=9.5)
    ax.set_yticks([1.48, 0.48])
    ax.set_yticklabels(["Actual real", "Actual fake"], fontsize=9.5, rotation=90, va="center")
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("CorefakeNet · 332 held-out (166 real / 166 fake)", fontsize=9.5, color=MUTED, pad=8)
    _save(fig, "fig_confusion.png")


def funding_ladder():
    """Four stages, each unlocked by evidence from the last."""
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.7)
    ax.axis("off")
    stages = [
        ("STAGE 1", "₹8 lakh", "Prototype → validated,\npilot-ready product",
         "CIIC-hosted grant\n(PRAYAS 2.0 / GENESIS / MSME)", TEAL, 1.65),
        ("STAGE 2", "₹20–30 lakh", "Paid pilots →\nfirst customers",
         "TANSEED · angels via CIIC\nIITMIC co-incubation", CYAN, 2.05),
        ("STAGE 3", "₹50 lakh–₹1 cr", "Scale after\ncustomer validation",
         "Angel / micro-VC\nSAMRIDH matching", VIOLET, 2.45),
        ("STAGE 4", "₹2–5 crore", "Category position",
         "Seed VCs — only after\nstrong traction", AMBER, 2.85),
    ]
    w = 2.3
    for i, (tag, amt, goal, src, colour, h) in enumerate(stages):
        x = 0.15 + i * 2.5
        top = 0.45 + h
        _box(ax, x, 0.45, w, h, "", colour, alpha=0.2)
        ax.text(x + 0.16, top - 0.22, tag, fontsize=8.5, fontweight="bold", color=colour)
        ax.text(x + 0.16, top - 0.58, amt, fontsize=16, fontweight="bold", color=CREAM)
        ax.text(x + 0.16, top - 0.86, goal, fontsize=8.6, color=CREAM, va="top", linespacing=1.3)
        ax.text(x + 0.16, 0.58, src, fontsize=7.8, color=MUTED, va="bottom", linespacing=1.3)
        if i < 3:
            _arrow(ax, x + w + 0.02, top - 0.1, x + 2.48, 0.45 + stages[i + 1][5] - 0.1)
    unlocks = ["LOIs · pilot · patent · DPIIT", "revenue · references", "growth · unit economics"]
    for i, u in enumerate(unlocks):
        ax.text(0.15 + i * 2.5 + 2.42, 0.16, "→ " + u, fontsize=7.0, color=MUTED, style="italic")
    _save(fig, "fig_ladder.png")


if __name__ == "__main__":
    corefakenet_architecture()
    confusion_matrix()
    funding_ladder()
