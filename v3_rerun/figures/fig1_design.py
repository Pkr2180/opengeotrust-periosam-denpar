"""Figure 1: study design. Drawn in code (matplotlib) - no generative-AI imagery. Output: fig1_design.pdf / .png (300 dpi)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent
C = dict(data="#E8F1FA", prep="#EAF5EA", model="#FFF4DD", meas="#F6E9F4", eval="#E9ECEF", edge="#33414E",
         ref="#1B7F5C", pred="#C2410C", v2="#9B2226", txt="#1F2933")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.6})

fig = plt.figure(figsize=(7.2, 9.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 133); ax.axis("off")


def panel(x, y, w, h, letter, title, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=color, ec=C["edge"], lw=0.9))
    ax.text(x + 1.2, y + h - 1.6, letter, fontsize=10, fontweight="bold", va="top", color=C["edge"])
    ax.text(x + 5.0, y + h - 1.6, title, fontsize=9, fontweight="bold", va="top", color=C["txt"])


def box(x, y, w, h, text, fc="white", ec=C["edge"], fs=7.2, bold=False, lw=0.8, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 1.0
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=C["txt"], linespacing=1.25)


def arrow(x0, y0, x1, y1, color=C["edge"], lw=1.1, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------- A data
panel(2, 114, 96, 17, "A", "Data: DenPAR benchmark (public, single source, single annotation set)", C["data"])
box(4, 116, 28, 11, "1,000 periapical radiographs\npredefined split\ntrain 650 | validation 150 | test 200", fs=7)
box(34, 116, 30, 11, "Annotations per image\ntooth masks (per tooth)\ncrest polylines  |  CEJ and apex points", fs=7)
box(66, 116, 30, 11, "Not in the data\nprobing depth, attachment loss,\nstage, pixel size, patient IDs", fs=7, ec=C["v2"])
arrow(32, 121.5, 34, 121.5); arrow(64, 121.5, 66, 121.5)

# ---------------------------------------------------------------- B preprocessing
panel(2, 96, 96, 16, "B", "Targets and training (one recipe for every model)", C["prep"])
box(4, 97.4, 29, 9.2, "Resize to 512 x 512\ncrest raster 7 px (3 and 5 px sweeps)\nCEJ / apex Gaussian heatmaps, sigma 8 px", fs=6.7)
box(35, 97.4, 29, 9.2, "Augmentation (all models)\nflip, brightness/contrast 15%,\nrotation 7 deg, scale 0.9-1.1,\nshift 5%; targets re-drawn", fs=6.7)
box(66, 97.4, 30, 9.2, "AdamW 1e-4, batch 4, <= 150 epochs\ncheckpoint: best validation per-image\ncrest Dice; seeds 11, 22, 33, 44, 55", fs=6.7)
arrow(33, 102.0, 35, 102.0); arrow(64, 102.0, 66, 102.0)

# ---------------------------------------------------------------- C model
panel(2, 70, 96, 24, "C", "Multi-task network and matched single-task comparators", C["model"])
box(4, 75, 17, 13, "ResNet-34\nencoder\n(ImageNet)\nshared", fc="#FFFFFF", fs=7.2, bold=True)
for i, (lab, col) in enumerate([("Tooth decoder + head\nDice + BCE", "#FFFFFF"),
                                ("Crest decoder + head\nTversky-Focal (weight 2)", "#FFFFFF"),
                                ("CEJ / apex decoder + head\nsigmoid, focal heatmap loss (0.5)", "#FFFFFF")]):
    y = 85.2 - i * 4.7
    box(26, y - 1.9, 32, 3.8, lab, fc=col, fs=6.6)
    arrow(21, 81.5, 26, y)
box(61, 76, 35, 12.5, "MC-dropout 0.30 in every decoder block (T = 20)\nNo auxiliary geometry loss\n\nComparators (crest head only):\nU-Net with same dropout, U-Net without,\nUNet++, MAnet (no dropout)", fs=6.4)
arrow(58, 82, 61, 82)
ax.text(4, 72.0, "Landmark head chosen on validation only among 5 candidates (K0-K3); test set touched once per final model.",
        fontsize=6.4, style="italic", color=C["txt"])

# ---------------------------------------------------------------- D measurement
panel(2, 31, 96, 37, "D", "Radiographic bone loss (RBL%) is measured identically on reference and prediction", C["meas"])
# schematic: thick predicted band, centre line, axis, CEJ/apex
sx, sy, sw, sh = 5, 33.5, 36, 28
ax.add_patch(Rectangle((sx, sy), sw, sh, fc="white", ec=C["edge"], lw=0.6))
tooth = Polygon([(sx + 15, sy + sh - 2), (sx + 27, sy + sh - 2), (sx + 25, sy + 3), (sx + 17, sy + 3)], fc="#F1F1F1", ec="#9AA5B1", lw=0.6)
ax.add_patch(tooth)
cej, apex = np.array([sx + 14.5, sy + sh - 6.5]), np.array([sx + 21, sy + 4])
ax.plot(*zip(cej, apex), color=C["edge"], lw=0.9, ls="--")
ax.plot(*cej, "o", ms=5, color="#1D4E89"); ax.plot(*apex, "^", ms=5, color="#7A4A00")
yb = sy + 15
ax.add_patch(Rectangle((sx + 3, yb - 1.7), 30, 3.4, fc="#F6B8A0", ec="none", alpha=0.9))          # 7-px predicted band
ax.plot([sx + 3, sx + 33], [yb, yb], color=C["pred"], lw=1.4)                                    # centre line (v3)
ax.plot([cej[0] + 2.6, cej[0] + 2.6], [cej[1], yb + 1.7], color=C["v2"], lw=1.0)
ax.plot([cej[0] + 5.4, cej[0] + 5.4], [cej[1], yb], color=C["pred"], lw=1.0)
ax.text(sx + 33.8, yb + 3.4, "band edge:\nbiased towards 0", fontsize=5.8, color=C["v2"], ha="right", va="bottom")
ax.text(sx + 33.8, yb - 2.6, "centre line:\nused here", fontsize=5.8, color=C["pred"], ha="right", va="top")
ax.text(sx + 1, sy + sh - 1.2, "predicted crest band (7 px)", fontsize=5.8, color=C["pred"], va="top")
ax.text(cej[0] - 1.2, cej[1] + 0.6, "CEJ", fontsize=5.8, ha="right"); ax.text(apex[0] + 1.4, apex[1] - 0.2, "apex", fontsize=5.8)
ax.annotate("", xy=(sx + 8, yb), xytext=(sx + 8, cej[1]), arrowprops=dict(arrowstyle="<->", lw=0.7, color=C["edge"]))
ax.text(sx + 8.8, (yb + cej[1]) / 2, "bone\nloss", fontsize=5.6, va="center")

box(44, 55.5, 25, 8.5, "Reference\npolyline -> 1-px line", fc="#E5F4EE", ec=C["ref"], fs=6.9)
box(71, 55.5, 25, 8.5, "Prediction\nthreshold -> 1-px centre line\n(ends restored)", fc="#FDEBDD", ec=C["pred"], fs=6.5)
arrow(56.5, 55.5, 63, 51.0, color=C["ref"]); arrow(83.5, 55.5, 77, 51.0, color=C["pred"])
box(48, 46.0, 44, 5.0, "same function: CEJ -> crest / CEJ -> apex x 100", fc="white", fs=7.0, bold=True)
ax.text(44, 44.7, "Two definitions: strict (crest crosses the axis);\nprojection (crest within 20 px of the axis).", fontsize=6.2,
        style="italic", color=C["txt"], va="top", linespacing=1.3)
box(44, 33.4, 16.5, 7.4, "A  reference landmarks\n+ predicted crest", fs=6.1)
box(62, 33.4, 16.5, 7.4, "B  oracle-assisted\nnearest predicted\nlandmark", fs=6.1)
box(80, 33.4, 16.5, 7.4, "C  fully automatic\ngeodesic pairing,\n16-px gate", fs=6.1)

# ---------------------------------------------------------------- E evaluation
panel(2, 3, 96, 26, "E", "Evaluation (every number is computed from saved per-image files)", C["eval"])
items = [("Segmentation", "per-image Dice, IoU,\nboundary HD95 / MSD,\nclDice, line distance"),
         ("Landmarks", "one-to-one matching,\nrecall / precision / F1\nat 4, 8, 16 px;\nmisses counted"),
         ("RBL agreement", "ICC(2,1) with CI, MAE,\nbias, limits of agreement,\nseverity bands,\nfailure rate by band"),
         ("Calibration", "ECE: whole image,\nreference band,\nlabel-free band;\nBrier score"),
         ("Robustness", "seed-level values;\nmean (SD) over seeds;\nwidth and loss-weight\nsweeps; measurement floor")]
w = 17.5
for i, (h, t) in enumerate(items):
    x = 4 + i * (w + 1.35)
    box(x, 11.6, w, 12.2, "", fs=6.2)
    ax.text(x + w / 2, 22.0, h, ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["txt"])
    ax.text(x + w / 2, 16.6, t, ha="center", va="center", fontsize=6.2, color=C["txt"], linespacing=1.3)
ax.text(50, 8.0, "Image-clustered bootstrap for intervals; test set: 200 images, 1,048 tooth sites.",
        ha="center", fontsize=6.6, color=C["txt"])
ax.text(50, 4.9, "CEJ, cemento-enamel junction; RBL, radiographic bone loss; HD95, 95th-percentile Hausdorff distance; "
        "ICC, intraclass correlation; ECE, expected calibration error.", ha="center", fontsize=5.9, color=C["txt"])

for (x, y0, y1) in [(50, 114, 112.3), (50, 96, 94.3), (50, 70, 68.3), (50, 31, 29.7)]:
    arrow(x, y0, x, y1, lw=1.3)

fig.savefig(OUT / "fig1_design.png", dpi=300)
fig.savefig(OUT / "fig1_design.pdf")
print("wrote", OUT / "fig1_design.png")
