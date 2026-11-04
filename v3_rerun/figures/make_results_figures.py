"""Results figures drawn from the saved result files (main Figures 3-5 and Supplementary Figures S1-S5).
Inputs: results/<run>/{analysis.json,sites_scored.csv}, inputs/runs/<run>/DONE.json, and (not stored in the repository because of size)
per-run prediction maps + histories under RUNS and the processed images under PROC. Outputs: figures/fig3_*.png ... figs5_*.png (300 dpi).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from v3lib import landmarks, rbl  # noqa: E402

RUNS = Path("F:/cache/v3_results")
PROC = Path("F:/cache/v3_vol_backup/processed")
SEEDS = [11, 22, 33, 44, 55]
COL = dict(A="#1B7F5C", B="#C28A00", C="#C2410C", ref="#17A2B8", pred="#E4572E", ink="#1F2933", grey="#6B7785")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def an(run):
    return json.loads((ROOT / "results" / run / "analysis.json").read_text())


def sites(run):
    return pd.read_csv(ROOT / "results" / run / "sites_scored.csv")


def done(run):
    return json.loads((ROOT / "inputs" / "runs" / run / "DONE.json").read_text())


# ------------------------------------------------------------------------------------------- qualitative panels
def case_panels(run, image_ids, fname, ncols=3, title_extra=""):
    """Rows = test images; columns = radiograph with reference, predicted probability, thinned prediction with landmarks."""
    n = len(image_ids)
    fig, axes = plt.subplots(n, ncols, figsize=(7.2, 2.35 * n))
    axes = np.atleast_2d(axes)
    pc = pd.read_csv(RUNS / run / "test" / "per_case.csv").set_index("image_id")
    thr = 0.5
    for r, iid in enumerate(image_ids):
        z = np.load(PROC / "Testing" / f"{iid}.npz", allow_pickle=True)
        m = np.load(RUNS / run / "test" / "maps" / f"{iid}.npz")
        img = z["image"]; prob = m["bone_prob"].astype(np.float32)
        thin = rbl.thin_prediction(prob >= thr)
        ref_line = rbl.thin_reference(list(z["polylines_xy"]))
        cej_p = landmarks.decode_peaks(m["kp_heatmaps"][0].astype(np.float32), 0.5)
        apx_p = landmarks.decode_peaks(m["kp_heatmaps"][1].astype(np.float32), 0.5)
        ys, xs = np.nonzero(ref_line)
        ty, tx = np.nonzero(thin)
        for c in range(ncols):
            ax = axes[r, c]; ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        ax = axes[r, 0]
        ax.scatter(xs, ys, s=0.6, c=COL["ref"], marker="s", linewidths=0)
        ok = np.isfinite(z["cej_xy"]).all(1) & (z["cej_xy"][:, 0] > 0)
        ax.scatter(z["cej_xy"][ok, 0], z["cej_xy"][ok, 1], s=14, c="#2F6BFF", marker="o", edgecolors="white", linewidths=0.4)
        oka = np.isfinite(z["apex_xy"]).all(1) & (z["apex_xy"][:, 0] > 0)
        ax.scatter(z["apex_xy"][oka, 0], z["apex_xy"][oka, 1], s=16, c="#FFB000", marker="^", edgecolors="white", linewidths=0.4)
        ax.set_title(f"Image {iid}: reference", fontsize=8, loc="left")
        ax = axes[r, 1]
        ax.imshow(np.ma.masked_less(prob, 0.05), cmap="magma", vmin=0, vmax=1, alpha=0.85)
        ax.set_title(f"Crest probability (Dice {pc.loc[int(iid) if str(iid).isdigit() else iid, 'bone_dice']:.2f})", fontsize=8, loc="left")
        ax = axes[r, 2]
        ax.scatter(xs, ys, s=0.6, c=COL["ref"], marker="s", linewidths=0, label="reference crest")
        ax.scatter(tx, ty, s=0.8, c=COL["pred"], marker="s", linewidths=0, label="predicted centre line")
        if len(cej_p):
            ax.scatter(cej_p[:, 0], cej_p[:, 1], s=14, c="#2F6BFF", marker="o", edgecolors="white", linewidths=0.4)
        if len(apx_p):
            ax.scatter(apx_p[:, 0], apx_p[:, 1], s=16, c="#FFB000", marker="^", edgecolors="white", linewidths=0.4)
        ax.set_title("Prediction and landmarks", fontsize=8, loc="left")
    h = [plt.Line2D([], [], marker="s", ls="", c=COL["ref"], ms=4, label="reference crest"),
         plt.Line2D([], [], marker="s", ls="", c=COL["pred"], ms=4, label="predicted centre line"),
         plt.Line2D([], [], marker="o", ls="", c="#2F6BFF", ms=4, label="CEJ"),
         plt.Line2D([], [], marker="^", ls="", c="#FFB000", ms=4, label="apex")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.025, 1, 1)); fig.savefig(HERE / fname, dpi=300); plt.close(fig)


pc11 = pd.read_csv(RUNS / "mt_s11" / "test" / "per_case.csv").sort_values("bone_dice").reset_index(drop=True)
q = lambda p: str(int(pc11.image_id.iloc[int(round(p * (len(pc11) - 1)))]))
main_cases = [q(0.90), q(0.50), q(0.10)]
supp_cases = [q(p) for p in (0.97, 0.80, 0.65, 0.35, 0.20, 0.03)]
case_panels("mt_s11", main_cases, "fig3_cases.png")
def case_grid(run, image_ids, fname):
    """Compact layout: 3 rows x 2 columns, one panel per test image (reference, predicted centre line and landmarks together)."""
    pcx = pd.read_csv(RUNS / run / "test" / "per_case.csv").set_index("image_id")
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.4))
    for ax, iid in zip(axes.ravel(), image_ids):
        z = np.load(PROC / "Testing" / f"{iid}.npz", allow_pickle=True); m = np.load(RUNS / run / "test" / "maps" / f"{iid}.npz")
        thin = rbl.thin_prediction(m["bone_prob"].astype(np.float32) >= 0.5); ref_line = rbl.thin_reference(list(z["polylines_xy"]))
        cej_p = landmarks.decode_peaks(m["kp_heatmaps"][0].astype(np.float32), 0.5); apx_p = landmarks.decode_peaks(m["kp_heatmaps"][1].astype(np.float32), 0.5)
        ax.imshow(z["image"], cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ys, xs = np.nonzero(ref_line); ty, tx = np.nonzero(thin)
        ax.scatter(xs, ys, s=0.9, c=COL["ref"], marker="s", linewidths=0); ax.scatter(tx, ty, s=1.0, c=COL["pred"], marker="s", linewidths=0)
        if len(cej_p):
            ax.scatter(cej_p[:, 0], cej_p[:, 1], s=12, c="#2F6BFF", marker="o", edgecolors="white", linewidths=0.4)
        if len(apx_p):
            ax.scatter(apx_p[:, 0], apx_p[:, 1], s=14, c="#FFB000", marker="^", edgecolors="white", linewidths=0.4)
        ax.set_title(f"Image {iid} (Dice {pcx.loc[int(iid), 'bone_dice']:.2f})", fontsize=8, loc="left")
    h = [plt.Line2D([], [], marker="s", ls="", c=COL["ref"], ms=4, label="reference crest"), plt.Line2D([], [], marker="s", ls="", c=COL["pred"], ms=4, label="predicted centre line"),
         plt.Line2D([], [], marker="o", ls="", c="#2F6BFF", ms=4, label="predicted CEJ"), plt.Line2D([], [], marker="^", ls="", c="#FFB000", ms=4, label="predicted apex")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.025, 1, 1)); fig.savefig(HERE / fname, dpi=300); plt.close(fig)


case_grid("mt_s11", supp_cases, "figs3_more_cases.png")
json.dump(dict(main_cases=main_cases, supplementary_cases=supp_cases, selection="mt_s11 test images at the 90/50/10th and 97/80/65/35/20/3rd percentile of per-image Dice"),
          open(HERE / "cases_selected.json", "w"), indent=1)

# ------------------------------------------------------------------------------------------- Figure 4: agreement
aA = {s: an(f"mt_s{s}") for s in SEEDS}
med_seed = sorted(SEEDS, key=lambda s: aA[s]["regime_A_p"]["icc"])[len(SEEDS) // 2]
S = sites(f"mt_s{med_seed}")
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4))
for j, (reg, lab) in enumerate((("A_p", "Regime A: reference landmarks"), ("C_p", "Regime C: fully automatic"))):
    ok = S.ref_rbl_p.notna() & S[reg].notna()
    x, y = S.ref_rbl_p[ok].values, S[reg][ok].values
    a = ax[0, j]; a.scatter(x, y, s=6, c=COL[reg[0]], alpha=0.5, linewidths=0)
    lim = [0, max(100, np.nanmax(np.r_[x, y]))]; a.plot(lim, lim, c=COL["ink"], lw=0.8, ls="--")
    a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel("Reference RBL (%)"); a.set_ylabel("Measured RBL (%)")
    r = aA[med_seed][f"regime_{reg}"]
    a.set_title(f"{'AB'[j]}  {lab}", fontsize=9)
    a.text(0.03, 0.97, f"n = {int(ok.sum())} of {r['n_ref']} sites\nICC {r['icc']:.2f}, MAE {r['mae']:.1f} points", transform=a.transAxes, va="top", fontsize=7.5)
    b = ax[1, j]; mean_ = (x + y) / 2; diff = y - x
    b.scatter(mean_, diff, s=6, c=COL[reg[0]], alpha=0.5, linewidths=0)
    bias, sd = diff.mean(), diff.std(ddof=1)
    for v, ls in ((bias, "-"), (bias + 1.96 * sd, ":"), (bias - 1.96 * sd, ":")):
        b.axhline(v, c=COL["ink"], lw=0.8, ls=ls)
    b.set_xlabel("Mean of reference and measured RBL (%)"); b.set_ylabel("Measured - reference (points)")
    b.set_title(f"{'CD'[j]}  Bland-Altman, regime {reg[0]}", fontsize=9)
    b.text(0.97, 0.97, f"bias {bias:+.1f}; limits {bias - 1.96 * sd:.1f} to {bias + 1.96 * sd:.1f}", transform=b.transAxes, ha="right", va="top", fontsize=7.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
fig.tight_layout(); fig.savefig(HERE / "fig4_agreement.png", dpi=300); plt.close(fig)

# ------------------------------------------------------------------------------------------- Figure 5: failure by band + reliability
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1]))
bands = ["<15", "15-33", ">33"]
for k, (reg, off) in enumerate((("A_p", -0.19), ("C_p", 0.19))):
    rates = np.array([aA[s][f"failure_by_band_{reg[0]}_p"]["rate"] for s in SEEDS]) * 100
    ax[0].bar(np.arange(3) + off, rates.mean(0), width=0.36, color=COL[reg[0]], label=f"Regime {reg[0]}")
    for s in range(len(SEEDS)):
        ax[0].scatter(np.arange(3) + off, rates[s], s=5, c=COL["ink"], zorder=3, linewidths=0)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(bands); ax[0].set_xlabel("Reference RBL band (%)"); ax[0].set_ylabel("Sites without a measurement (%)")
ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0, columnspacing=0.8); ax[0].set_ylim(0, 66); ax[0].set_title("A  Failure by severity", fontsize=9)
for j, (reg, name) in enumerate((("all", "Whole image"), ("ref_band", "Reference band"), ("free_band", "Label-free band"))):
    a = ax[j + 1]
    for s in SEEDS:
        rel = aA[s]["calibration"][reg]["reliability"]
        cnt = np.array(rel["count"]); mp = np.array(rel["mean_p"]); fp = np.array(rel["frac_pos"])
        k = cnt > 0
        a.plot(mp[k], fp[k], c=COL["C"], lw=0.8, alpha=0.7, marker="o", ms=2)
    a.plot([0, 1], [0, 1], c=COL["ink"], lw=0.8, ls="--"); a.set_xlim(0, 1); a.set_ylim(0, 1)
    ece = np.mean([aA[s]["calibration"][reg]["ece"] for s in SEEDS])
    a.set_title(f"{'BCD'[j]}  {name}", fontsize=9); a.set_xlabel("Mean predicted probability")
    a.text(0.04, 0.95, f"ECE {ece:.3f}", transform=a.transAxes, va="top", fontsize=7.5)
    if j == 0:
        a.set_ylabel("Observed crest fraction")
fig.tight_layout(); fig.savefig(HERE / "fig5_failure_calibration.png", dpi=300); plt.close(fig)

# ------------------------------------------------------------------------------------------- Supplementary Figure S1: training curves
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for a, (pre, name) in zip(ax, (("mt_s", "Multi-task network"), ("st_unet_do_s", "Single-task U-Net with dropout"))):
    for s in SEEDS:
        h = json.loads((RUNS / f"{pre}{s}" / "history.json").read_text())
        ep = [e["epoch"] for e in h["history"]]; v = [e["val_bone_dice"] for e in h["history"]]
        a.plot(ep, v, lw=0.9, label=f"seed {s}"); a.scatter([h["best_epoch"]], [h["best_val_bone_dice"]], s=14, zorder=3, c=COL["ink"], marker="*")
    a.set_title(name, fontsize=9); a.set_xlabel("Epoch"); a.set_ylim(0, 0.65)
ax[0].set_ylabel("Validation crest Dice (per image)"); ax[1].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(HERE / "figs1_training_curves.png", dpi=300); plt.close(fig)

# ------------------------------------------------------------------------------------------- Supplementary Figure S2: sweeps
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
width = [("3 px", "mt_t3_s", SEEDS[:3]), ("5 px", "mt_t5_s", SEEDS[:3]), ("7 px (reference)", "mt_s", SEEDS[:3])]
weight = [("0.5", "mt_w0.5_s", SEEDS[:3]), ("1", "mt_w1.0_s", SEEDS[:3]), ("2 (reference)", "mt_s", SEEDS[:3]), ("4", "mt_w4.0_s", SEEDS[:3])]
for a, (items, ttl, xl) in zip(ax, ((width, "A  Crest target width", "Target width"), (weight, "B  Crest loss weight", "Loss weight"))):
    for i, (lab, pre, ss) in enumerate(items):
        v = [done(f"{pre}{s}")["test"]["mean_bone_dice"] for s in ss]
        a.scatter([i] * len(v), v, s=14, c=COL["ink"], zorder=3); a.plot([i - .2, i + .2], [np.mean(v)] * 2, c=COL["C"], lw=1.6)
    a.set_xticks(range(len(items))); a.set_xticklabels([x[0] for x in items], fontsize=7); a.set_xlabel(xl); a.set_title(ttl, fontsize=9)
ax[0].set_ylabel("Test crestal-bone Dice (per image)")
fig.tight_layout(); fig.savefig(HERE / "figs2_sweeps.png", dpi=300); plt.close(fig)

# ------------------------------------------------------------------------------------------- Supplementary Figure S4: landmarks by seed
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
gates = [4, 8, 16]
for k, (kind, ls) in enumerate((("cej", "-"), ("apex", "--"))):
    for s in SEEDS:
        t = done(f"mt_s{s}")["test"][f"landmarks_{kind}"]
        ax[0].plot(gates, [t[f"f1@{g}"] for g in gates], c=COL["A" if kind == "cej" else "C"], ls=ls, lw=0.9, alpha=0.8, marker="o", ms=2.5)
ax[0].set_xscale("log", base=2); ax[0].set_xticks(gates); ax[0].set_xticklabels(gates); ax[0].set_xlabel("Matching gate (px)"); ax[0].set_ylabel("F1")
ax[0].set_title("A  F1 by gate", fontsize=9)
ax[0].legend(handles=[plt.Line2D([], [], c=COL["A"], label="CEJ"), plt.Line2D([], [], c=COL["C"], ls="--", label="Apex")], frameon=False, fontsize=7)
for a, (m, ttl) in zip(ax[1:], (("recall", "B  Recall at 8 px"), ("precision", "C  Precision at 8 px"))):
    for i, kind in enumerate(("cej", "apex")):
        v = [done(f"mt_s{s}")["test"][f"landmarks_{kind}"][f"{m}@8"] for s in SEEDS]
        a.scatter([i] * 5, v, s=14, c=COL["ink"], zorder=3); a.plot([i - .2, i + .2], [np.mean(v)] * 2, c=COL["C"], lw=1.6)
    a.set_xticks([0, 1]); a.set_xticklabels(["CEJ", "Apex"]); a.set_ylim(0, 1); a.set_title(ttl, fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "figs4_landmarks.png", dpi=300); plt.close(fig)

# ------------------------------------------------------------------------------------------- Supplementary Figure S5: yield vs tolerance, coverage vs agreement
tols = np.linspace(0, 15, 61)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for reg in ("A_p", "B_p", "C_p"):
    curves = []
    for s in SEEDS:
        S_ = sites(f"mt_s{s}"); ok = S_.ref_rbl_p.notna(); e = (S_[reg] - S_.ref_rbl_p).abs()[ok]
        curves.append([(e.fillna(1e9) <= t).mean() * 100 for t in tols])
    c = np.array(curves)
    ax[0].plot(tols, c.mean(0), c=COL[reg[0]], lw=1.4, label=f"Regime {reg[0]}"); ax[0].fill_between(tols, c.min(0), c.max(0), color=COL[reg[0]], alpha=0.2, linewidth=0)
ax[0].axvline(5, c=COL["grey"], lw=0.7, ls=":"); ax[0].set_xlabel("Tolerance (percentage points)"); ax[0].set_ylabel("Sites measured within tolerance (%)")
ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("A  Usable-measurement curve", fontsize=9)
for reg in ("A_p", "B_p", "C_p"):
    fl = [aA[s][f"regime_{reg}"]["failure_pct"] for s in SEEDS]; ic = [aA[s][f"regime_{reg}"]["icc"] for s in SEEDS]
    ax[1].scatter(fl, ic, s=18, c=COL[reg[0]], label=f"Regime {reg[0]}")
ax[1].set_xlabel("Sites without a measurement (%)"); ax[1].set_ylabel("ICC(2,1) on measured sites"); ax[1].set_title("B  Agreement against coverage, all seeds", fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "figs5_yield_tolerance.png", dpi=300); plt.close(fig)
print("figures written:", sorted(p.name for p in HERE.glob("fig*.png")), "| median-ICC seed for Figure 4:", med_seed)
