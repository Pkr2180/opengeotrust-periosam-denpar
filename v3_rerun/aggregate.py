"""Aggregate saved per-run results into tables (csv) and figures. Everything printed or plotted is read from files.
Usage: python aggregate.py   ->  tables/*.csv, figures/fig2_*.png, tables/aggregate.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RAW = HERE / "inputs" / "runs"
RES = HERE / "results"
TAB = HERE / "tables"; TAB.mkdir(exist_ok=True)
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
SEEDS = [11, 22, 33, 44, 55]
AGG = {}


def done(run):
    return json.loads((RAW / run / "DONE.json").read_text())


def ms(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)), float(np.nanstd(x, ddof=1)) if len(x) > 1 else float("nan")


def fmt(x, d=3):
    m, s = ms(x)
    return f"{m:.{d}f} ({s:.{d}f})"


def welch_mw(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return dict(welch_p=float(t.pvalue), mw_p=float(u.pvalue), diff=float(a.mean() - b.mean()))


# ---------------------------------------------------------------- 1. segmentation, multi-task vs single-task
seg_keys = ["mean_bone_dice", "mean_bone_iou", "mean_bone_hd95", "mean_bone_msd", "mean_bone_cldice", "mean_line_mean_px",
            "mean_tooth_dice", "mean_tooth_hd95"]
rows, seg = [], {}
for grp, pre in (("multi-task", "mt_s"), ("single-task U-Net (dropout)", "st_unet_do_s")):
    vals = {k: [done(f"{pre}{s}")["test"][k] for s in SEEDS] for k in seg_keys if k in done(f"{pre}11")["test"]}
    seg[grp] = vals
    rows.append(dict(model=grp, **{k: fmt(v, 2 if "hd95" in k or "msd" in k or "px" in k else 3) for k, v in vals.items()}))
pd.DataFrame(rows).to_csv(TAB / "table_segmentation.csv", index=False)
AGG["segmentation"] = {g: {k: ms(v) for k, v in d.items()} for g, d in seg.items()}
AGG["segmentation_tests"] = {k: welch_mw(seg["multi-task"][k], seg["single-task U-Net (dropout)"][k]) for k in seg["multi-task"]
                             if k in seg["single-task U-Net (dropout)"]}

# ---------------------------------------------------------------- 2. comparators (all single-task + multitask), test bone Dice
comp_rows, comp = [], {}
for label, pre, ss in (("Multi-task (dropout 0.30)", "mt_s", SEEDS), ("U-Net + dropout", "st_unet_do_s", SEEDS),
                       ("U-Net, no dropout", "st_unet_nodo_s", SEEDS[:3]), ("UNet++", "st_unetpp_s", SEEDS[:3]),
                       ("MAnet", "st_manet_s", SEEDS[:3])):
    d = [done(f"{pre}{s}")["test"] for s in ss]
    comp[label] = dict(dice=[x["mean_bone_dice"] for x in d], hd95=[x["mean_bone_hd95"] for x in d],
                       cldice=[x["mean_bone_cldice"] for x in d], val=[done(f"{pre}{s}")["train"]["best_val_bone_dice"] for s in ss])
    comp_rows.append(dict(model=label, n_seeds=len(ss), test_dice=fmt(comp[label]["dice"]), test_hd95=fmt(comp[label]["hd95"], 1),
                          test_cldice=fmt(comp[label]["cldice"]), val_dice=fmt(comp[label]["val"]),
                          seeds_dice=", ".join(f"{v:.3f}" for v in comp[label]["dice"])))
pd.DataFrame(comp_rows).to_csv(TAB / "table_comparators.csv", index=False)
AGG["comparators"] = {k: {a: list(map(float, b)) for a, b in v.items()} for k, v in comp.items()}

# ---------------------------------------------------------------- 3. landmark head (multi-task only)
lm_rows = []
for kind in ("cej", "apex"):
    for g in (4, 8, 16):
        r = [done(f"mt_s{s}")["test"][f"landmarks_{kind}"] for s in SEEDS]
        lm_rows.append(dict(landmark=kind.upper(), gate_px=g, recall=fmt([x[f"recall@{g}"] for x in r]),
                            precision=fmt([x[f"precision@{g}"] for x in r]), f1=fmt([x[f"f1@{g}"] for x in r]),
                            mre_matched_px=fmt([x[f"mre_matched@{g}"] for x in r], 2)))
pd.DataFrame(lm_rows).to_csv(TAB / "table_landmarks.csv", index=False)
AGG["landmarks_f1_8"] = {k: ms([done(f"mt_s{s}")["test"][f"landmarks_{k}"]["f1@8"] for s in SEEDS]) for k in ("cej", "apex")}

# ---------------------------------------------------------------- 4. RBL agreement (analysis.json): multi-task vs single-task, regimes
def an(run):
    return json.loads((RES / run / "analysis.json").read_text())


mt = {s: an(f"mt_s{s}") for s in SEEDS}
rbl_rows, rbl = [], {}
for defn, suf in (("projection", "_p"), ("strict", "")):
    for reg in ("A", "B", "B_gated", "C"):
        key = f"regime_{reg}{suf}"
        r = [mt[s][key] for s in SEEDS]
        rbl[f"{defn}_{reg}"] = {m: [x[m] for x in r] for m in ("n_ref", "n_measured", "failure_pct", "mae", "bias", "icc", "band_agreement")}
        rbl_rows.append(dict(definition=defn, regime=reg, n_ref=int(r[0]["n_ref"]), failure_pct=fmt([x["failure_pct"] for x in r], 1),
                             icc=fmt([x["icc"] for x in r]), mae_pp=fmt([x["mae"] for x in r], 2), bias_pp=fmt([x["bias"] for x in r], 2),
                             band_agreement=fmt([x["band_agreement"] for x in r])))
pd.DataFrame(rbl_rows).to_csv(TAB / "table_rbl_regimes.csv", index=False)
AGG["rbl_mt"] = {k: {m: ms(v) for m, v in d.items()} for k, d in rbl.items()}
# v2-style leading-edge arm (sensitivity): same predictions, band-edge measurement
AGG["v2edge_bias_A_strict"] = ms([mt[s]["regime_A_v2edge"]["bias"] for s in SEEDS])
# single-task has no landmark head: regime A only
st = {s: an(f"st_unet_do_s{s}") for s in SEEDS}
st_rows = []
for defn, suf in (("projection", "_p"), ("strict", "")):
    for lab, d in (("multi-task", mt), ("single-task U-Net", st)):
        r = [d[s][f"regime_A{suf}"] for s in SEEDS]
        st_rows.append(dict(definition=defn, model=lab, failure_pct=fmt([x["failure_pct"] for x in r], 1), icc=fmt([x["icc"] for x in r]),
                            mae_pp=fmt([x["mae"] for x in r], 2), bias_pp=fmt([x["bias"] for x in r], 2)))
pd.DataFrame(st_rows).to_csv(TAB / "table_rbl_regimeA_mt_vs_st.csv", index=False)
AGG["rbl_A_tests"] = {defn: {m: welch_mw([mt[s][f"regime_A{suf}"][m] for s in SEEDS], [st[s][f"regime_A{suf}"][m] for s in SEEDS])
                             for m in ("icc", "mae", "bias", "failure_pct")} for defn, suf in (("projection", "_p"), ("strict", ""))}

# ---------------------------------------------------------------- 5. site-level severity bands (projection), multi-task mean over seeds
band_rows = []
for b in mt[11]["site_band_metrics_p"]:
    sb = [mt[s]["site_band_metrics_p"][b] for s in SEEDS]
    band_rows.append(dict(band=b, n_sites=sb[0]["n_sites"], n_images=sb[0]["n_images"],
                          window_dice=fmt([x["win_dice"][0] for x in sb]), window_cldice=fmt([x["win_cldice"][0] for x in sb]),
                          line_dist_px=fmt([x["win_line_mean_px"][0] for x in sb], 2), mae_A_pp=fmt([x["mae_A"][0] for x in sb], 2)))
pd.DataFrame(band_rows).to_csv(TAB / "table_severity_bands.csv", index=False)

# ---------------------------------------------------------------- 6. calibration regions
cal_rows = []
for reg in ("all", "ref_band", "free_band"):
    c = [mt[s]["calibration"][reg] for s in SEEDS]
    cal_rows.append(dict(region=reg, ece=fmt([x["ece"] for x in c], 4), brier=fmt([x["brier"] for x in c], 4),
                         positive_rate=fmt([x["positive_rate"] for x in c], 4)))
pd.DataFrame(cal_rows).to_csv(TAB / "table_calibration.csv", index=False)
AGG["uncertainty_spearman"] = [mt[s]["uncertainty"]["spearman_entropy_vs_error"][0] for s in SEEDS]

# ---------------------------------------------------------------- 7. sweeps (thickness, w_bone) - validation Dice always; test Dice flagged
sweep_rows = []
def sweep(label, pre, ss=SEEDS[:3]):
    d = [done(f"{pre}{s}") for s in ss]
    return dict(setting=label, n_seeds=len(ss), val_dice=fmt([x["train"]["best_val_bone_dice"] for x in d]),
                test_dice=fmt([x["test"]["mean_bone_dice"] for x in d]), test_hd95=fmt([x["test"]["mean_bone_hd95"] for x in d], 1))
for label, pre in (("crest raster 3 px", "mt_t3_s"), ("crest raster 5 px", "mt_t5_s"), ("loss weight 0.5", "mt_w0.5_s"),
                   ("loss weight 1.0", "mt_w1.0_s"), ("loss weight 4.0", "mt_w4.0_s")):
    sweep_rows.append(sweep(label, pre))
ref3 = [done(f"mt_s{s}") for s in SEEDS[:3]]
sweep_rows.insert(0, dict(setting="reference (7 px, weight 2)", n_seeds=3, val_dice=fmt([x["train"]["best_val_bone_dice"] for x in ref3]),
                          test_dice=fmt([x["test"]["mean_bone_dice"] for x in ref3]), test_hd95=fmt([x["test"]["mean_bone_hd95"] for x in ref3], 1)))
pd.DataFrame(sweep_rows).to_csv(TAB / "table_sweeps.csv", index=False)

# ---------------------------------------------------------------- 8. duplicate runs on the second account (reproducibility)
dup = RAW / "_second_account"
if dup.exists():
    drows = []
    for p in sorted(dup.glob("*/DONE.json")):
        a = json.loads(p.read_text()); b = done(p.parent.name)
        drows.append(dict(run=p.parent.name, test_dice_a=a["test"]["mean_bone_dice"], test_dice_b=b["test"]["mean_bone_dice"],
                          diff=a["test"]["mean_bone_dice"] - b["test"]["mean_bone_dice"]))
    pd.DataFrame(drows).to_csv(TAB / "table_duplicate_runs.csv", index=False)
    AGG["duplicate_max_abs_diff"] = float(np.max(np.abs([r["diff"] for r in drows]))) if drows else None

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
labs = list(comp)
for i, l in enumerate(labs):
    v = comp[l]["dice"]; ax[0].scatter([i] * len(v), v, s=14, color="#33414E", alpha=.8)
    ax[0].plot([i - .25, i + .25], [np.mean(v)] * 2, color="#C2410C", lw=1.6)
ax[0].set_xticks(range(len(labs))); ax[0].set_xticklabels(["MT", "U-Net\n+do", "U-Net", "UNet\n++", "MAnet"], fontsize=7)
ax[0].set_ylabel("Test bone Dice (per image)"); ax[0].set_title("A  Segmentation", loc="left", fontsize=8.5, fontweight="bold")
for j, (reg, col) in enumerate((("A_p", "#1B7F5C"), ("B_p", "#C28A00"), ("C_p", "#C2410C"))):
    ic = [mt[s][f"regime_{reg}"]["icc"] for s in SEEDS]; fl = [mt[s][f"regime_{reg}"]["failure_pct"] for s in SEEDS]
    ax[1].scatter(fl, ic, s=18, color=col, label=reg[0])
ax[1].set_xlabel("Sites without a measurement (%)"); ax[1].set_ylabel("ICC(2,1) on measured sites")
ax[1].legend(title="Regime", fontsize=7, frameon=False); ax[1].set_title("B  Agreement vs coverage", loc="left", fontsize=8.5, fontweight="bold")
bands = [r["band"] for r in band_rows]
wd = [[mt[s]["site_band_metrics_p"][b]["win_dice"][0] for s in SEEDS] for b in bands]
ax[2].boxplot(wd, tick_labels=bands, widths=.5)
ax[2].set_xlabel("Reference RBL band (%)"); ax[2].set_ylabel("Window Dice at site"); ax[2].set_title("C  By severity", loc="left", fontsize=8.5, fontweight="bold")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig2_results.png", dpi=300); fig.savefig(FIG / "fig2_results.pdf")

(TAB / "aggregate.json").write_text(json.dumps(AGG, indent=2, default=float))
print("ok; tables:", sorted(p.name for p in TAB.glob("*.csv")))
