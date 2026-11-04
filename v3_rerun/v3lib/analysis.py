"""Per-run analysis: turns raw per-image outputs (maps + audit sites) into every number the manuscript reports.

Inputs  : processed cache (Testing), audit sites_all.csv, runs/<id>/test/{maps/*.npz, per_case.csv}
Outputs : <out>/analysis.json and <out>/sites_scored.csv      (nothing is typed in; the manuscript is generated from these)

Two RBL definitions (PROTOCOL.md amendment 5), each applied identically to reference and prediction:
  strict      the annotated crest must cross the CEJ-apex axis (v2-comparable)          suffix ""
  projection  most coronal crest point within PROJ_G px of the axis, projected on it    suffix "_p"
Three regimes per definition:
  A  reference landmarks + predicted crest     (isolates crest segmentation; also valid for single-task models)
  B  oracle-assisted: predicted landmark nearest the reference one, no gate (the v2 definition)
  C  fully automatic: the model pairs its own landmarks (geodesic pairing through the PREDICTED tooth mask by default);
     a reference site is scored only if a predicted site lies within GATE px of BOTH reference landmarks, else: failure
The predicted crest is measured on its 1-px centre line (end-extended), through the same function as the reference.
The v2 leading-edge arm (`*_v2edge`) is computed only to show the size of that artefact.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import distance_transform_edt

from . import landmarks as lm
from . import metrics as M
from . import rbl
from . import sites as sitelib
from . import stats as vstats

GATE = 16.0
WIN = 32            # site window half-width (px)
NBIN = 15
BAND_PX = 15
PROJ_G = 20.0
DEFS = {"": ("ref_rbl", lambda c, a, line: rbl.rbl_percent(c, a, line)),
        "_p": ("ref_rbl_p", lambda c, a, line: rbl.rbl_percent_projection(c, a, line, PROJ_G))}


# ------------------------------------------------------------------ helpers
def _nearest(pts: np.ndarray, p: np.ndarray):
    if len(pts) == 0:
        return None, np.inf
    d = np.linalg.norm(pts - p[None], axis=1)
    k = int(np.argmin(d))
    return pts[k], float(d[k])


def auto_sites(cej_p, apex_p, method: str = "geodesic", lam: float = 0.5, tooth_mask=None):
    if method == "geodesic":
        pairs = sitelib.pair_geodesic(cej_p, apex_p, tooth_mask if tooth_mask is not None else np.zeros((512, 512)))
    else:
        pairs = sitelib.pair_many_to_one(cej_p, apex_p, lam)
    return [(np.asarray(c, float), np.asarray(a, float)) for c, a in pairs]


def assign_auto(ref_sites, cand_sites, gate=GATE):
    """One-to-one: each candidate used at most once, scored only when BOTH landmarks are within the gate."""
    pairs = []
    for i, (rc, ra) in enumerate(ref_sites):
        for j, (pc, pa) in enumerate(cand_sites):
            dc, da = np.linalg.norm(pc - rc), np.linalg.norm(pa - ra)
            if dc <= gate and da <= gate:
                pairs.append((dc + da, i, j))
    pairs.sort()
    used_i, used_j, out = set(), set(), {}
    for _, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j); out[i] = j
    return out


def window_metrics(pred_b, gt7, thin_ref, centre_xy, half=WIN):
    cx, cy = int(round(centre_xy[0])), int(round(centre_xy[1]))
    y0, y1, x0, x1 = max(0, cy - half), min(512, cy + half), max(0, cx - half), min(512, cx + half)
    p, g, r = pred_b[y0:y1, x0:x1], gt7[y0:y1, x0:x1], thin_ref[y0:y1, x0:x1]
    out = dict(win_dice=M.dice(p, g), win_cldice=M.cl_dice(p, g))
    dd = M.line_distances(p, r)
    out["win_line_mean_px"] = float(dd.mean()) if dd is not None else np.nan
    return out


def region_bins(prob, y, region):
    """Per-image calibration statistics for one pixel region: (NBIN,3) [count, sum_p, sum_y], Brier sum, n."""
    p = prob[region].astype(np.float64); t = y[region].astype(np.float64)
    if p.size == 0:
        return np.zeros((NBIN, 3)), 0.0, 0
    idx = np.clip((p * NBIN).astype(int), 0, NBIN - 1)          # equal-width bins over [0,1]
    stat = np.stack([np.bincount(idx, minlength=NBIN), np.bincount(idx, weights=p, minlength=NBIN),
                     np.bincount(idx, weights=t, minlength=NBIN)], 1)
    return stat, float(((p - t) ** 2).sum()), int(p.size)


def ece_from_stats(stat_sum: np.ndarray):
    n = stat_sum[:, 0]
    N = n.sum()
    ok = n > 0
    return float((n[ok] / N * np.abs(stat_sum[ok, 2] / n[ok] - stat_sum[ok, 1] / n[ok])).sum()) if N else float("nan")


# ------------------------------------------------------------------ main
def analyze_run(run_dir: str | Path, proc_dir: str | Path, sites_csv: str | Path, rel_thr: float,
                out_dir: str | Path, has_landmarks: bool = True, B: int = 2000, pair_method: str = "geodesic",
                pair_lam: float = 0.5, exclude_ids: tuple = ()) -> dict:
    run, proc, out = Path(run_dir), Path(proc_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sites_all = pd.read_csv(sites_csv)
    sites_all = sites_all[sites_all.split == "Testing"]
    per_case = pd.read_csv(run / "test" / "per_case.csv")
    ids = [i for i in per_case.image_id.astype(str) if i not in set(map(str, exclude_ids))]
    per_case = per_case[per_case.image_id.astype(str).isin(ids)]

    srows = []
    cal_stats = {k: [] for k in ("all", "ref_band", "free_band")}
    cal_brier = {k: [] for k in cal_stats}; cal_n = {k: [] for k in cal_stats}
    for iid in ids:
        z = np.load(proc / "Testing" / f"{iid}.npz", allow_pickle=True)
        m = np.load(run / "test" / "maps" / f"{iid}.npz")
        prob = m["bone_prob"].astype(np.float32)
        pb = prob >= 0.5
        gt7 = z["bone7"].astype(bool)
        ref_line = rbl.thin_reference(list(z["polylines_xy"]))
        thin_pred = rbl.thin_prediction(pb)

        dt_ref = distance_transform_edt(~ref_line) if ref_line.any() else np.full(prob.shape, np.inf)
        dt_free = distance_transform_edt(~(prob > 0.1)) if (prob > 0.1).any() else np.full(prob.shape, np.inf)
        regions = dict(all=np.ones_like(gt7, bool), ref_band=dt_ref <= BAND_PX, free_band=dt_free <= BAND_PX)
        for k, reg in regions.items():
            st, br, n = region_bins(prob, gt7, reg)
            cal_stats[k].append(st); cal_brier[k].append(br); cal_n[k].append(n)

        cej_p = apex_p = np.zeros((0, 2), np.float32)
        tooth_pred = None
        if has_landmarks and "kp_heatmaps" in m.files:
            hm = m["kp_heatmaps"].astype(np.float32)
            cej_p, apex_p = lm.decode_peaks(hm[0], rel_thr), lm.decode_peaks(hm[1], rel_thr)
            tooth_pred = (m["tooth_prob"].astype(np.float32) >= 0.5) if "tooth_prob" in m.files else None
        cand = auto_sites(cej_p, apex_p, pair_method, pair_lam, tooth_pred) if has_landmarks and len(cej_p) and len(apex_p) else []

        sub = sites_all[sites_all.image_id.astype(str) == iid]
        ref_sites = [(np.array([r.cej_x, r.cej_y]), np.array([r.apex_x, r.apex_y])) for r in sub.itertuples()]
        assign = assign_auto(ref_sites, cand) if cand else {}
        for k, r in enumerate(sub.itertuples()):
            c_ref, a_ref = ref_sites[k]
            row = dict(image_id=iid, site=int(r.site), ambiguous=int(r.ambiguous), axis_px=r.axis_px,
                       ref_rbl=r.ref_rbl, ref_rbl_p=r.ref_rbl_p)
            if pd.isna(r.ref_rbl) and pd.isna(r.ref_rbl_p):
                srows.append(row); continue
            cp, dc = _nearest(cej_p, c_ref) if has_landmarks else (None, np.inf)
            ap, da = _nearest(apex_p, a_ref) if has_landmarks else (None, np.inf)
            if has_landmarks:
                row["B_dc"], row["B_da"] = dc, da
            row["C_assigned"] = int(k in assign) if has_landmarks else np.nan
            for sfx, (refcol, fn) in DEFS.items():
                ref_v = getattr(r, refcol)
                if pd.isna(ref_v):
                    continue
                crossing = c_ref + (ref_v / 100.0) * (a_ref - c_ref)
                for kk, vv in window_metrics(pb, gt7, ref_line, crossing).items():
                    row[kk + sfx] = vv
                row["A" + sfx] = fn(c_ref, a_ref, thin_pred)
                if sfx == "":
                    row["A_v2edge"] = rbl.rbl_percent_leading_edge(c_ref, a_ref, pb)
                if has_landmarks and cp is not None and ap is not None:
                    row["B" + sfx] = fn(cp, ap, thin_pred)
                    row["B_gated" + sfx] = row["B" + sfx] if (dc <= GATE and da <= GATE) else None
                    if sfx == "":
                        row["B_v2edge"] = rbl.rbl_percent_leading_edge(cp, ap, pb)
                if k in assign:
                    pc, pa = cand[assign[k]]
                    row["C" + sfx] = fn(pc, pa, thin_pred)
                    if sfx == "":
                        row["C_v2edge"] = rbl.rbl_percent_leading_edge(pc, pa, pb)
            srows.append(row)
    df = pd.DataFrame(srows)
    df.to_csv(out / "sites_scored.csv", index=False)
    res = dict(run=run.name, n_images=len(ids), excluded_images=list(map(str, exclude_ids)), sites_total=int(len(df)),
               rel_thr=rel_thr, pair_method=pair_method, pair_lam=pair_lam, proj_lateral_px=PROJ_G)

    def regime(col: str, refcol: str, comp: pd.DataFrame) -> dict | None:
        if col not in comp:
            return None
        s = comp.dropna(subset=[col])
        r = dict(n_ref=int(len(comp)), n_images_ref=int(comp.image_id.nunique()), n_measured=int(len(s)),
                 n_failed=int(len(comp) - len(s)), failure_pct=float(100 * (len(comp) - len(s)) / max(len(comp), 1)))
        if len(s) < 5:
            return r
        e = (s[col] - s[refcol]).to_numpy(); ae = np.abs(e)
        icc, lo, hi = vstats.icc21(s[refcol], s[col])
        _, clo, chi = vstats.cluster_bootstrap_icc(s[refcol].to_numpy(), s[col].to_numpy(), s.image_id.to_numpy(), B=B)
        mae = vstats.cluster_bootstrap(ae, s.image_id.to_numpy(), np.mean, B=B)
        med = vstats.cluster_bootstrap(ae, s.image_id.to_numpy(), np.median, B=B)
        bias = vstats.cluster_bootstrap(e, s.image_id.to_numpy(), np.mean, B=B)
        r.update(mae=mae[0], mae_ci=[mae[1], mae[2]], median_ae=med[0], median_ae_ci=[med[1], med[2]],
                 bias=bias[0], bias_ci=[bias[1], bias[2]],
                 loa=[float(e.mean() - 1.96 * e.std(ddof=1)), float(e.mean() + 1.96 * e.std(ddof=1))],
                 icc=icc, icc_ci_analytic=[lo, hi], icc_ci_cluster_bootstrap=[clo, chi], pred_zero_n=int((s[col] <= 0.5).sum()))
        rb = s[refcol].map(rbl.band).to_numpy(); pbn = s[col].map(rbl.band).to_numpy()
        cm = np.zeros((3, 3), int)
        for a_, b_ in zip(rb, pbn):
            cm[a_, b_] += 1
        r["band_confusion"] = cm.tolist(); r["band_agreement"] = float(np.trace(cm) / cm.sum())
        r["under_staged"] = int(np.tril(cm, -1).sum()); r["over_staged"] = int(np.triu(cm, 1).sum())
        rho = stats.spearmanr(s[refcol], ae)
        r["error_vs_severity_spearman"] = [float(rho.statistic), float(rho.pvalue)]
        return r

    for sfx, (refcol, _) in DEFS.items():
        comp = df.dropna(subset=[refcol]).copy()
        res[f"sites_ref_computable{sfx}"] = int(len(comp)); res[f"images_with_scored_site{sfx}"] = int(comp.image_id.nunique())
        names = ["A", "B", "B_gated", "C"] + (["A_v2edge", "B_v2edge", "C_v2edge"] if sfx == "" else [])
        for col in names:
            res[f"regime_{col}{sfx}"] = regime(col + ("" if col.endswith("v2edge") else sfx), refcol, comp)
        bands = comp[refcol].map(rbl.band)
        for col in ("A", "B", "C"):
            if col + sfx not in comp:
                continue
            fails = [int(comp.loc[bands == b, col + sfx].isna().sum()) for b in range(3)]
            tot = [int((bands == b).sum()) for b in range(3)]
            ok = all(tot) and sum(fails) not in (0, sum(tot))
            z_, p_ = vstats.cochran_armitage(fails, tot) if ok else (float("nan"), float("nan"))
            res[f"failure_by_band_{col}{sfx}"] = dict(failed=fails, total=tot, rate=[f / t if t else None for f, t in zip(fails, tot)],
                                                      trend_z=z_, trend_p=p_)
        bm = {}
        for b in range(3):
            sb = comp[bands == b]
            d = dict(n_sites=int(len(sb)), n_images=int(sb.image_id.nunique()))
            for c in ("win_dice", "win_cldice", "win_line_mean_px"):
                d[c] = list(vstats.cluster_bootstrap(sb[c + sfx].to_numpy(), sb.image_id.to_numpy(), np.nanmean, B=B))
            if "A" + sfx in sb:
                s2 = sb.dropna(subset=["A" + sfx])
                if len(s2):
                    d["mae_A"] = list(vstats.cluster_bootstrap((s2["A" + sfx] - s2[refcol]).abs().to_numpy(), s2.image_id.to_numpy(), np.mean, B=B))
            bm[rbl.BAND_NAMES[b]] = d
        res[f"site_band_metrics{sfx}"] = bm

    rng = np.random.default_rng(0)
    cal = {}
    for k in cal_stats:
        S_ = np.stack(cal_stats[k]); Br = np.asarray(cal_brier[k]); N_ = np.asarray(cal_n[k])
        tot = S_.sum(0)
        boots = [ece_from_stats(S_[rng.integers(0, len(S_), len(S_))].sum(0)) for _ in range(B)]
        cal[k] = dict(ece=ece_from_stats(tot), ece_ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                      brier=float(Br.sum() / max(N_.sum(), 1)), positive_rate=float(tot[:, 2].sum() / max(tot[:, 0].sum(), 1)),
                      n_pixels=int(N_.sum()),
                      reliability=dict(count=tot[:, 0].tolist(), mean_p=(tot[:, 1] / np.maximum(tot[:, 0], 1)).tolist(),
                                       frac_pos=(tot[:, 2] / np.maximum(tot[:, 0], 1)).tolist()))
    res["calibration"] = cal
    res["calibration_ratio_refband_over_all"] = float(cal["ref_band"]["ece"] / cal["all"]["ece"]) if cal["all"]["ece"] else float("nan")
    res["calibration_ratio_freeband_over_all"] = float(cal["free_band"]["ece"] / cal["all"]["ece"]) if cal["all"]["ece"] else float("nan")

    if "entropy_mean" in per_case and per_case.entropy_mean.nunique() > 1:
        rho = stats.spearmanr(per_case.entropy_mean, 1 - per_case.bone_dice)
        res["uncertainty"] = dict(spearman_entropy_vs_error=[float(rho.statistic), float(rho.pvalue)], n=int(len(per_case)))

    seg = {}
    for c in per_case.columns:
        if c == "image_id" or per_case[c].dtype == object:
            continue
        seg[c] = list(vstats.cluster_bootstrap(per_case[c].to_numpy(), np.arange(len(per_case)), np.nanmean, B=B))
    res["per_image_summary"] = seg
    (out / "analysis.json").write_text(json.dumps(res, indent=2))
    return res
