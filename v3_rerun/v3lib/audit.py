"""Data audit (no model involved). Writes sites_all.csv, images_all.csv, dhash_pairs.csv and data_audit.json.

Everything here is a property of DenPAR and of the measurement definitions, independent of any trained model.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import rbl, sites as sitelib

SPLITS = ["Training", "Validation", "Testing"]
LAMS = [0.0, 0.5, 1.0, 2.0, 4.0]
G_GRID = [10, 20, 30, 40]
G_PRIMARY = 20.0
S = 512


def run_audit(proc_dir: str | Path, out_dir: str | Path, log=print) -> dict:
    proc, out = Path(proc_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pair_acc: dict = {}
    rows, per_img, hashes = [], [], {}
    widths, coverage = [], {g: [0, 0] for g in [0] + G_GRID}
    floor = {sp: {"cross": [], "proj": [], "edge": [], "px_cross": [], "px_proj": []} for sp in SPLITS}

    for split in SPLITS:
        files = sorted((proc / split).glob("*.npz"))
        for n_f, f in enumerate(files):
            z = np.load(f, allow_pickle=True)
            iid = f.stem
            cej, apx = z["cej_xy"], z["apex_xy"]
            polys, polys_o = list(z["polylines_xy"]), list(z["polylines_xy_orig"])
            H, W = [int(v) for v in z["orig_hw"]]
            ref = rbl.thin_reference(polys)
            thin_gt = rbl.thin_prediction(z["bone7"].astype(bool))          # a PERFECT prediction, thinned like any prediction
            thick = z["bone7"].astype(bool)
            tooth_union = z["tooth_mask"]
            ss, st = sitelib.build_sites(cej, apx, z["tooth_stack"])
            gp = sitelib.greedy_pairs(cej, apx)
            for meth, lam in [("greedy", 0.0)] + [("many", l_) for l_ in LAMS] + [("geodesic", 0.0)]:
                ok_, tot_ = sitelib.pairing_accuracy(ss, cej, apx, meth, lam, tooth_mask=tooth_union)
                key = f"many_{lam}" if meth == "many" else meth
                a_ = pair_acc.setdefault((split, key), [0, 0]); a_[0] += ok_; a_[1] += tot_
            tset = {(tuple(np.round(x["cej"].astype(np.float32), 3)), tuple(np.round(x["apex"].astype(np.float32), 3))) for x in ss}
            gset = {(tuple(np.round(np.float32(c), 3)), tuple(np.round(np.float32(a), 3))) for c, a in gp}
            agree = len(tset & gset)
            for t_ in z["tooth_stack"]:
                ys, xs = np.nonzero(t_)
                if len(xs):
                    widths.append(int(xs.max() - xs.min() + 1))
            n_ref = 0
            ref_o = rbl.thin_reference(polys_o, size=max(H, W)) if ss else None
            sx_, sy_ = W / S, H / S
            for k, x in enumerate(ss):
                r = rbl.rbl_percent(x["cej"], x["apex"], ref)
                rp = rbl.rbl_percent_projection(x["cej"], x["apex"], ref, G_PRIMARY)
                r_o = rbl.rbl_percent(x["cej"] * [sx_, sy_], x["apex"] * [sx_, sy_], ref_o)
                length = float(np.linalg.norm(x["apex"] - x["cej"]))
                row = dict(split=split, image_id=iid, site=k, tooth=x["tooth"], ambiguous=int(x["ambiguous"]),
                           cej_x=x["cej"][0], cej_y=x["cej"][1], apex_x=x["apex"][0], apex_y=x["apex"][1],
                           axis_px=length, ref_rbl=r, ref_rbl_p=rp, ref_rbl_orig=r_o)
                for g in G_GRID:
                    coverage[g][1] += 1
                    coverage[g][0] += int(rbl.rbl_percent_projection(x["cej"], x["apex"], ref, g) is not None)
                coverage[0][1] += 1; coverage[0][0] += int(r is not None)
                # perfect-prediction floor: the 7-px reference mask, thinned and measured like a prediction
                for name, ref_v, pred_v in (("cross", r, rbl.rbl_percent(x["cej"], x["apex"], thin_gt)),
                                            ("proj", rp, rbl.rbl_percent_projection(x["cej"], x["apex"], thin_gt, G_PRIMARY)),
                                            ("edge", r, rbl.rbl_percent_leading_edge(x["cej"], x["apex"], thick))):
                    row[f"perfect_delta_{name}"] = (pred_v - ref_v) if (ref_v is not None and pred_v is not None) else np.nan
                    if ref_v is not None and pred_v is None:
                        row[f"perfect_missing_{name}"] = 1
                    if ref_v is not None and pred_v is not None:
                        floor[split][name].append(pred_v - ref_v)
                        if name in ("cross", "proj"):
                            floor[split][f"px_{name}"].append((pred_v - ref_v) / 100.0 * length)
                rows.append(row)
                n_ref += int(r is not None)
            per_img.append(dict(split=split, image_id=iid, orig_h=H, orig_w=W, aspect=W / H, n_polylines=len(polys),
                                bone7_frac=float(z["bone7"].mean()), n_greedy_pairs=len(gp), greedy_agree_with_tooth=int(agree),
                                **st, n_ref_computable=n_ref))
            g = cv2.resize((z["image"] * 255).astype(np.uint8), (9, 8), interpolation=cv2.INTER_AREA)
            hashes[(split, iid)] = (g[:, 1:] > g[:, :-1]).ravel()
            if n_f % 100 == 0:
                log(f"[audit] {split} {n_f}/{len(files)}")

    sites_df, img_df = pd.DataFrame(rows), pd.DataFrame(per_img)
    sites_df.to_csv(out / "sites_all.csv", index=False); img_df.to_csv(out / "images_all.csv", index=False)

    keys = list(hashes); H64 = np.stack([hashes[k] for k in keys])
    pairs = []
    for i in range(len(keys)):
        d = (H64[i + 1:] != H64[i]).sum(1)
        for j in np.where(d <= 6)[0]:
            pairs.append(dict(a_split=keys[i][0], a=keys[i][1], b_split=keys[i + 1 + j][0], b=keys[i + 1 + j][1], hamming=int(d[j])))
    pd.DataFrame(pairs).to_csv(out / "dhash_pairs.csv", index=False)
    cross = [p for p in pairs if p["a_split"] != p["b_split"]]

    methods = sorted({m for _, m in pair_acc})
    pacc = {m: {sp: (pair_acc[(sp, m)][0] / pair_acc[(sp, m)][1] if pair_acc.get((sp, m), [0, 0])[1] else None) for sp in SPLITS}
            for m in methods}
    trval = {m: (pair_acc[("Training", m)][0] + pair_acc[("Validation", m)][0]) /
                max(pair_acc[("Training", m)][1] + pair_acc[("Validation", m)][1], 1)
             for m in methods if m != "greedy"}
    best = max(trval, key=lambda m: (round(trval[m], 6), m == "geodesic"))   # chosen on training + validation only

    def fl(v, within_px=None):
        v = np.asarray(v, float)
        if len(v) == 0:
            return None
        d = dict(n=int(len(v)), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                 mae=float(np.abs(v).mean()), p95_abs=float(np.percentile(np.abs(v), 95)),
                 share_within_1pp=float((np.abs(v) <= 1).mean()))
        return d

    comp = sites_df.dropna(subset=["ref_rbl"])
    comp_p = sites_df.dropna(subset=["ref_rbl_p"])
    test_floor = {k: fl(v) for k, v in floor["Testing"].items() if not k.startswith("px_")}
    test_floor["px_cross_p95_abs"] = float(np.percentile(np.abs(floor["Testing"]["px_cross"]), 95)) if floor["Testing"]["px_cross"] else None
    test_floor["px_proj_p95_abs"] = float(np.percentile(np.abs(floor["Testing"]["px_proj"]), 95)) if floor["Testing"]["px_proj"] else None
    test_floor["missing_cross"] = int(sites_df[sites_df.split == "Testing"].get("perfect_missing_cross", pd.Series(dtype=float)).fillna(0).sum())
    res = dict(
        pairing_accuracy=pacc, pairing_trainval_accuracy=trval, pairing_selected=best,
        pair_lam_selected=float(best.split("_")[1]) if best.startswith("many") else None,
        images=img_df.groupby("split").size().to_dict(),
        sites_total=int(len(sites_df)), sites_per_split=sites_df.groupby("split").size().to_dict(),
        ref_computable_strict=int(len(comp)), ref_computable_strict_per_split=comp.groupby("split").size().to_dict(),
        ref_computable_projection=int(len(comp_p)), ref_computable_projection_per_split=comp_p.groupby("split").size().to_dict(),
        images_with_strict_site_test=int(comp[comp.split == "Testing"].image_id.nunique()),
        images_with_proj_site_test=int(comp_p[comp_p.split == "Testing"].image_id.nunique()),
        coverage_by_lateral_gate={("strict" if g == 0 else str(g)): (coverage[g][0] / coverage[g][1] if coverage[g][1] else None) for g in coverage},
        tooth_width_px=dict(median=float(np.median(widths)), p10=float(np.percentile(widths, 10)), p90=float(np.percentile(widths, 90))),
        cej_total=int(img_df.n_cej.sum()), apex_total=int(img_df.n_apex.sum()),
        cej_unassigned=int(img_df.cej_unassigned.sum()), apex_unassigned=int(img_df.apex_unassigned.sum()),
        cej_ambiguous=int(img_df.cej_ambiguous.sum()), cej_without_apex=int(img_df.cej_no_apex.sum()),
        greedy_pairs_total=int(img_df.n_greedy_pairs.sum()), greedy_pairs_agreeing_with_tooth_sites=int(img_df.greedy_agree_with_tooth.sum()),
        ambiguous_sites=int(sites_df.ambiguous.sum()),
        perfect_prediction_floor_test=test_floor,
        perfect_prediction_floor_all_splits={sp: {k: fl(v) for k, v in floor[sp].items() if not k.startswith("px_")} for sp in SPLITS},
        resize_sensitivity_pp=dict(n=int(sites_df.ref_rbl_orig.notna().sum()),
                                   mean=float((sites_df.ref_rbl_orig - sites_df.ref_rbl).mean()),
                                   p95_abs=float((sites_df.ref_rbl_orig - sites_df.ref_rbl).abs().quantile(0.95))),
        aspect_ratio=dict(min=float(img_df.aspect.min()), median=float(img_df.aspect.median()), max=float(img_df.aspect.max())),
        near_duplicates=dict(pairs_total=len(pairs), cross_split=len(cross),
                             involving_test=len([p for p in cross if "Testing" in (p["a_split"], p["b_split"])]),
                             test_image_ids=sorted({(p["a"] if p["a_split"] == "Testing" else p["b"]) for p in cross
                                                    if "Testing" in (p["a_split"], p["b_split"])})),
        empty_bone_images=img_df[img_df.n_polylines == 0].groupby("split").size().to_dict(),
        bone7_frac_test_mean_pct=float(100 * img_df[img_df.split == "Testing"].bone7_frac.mean()),
    )
    # Gate (amendment 4, see PROTOCOL.md): the v2 defect was a SYSTEMATIC bias, so the gate is on the signed mean error of a
    # perfect prediction (|mean| <= 0.5 pp) for both definitions; the spread is reported as the measurement floor.
    gate = {}
    for name in ("cross", "proj"):
        f_ = test_floor[name]
        gate[name] = dict(mean=f_["mean"] if f_ else None, passed=bool(f_ and abs(f_["mean"]) <= 0.5))
    gate["v2_leading_edge_mean"] = test_floor["edge"]["mean"] if test_floor.get("edge") else None
    res["perfect_prediction_gate"] = gate
    (out / "data_audit.json").write_text(json.dumps(res, indent=2))
    return res
