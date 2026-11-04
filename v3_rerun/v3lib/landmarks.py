"""Landmark decoding and evaluation.

Peaks: local maxima of the heatmap above max(rel_thr * channel_max, ABS_MIN), min separation 12 px (1.5 sigma),
refined by a centre of mass over +-3 sigma. Matching: one-to-one Hungarian assignment with a distance gate, so a single
predicted peak cannot be credited to several reference landmarks (the v2 nearest-neighbour rule could), and
every reference landmark counts (a missing prediction is a miss, never a skipped image).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max

SIGMA = 8.0
ABS_MIN = 0.02
MIN_DIST = 12
GATES = (4, 8, 16)


def decode_peaks(heatmap: np.ndarray, rel_thr: float = 0.35, sigma: float = SIGMA) -> np.ndarray:
    """(H,W) -> (N,2) [x, y] sub-pixel peaks."""
    hm = np.clip(np.asarray(heatmap, np.float32), 0, None)
    mx = float(hm.max()) if hm.size else 0.0
    if mx <= ABS_MIN:
        return np.zeros((0, 2), np.float32)
    coords = peak_local_max(hm, min_distance=MIN_DIST, threshold_abs=max(rel_thr * mx, ABS_MIN))
    if coords.size == 0:
        return np.zeros((0, 2), np.float32)
    r = int(round(3 * sigma))
    H, W = hm.shape
    out = []
    for cy, cx in coords:
        y0, y1, x0, x1 = max(0, cy - r), min(H, cy + r + 1), max(0, cx - r), min(W, cx + r + 1)
        win = hm[y0:y1, x0:x1]
        s = float(win.sum())
        if s <= 1e-8:
            out.append([float(cx), float(cy)]); continue
        ys, xs = np.arange(y0, y1, dtype=np.float32), np.arange(x0, x1, dtype=np.float32)
        out.append([float((win.sum(0) * xs).sum() / s), float((win.sum(1) * ys).sum() / s)])
    return np.asarray(out, np.float32)


def match(pred_xy: np.ndarray, ref_xy: np.ndarray, gate: float):
    """One-to-one assignment within `gate` px. Returns (matched_distances, n_pred, n_ref)."""
    pred_xy = np.atleast_2d(pred_xy).reshape(-1, 2)
    ref_xy = np.atleast_2d(ref_xy).reshape(-1, 2)
    if len(pred_xy) == 0 or len(ref_xy) == 0:
        return np.zeros(0), len(pred_xy), len(ref_xy)
    d = np.linalg.norm(ref_xy[:, None] - pred_xy[None], axis=-1)
    cost = np.where(d <= gate, d, 1e6)
    ri, pi = linear_sum_assignment(cost)
    keep = cost[ri, pi] < 1e6
    return d[ri[keep], pi[keep]], len(pred_xy), len(ref_xy)


def landmark_scores(per_image: list[dict], gates=GATES) -> dict:
    """per_image: [{'pred': (N,2), 'ref': (M,2)}, ...] for ONE landmark type, all images. No image is dropped."""
    out = {}
    n_ref = sum(len(np.atleast_2d(x["ref"]).reshape(-1, 2)) for x in per_image)
    n_pred = sum(len(np.atleast_2d(x["pred"]).reshape(-1, 2)) for x in per_image)
    out["n_ref"], out["n_pred"] = int(n_ref), int(n_pred)
    for g in gates:
        tp, dists = 0, []
        for x in per_image:
            d, _, _ = match(x["pred"], x["ref"], g)
            tp += len(d); dists.extend(d.tolist())
        rec = tp / n_ref if n_ref else float("nan")
        prec = tp / n_pred if n_pred else 0.0
        f1 = 0.0 if (rec + prec) == 0 or not np.isfinite(rec) else 2 * rec * prec / (rec + prec)
        out[f"recall@{g}"], out[f"precision@{g}"], out[f"f1@{g}"] = float(rec), float(prec), float(f1)
        out[f"mre_matched@{g}"] = float(np.mean(dists)) if dists else float("nan")
    # v2-style nearest-neighbour radial error, computed over EVERY reference landmark that has at least one prediction
    nn_err, no_pred = [], 0
    for x in per_image:
        ref, pred = np.atleast_2d(x["ref"]).reshape(-1, 2), np.atleast_2d(x["pred"]).reshape(-1, 2)
        if len(ref) and len(pred):
            nn_err.extend(np.linalg.norm(ref[:, None] - pred[None], axis=-1).min(1).tolist())
        elif len(ref):
            no_pred += len(ref)
    out["nn_mre_px"] = float(np.mean(nn_err)) if nn_err else float("nan")
    out["nn_median_px"] = float(np.median(nn_err)) if nn_err else float("nan")
    out["ref_without_any_prediction"] = int(no_pred)
    return out
