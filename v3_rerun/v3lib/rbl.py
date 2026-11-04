"""Radiographic bone loss (RBL%) measurement.

RBL% = |CEJ -> first crossing of the crest line| / |CEJ -> apex| * 100, along the CEJ-apex axis.

REFERENCE and PREDICTION go through the same function on a 1-px line. The predicted band (the model is
trained on 7-px targets) is first reduced to its 1-px centre line with `thin_prediction`; measuring the
leading edge of a thick band instead of its centre line biases the result towards zero (v2 defect).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

IMG = 512
TOL_PX = 1.5
N_SAMPLES = 2048
MIN_AXIS_PX = 20.0          # shorter CEJ-apex axes are implausible and not scored


def thin_reference(polylines, size: int = IMG) -> np.ndarray:
    """Reference crest: each annotated polyline drawn separately at 1 px (never joined)."""
    m = np.zeros((size, size), np.uint8)
    for pl in polylines or []:
        pl = np.asarray(pl, np.float32)
        if pl.ndim == 2 and len(pl) >= 2:
            cv2.polylines(m, [np.round(pl).astype(np.int32).reshape(-1, 1, 2)], False, 1, 1)
    return m.astype(bool)


def _extend_endpoints(sk: np.ndarray, length: int, back: int = 6) -> np.ndarray:
    """Extend every skeleton endpoint by `length` px along its local direction.

    Skeletonising a band of half-width w retracts each free end by about w, so a crest that ends exactly on the CEJ-apex axis
    loses its crossing even for a PERFECT segmentation. Extending by the half-width restores the thick band's extent.
    """
    out = sk.copy()
    nb = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    ends = np.argwhere(sk & (nb == 1))
    for y, x in ends:
        path, prev, cur = [(y, x)], None, (y, x)
        for _ in range(back):
            ny = [(cur[0] + dy, cur[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                  if (dy or dx) and 0 <= cur[0] + dy < sk.shape[0] and 0 <= cur[1] + dx < sk.shape[1]
                  and sk[cur[0] + dy, cur[1] + dx] and (cur[0] + dy, cur[1] + dx) != prev and (cur[0] + dy, cur[1] + dx) not in path]
            if not ny:
                break
            prev, cur = cur, ny[0]
            path.append(cur)
        if len(path) < 3:
            continue
        d = np.array([y - path[-1][0], x - path[-1][1]], float)
        n = np.linalg.norm(d)
        if n == 0:
            continue
        d /= n
        cv2.line(out.view(np.uint8), (int(x), int(y)), (int(round(x + d[1] * length)), int(round(y + d[0] * length))), 1, 1)
    return out.astype(bool)


def thin_prediction(prob_or_mask, threshold: float = 0.5, extend: int = 3) -> np.ndarray:
    """Predicted crest centre line: threshold, skeletonise to 1 px, restore the end retraction (extend = target half-width)."""
    m = np.asarray(prob_or_mask)
    m = m >= threshold if m.dtype != bool else m
    sk = skeletonize(m)
    return _extend_endpoints(sk, extend) if extend and sk.any() else sk


def rbl_percent(cej_xy, apex_xy, line: np.ndarray, tol: float = TOL_PX,
                n: int = N_SAMPLES, min_axis: float = MIN_AXIS_PX):
    """RBL% along the axis, or None when there is no crossing / implausible axis."""
    cej = np.asarray(cej_xy, float)
    apex = np.asarray(apex_xy, float)
    length = float(np.linalg.norm(apex - cej))
    if length < min_axis or not np.asarray(line).any():
        return None
    dt = distance_transform_edt(~np.asarray(line, bool))
    ts = np.linspace(0.0, 1.0, n)
    pts = cej[None] + ts[:, None] * (apex - cej)[None]
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, line.shape[1] - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, line.shape[0] - 1)
    hit = np.where(dt[yi, xi] <= tol)[0]
    if hit.size == 0:
        return None
    # centre of the FIRST contiguous run of axis samples within `tol` of the line: the crossing point.
    # (taking the first sample instead would place the crossing `tol` px too early, for every site.)
    stop = np.where(np.diff(hit) > 1)[0]
    run = hit[: stop[0] + 1] if stop.size else hit
    return float(ts[run].mean() * 100.0)


def rbl_percent_projection(cej_xy, apex_xy, line: np.ndarray, lateral_px: float = 20.0, min_axis: float = MIN_AXIS_PX):
    """Alternative definition: the most coronal crest point within `lateral_px` of the CEJ-apex axis, projected onto it.

    The strict definition needs the annotated crest to CROSS the axis, which happens at only about a quarter of DenPAR sites
    (the crest is drawn beside the root surface, not through it). Radiographic bone level is clinically read as the distance
    from the CEJ to the crest at the root surface, measured along the root, so a projected crest point is the closer analogue.
    Used identically for reference and prediction; reported as a sensitivity/coverage analysis beside the strict definition.
    """
    cej, apex = np.asarray(cej_xy, float), np.asarray(apex_xy, float)
    ax = apex - cej
    length = float(np.linalg.norm(ax))
    ys, xs = np.nonzero(np.asarray(line, bool))
    if length < min_axis or xs.size == 0:
        return None
    u = ax / length
    d = np.stack([xs - cej[0], ys - cej[1]], 1).astype(float)
    t = d @ u / length
    lateral = np.abs(d[:, 0] * u[1] - d[:, 1] * u[0])
    ok = (t >= -0.02) & (t <= 1.0) & (lateral <= lateral_px)
    if not ok.any():
        return None
    return float(max(t[ok].min(), 0.0) * 100.0)


def rbl_percent_leading_edge(cej_xy, apex_xy, mask, tol: float = TOL_PX, n: int = 1024, min_axis: float = MIN_AXIS_PX):
    """The v2 routine, kept ONLY as a sensitivity arm: first axis sample within `tol` of a (thick) mask.

    On a 7-px predicted band this lands at the band's leading edge, not its centre line, and biases RBL% towards zero.
    Never used for a reported result; the analysis reports it beside the v3 value to show the size of the artefact.
    """
    cej, apex = np.asarray(cej_xy, float), np.asarray(apex_xy, float)
    if np.linalg.norm(apex - cej) < min_axis or not np.asarray(mask).any():
        return None
    dt = distance_transform_edt(~np.asarray(mask, bool))
    ts = np.linspace(0.0, 1.0, n)
    p = cej[None] + ts[:, None] * (apex - cej)[None]
    xi = np.clip(np.round(p[:, 0]).astype(int), 0, mask.shape[1] - 1)
    yi = np.clip(np.round(p[:, 1]).astype(int), 0, mask.shape[0] - 1)
    h = np.where(dt[yi, xi] <= tol)[0]
    return None if h.size == 0 else float(ts[h[0]] * 100.0)


def band(v: float) -> int:
    """0: <15%, 1: 15-33%, 2: >33%."""
    return 0 if v < 15 else (1 if v <= 33 else 2)


BAND_NAMES = ["<15", "15-33", ">33"]


def perfect_prediction_check(sites, ref_line, gt_mask7, tolerance_pp: float = 1.0):
    """Feed the 7-px reference mask through the prediction pipeline.

    A correct pipeline returns the reference RBL (to within `tolerance_pp`). Returns
    (n_scored, n_within, deltas).
    """
    thin = thin_prediction(gt_mask7, threshold=0.5)
    deltas = []
    for cej, apex in sites:
        r = rbl_percent(cej, apex, ref_line)
        p = rbl_percent(cej, apex, thin)
        if r is None:
            continue
        deltas.append(np.nan if p is None else p - r)
    d = np.asarray(deltas, float)
    ok = np.isfinite(d) & (np.abs(d) <= tolerance_pp)
    return int(len(d)), int(ok.sum()), d
