"""Single implementation of every segmentation metric used in v3.

Per-image Dice is the ONLY Dice used for checkpoint selection and reporting.
`pooled_dice` exists so a reader can see the difference; it is never used for a result.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from skimage.morphology import skeletonize


def _b(x) -> np.ndarray:
    return np.asarray(x).astype(bool)


def dice(pred, gt) -> float:
    p, g = _b(pred), _b(gt)
    s = p.sum() + g.sum()
    if s == 0:
        return 1.0                       # both empty
    return float(2.0 * np.logical_and(p, g).sum() / s)


def iou(pred, gt) -> float:
    p, g = _b(pred), _b(gt)
    u = np.logical_or(p, g).sum()
    return 1.0 if u == 0 else float(np.logical_and(p, g).sum() / u)


def precision(pred, gt) -> float:
    p, g = _b(pred), _b(gt)
    return 0.0 if p.sum() == 0 else float(np.logical_and(p, g).sum() / p.sum())


def recall(pred, gt) -> float:
    p, g = _b(pred), _b(gt)
    return 0.0 if g.sum() == 0 else float(np.logical_and(p, g).sum() / g.sum())


def pooled_dice(preds, gts) -> float:
    """Dice over all pixels of a set of images (NOT used for any reported result)."""
    p = np.concatenate([_b(x).ravel() for x in preds])
    g = np.concatenate([_b(x).ravel() for x in gts])
    return dice(p, g)


def boundary(mask) -> np.ndarray:
    """1-pixel inner boundary of a binary mask."""
    m = _b(mask)
    if not m.any():
        return m
    return m & ~binary_erosion(m, structure=generate_binary_structure(2, 2), border_value=0)


def surface_distances(pred, gt):
    """Symmetric boundary-to-boundary distances (pred->gt and gt->pred), in pixels.

    Returns None when either mask is empty (distance undefined).
    """
    p, g = _b(pred), _b(gt)
    if not p.any() or not g.any():
        return None
    bp, bg = boundary(p), boundary(g)
    d_to_g = distance_transform_edt(~bg)
    d_to_p = distance_transform_edt(~bp)
    return np.concatenate([d_to_g[bp], d_to_p[bg]])


def hd95_msd(pred, gt):
    d = surface_distances(pred, gt)
    if d is None:
        return float("nan"), float("nan")
    return float(np.percentile(d, 95)), float(d.mean())


def seg_metrics(pred, gt) -> dict:
    hd, msd = hd95_msd(pred, gt)
    return dict(dice=dice(pred, gt), iou=iou(pred, gt), precision=precision(pred, gt),
                recall=recall(pred, gt), hd95=hd, msd=msd, gt_empty=int(not _b(gt).any()))


# ---------------------------------------------------------------- crest line metrics
def cl_dice(pred, gt) -> float:
    """clDice (Shit et al. 2021): skeleton-in-mask precision/sensitivity."""
    p, g = _b(pred), _b(gt)
    if not p.any() or not g.any():
        return 0.0
    sp, sg = skeletonize(p), skeletonize(g)
    if not sp.any() or not sg.any():
        return 0.0
    tprec = np.logical_and(sp, g).sum() / sp.sum()
    tsens = np.logical_and(sg, p).sum() / sg.sum()
    return 0.0 if (tprec + tsens) == 0 else float(2 * tprec * tsens / (tprec + tsens))


def line_distances(pred, ref_line):
    """Distance from each reference-crest skeleton point to the nearest predicted-crest skeleton point."""
    sp, sg = skeletonize(_b(pred)), skeletonize(_b(ref_line))
    if not sp.any() or not sg.any():
        return None
    return distance_transform_edt(~sp)[sg]
