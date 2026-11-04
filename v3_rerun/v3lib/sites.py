"""Reference site construction from DenPAR tooth masks (no nearest-neighbour pairing between CEJ and apex).

A site = one annotated CEJ + the nearest annotated apex that belongs to the SAME tooth.
A point belongs to the tooth whose mask is nearest to it; a point is 'ambiguous' when the second-nearest
tooth is within AMBIG_PX of the nearest. All exclusions are counted so the paper can report them.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

AMBIG_PX = 2.0
MAX_ASSIGN_PX = 12.0          # a point farther than this from every tooth mask is left unassigned


def _dist_stack(tooth_stack: np.ndarray) -> np.ndarray:
    return np.stack([distance_transform_edt(~(tooth_stack[k] > 0)) for k in range(len(tooth_stack))])


def assign_points(points_xy: np.ndarray, dists: np.ndarray):
    """-> (tooth_idx[int, -1 if unassigned], ambiguous[bool]) for each point."""
    pts = np.atleast_2d(points_xy).reshape(-1, 2)
    h, w = dists.shape[1:]
    idx, amb = [], []
    for x, y in pts:
        xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
        d = dists[:, yi, xi]
        order = np.argsort(d)
        if len(d) == 0 or d[order[0]] > MAX_ASSIGN_PX:
            idx.append(-1); amb.append(False); continue
        idx.append(int(order[0]))
        amb.append(bool(len(d) > 1 and d[order[1]] - d[order[0]] < AMBIG_PX))
    return np.asarray(idx, int), np.asarray(amb, bool)


def build_sites(cej_xy, apex_xy, tooth_stack):
    """Return (sites, stats). sites: list of dict(cej, apex, tooth, ambiguous)."""
    cej_xy = np.atleast_2d(cej_xy).reshape(-1, 2)
    apex_xy = np.atleast_2d(apex_xy).reshape(-1, 2)
    stats = dict(n_teeth=int(len(tooth_stack)), n_cej=int(len(cej_xy)), n_apex=int(len(apex_xy)),
                 cej_unassigned=0, apex_unassigned=0, cej_ambiguous=0, cej_no_apex=0, n_sites=0)
    if len(tooth_stack) == 0 or len(cej_xy) == 0:
        return [], stats
    dists = _dist_stack(tooth_stack)
    ci, ca = assign_points(cej_xy, dists)
    ai, _ = assign_points(apex_xy, dists) if len(apex_xy) else (np.zeros(0, int), np.zeros(0, bool))
    stats["cej_unassigned"] = int((ci < 0).sum())
    stats["apex_unassigned"] = int((ai < 0).sum())
    stats["cej_ambiguous"] = int(ca.sum())
    sites = []
    for j, (c, t) in enumerate(zip(cej_xy, ci)):
        if t < 0:
            continue
        cand = [k for k in range(len(apex_xy)) if ai[k] == t]
        if not cand:
            stats["cej_no_apex"] += 1
            continue
        k = min(cand, key=lambda k_: np.linalg.norm(apex_xy[k_] - c))
        sites.append(dict(cej=c.astype(float), apex=apex_xy[k].astype(float),
                          tooth=int(t), ambiguous=bool(ca[j])))
    stats["n_sites"] = len(sites)
    return sites, stats


def pair_many_to_one(cej_xy, apex_xy, lam: float = 1.0):
    """Automatic pairing used by the fully automatic regime.

    Each CEJ takes the apex minimising  distance + lam * |dx|  (roots are roughly vertical). An apex may serve several CEJs,
    because a tooth has a mesial and a distal CEJ but usually one apex; one-to-one matching (v2) is wrong by construction and
    discards about half of the sites. `lam` is chosen on training + validation reference landmarks by agreement with the
    tooth-mask pairing (audit_v3), never on test.
    """
    cej_xy = np.atleast_2d(cej_xy).reshape(-1, 2)
    apex_xy = np.atleast_2d(apex_xy).reshape(-1, 2)
    if len(cej_xy) == 0 or len(apex_xy) == 0:
        return []
    d = np.linalg.norm(cej_xy[:, None] - apex_xy[None], axis=-1) + lam * np.abs(cej_xy[:, None, 0] - apex_xy[None, :, 0])
    return [(cej_xy[i], apex_xy[int(np.argmin(d[i]))]) for i in range(len(cej_xy))]


def pair_geodesic(cej_xy, apex_xy, tooth_mask: np.ndarray, outside_cost: float = 30.0):
    """Each CEJ takes the apex with the shortest path that stays inside the (predicted) tooth mask where possible.

    Adjacent teeth that touch still share a path, but staying inside the mask is cheaper along the same tooth, so this
    separates neighbours that straight-line distance cannot. Cost: 1 per pixel inside the mask, `outside_cost` outside.
    """
    from skimage.graph import MCP_Geometric
    cej_xy = np.atleast_2d(cej_xy).reshape(-1, 2)
    apex_xy = np.atleast_2d(apex_xy).reshape(-1, 2)
    if len(cej_xy) == 0 or len(apex_xy) == 0:
        return []
    cost = np.where(np.asarray(tooth_mask) > 0, 1.0, float(outside_cost))
    h, w = cost.shape
    out = []
    for c in cej_xy:
        cy, cx = int(np.clip(round(c[1]), 0, h - 1)), int(np.clip(round(c[0]), 0, w - 1))
        cum, _ = MCP_Geometric(cost).find_costs([(cy, cx)])
        dd = [cum[int(np.clip(round(a[1]), 0, h - 1)), int(np.clip(round(a[0]), 0, w - 1))] for a in apex_xy]
        out.append((c, apex_xy[int(np.argmin(dd))]))
    return out


def pairing_accuracy(tooth_sites, cej_xy, apex_xy, method: str = "many", lam: float = 1.0,
                     tooth_mask: np.ndarray | None = None) -> tuple[int, int]:
    """How many tooth-mask sites does an automatic pairing rule reproduce? -> (correct, total)."""
    if method == "many":
        pairs = pair_many_to_one(cej_xy, apex_xy, lam)
    elif method == "geodesic":
        pairs = pair_geodesic(cej_xy, apex_xy, tooth_mask)
    else:
        pairs = greedy_pairs(cej_xy, apex_xy)
    got = {tuple(np.round(np.asarray(c, float), 3)): tuple(np.round(np.asarray(a, float), 3)) for c, a in pairs}
    ok = sum(1 for s in tooth_sites
             if got.get(tuple(np.round(np.asarray(s["cej"], float), 3))) == tuple(np.round(np.asarray(s["apex"], float), 3)))
    return ok, len(tooth_sites)


def greedy_pairs(cej_xy, apex_xy):
    """The v2 heuristic (ascending-distance greedy matching), kept ONLY to measure how often it was wrong."""
    cej_xy = np.atleast_2d(cej_xy).reshape(-1, 2)
    apex_xy = np.atleast_2d(apex_xy).reshape(-1, 2)
    if len(cej_xy) == 0 or len(apex_xy) == 0:
        return []
    d = np.linalg.norm(cej_xy[:, None] - apex_xy[None], axis=-1)
    used_c, used_a, out = set(), set(), []
    for i, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
        if i in used_c or j in used_a:
            continue
        used_c.add(i); used_a.add(j)
        out.append((cej_xy[i], apex_xy[j]))
    return out
