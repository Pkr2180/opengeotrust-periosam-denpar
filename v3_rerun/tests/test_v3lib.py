"""Unit tests for the v3 measurement library. Run: python -m pytest v3_rerun/tests -q"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3lib import metrics, rbl, sites, stats as v3stats  # noqa: E402

S = 512


def crest_mask(poly, thickness):
    m = np.zeros((S, S), np.uint8)
    cv2.polylines(m, [np.round(np.asarray(poly, np.float32)).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness)
    return m.astype(bool)


# ------------------------------------------------------------------ RBL measurement
def test_thin_reference_recovers_known_rbl():
    poly = [[40, 130], [160, 130]]                    # horizontal crest at y=130
    line = rbl.thin_reference([poly])
    r = rbl.rbl_percent((100, 100), (100, 300), line)  # axis length 200, crest at 30 px -> 15%
    assert r == pytest.approx(15.0, abs=0.3)


def v2_first_hit(cej, apex, mask, tol=1.5, n=1024):
    """The v2 routine verbatim: first axis sample within tol of the (thick) predicted mask."""
    from scipy.ndimage import distance_transform_edt
    cej, apex = np.asarray(cej, float), np.asarray(apex, float)
    dt = distance_transform_edt(~mask)
    ts = np.linspace(0, 1, n)
    p = cej[None] + ts[:, None] * (apex - cej)[None]
    xi = np.clip(np.round(p[:, 0]).astype(int), 0, S - 1); yi = np.clip(np.round(p[:, 1]).astype(int), 0, S - 1)
    h = np.where(dt[yi, xi] <= tol)[0]
    return None if h.size == 0 else float(ts[h[0]] * 100)


def test_v2_leading_edge_method_is_biased_and_v3_is_not():
    poly = [[40, 130], [160, 130]]
    thick = crest_mask(poly, 7)
    ref = rbl.thin_reference([poly])
    r_ref = rbl.rbl_percent((100, 100), (100, 300), ref)
    v2 = v2_first_hit((100, 100), (100, 300), thick)                  # old: edge of the 7-px band
    v3 = rbl.rbl_percent((100, 100), (100, 300), rbl.thin_prediction(thick))
    assert v2 - r_ref < -1.5, "the v2 method must show the negative bias this test documents"
    assert abs(v3 - r_ref) < 0.6


def test_v2_returns_zero_when_crest_is_near_cej_v3_does_not():
    poly = [[40, 106], [160, 106]]                    # crest 6 px below the CEJ (3% of a 200 px axis)
    thick = crest_mask(poly, 7)
    ref = rbl.rbl_percent((100, 100), (100, 300), rbl.thin_reference([poly]))
    v2 = v2_first_hit((100, 100), (100, 300), thick)
    assert v2 < 0.5 and ref - v2 > 2.0                       # v2 artefact: ~0% against a true ~3%
    v3 = rbl.rbl_percent((100, 100), (100, 300), rbl.thin_prediction(thick))
    assert abs(v3 - ref) < 1.0


def test_perfect_prediction_gate_passes_on_varied_sites():
    rng = np.random.default_rng(1)
    polys, site_list = [], []
    for i in range(6):
        x0 = 40 + 75 * i
        y = int(rng.integers(120, 220))
        polys.append([[x0 - 20, y + int(rng.integers(-6, 6))], [x0, y], [x0 + 20, y + int(rng.integers(-6, 6))]])
        site_list.append(((x0, 90), (x0, 330 + int(rng.integers(-20, 20)))))
    ref = rbl.thin_reference(polys)
    gt7 = np.zeros((S, S), bool)
    for p in polys:
        gt7 |= crest_mask(p, 7)
    n, ok, d = rbl.perfect_prediction_check(site_list, ref, gt7)
    assert n >= 5 and ok / n >= 0.95, f"perfect-prediction gate failed: {ok}/{n}, deltas {d}"


def test_no_crossing_returns_none():
    line = rbl.thin_reference([[[300, 300], [350, 300]]])
    assert rbl.rbl_percent((100, 100), (100, 300), line) is None


def test_short_axis_is_not_scored():
    line = rbl.thin_reference([[[40, 105], [160, 105]]])
    assert rbl.rbl_percent((100, 100), (100, 110), line) is None


# ------------------------------------------------------------------ segmentation metrics
def test_per_image_dice_differs_from_pooled_dice():
    big_gt = np.zeros((S, S), bool); big_gt[100:300, 100:300] = True
    small_gt = np.zeros((S, S), bool); small_gt[10:14, 10:14] = True
    preds = [big_gt.copy(), np.zeros((S, S), bool)]          # perfect on the big one, total miss on the small one
    gts = [big_gt, small_gt]
    per_image = np.mean([metrics.dice(p, g) for p, g in zip(preds, gts)])
    pooled = metrics.pooled_dice(preds, gts)
    assert per_image == pytest.approx(0.5)
    assert pooled > 0.99 and abs(pooled - per_image) > 0.4


def test_empty_gt_conventions():
    z = np.zeros((S, S), bool)
    nz = z.copy(); nz[5:9, 5:9] = True
    assert metrics.dice(z, z) == 1.0
    assert metrics.dice(nz, z) == 0.0


def test_boundary_hd95_matches_known_shift_and_old_all_pixel_method_understates():
    yy, xx = np.mgrid[0:S, 0:S]
    a = (yy - 256) ** 2 + (xx - 220) ** 2 <= 60 ** 2
    b = (yy - 256) ** 2 + (xx - 232) ** 2 <= 60 ** 2          # shifted 12 px
    hd, msd = metrics.hd95_msd(a, b)
    assert 9.0 <= hd <= 12.5
    # v2 all-pixel version
    from scipy.ndimage import distance_transform_edt as edt
    old = np.concatenate([edt(~a)[b], edt(~b)[a]])
    assert np.percentile(old, 95) < hd * 0.6, "all-pixel distances must understate the boundary distance"


def test_cl_dice_is_one_for_identical_lines():
    m = crest_mask([[40, 200], [200, 180], [400, 210]], 7)
    assert metrics.cl_dice(m, m) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------ statistics
def test_icc21_matches_pingouin_point_and_ci():
    pg = pytest.importorskip("pingouin")
    import pandas as pd
    rng = np.random.default_rng(3)
    truth = rng.gamma(2.0, 6.0, 150)
    x, y = truth + rng.normal(0, 2, 150), truth + rng.normal(-1.0, 3, 150)
    icc, lo, hi = v3stats.icc21(x, y)
    df = pd.DataFrame({"t": np.r_[np.arange(150), np.arange(150)], "r": ["a"] * 150 + ["b"] * 150, "v": np.r_[x, y]})
    ref = pg.intraclass_corr(df, targets="t", raters="r", ratings="v").set_index("Type").loc["ICC(A,1)"]
    assert icc == pytest.approx(ref["ICC"], abs=1e-3)
    assert lo == pytest.approx(ref["CI95"][0], abs=0.01)  # pingouin rounds CIs to 2 dp
    assert hi == pytest.approx(ref["CI95"][1], abs=0.01)


def test_icc_ci_is_not_degenerate_like_v2():
    rng = np.random.default_rng(5)
    t = rng.gamma(2.0, 6.0, 221)
    x, y = t, t + rng.normal(-2.8, 4.2, 221)
    icc, lo, hi = v3stats.icc21(x, y)
    assert icc - lo > 0.01 and hi - icc > 0.01 and lo < icc < hi


def test_cochran_armitage_detects_a_trend():
    z, p = v3stats.cochran_armitage([93, 37, 19], [256, 81, 33])
    assert p < 0.05 and z > 0


def test_cluster_bootstrap_is_wider_than_naive_when_clustered():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 5)
    vals = np.repeat(rng.normal(0, 1, 40), 5) + rng.normal(0, 0.1, 200)
    pt, lo, hi = v3stats.cluster_bootstrap(vals, clusters)
    naive = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals))
    assert (hi - lo) / 2 > naive * 1.5


# ------------------------------------------------------------------ site construction
def _two_teeth():
    a = np.zeros((S, S), np.uint8); a[10:200, 10:52] = 1       # long tooth A
    b = np.zeros((S, S), np.uint8); b[10:80, 53:95] = 1        # short tooth B
    return np.stack([a, b])


def test_tooth_based_sites_are_correct_where_greedy_pairing_fails():
    teeth = _two_teeth()
    cej = np.array([[50, 20], [90, 20]], float)                 # A, B
    apex = np.array([[30, 200], [60, 60]], float)               # A, B
    s, st = sites.build_sites(cej, apex, teeth)
    got = {(tuple(x["cej"]), tuple(x["apex"])) for x in s}
    assert got == {((50.0, 20.0), (30.0, 200.0)), ((90.0, 20.0), (60.0, 60.0))}
    greedy = {(tuple(c), tuple(a)) for c, a in sites.greedy_pairs(cej, apex)}
    assert greedy != got, "this configuration is built so the v2 greedy heuristic mispairs"
    assert st["n_sites"] == 2 and st["cej_unassigned"] == 0


def test_many_to_one_pairing_fixes_the_greedy_failure_and_allows_shared_apex():
    # two adjacent teeth with near-equal axis lengths: ascending-distance greedy matching crosses them
    cej = np.array([[160, 120.0], [220, 134.0]]); apex = np.array([[165, 330.0], [225, 340.0]])
    greedy = {(tuple(c), tuple(a)) for c, a in sites.greedy_pairs(cej, apex)}
    assert ((220.0, 134.0), (165.0, 330.0)) in greedy                       # the v2 error
    many = {(tuple(c), tuple(a)) for c, a in sites.pair_many_to_one(cej, apex, lam=1.0)}
    assert many == {((160.0, 120.0), (165.0, 330.0)), ((220.0, 134.0), (225.0, 340.0))}
    # mesial + distal CEJ of ONE tooth share its single apex (one-to-one matching would drop one of them)
    two_cej = np.array([[168.0, 380.0], [195.0, 364.0]]); one_apex = np.array([[163.0, 764.0]])
    assert len(sites.pair_many_to_one(two_cej, one_apex, 1.0)) == 2 and len(sites.greedy_pairs(two_cej, one_apex)) == 1


def test_pairing_accuracy_counts_agreement_with_tooth_sites():
    teeth = _two_teeth()
    cej = np.array([[50, 20], [90, 20]], float); apex = np.array([[30, 200], [60, 60]], float)
    s, _ = sites.build_sites(cej, apex, teeth)
    # this geometry (short tooth B directly beside long tooth A) defeats nearest-apex pairing for CEJ_A as well:
    # the accuracy function must report the miss, not hide it
    ok, tot = sites.pairing_accuracy(s, cej, apex, "many", lam=1.0)
    assert (ok, tot) == (1, 2)
    perfect_cej = np.array([[50, 20], [90, 20]], float); perfect_apex = np.array([[48, 200], [90, 78]], float)
    s2, _ = sites.build_sites(perfect_cej, perfect_apex, teeth)
    assert sites.pairing_accuracy(s2, perfect_cej, perfect_apex, "many", lam=4.0) == (2, 2)


def test_points_far_from_every_tooth_are_counted_not_forced():
    teeth = _two_teeth()
    s, st = sites.build_sites(np.array([[400, 400.0]]), np.array([[30, 200.0]]), teeth)
    assert s == [] and st["cej_unassigned"] == 1


def test_cej_without_apex_on_same_tooth_is_excluded_and_counted():
    teeth = _two_teeth()
    s, st = sites.build_sites(np.array([[50, 20.0], [90, 20.0]]), np.array([[30, 200.0]]), teeth)
    assert len(s) == 1 and st["cej_no_apex"] == 1

