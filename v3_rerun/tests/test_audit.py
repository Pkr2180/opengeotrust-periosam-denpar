import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train_side import make_cache  # noqa: E402
from v3lib import audit, rbl, sites  # noqa: E402


def test_projection_covers_a_crest_that_sits_beside_the_axis():
    line = rbl.thin_reference([[[120, 150], [200, 150]]])                 # crest 20 px to the side of the axis x=100
    assert rbl.rbl_percent((100, 100), (100, 300), line) is None          # strict definition: no crossing
    assert rbl.rbl_percent_projection((100, 100), (100, 300), line, lateral_px=25) == pytest.approx(25.0, abs=0.6)
    assert rbl.rbl_percent_projection((100, 100), (100, 300), line, lateral_px=10) is None


def test_projection_agrees_with_strict_when_the_crest_crosses():
    line = rbl.thin_reference([[[40, 130], [160, 130]]])
    a = rbl.rbl_percent((100, 100), (100, 300), line)
    b = rbl.rbl_percent_projection((100, 100), (100, 300), line, 20)
    assert abs(a - b) < 0.6


def test_endpoint_extension_never_loses_a_crossing_and_adds_no_bias_on_random_segment_ends():
    """Crest segments ending within a few px of the axis: the case that made 9.8% of perfect-prediction sites unmeasurable."""
    import cv2
    rng = np.random.default_rng(0)
    d_noext, d_ext, miss_noext, miss_ext, n_ref = [], [], 0, 0, 0
    for _ in range(150):
        y = int(rng.integers(130, 220)); xe = int(rng.integers(96, 104)); ang = rng.uniform(-0.5, 0.5)
        poly = np.array([[40, y - int(60 * np.tan(ang))], [xe, y]], np.int32)
        thick = np.zeros((512, 512), np.uint8); cv2.polylines(thick, [poly.reshape(-1, 1, 2)], False, 1, 7)
        thick = thick.astype(bool)
        r = rbl.rbl_percent((100, 100), (100, 300), rbl.thin_reference([poly.astype(float)]))
        if r is None:
            continue
        n_ref += 1
        for ext, dl in ((0, d_noext), (3, d_ext)):
            p = rbl.rbl_percent((100, 100), (100, 300), rbl.thin_prediction(thick, extend=ext))
            if p is None:
                miss_noext += ext == 0; miss_ext += ext == 3
            else:
                dl.append(p - r)
    assert n_ref > 30
    assert miss_ext <= miss_noext and miss_ext <= 0.02 * n_ref
    assert abs(np.mean(d_ext)) < 0.4


def test_extension_does_not_change_a_long_line_or_add_bias():
    thick = np.zeros((512, 512), bool); thick[147:154, 40:300] = True
    a, b = rbl.thin_prediction(thick, extend=0), rbl.thin_prediction(thick)
    assert b.sum() >= a.sum() and b.sum() - a.sum() <= 12


def test_geodesic_pairing_runs_and_prefers_the_same_tooth():
    a = np.zeros((512, 512), np.uint8); a[10:200, 10:52] = 1
    b = np.zeros((512, 512), np.uint8); b[10:80, 53:95] = 1
    union = np.maximum(a, b)
    cej = np.array([[50, 20.0], [90, 20.0]]); apex = np.array([[30, 198.0], [75, 78.0]])
    pairs = sites.pair_geodesic(cej, apex, union)
    got = {tuple(c): tuple(ap) for c, ap in pairs}
    assert got[(90.0, 20.0)] == (75.0, 78.0)
    assert len(got) == 2


def test_audit_runs_end_to_end_on_a_synthetic_cache(tmp_path):
    make_cache(tmp_path / "c", n_per_split=3)
    res = audit.run_audit(tmp_path / "c", tmp_path / "o", log=lambda s: None)
    for k in ("pairing_accuracy", "ref_computable_strict", "coverage_by_lateral_gate", "perfect_prediction_gate",
              "perfect_prediction_floor_test", "near_duplicates", "resize_sensitivity_pp"):
        assert k in res
    assert res["perfect_prediction_gate"]["cross"]["passed"] and res["perfect_prediction_gate"]["proj"]["passed"]
    assert res["perfect_prediction_floor_test"]["edge"]["mean"] < res["perfect_prediction_floor_test"]["cross"]["mean"] - 1.0
    assert (tmp_path / "o" / "sites_all.csv").exists() and (tmp_path / "o" / "data_audit.json").exists()
