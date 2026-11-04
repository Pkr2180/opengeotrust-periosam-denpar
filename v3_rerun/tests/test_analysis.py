"""The analysis module must give (near) perfect numbers for a perfect model, and expose the v2 artefact for the same input."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train_side import make_cache  # noqa: E402
from v3lib import analysis, rbl, sites as sitelib  # noqa: E402


@pytest.fixture(scope="module")
def perfect(tmp_path_factory):
    root = tmp_path_factory.mktemp("perfect")
    cache = root / "cache"
    make_cache(cache, n_per_split=4)
    run = root / "run"; (run / "test" / "maps").mkdir(parents=True)
    rows, srows = [], []
    for f in sorted((cache / "Testing").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        np.savez_compressed(run / "test" / "maps" / f.name, bone_prob=z["bone7"].astype(np.float16),
                            tooth_prob=z["tooth_mask"].astype(np.float16),
                            kp_heatmaps=np.stack([z["cej_hm"], z["apex_hm"]]).astype(np.float16))
        rows.append(dict(image_id=f.stem, bone_dice=1.0, entropy_mean=float(np.random.default_rng(0).random())))
        ss, _ = sitelib.build_sites(z["cej_xy"], z["apex_xy"], z["tooth_stack"])
        ref = rbl.thin_reference(list(z["polylines_xy"]))
        for k, s in enumerate(ss):
            srows.append(dict(split="Testing", image_id=f.stem, site=k, tooth=s["tooth"], ambiguous=0,
                              cej_x=s["cej"][0], cej_y=s["cej"][1], apex_x=s["apex"][0], apex_y=s["apex"][1],
                              axis_px=float(np.linalg.norm(s["apex"] - s["cej"])),
                              ref_rbl=rbl.rbl_percent(s["cej"], s["apex"], ref),
                              ref_rbl_p=rbl.rbl_percent_projection(s["cej"], s["apex"], ref, 20.0)))
    pd.DataFrame(rows).to_csv(run / "test" / "per_case.csv", index=False)
    pd.DataFrame(srows).to_csv(root / "sites.csv", index=False)
    return analysis.analyze_run(run, cache, root / "sites.csv", 0.35, root / "out", B=50, pair_method="geodesic")


def test_perfect_model_has_no_failures_and_tiny_error(perfect):
    for col in ("A", "B", "C", "A_p", "B_p", "C_p"):
        r = perfect[f"regime_{col}"]
        assert r["n_failed"] == 0, col
        assert r["mae"] < 1.0, (col, r["mae"])
        assert abs(r["bias"]) < 1.0, (col, r["bias"])


def test_v2_leading_edge_arm_shows_the_negative_bias_on_identical_predictions(perfect):
    v3, v2 = perfect["regime_A"]["bias"], perfect["regime_A_v2edge"]["bias"]
    assert v2 < v3 - 1.0 and v2 < -1.0


def test_perfect_probabilities_are_perfectly_calibrated(perfect):
    assert perfect["calibration"]["all"]["ece"] < 0.01
    assert perfect["calibration"]["ref_band"]["ece"] < 0.01 and perfect["calibration"]["free_band"]["ece"] < 0.01
    assert perfect["calibration"]["all"]["positive_rate"] == pytest.approx(
        perfect["calibration"]["all"]["reliability"]["frac_pos"][-1] * perfect["calibration"]["all"]["reliability"]["count"][-1]
        / perfect["calibration"]["all"]["n_pixels"], rel=0.05)


def test_site_band_metrics_are_site_level_and_perfect(perfect):
    b = perfect["site_band_metrics"]
    total = sum(v["n_sites"] for v in b.values())
    assert total == perfect["sites_ref_computable"]
    for v in b.values():
        if v["n_sites"]:
            assert v["win_dice"][0] > 0.99


def test_counts_are_consistent(perfect):
    assert perfect["images_with_scored_site"] <= perfect["n_images"]
    assert perfect["sites_ref_computable"] <= perfect["sites_total"]

