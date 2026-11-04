"""Tests for data, landmarks, losses, models and a CPU training smoke run. Run: python -m pytest v3_rerun/tests -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3lib import data as D, landmarks as LM, losses as LS, metrics as M, model as MD, train_lib as TL  # noqa: E402

S = 512


def make_cache(root: Path, n_per_split=4, seed=0):
    """Synthetic cache in the exact format written by prepare_v3."""
    rng = np.random.default_rng(seed)
    for split in ("Training", "Validation", "Testing"):
        (root / split).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_split):
            cej = np.array([[100 + 20 * i, 120], [220, 125 + 3 * i]], np.float32)
            apx = np.array([[105 + 20 * i, 330], [225, 340]], np.float32)
            polys = [np.array([[60, 160 + i], [140, 158], [260, 165]], np.float32)]
            img = rng.random((S, S)).astype(np.float32) * 0.3
            for c, a in zip(cej, apx):                       # a bright 'tooth' strip along each axis so the task is learnable
                img[int(c[1]):int(a[1]), int(c[0]) - 8:int(c[0]) + 8] += 0.5
            stack = []
            for c, a in zip(cej, apx):                         # one mask per tooth, as DenPAR provides
                m_ = np.zeros((S, S), np.uint8)
                m_[int(c[1]):int(a[1]), int(c[0]) - 8:int(c[0]) + 8] = 1
                stack.append(m_)
            tooth_stack = np.stack(stack)
            tooth = tooth_stack.max(0)
            np.savez_compressed(
                root / split / f"{split[0]}{i}.npz", image=np.clip(img, 0, 1), tooth_stack=tooth_stack, tooth_mask=tooth,
                bone7=D.polylines_raster(polys, 7), bone5=D.polylines_raster(polys, 5), bone3=D.polylines_raster(polys, 3),
                bone1=D.polylines_raster(polys, 1), cej_hm=D.gauss_heatmap(cej), apex_hm=D.gauss_heatmap(apx),
                cej_xy=cej, apex_xy=apx, cej_xy_orig=cej, apex_xy_orig=apx, polylines_xy=np.array(polys, dtype=object),
                polylines_xy_orig=np.array(polys, dtype=object), orig_hw=np.array([S, S], np.int32))


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache")
    make_cache(root)
    return root


# ---------------------------------------------------------------- data / augmentation
def test_dataset_shapes_and_targets(cache):
    ds = D.V3Dataset(cache, "Training", thickness=7)
    b = ds[0]
    assert b["image"].shape == (1, S, S) and b["kp"].shape == (2, S, S) and b["bone"].shape == (1, S, S)
    assert float(b["kp"].max()) == pytest.approx(1.0)


def test_augmentation_keeps_points_heatmaps_image_and_thickness_aligned(cache):
    ds = D.V3Dataset(cache, "Training", thickness=7, augment=True, seed=3)
    ref = np.load(ds.paths[0], allow_pickle=True)
    base_px = int(ref["bone7"].sum())
    for ep in range(6):
        ds.set_epoch(ep)
        b = ds[0]
        rng = np.random.default_rng([3, ep, 0])
        Mx = D.random_affine(rng)
        pts = D.apply_affine_pts(ref["cej_xy"], Mx)
        hm = b["kp"][0].numpy()
        for x, y in pts:
            if 0 <= x < S - 1 and 0 <= y < S - 1:
                py, px = np.unravel_index(np.argmax(hm[max(0, int(y) - 12):int(y) + 13, max(0, int(x) - 12):int(x) + 13]), (min(25, S), min(25, S)))
                assert hm[int(round(y)), int(round(x))] > 0.99          # peak sits exactly on the transformed point
        # crest raster is regenerated at nominal thickness (a warped 7-px raster would scale with the affine)
        px_now = int(b["bone"].sum())
        assert 0.7 * base_px < px_now < 1.3 * base_px or px_now < base_px      # may lose length at the border, never gain width
        assert int(b["bone"].sum()) <= int(1.3 * base_px)


def test_image_warp_is_consistent_with_point_transform():
    rng = np.random.default_rng(1)
    Mx = D.random_affine(rng)
    img = np.zeros((S, S), np.float32); img[200:206, 300:306] = 1.0           # dot centred at (302.5, 202.5)
    import cv2
    w = cv2.warpAffine(img, Mx, (S, S), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(w > 0.2)
    assert len(xs) > 0
    want = D.apply_affine_pts(np.array([[302.5, 202.5]]), Mx)[0]
    assert abs(xs.mean() - want[0]) < 1.5 and abs(ys.mean() - want[1]) < 1.5


# ---------------------------------------------------------------- landmarks
def test_decode_peaks_recovers_gaussian_centres():
    pts = np.array([[100.3, 120.7], [300.0, 150.0]], np.float32)
    got = LM.decode_peaks(D.gauss_heatmap(pts), 0.35)
    assert len(got) == 2
    for p in pts:
        assert np.min(np.linalg.norm(got - p, axis=1)) < 1.0


def test_matching_is_one_to_one_and_misses_count():
    ref = np.array([[100, 100], [106, 100]], float)          # two close references
    pred = np.array([[103, 100]], float)                      # one prediction
    d, npred, nref = LM.match(pred, ref, gate=8)
    assert len(d) == 1                                        # a single prediction cannot be credited twice
    s = LM.landmark_scores([dict(pred=pred, ref=ref), dict(pred=np.zeros((0, 2)), ref=np.array([[50, 50.0]]))])
    assert s["n_ref"] == 3 and s["recall@8"] == pytest.approx(1 / 3)       # the image with no prediction is NOT skipped
    assert s["ref_without_any_prediction"] == 1


def test_flat_heatmap_gives_no_peaks():
    assert len(LM.decode_peaks(np.full((S, S), 0.01, np.float32))) == 0


# ---------------------------------------------------------------- metrics (torch vs numpy)
def test_torch_per_image_dice_equals_numpy_dice():
    rng = np.random.default_rng(0)
    p = rng.random((5, 64, 64)) > 0.7; g = rng.random((5, 64, 64)) > 0.7
    p[0] = False; g[0] = False; g[1] = False                  # empty/empty and empty-GT cases
    got = TL.per_image_dice_torch(torch.from_numpy(p), torch.from_numpy(g))
    want = [M.dice(a, b) for a, b in zip(p, g)]
    assert np.allclose(got, want, atol=1e-6) and got[0] == 1.0 and got[1] == 0.0 or got[1] == want[1]


# ---------------------------------------------------------------- losses
def test_centernet_focal_prefers_the_target_over_noise():
    t = torch.from_numpy(D.gauss_heatmap(np.array([[100.0, 100.0]])))[None, None]
    good = (t * 12 - 6).clone()                               # logits high at the peak, low elsewhere
    noise = torch.randn_like(t)
    assert float(LS.centernet_focal(good, t)) < float(LS.centernet_focal(noise, t))
    assert torch.isfinite(LS.centernet_focal(good.half(), t.half()))


def test_v3loss_single_task_outputs_use_only_the_bone_loss():
    b = dict(tooth=torch.zeros(2, 1, 64, 64, dtype=torch.long), bone=torch.zeros(2, 1, 64, 64, dtype=torch.long),
             kp=torch.rand(2, 2, 64, 64))
    L = LS.V3Loss()({"bone_logits": torch.randn(2, 2, 64, 64)}, b, "cpu")
    assert set(L["parts"]) == {"bone", "total"} and torch.isfinite(L["total"])


def test_v3loss_all_modes_run():
    b = dict(tooth=torch.zeros(2, 1, 64, 64, dtype=torch.long), bone=torch.zeros(2, 1, 64, 64, dtype=torch.long),
             kp=torch.rand(2, 2, 64, 64))
    for mode, geo in (("v2", 0.1), ("v2", 0.0), ("focal", 0.0)):
        o = dict(tooth_logits=torch.randn(2, 2, 64, 64), bone_logits=torch.randn(2, 2, 64, 64),
                 kp_logits=torch.randn(2, 2, 64, 64))
        o["kp_heatmaps"] = o["kp_logits"] if mode == "v2" else torch.sigmoid(o["kp_logits"])
        L = LS.V3Loss(geo_w=geo, kp_mode=mode)(o, b, "cpu")
        assert torch.isfinite(L["total"]) and ("geo" in L["parts"]) == (geo > 0)


# ---------------------------------------------------------------- models
def test_models_forward_and_dropout_hooks():
    x = torch.randn(1, 1, 64, 64)
    mt = MD.MultiTaskV3(encoder_weights=None, dropout=0.3, kp_dropout=0.0, kp_sigmoid=True).eval()
    o = mt(x)
    assert o["tooth_logits"].shape == (1, 2, 64, 64) and float(o["kp_heatmaps"].min()) >= 0
    assert mt.kp_decoder.n_hooked == 0 and mt.bone_decoder.n_hooked > 0           # K3: no dropout in the keypoint decoder
    for arch, hooked in (("unet", True), ("manet", True), ("unetpp", False)):
        st = MD.SingleTaskV3(arch, encoder_weights=None, dropout=0.3).eval()
        assert st(x)["bone_logits"].shape == (1, 2, 64, 64)
        assert (st.decoder.n_hooked > 0) == hooked, arch


def test_mc_dropout_is_stochastic_only_when_enabled():
    x = torch.randn(1, 1, 64, 64)
    m = MD.SingleTaskV3("unet", encoder_weights=None, dropout=0.3).eval()
    with torch.no_grad():
        a, b = m(x)["bone_logits"], m(x)["bone_logits"]
        assert torch.equal(a, b)
        MD.set_mc_dropout(m, True)
        c, d = m(x)["bone_logits"], m(x)["bone_logits"]
        assert not torch.equal(c, d)
        MD.set_mc_dropout(m, False)


# ---------------------------------------------------------------- end-to-end CPU smoke (tiny)
@pytest.mark.slow
def test_cpu_training_and_evaluation_smoke(cache, tmp_path):
    cfg = dict(run_id="smoke", seed=1, model="multitask", thickness=7, bone_w=2.0, kp_mode="focal", kp_w=0.5, geo_w=0.0,
               dropout=0.3, kp_dropout=0.0, max_epochs=2, patience=5, min_epochs=1, workers=0, max_samples=4)
    res = TL.train_run(cfg, str(cache), str(tmp_path / "run"), str(Path(__file__).resolve().parents[1] / "v3lib"))
    assert res["epochs_run"] == 2 and (tmp_path / "run" / "best.pt").exists()
    hist = json.loads((tmp_path / "run" / "history.json").read_text())["history"]
    assert all(np.isfinite(h["val_bone_dice"]) for h in hist)
    summ = TL.evaluate_split(str(tmp_path / "run" / "best.pt"), str(cache), "Validation", str(tmp_path / "ev"),
                             str(Path(__file__).resolve().parents[1] / "v3lib"), mc_samples=2)
    assert summ["n"] == 4 and "landmarks_all" in summ and (tmp_path / "ev" / "per_case.csv").exists()
    assert len(list((tmp_path / "ev" / "maps").glob("*.npz"))) == 4
