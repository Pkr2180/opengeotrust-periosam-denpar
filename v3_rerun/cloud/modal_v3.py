"""v3 pipeline on Modal (workspace: pradeepkumar-sdc).

  modal run cloud/modal_v3.py::prepare_v3     CPU  raw DenPAR (volume denpar-opengeotrust) -> volume denpar-v3
  modal run cloud/modal_v3.py::audit_v3       CPU  data audit + sites + gates (aborts if the perfect-prediction gate fails)

Run from the v3_rerun directory.  PowerShell:
  $env:MODAL_PROFILE="pradeepkumar-sdc"; $env:PYTHONIOENCODING="utf-8"; modal run cloud/modal_v3.py::prepare_v3
Never wrap `modal run` in `timeout` (SIGTERM tears the app down).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

app = modal.App("opengeotrust-v3")
src_vol = modal.Volume.from_name("denpar-opengeotrust", create_if_missing=True)                    # raw DenPAR lives here (read only use)
vol = modal.Volume.from_name("denpar-v3", create_if_missing=True)
SRC, V3 = "/src", "/data"
RAW = f"{SRC}/raw/DenPAR"
PROC = f"{V3}/processed"
AUD = f"{V3}/audit"
SPLITS = ["Training", "Validation", "Testing"]
S = 512

HERE = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(["libgl1", "libglib2.0-0"])
    .pip_install(["numpy>=1.24.0,<2.0.0", "scipy>=1.11.0", "scikit-image>=0.21.0", "opencv-python-headless>=4.8.0",
                  "Pillow>=10.0.0", "pandas>=2.0.0", "loguru>=0.7.0", "PyYAML>=6.0", "tqdm>=4.65.0"])
    .add_local_dir(str(HERE.parent.parent / "opengeotrust-repo" / "src"), remote_path="/app/src")
    .add_local_dir(str(HERE.parent / "v3lib"), remote_path="/app/v3lib")
)


def _setup():
    sys.path.insert(0, "/app"); os.chdir("/app")


def polylines_raster(polys_xy, thickness: int) -> "np.ndarray":
    import cv2, numpy as np
    m = np.zeros((S, S), np.uint8)
    for pl in polys_xy:
        pl = np.asarray(pl, np.float32)
        if len(pl) >= 2:
            cv2.polylines(m, [np.clip(np.round(pl), 0, S - 1).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness)
    return m


def gauss_heatmap(points_xy, sigma: float = 8.0):
    import numpy as np
    hm = np.zeros((S, S), np.float32)
    r = int(3 * sigma)
    for x, y in np.atleast_2d(points_xy).reshape(-1, 2):
        cx, cy = int(round(x)), int(round(y))
        if not (0 <= cx < S and 0 <= cy < S):
            continue
        x0, x1, y0, y1 = max(0, cx - r), min(S, cx + r + 1), max(0, cy - r), min(S, cy + r + 1)
        xs, ys = np.arange(x0, x1) - cx, np.arange(y0, y1) - cy
        g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2 * sigma ** 2))
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g)
    return hm


# ====================================================================== prepare
@app.function(image=image, volumes={SRC: src_vol, V3: vol}, timeout=7200, cpu=4.0, memory=16384)
def prepare_v3(force: bool = False):
    """Build the v3 cache: image, per-tooth stack, bone targets at 3/5/7 px, raw points/polylines, heatmaps."""
    _setup()
    import numpy as np
    from PIL import Image
    from src.data.parse_denpar import load_all_splits

    out = Path(PROC); out.mkdir(parents=True, exist_ok=True)

    base = Path(RAW)
    all_splits = load_all_splits(str(base), None)
    counts, errors = {}, []
    for split, samples in all_splits.items():
        (out / split).mkdir(exist_ok=True)
        n_ok = 0
        for s in samples:
            dst = out / split / f"{s.image_id}.npz"
            if dst.exists() and not force:
                n_ok += 1; continue
            try:
                im = Image.open(s.image_path).convert("L")
                W, H = im.size
                sx, sy = S / W, S / H
                img = (np.asarray(im.resize((S, S), Image.BILINEAR), np.float32) / 255.0)

                stack = []
                for mp in s.tooth_mask_paths:
                    t = np.asarray(Image.open(mp).convert("L").resize((S, S), Image.NEAREST)) > 127
                    if t.any():
                        stack.append(t.astype(np.uint8))
                tooth_stack = np.stack(stack) if stack else np.zeros((0, S, S), np.uint8)
                tooth_union = tooth_stack.max(0) if len(stack) else np.zeros((S, S), np.uint8)

                def pts(plist, scale=True):
                    a = np.asarray([[p["x"], p["y"]] for p in plist], np.float32).reshape(-1, 2)
                    return a * np.asarray([sx, sy], np.float32) if scale else a

                cej_o = pts(s.keypoint_ann.cej_points, False) if s.keypoint_ann else np.zeros((0, 2), np.float32)
                apx_o = pts(s.keypoint_ann.apex_points, False) if s.keypoint_ann else np.zeros((0, 2), np.float32)
                cej, apx = cej_o * np.asarray([sx, sy], np.float32), apx_o * np.asarray([sx, sy], np.float32)

                polys_o, polys = [], []
                if s.bone_ann:
                    for pl in s.bone_ann.polylines:
                        if len(pl) >= 2:
                            a = np.asarray([[p["x"], p["y"]] for p in pl], np.float32)
                            polys_o.append(a); polys.append(a * np.asarray([sx, sy], np.float32))
                po = np.empty(len(polys_o), dtype=object); pp = np.empty(len(polys), dtype=object)
                for i, (a, b) in enumerate(zip(polys_o, polys)):
                    po[i], pp[i] = a, b

                np.savez_compressed(
                    dst, image=img, tooth_stack=tooth_stack, tooth_mask=tooth_union,
                    bone7=polylines_raster(polys, 7), bone5=polylines_raster(polys, 5), bone3=polylines_raster(polys, 3),
                    bone1=polylines_raster(polys, 1),
                    cej_hm=gauss_heatmap(cej), apex_hm=gauss_heatmap(apx),
                    cej_xy=cej, apex_xy=apx, cej_xy_orig=cej_o, apex_xy_orig=apx_o,
                    polylines_xy=pp, polylines_xy_orig=po, orig_hw=np.asarray([H, W], np.int32))
                n_ok += 1
            except Exception as e:                                   # never silent: every failure is listed
                errors.append(f"{split}/{s.image_id}: {type(e).__name__}: {e}")
        counts[split] = n_ok
        print(f"[prep] {split}: {n_ok}/{len(samples)}")
        vol.commit()
    res = {"counts": counts, "n_errors": len(errors), "errors": errors[:50]}
    Path(f"{V3}/prepare_report.json").write_text(json.dumps(res, indent=2)); vol.commit()
    print(json.dumps(res, indent=2))
    return res


# ======================================================================= GPU
gpu_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(["libgl1", "libglib2.0-0"])
    .pip_install(["numpy>=1.24.0,<2.0.0", "torch==2.2.0", "torchvision==0.17.0", "segmentation-models-pytorch==0.5.0",
                  "scipy>=1.11.0", "scikit-image>=0.21.0", "opencv-python-headless>=4.8.0", "Pillow>=10.0.0",
                  "pandas>=2.0.0", "loguru>=0.7.0", "PyYAML>=6.0", "tqdm>=4.65.0"])
    .add_local_dir(str(HERE.parent.parent / "opengeotrust-repo" / "src"), remote_path="/app/src")
    .add_local_dir(str(HERE.parent / "v3lib"), remote_path="/app/v3lib")
)
LIB = "/app/v3lib"
RUNS = f"{V3}/runs"


@app.function(image=gpu_image, volumes={V3: vol}, gpu="A10G", timeout=3600)
def smoke_gpu():
    """Real-data mini run (8 images, 2 epochs) + evaluation for the K0/K3 code paths and each single-task arch."""
    _setup()
    import time, torch, segmentation_models_pytorch as smp
    from v3lib import plan, train_lib as TL
    info = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, smp=smp.__version__)
    res = {}
    for k in ("K0", "K3"):
        cfg = {**plan.candidate_cfgs()[list(plan.K).index(k)], "run_id": f"smoke_{k}", "max_epochs": 2, "min_epochs": 1,
               "patience": 5, "max_samples": 8, "workers": 2}
        t0 = time.time()
        tr = TL.train_run(cfg, PROC, f"{V3}/smoke/{k}", LIB)
        ev = TL.evaluate_split(f"{V3}/smoke/{k}/best.pt", PROC, "Validation", f"{V3}/smoke/{k}/val", LIB, mc_samples=3,
                               save_maps=True, thr_sweep=plan.THR_GRID, max_samples=8)
        res[k] = dict(train=tr, sec=round(time.time() - t0, 1), n_eval=ev["n"], bone_dice=ev["mean_bone_dice"],
                      tooth_dice=ev.get("mean_tooth_dice"), landmark_keys=sorted(ev.get("landmark_thr_sweep", {})))
    for arch in ("unet", "unetpp", "manet"):
        cfg = {**plan.BASE, "run_id": f"smoke_st_{arch}", "model": "single", "arch": arch, "seed": 1, "max_epochs": 1,
               "min_epochs": 1, "max_samples": 8, "workers": 2, "dropout": 0.0 if arch != "unet" else 0.3}
        TL.train_run(cfg, PROC, f"{V3}/smoke/st_{arch}", LIB)
        ev = TL.evaluate_split(f"{V3}/smoke/st_{arch}/best.pt", PROC, "Validation", f"{V3}/smoke/st_{arch}/val", LIB,
                               mc_samples=2, save_maps=False, max_samples=8)
        res[f"st_{arch}"] = dict(n_eval=ev["n"], bone_dice=ev["mean_bone_dice"])
    vol.commit()
    out = dict(info=info, runs=res)
    print(json.dumps(out, indent=2))
    return out


@app.function(image=gpu_image, volumes={V3: vol}, gpu="A10G", timeout=8 * 3600, retries=0)
def run_one(cfg: dict):
    """Train -> validation evaluation (always) -> test evaluation (once, only for final-model runs)."""
    _setup()
    from v3lib import plan, train_lib as TL
    out = Path(RUNS) / cfg["run_id"]
    done = out / "DONE.json"
    vol.reload()
    if done.exists() and not cfg.get("force"):
        print(f"[skip] {cfg['run_id']} already done")
        return json.loads(done.read_text())
    tr = TL.train_run(cfg, PROC, str(out), LIB, log=lambda s: print(s, flush=True))
    vol.commit()
    thr_sweep = plan.THR_GRID if cfg["model"] == "multitask" else None
    val = TL.evaluate_split(str(out / "best.pt"), PROC, "Validation", str(out / "val"), LIB, mc_samples=0,
                            save_maps=False, rel_thr=cfg.get("rel_thr", 0.35), thr_sweep=thr_sweep)
    res = dict(cfg=cfg, train=tr, val=val)
    if cfg.get("eval_test"):
        res["test"] = TL.evaluate_split(str(out / "best.pt"), PROC, "Testing", str(out / "test"), LIB, mc_samples=20,
                                        save_maps=bool(cfg.get("save_maps")), rel_thr=cfg.get("rel_thr", 0.35))
    done.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.function(image=image, volumes={V3: vol}, timeout=1800)
def read_summaries():
    """Collect validation summaries of finished candidate runs and apply the frozen selection rule."""
    _setup()
    from v3lib import plan
    vol.reload()
    sums, missing = {}, []
    for k in plan.K:
        p = Path(RUNS) / f"cand_{k}_s11" / "DONE.json"
        if p.exists():
            sums[k] = json.loads(p.read_text())["val"]
        else:
            missing.append(k)
    if missing:
        return dict(status="incomplete", missing=missing)
    sel = plan.select_candidate(sums)
    Path(f"{V3}/selection.json").write_text(json.dumps(sel, indent=2)); vol.commit()
    return sel


@app.function(image=image, volumes={V3: vol}, timeout=1800)
def collect(prefix: str = ""):
    """Run status (done / epochs so far / best val) without downloading anything."""
    vol.reload()
    out = {}
    for d in sorted(Path(RUNS).glob("*")) if Path(RUNS).exists() else []:
        if prefix and not d.name.startswith(prefix):
            continue
        st = {"done": (d / "DONE.json").exists()}
        h = d / "history.json"
        if h.exists():
            hh = json.loads(h.read_text())
            st.update(epochs=len(hh["history"]), best_val_bone=round(hh["best_val_bone_dice"], 4), best_epoch=hh["best_epoch"])
        out[d.name] = st
    return out


@app.local_entrypoint()
def launch_candidates():
    sys.path.insert(0, str(HERE.parent))
    from v3lib import plan
    calls = [run_one.spawn(c) for c in plan.candidate_cfgs()]
    print("spawned", len(calls), "candidate runs:", [c.object_id for c in calls])


@app.local_entrypoint()
def select_head():
    print(json.dumps(read_summaries.remote(), indent=2))


@app.local_entrypoint()
def launch_main():
    sys.path.insert(0, str(HERE.parent))
    from v3lib import plan
    sel = read_summaries.remote()
    if "head" not in sel:
        raise SystemExit(f"candidate selection not available: {sel}")
    cfgs = plan.main_cfgs(sel["head"], sel["rel_thr"])
    calls = [run_one.spawn(c) for c in cfgs]
    print(f"head={sel['head']} thr={sel['rel_thr']}; spawned {len(calls)} runs")


@app.local_entrypoint()
def launch_tail(start: int = 22):
    """Spawn main-plan runs [start:] only (used to split the queue over a second workspace)."""
    sys.path.insert(0, str(HERE.parent))
    from v3lib import plan
    sel = read_summaries.remote()
    cfgs = plan.main_cfgs(sel["head"], sel["rel_thr"])[start:]
    for c in cfgs:
        run_one.spawn(c)
    print(f"spawned {len(cfgs)} runs: {[c['run_id'] for c in cfgs]}")


@app.local_entrypoint()
def progress(prefix: str = ""):
    for k, v in collect.remote(prefix).items():
        print(k, v)


# ======================================================================= audit
@app.function(image=image, volumes={V3: vol}, timeout=14400, cpu=4.0, memory=16384)
def audit_v3():
    """Data audit (see v3lib/audit.py). The perfect-prediction gate is a bias gate (amendment 4 in PROTOCOL.md)."""
    _setup()
    from v3lib import audit
    Path(AUD).mkdir(parents=True, exist_ok=True)
    res = audit.run_audit(PROC, AUD, log=lambda s: print(s, flush=True))
    vol.commit()
    print(json.dumps(res, indent=2))
    bad = [k for k, v in res["perfect_prediction_gate"].items() if isinstance(v, dict) and not v["passed"]]
    if bad:
        raise RuntimeError(f"perfect-prediction bias gate FAILED for {bad}: {res['perfect_prediction_gate']}")
    return res
