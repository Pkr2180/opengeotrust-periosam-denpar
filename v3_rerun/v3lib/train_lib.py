"""Training and evaluation loops (GPU). One definition of every selection and reporting metric (see metrics.py)."""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import landmarks as lm
from . import metrics as M
from .data import V3Dataset
from .losses import V3Loss
from .model import MultiTaskV3, SingleTaskV3, n_params, set_mc_dropout


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def code_hash(lib_dir: str | Path) -> str:
    h = hashlib.sha256()
    for f in sorted(Path(lib_dir).glob("*.py")):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def per_image_dice_torch(pred: torch.Tensor, gt: torch.Tensor) -> list[float]:
    """pred, gt: (B,H,W) bool. Same convention as metrics.dice (both empty -> 1.0)."""
    inter = (pred & gt).flatten(1).sum(1).float()
    s = pred.flatten(1).sum(1).float() + gt.flatten(1).sum(1).float()
    out = torch.where(s == 0, torch.ones_like(s), 2 * inter / s.clamp(min=1))
    return out.cpu().tolist()


def build_model(cfg: dict, device):
    if cfg["model"] == "multitask":
        m = MultiTaskV3(encoder_weights="imagenet", dropout=cfg.get("dropout", 0.30),
                        kp_dropout=cfg.get("kp_dropout"), kp_sigmoid=cfg.get("kp_mode", "v2") == "focal")
    else:
        m = SingleTaskV3(arch=cfg["arch"], encoder_weights="imagenet", dropout=cfg.get("dropout", 0.30))
    return m.to(device)


def train_run(cfg: dict, data_root: str, out_dir: str, lib_dir: str, log=print) -> dict:
    """cfg keys: run_id, seed, model('multitask'|'single'), arch, thickness, bone_w, kp_mode, kp_w, geo_w, dropout,
    kp_dropout, max_epochs, patience, min_epochs."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    tr = V3Dataset(data_root, "Training", cfg["thickness"], augment=cfg.get("augment", True), seed=cfg["seed"],
                   max_samples=cfg.get("max_samples"))
    va = V3Dataset(data_root, "Validation", cfg["thickness"], augment=False, max_samples=cfg.get("max_samples"))
    g = torch.Generator(); g.manual_seed(cfg["seed"])
    dl_tr = DataLoader(tr, batch_size=cfg.get("batch_size", 4), shuffle=True, num_workers=cfg.get("workers", 4), drop_last=True, generator=g,
                       persistent_workers=cfg.get("workers", 4) > 0)
    dl_va = DataLoader(va, batch_size=cfg.get("batch_size", 4), shuffle=False, num_workers=min(2, cfg.get("workers", 4)))

    model = build_model(cfg, dev)
    crit = V3Loss(bone_w=cfg.get("bone_w", 2.0), kp_w=cfg.get("kp_w", 0.5), geo_w=cfg.get("geo_w", 0.0),
                  kp_mode=cfg.get("kp_mode", "v2")).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10, min_lr=1e-6)
    use_amp = dev.type == "cuda"
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))          # torch 2.2 (Modal image) has only the latter
    cfg = {**cfg, "n_params": n_params(model), "code_hash": code_hash(lib_dir), "torch": torch.__version__}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log(f"[{cfg['run_id']}] params {cfg['n_params']:,}  code {cfg['code_hash']}")

    best, best_ep, bad, hist = -1.0, -1, 0, []
    for ep in range(cfg["max_epochs"]):
        t0 = time.time(); tr.set_epoch(ep); model.train()
        tl = {}
        for b in dl_tr:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                o = model(b["image"].to(dev))
                L = crit(o, b, dev)
            scaler.scale(L["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            for k, v in L["parts"].items():
                tl[k] = tl.get(k, 0.0) + v
        tl = {f"train_{k}": v / len(dl_tr) for k, v in tl.items()}

        model.eval(); vb, vt, vloss = [], [], 0.0
        with torch.no_grad():
            for b in dl_va:
                o = model(b["image"].to(dev))
                vloss += crit(o, b, dev)["parts"]["total"]
                bone_pred = o["bone_logits"].argmax(1).bool()
                vb += per_image_dice_torch(bone_pred, b["bone"].squeeze(1).to(dev).bool())
                if "tooth_logits" in o:
                    vt += per_image_dice_torch(o["tooth_logits"].argmax(1).bool(), b["tooth"].squeeze(1).to(dev).bool())
        v_bone = float(np.mean(vb))
        sched.step(v_bone)
        row = dict(epoch=ep, val_bone_dice=v_bone, val_tooth_dice=float(np.mean(vt)) if vt else None,
                   val_loss=vloss / len(dl_va), lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 1), **tl)
        hist.append(row)
        if v_bone > best:
            best, best_ep, bad = v_bone, ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val_bone_dice": v_bone, "cfg": cfg}, out / "best.pt")
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            log(f"[{cfg['run_id']}] ep{ep:3d} val bone {v_bone:.4f} best {best:.4f}@{best_ep} loss {row['val_loss']:.3f} {row['sec']}s")
        (out / "history.json").write_text(json.dumps(dict(history=hist, best_epoch=best_ep, best_val_bone_dice=best), indent=2))
        if bad >= cfg.get("patience", 30) and ep + 1 >= cfg.get("min_epochs", 30):
            log(f"[{cfg['run_id']}] early stop at epoch {ep}")
            break
    res = dict(run_id=cfg["run_id"], best_epoch=best_ep, best_val_bone_dice=best, epochs_run=len(hist))
    (out / "train_result.json").write_text(json.dumps(res, indent=2))
    return res


@torch.no_grad()
def evaluate_split(ckpt_path: str, data_root: str, split: str, out_dir: str, lib_dir: str, mc_samples: int = 20,
                   save_maps: bool = True, rel_thr: float = 0.35, thr_sweep: tuple | None = None, max_samples: int | None = None,
                   log=print) -> dict:
    """Per-image evaluation on `split`. Writes per_case.csv (+ per-image .npz maps if save_maps) and returns a summary.

    Landmark scores are computed for the multi-task model over ALL images. No image is skipped.
    """
    import pandas as pd
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=dev)
    cfg = ck["cfg"]
    model = build_model(cfg, dev); model.load_state_dict(ck["model"]); model.eval()
    has_dropout = any(isinstance(m, torch.nn.Dropout2d) and m.p > 0 for m in model.modules())
    ds = V3Dataset(data_root, split, cfg["thickness"], augment=False, max_samples=max_samples)
    out = Path(out_dir); (out / "maps").mkdir(parents=True, exist_ok=True)
    rows, sw_cej, sw_apx = [], {}, {}
    for i in range(len(ds)):
        b = ds[i]; iid = b["image_id"]
        z = np.load(ds.paths[i], allow_pickle=True)
        x = b["image"][None].to(dev)
        o = model(x)
        p_bone = torch.softmax(o["bone_logits"], 1)[0, 1].cpu().numpy()
        gt_bone = z[f"bone{cfg['thickness']}"].astype(bool)
        thin_ref = z["bone1"].astype(bool)
        pred_b = p_bone >= 0.5
        row = dict(image_id=iid)
        for k, v in M.seg_metrics(pred_b, gt_bone).items():
            row[f"bone_{k}"] = v
        row["bone_cldice"] = M.cl_dice(pred_b, gt_bone)
        dd = M.line_distances(pred_b, thin_ref)
        row["line_mean_px"] = float(dd.mean()) if dd is not None else np.nan
        row["line_p95_px"] = float(np.percentile(dd, 95)) if dd is not None else np.nan
        for t in (2, 4, 8):
            row[f"line_within{t}"] = float((dd <= t).mean()) if dd is not None else np.nan
        maps = dict(bone_prob=p_bone.astype(np.float16))
        if "tooth_logits" in o:
            p_tooth = torch.softmax(o["tooth_logits"], 1)[0, 1].cpu().numpy()
            for k, v in M.seg_metrics(p_tooth >= 0.5, z["tooth_mask"].astype(bool)).items():
                row[f"tooth_{k}"] = v
            maps["tooth_prob"] = p_tooth.astype(np.float16)
        if "kp_heatmaps" in o:
            hm = o["kp_heatmaps"][0].float().cpu().numpy()
            maps["kp_heatmaps"] = hm.astype(np.float16)
            for t_ in (thr_sweep or (rel_thr,)):
                sw_cej.setdefault(t_, []).append(dict(pred=lm.decode_peaks(hm[0], t_), ref=z["cej_xy"]))
                sw_apx.setdefault(t_, []).append(dict(pred=lm.decode_peaks(hm[1], t_), ref=z["apex_xy"]))
        if has_dropout and mc_samples > 0:
            set_mc_dropout(model, True)
            mc = np.stack([torch.softmax(model(x)["bone_logits"], 1)[0, 1].cpu().numpy() for _ in range(mc_samples)])
            set_mc_dropout(model, False)
            mp = mc.mean(0)
            ent = -(mp * np.log(mp + 1e-9) + (1 - mp) * np.log(1 - mp + 1e-9))
            row["entropy_mean"] = float(ent.mean())
            maps["bone_prob_mc"] = mp.astype(np.float16); maps["entropy"] = ent.astype(np.float16)
        rows.append(row)
        if save_maps:
            np.savez_compressed(out / "maps" / f"{iid}.npz", **maps)
    df = pd.DataFrame(rows); df.to_csv(out / "per_case.csv", index=False)
    summ = dict(run_id=cfg["run_id"], split=split, n=len(df), epoch=ck["epoch"])
    for c in df.columns:
        if c != "image_id" and df[c].dtype != object:
            summ[f"mean_{c}"] = float(np.nanmean(df[c]))
    if sw_cej:
        summ["rel_thr"] = rel_thr
        summ["landmarks_cej"], summ["landmarks_apex"] = lm.landmark_scores(sw_cej[rel_thr]), lm.landmark_scores(sw_apx[rel_thr])
        summ["landmarks_all"] = lm.landmark_scores(sw_cej[rel_thr] + sw_apx[rel_thr])
        if thr_sweep:                                   # validation only: the threshold is chosen here, then frozen for test
            summ["landmark_thr_sweep"] = {str(t_): lm.landmark_scores(sw_cej[t_] + sw_apx[t_]) for t_ in thr_sweep}
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    return summ


