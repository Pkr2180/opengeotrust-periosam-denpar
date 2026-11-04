"""Experiment plan (see PROTOCOL.md). Pure functions: no I/O, so the plan can be inspected and unit-tested."""
from __future__ import annotations

SEEDS = [11, 22, 33, 44, 55]
SWEEP_SEEDS = [11, 22, 33]
THR_GRID = (0.2, 0.35, 0.5)

BASE = dict(thickness=7, bone_w=2.0, dropout=0.30, max_epochs=150, patience=30, min_epochs=30, augment=True,
            batch_size=4, workers=4, eval_test=False, save_maps=False, rel_thr=0.35)

K = {
    "K0":  dict(kp_mode="v2",    kp_w=0.5, geo_w=0.1, kp_dropout=0.30),     # v2 exactly (defects included)
    "K0g": dict(kp_mode="v2",    kp_w=0.5, geo_w=0.0, kp_dropout=0.30),     # v2 minus the defective geometry loss
    "K1":  dict(kp_mode="focal", kp_w=0.5, geo_w=0.0, kp_dropout=0.30),
    "K2":  dict(kp_mode="focal", kp_w=2.0, geo_w=0.0, kp_dropout=0.30),
    "K3":  dict(kp_mode="focal", kp_w=2.0, geo_w=0.0, kp_dropout=0.0),
}
BONE_GUARD = 0.01                       # a candidate may not lose more than this much validation bone Dice versus K0


def candidate_cfgs() -> list[dict]:
    return [{**BASE, "model": "multitask", "seed": 11, "run_id": f"cand_{k}_s11", "head": k, **v} for k, v in K.items()]


def select_candidate(summaries: dict[str, dict]) -> dict:
    """summaries: {'K0': val summary.json, ...}. Returns the frozen head + threshold and the full table.

    Rule (PROTOCOL.md): per candidate pick the peak threshold with the best validation landmark F1@8; among candidates whose
    validation bone Dice is >= K0 - BONE_GUARD choose the highest F1@8. Ties resolve towards the earlier (less changed) candidate.
    """
    table = {}
    for name in K:
        s = summaries[name]
        sweep = s["landmark_thr_sweep"]
        t_best = max(sweep, key=lambda t: (sweep[t]["f1@8"] if sweep[t]["f1@8"] == sweep[t]["f1@8"] else -1))
        table[name] = dict(val_bone_dice=s["mean_bone_dice"], thr=float(t_best), f1_8=sweep[t_best]["f1@8"],
                           recall_8=sweep[t_best]["recall@8"], precision_8=sweep[t_best]["precision@8"],
                           mre_matched_8=sweep[t_best]["mre_matched@8"], val_tooth_dice=s.get("mean_tooth_dice"))
    floor = table["K0"]["val_bone_dice"] - BONE_GUARD
    eligible = [n for n in K if table[n]["val_bone_dice"] >= floor]
    best = max(eligible, key=lambda n: (round(table[n]["f1_8"], 6), -list(K).index(n)))
    return dict(head=best, rel_thr=table[best]["thr"], table=table, eligible=eligible, bone_floor=floor)


def main_cfgs(head: str, rel_thr: float) -> list[dict]:
    """Every final-model run. Test split is evaluated once per run."""
    h = {**K[head], "head": head}
    common = {**BASE, "eval_test": True, "rel_thr": rel_thr}
    out = []
    for s in SEEDS:                                                    # multi-task, selected head
        out.append({**common, **h, "model": "multitask", "seed": s, "run_id": f"mt_s{s}", "save_maps": True})
    for s in SEEDS:                                                    # matched single-task U-Net (same decoder dropout)
        out.append({**common, "model": "single", "arch": "unet", "seed": s, "run_id": f"st_unet_do_s{s}", "save_maps": True})
    for s in SWEEP_SEEDS:                                              # the v2 comparator: no dropout
        out.append({**common, "model": "single", "arch": "unet", "dropout": 0.0, "seed": s, "run_id": f"st_unet_nodo_s{s}"})
    for arch in ("unetpp", "manet"):
        for s in SWEEP_SEEDS:
            out.append({**common, "model": "single", "arch": arch, "dropout": 0.0, "seed": s, "run_id": f"st_{arch}_s{s}"})
    for t in (3, 5):                                                   # thickness sweep (7 px = the main multi-task runs)
        for s in SWEEP_SEEDS:
            out.append({**common, **h, "model": "multitask", "thickness": t, "seed": s, "run_id": f"mt_t{t}_s{s}"})
    for w in (0.5, 1.0, 4.0):                                          # w_bone sweep (2.0 = the main multi-task runs)
        for s in SWEEP_SEEDS:
            out.append({**common, **h, "model": "multitask", "bone_w": w, "seed": s, "run_id": f"mt_w{w}_s{s}"})
    ids = [c["run_id"] for c in out]
    assert len(ids) == len(set(ids)), "duplicate run_id"
    return out
