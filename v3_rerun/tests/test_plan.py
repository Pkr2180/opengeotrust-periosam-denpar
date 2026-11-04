import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3lib import plan  # noqa: E402


def _sum(bone, f1_by_thr):
    return dict(mean_bone_dice=bone, mean_tooth_dice=0.96,
                landmark_thr_sweep={str(t): {"f1@8": f, "recall@8": f, "precision@8": f, "mre_matched@8": 5.0}
                                    for t, f in f1_by_thr.items()})


def test_unique_ids_and_counts():
    m = plan.main_cfgs("K3", 0.35)
    assert len(m) == 34 and len({c["run_id"] for c in m}) == 34
    assert all(c["eval_test"] for c in m) and not any(c["eval_test"] for c in plan.candidate_cfgs())


def test_candidates_never_touch_test_split():
    assert all(not c["eval_test"] for c in plan.candidate_cfgs()) and len(plan.candidate_cfgs()) == 5


def test_selection_picks_best_f1_within_bone_guard():
    s = {"K0": _sum(0.58, {0.2: 0.05, 0.35: 0.10, 0.5: 0.08}),
         "K0g": _sum(0.58, {0.2: 0.10, 0.35: 0.12, 0.5: 0.09}),
         "K1": _sum(0.575, {0.2: 0.40, 0.35: 0.55, 0.5: 0.50}),
         "K2": _sum(0.55, {0.2: 0.70, 0.35: 0.80, 0.5: 0.75}),       # best landmarks but loses 0.03 bone Dice -> ineligible
         "K3": _sum(0.572, {0.2: 0.60, 0.35: 0.62, 0.5: 0.61})}
    r = plan.select_candidate(s)
    assert r["head"] == "K3" and r["rel_thr"] == 0.35 and "K2" not in r["eligible"]


def test_selection_falls_back_to_baseline_when_repairs_fail():
    flat = lambda b: _sum(b, {0.2: 0.1, 0.35: 0.1, 0.5: 0.1})
    r = plan.select_candidate({k: flat(0.58) for k in plan.K})
    assert r["head"] == "K0"                        # ties resolve towards the least-changed candidate
