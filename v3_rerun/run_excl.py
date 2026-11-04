"""Sensitivity: drop the two test images (166, 852) that have near-duplicates in another split (PROTOCOL disclosure)."""
import json, sys
from pathlib import Path
from v3lib import analysis
RES = Path("F:/cache/v3_results"); PROC = Path("F:/cache/v3_vol_backup/processed")
SITES = Path("F:/cache/v3_vol_backup/audit/sites_all.csv"); OUT = Path(__file__).parent / "results_excl"
THR = json.loads(Path("F:/cache/v3_vol_backup/selection.json").read_text())["rel_thr"]
for r in sys.argv[1:]:
    res = analysis.analyze_run(RES / r, PROC, SITES, THR, OUT / r, has_landmarks=r.startswith("mt_"), B=500,
                               pair_method="geodesic", exclude_ids=(166, 852))
    (OUT / r).mkdir(parents=True, exist_ok=True)
    (OUT / r / "analysis.json").write_text(json.dumps(res, indent=2, default=float)); print(r, "ok", flush=True)
