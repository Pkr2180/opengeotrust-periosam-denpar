"""Per-run analysis of the saved test outputs -> results/<run>/analysis.json (+ csv). Usage: python run_analysis.py [run ...]"""
import json, sys
from pathlib import Path
from v3lib import analysis

RES = Path("F:/cache/v3_results"); PROC = Path("F:/cache/v3_vol_backup/processed")
SITES = Path("F:/cache/v3_vol_backup/audit/sites_all.csv"); OUT = Path(__file__).parent / "results"
THR = json.loads(Path("F:/cache/v3_vol_backup/selection.json").read_text())["rel_thr"]
runs = sys.argv[1:] or sorted(p.name for p in RES.iterdir())
for r in runs:
    has_lm = r.startswith("mt_")
    res = analysis.analyze_run(RES / r, PROC, SITES, THR, OUT / r, has_landmarks=has_lm,
                               B=2000, pair_method="geodesic")
    (OUT / r / "analysis.json").write_text(json.dumps(res, indent=2, default=float))
    print(r, "ok", flush=True)
