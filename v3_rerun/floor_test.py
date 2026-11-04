"""Measurement floor on the test split with the final thinning routine: a perfect prediction fed through the prediction pipeline."""
import json
from pathlib import Path
import numpy as np
from v3lib import rbl, sites as sitelib
P = Path("F:/cache/v3_vol_backup/processed/Testing")
d = {"cross": [], "proj": [], "edge": []}; missing = {"cross": 0, "proj": 0, "edge": 0}; n_ref = {"cross": 0, "proj": 0, "edge": 0}
for f in sorted(P.glob("*.npz")):
    z = np.load(f, allow_pickle=True)
    ref = rbl.thin_reference(list(z["polylines_xy"])); thick = z["bone7"].astype(bool); thin = rbl.thin_prediction(thick)
    ss, _ = sitelib.build_sites(z["cej_xy"], z["apex_xy"], z["tooth_stack"])
    for x in ss:
        c, a = x["cej"], x["apex"]
        for name, rv, pv in (("cross", rbl.rbl_percent(c, a, ref), rbl.rbl_percent(c, a, thin)),
                             ("proj", rbl.rbl_percent_projection(c, a, ref, 20.0), rbl.rbl_percent_projection(c, a, thin, 20.0)),
                             ("edge", rbl.rbl_percent(c, a, ref), rbl.rbl_percent_leading_edge(c, a, thick))):
            if rv is None: continue
            n_ref[name] += 1
            if pv is None: missing[name] += 1
            else: d[name].append(pv - rv)
out = {}
for k, v in d.items():
    v = np.asarray(v); out[k] = dict(n=int(len(v)), n_ref=n_ref[k], missing=missing[k], mean=float(v.mean()), sd=float(v.std(ddof=1)),
                                     mae=float(np.abs(v).mean()), p95_abs=float(np.percentile(np.abs(v), 95)), share_within_1pp=float((np.abs(v) <= 1).mean()))
Path("F:/cache/v3_audit_final/floor_test.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))
