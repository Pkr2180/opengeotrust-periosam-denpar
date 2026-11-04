# Analysis for the manuscript

*What Segmentation Scores Miss in Automated Periapical Bone-Level Measurement: Measurement Coverage, Target Width and Boundary Calibration on a Public Benchmark*

This folder contains everything needed to regenerate every number, table and figure in the manuscript from the saved result files.

| Path | Content |
|---|---|
| `PROTOCOL.md` | Analysis protocol, frozen before the final runs, with the four post-audit amendments (4-7) and their reasons |
| `v3lib/` | Library: data pipeline, model, losses, RBL% measurement, site construction and pairing, landmark scoring, statistics, audit |
| `cloud/modal_v3.py` | Modal (GPU) entry points used for training and evaluation |
| `tests/` | Unit tests (`python -m pytest tests -m "not slow"`; 46 pass). They include a perfect-prediction check and a reproduction of the leading-edge measurement artefact on synthetic data |
| `inputs/` | Per-run `DONE.json` summaries (34 final runs, 12 duplicate runs on a second account), landmark-head candidate summaries, selection file, data audit, measurement-floor file |
| `results/`, `results_excl/` | Per-run site-level and summary analysis (`analysis.json`, `sites_scored.csv`) for the multi-task and single-task U-Net seeds, and the sensitivity analysis excluding two near-duplicate test images |
| `tables/`, `figures/` | Aggregated tables and figures (`figures/fig1_design.py` draws Figure 1 in code; `aggregate.py` draws Figure 2) |

## Reproduce the tables, figures and manuscript

```
pip install -r ../requirements.txt segmentation-models-pytorch==0.5.0 python-docx scipy pandas matplotlib
python aggregate.py      # tables/*.csv, tables/aggregate.json, figures/fig2_results.*
python figures/fig1_design.py
python figures/make_results_figures.py   # Figures 3-5 and Supplementary Figures S1-S5 (needs the per-run prediction maps, which are not stored here)
python build_all.py      # regenerates the manuscript documents locally into submission/ (not distributed in this repository) and checks that references, tables, figures and supplementary tables are cited in order
```

Retraining and re-analysis from raw images need the DenPAR dataset (https://doi.org/10.5281/zenodo.16645076), a GPU, and the Modal scripts (`cloud/modal_v3.py`); the large per-run prediction maps and checkpoints are not stored in the repository. `run_analysis.py`, `run_excl.py` and `floor_test.py` recompute `results/`, `results_excl/` and `inputs/audit/floor_test.json` from those maps.

## Notes

* Seeds: 11, 22, 33, 44, 55 (main comparison); 11, 22, 33 for comparators and sweeps.
* The first compute account stopped before the final runs completed; all final runs were restarted from scratch with the same code and seeds on a second account. Twelve sweep runs were also run on a third account and agree (Supplementary Table S9 in the manuscript).
* The landmark-head candidate summaries were produced on the first account.
* No claim is made about periodontal diagnosis, staging or clinical utility.
