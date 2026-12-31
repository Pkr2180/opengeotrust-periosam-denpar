# OpenGeoTrust-PerioSAM

**Question.** Do good segmentation scores mean that AI measures periodontal bone level correctly?

**Answer.** Not on their own. Where the fully automatic pipeline produced a measurement, agreement with the reference was high (ICC 0.934), but it gave no measurement at 49.5% of sites. Overlap scores do not show that gap.

![Segmentation scores by model, agreement against sites without a measurement, and segmentation score by severity](v3_rerun/figures/fig2_results.png)

*Panel B shows the main point: the fully automatic setting (C) agrees well with the reference but leaves about half the sites unmeasured. From `v3_rerun/tables/table_rbl_regimes.csv`, projection definition, mean of five seeds.*

[Project page](https://pkr2180.github.io/projects/opengeotrust-periosam-denpar/) · [How to cite](CITATION.cff) · [More projects](https://pkr2180.github.io/projects/)

> **Status note (November 2026).** The analysis reported in the manuscript *What Segmentation Scores Miss in Automated Periapical Bone-Level Measurement* lives in [`v3_rerun/`](v3_rerun/README.md).
> The earlier scripts in `src/`, `scripts/`, `cloud/modal_train.py` and `notebooks/` belong to a superseded analysis whose measurement procedure was found to be biased; their outputs should not be cited. Use `v3_rerun/` for all reproducible results.

**Geometry-Aware Multi-Task Deep Learning for Crestal Bone Line Segmentation,
Landmark Detection, and Calibrated Uncertainty Quantification
from Intraoral Periapical Radiographs**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dataset: DenPAR](https://img.shields.io/badge/dataset-DenPAR%20(Zenodo)-orange.svg)](https://zenodo.org/record/16645076)
[![Modal GPU](https://img.shields.io/badge/training-Modal%20A10G-purple.svg)](https://modal.com)

---

## Repository Structure

```
opengeotrust-periosam-denpar/
├── cloud/
│   └── modal_train.py          # Self-contained Modal GPU training pipeline
├── config/
│   ├── config.yaml             # Local training config
│   └── modal_config.yaml       # Modal cloud config
├── notebooks/
│   ├── 01_dataset_qc.ipynb
│   ├── 02_visualize_annotations.ipynb
│   └── 03_error_analysis.ipynb
├── scripts/
│   ├── 00_download_or_place_denpar.py
│   ├── 01_inspect_dataset.py
│   ├── 02_preprocess_denpar.py
│   ├── 03_cpu_dry_run.py
│   ├── 04_train_baseline_local.py
│   ├── 05_train_modal_gpu.py
│   ├── 06_evaluate_testset.py
│   └── 07_generate_publication_figures.py
├── src/
│   ├── data/                   # Dataset loading, parsing, preprocessing
│   ├── evaluation/             # All metric modules + evaluation script
│   ├── losses/                 # Tversky-Focal, geometry, calibration losses
│   ├── models/                 # MultiTask U-Net, geometry/keypoint/uncertainty heads
│   ├── training/               # Per-task and multi-task training loops
│   ├── utils/                  # Seed, I/O, logging, checks
│   └── visualization/          # Figure panels, uncertainty maps, post-hoc analysis
├── v3_rerun/                   # Analysis reported in the manuscript (start here)
├── environment.yml
├── requirements.txt
└── README.md
```

---

## Quick Start

### Prerequisites

```powershell
# Clone
git clone https://github.com/Pkr2180/opengeotrust-periosam-denpar.git
cd opengeotrust-periosam-denpar

# Install
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / Mac
pip install -r requirements.txt
```

### Reproduce results with Modal (recommended — no GPU required locally)

```powershell
pip install modal
modal token new                 # one-time login

# Full pipeline: download DenPAR → preprocess → train → evaluate → figures
modal run cloud/modal_train.py --task multitask --full --gpu A10G

# Evaluation only (checkpoint already on Modal volume)
modal run cloud/modal_train.py --task multitask --full --eval-only

# Download results to local
modal volume get denpar-opengeotrust /outputs ./outputs
```


---

## Dataset

**DenPAR — Annotated Intra-Oral Periapical Radiographs**

- Zenodo DOI: [10.5281/zenodo.16645076](https://doi.org/10.5281/zenodo.16645076)
- 1,000 IOPA radiographs · tooth masks · bone-line polylines · CEJ/apex keypoints
- Splits: 650 train / 150 validation / 200 test (original partition)
- Licence: CC-BY 4.0

The Modal pipeline downloads DenPAR automatically. For local training:

```
data/raw/DenPAR/
├── Training/
│   ├── Images/
│   ├── Masks (Radiograph-wise)/
│   ├── Masks (Tooth-wise)/
│   ├── Bone Level Annotations/
│   └── Key Points Annotations/
├── Validation/    (same structure)
└── Testing/       (same structure)
```

Model checkpoints are **not** stored in this repository (binary size).  
Retrieve from the Modal volume:

```powershell
modal volume ls denpar-opengeotrust /checkpoints/multitask
modal volume get denpar-opengeotrust /checkpoints/multitask/best.pt outputs/checkpoints/multitask_best.pt
```

---

## Architecture

```
Input  512×512 grayscale IOPA
           │
   ┌───────▼────────────────┐
   │  ResNet-34 Encoder      │  ← ImageNet pretrained, shared across all tasks
   │  (5 spatial scales)     │
   └──┬──────────┬──────┬───┘
      │          │      │
 ┌────▼───┐ ┌───▼──┐ ┌─▼──────┐
 │ Tooth  │ │ Bone │ │Keypoint│
 │ Decoder│ │Decoder│ │Decoder │
 └────┬───┘ └───┬──┘ └─┬──────┘
      │         │       │
 Tooth mask  Bone-line  CEJ + apex heatmaps
```

---

## Reproducibility (earlier, superseded run)

| Item | Value |
|------|-------|
| Random seed | 42 |
| Framework | PyTorch 2.x |
| GPU | NVIDIA A10G 24 GB (Modal) |
| Training time | ~26 GPU-minutes (39 epochs) |
| Best epoch | 24 (val bone DSC = 0.578) |
| Optimiser | AdamW (lr=1e-4, wd=1e-4) |
| Scheduler | ReduceLROnPlateau (patience=10, factor=0.5) |
| Early stopping | patience=30, min_epoch=30 |

All training arguments are saved inside each `.pt` checkpoint under the key `"args"`.

---

## License

Code: **MIT**  
Dataset (DenPAR): **CC-BY 4.0** — cite Zenodo DOI in all publications.
