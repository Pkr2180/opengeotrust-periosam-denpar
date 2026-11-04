# Findings from the audit of the v2 manuscript and code (2026-11-04)

Each finding was verified from code or saved data. "Effect" is what it did to the v2 manuscript.

| # | Finding | Evidence | Effect on v2 claims |
|---|---------|----------|---------------------|
| 1 | Reference RBL measured on a 1-px crest line; prediction measured on the leading edge of a ~7-px thresholded band | `modal_revision.py` lines 112, 151-163; 53/221 zero predictions, median reference 4.5%; Fig 7 straight diagonal | bias -2.8 pp, 24% "degenerate" sites and the under-staging finding are largely artefact |
| 2 | ICC CI from a one-way/consistency formula | `rbl_validation_analysis.py` `icc21` | reported 0.869-0.921; bootstrap 0.80-0.92 |
| 3 | Dice pooled over batches of 4 for checkpoint selection, comparators, sweeps and all seed runs; headline test DSC per-image | `modal_retrain.py` `bone_dice`, `compare`, `train_variant`, `modal_revision.py` `seed_repeat` | "val 0.5963" vs "val 0.5827" for one model; MT-vs-ST single-run difference mixes metrics |
| 4 | Tooth HD95/MSD computed over all pixels, not boundaries | `modal_retrain.py` `seg_metrics` | 0.58 / 0.34 px grossly understated |
| 5 | Reference sites by greedy CEJ-apex pairing; 2114 landmarks vs 1760 in pairs; auto-regime sites scored up to 198 px away | `fix_keypoint_geometry.py`, `reviewer_analyses.json` | site definition unvalidated; auto-regime "failure" partly mis-assignment |
| 6 | Band Dice is whole-image Dice averaged over images containing a site of that band; "All sites n=370" uses 200 images | `rbl_validation_analysis.py` Table 4 block | "performance degrades with severity" overstated for segmentation metrics |
| 7 | Comparators lack the MC-dropout the multi-task model has | `multitask_smp.py` `_Wrap.forward` ignores `drop` | "differ only in auxiliary heads" is false |
| 8 | Geometry loss: global-softmax collinearity term, double sigmoid, proximity opposite to the described effect | `geometry_losses.py`, `train_multitask.py` | likely contributes to the unexplained landmark failure; Methods text does not match code |
| 9 | Keypoint loss MSE on sparse heatmaps with a linear head | `segmentation_losses.py` `KeypointHeatmapLoss` | candidate cause of the landmark failure (low-amplitude heatmaps) |
| 10 | Landmark metrics skip images with no predicted peak | `modal_retrain.py` evaluate (`if len(ref) and len(pred)`) | MRE/PCK survivorship bias |
| 11 | Supplement says per-image min-max normalisation; code divides by 255 | `preprocess.py` line 134 vs SM-2 Step 3 | Methods/code mismatch |
| 12 | Images resized to 512x512 without preserving aspect ratio | `preprocess.py` | RBL ratio along slanted axes slightly distorted (quantified in v3 audit) |
| 13 | Training rasterisation truncated coordinates (`int()`), thin reference used `round()` | `preprocess.py` vs `modal_retrain.py` `thin_crest` | half-pixel offset between target and reference |
| 14 | ECE all-pixels differs between `eval_results_v2.json` (0.0022) and `reviewer_analyses.json` (0.0041) | files | the "40x" ratio depends on the subsample (73x with the other) |
| 15 | Multi-task seed files never saved; only single-task | `audit_src/` | 3 of 6 seed values untraceable |
| 16 | Figure 1 is a ChatGPT image; AI statement says AI used only for language | md5 identical to `ChatGPT Image Aug 11...png` | Elsevier policy violation; contradicts the disclosure |
| 17 | No references, revision-history language, wrong table cross-references, placeholders | manuscript text | submission-readiness failures |
| 18 | ECE crest band is defined by the reference crest (conditions on the label) | `modal_revision.py` line 119 | caveat; v3 adds a label-free band |
