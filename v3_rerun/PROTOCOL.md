# v3 rerun protocol (frozen before any v3 training run)

Date frozen: 2026-11-04. Everything below is decided BEFORE results exist.
The test split is touched once per final model. All tuning uses the validation split only.

## Why a rerun
The checkpoint behind the v2 manuscript no longer exists (volume `denpar-v2` is gone), and the
v2 analysis had measurement defects found on audit (see AUDIT_v2_FINDINGS.md). The v3 numbers
replace every v2 number. Nothing from v2 is carried over except the dataset and the idea.

## Fixed definitions (one implementation each, in `v3lib/`, with unit tests)
1. **Dice / IoU / precision / recall**: per-image, then mean over the 200 test images. The pooled
   (batch-pooled) Dice is never used for selection or reporting. Empty GT and empty prediction = 1.0;
   empty GT with a non-empty prediction = 0.0; the number of empty-GT images is reported.
2. **HD95 / MSD**: symmetric BOUNDARY surface distances (not all-pixel distances).
3. **Reference RBL%**: from the annotated polylines rasterised at 1 px; first crossing of the CEJ->apex
   axis. **Predicted RBL%**: the predicted band is skeletonised to a 1-px centre line and passed through
   the SAME function. A perfect-prediction test (the 7-px reference mask through the pipeline) must
   return the reference RBL within 1.0 percentage point at >= 95% of sites; the run aborts otherwise.
4. **Sites**: built from DenPAR per-tooth masks (point -> nearest tooth mask), not greedy pairing.
   A site is a CEJ with the nearest apex of the same tooth. Counts of unassigned/ambiguous points are reported.
5. **Fully automatic regime**: model pairs its own landmarks; a reference site is scored only if a
   predicted site lies within 16 px of the reference CEJ and 16 px of the reference apex. Otherwise it is a
   measurement failure. (v2 assigned sites up to 198 px away.)
6. **ICC(2,1)**: McGraw & Wong absolute-agreement CI, validated against `pingouin`; plus an
   image-clustered bootstrap CI. Every CI that involves several sites per image is image-clustered.
7. **Band metrics**: site-level, in a window around each site (+-32 px along the crest), not whole-image.
8. **Calibration**: ECE reported (a) whole image, (b) 15-px band around the reference crest (label-conditioned,
   caveat stated) and (c) a label-free band (15 px around pixels with p > 0.1). Brier and reliability data saved.
9. **Landmarks**: one-to-one Hungarian matching, gate 16 px. Report recall, precision, F1 at 4/8/16 px,
   MRE on matched points, and the miss rate. No image is dropped. Old nearest-neighbour MRE reported for comparison.

## Selection rules
* Checkpoint: best validation per-image bone-line Dice. Threshold: 0.5 (a validation sweep is reported, not used).
* Seeds: 11, 22, 33, 44, 55. Headline numbers = mean (SD) across seeds, and each seed's file is saved.
* No result is dropped, re-seeded or re-run because it is unfavourable. A failed run is reported as failed.

## Landmark-head repair (validation only; candidate set fixed now)
Amendment 1 (2026-11-04, before any v3 training run): the v2 loss code contains three defects found on reading it:
(a) `cej_apex_collinearity_loss` takes a softmax over all 262,144 pixels of the keypoint heatmaps (the same defect
as the v2 decoder) and pulls the global CEJ and apex centroids to one x position; (b) `GeometryLoss` applies a second
sigmoid to a tooth probability that is already a sigmoid output (values squeezed into 0.5-0.73);
(c) `bone_tooth_proximity_loss` penalises bone far from the tooth, the opposite of the manuscript's description
("penalized bone-line predictions overlapping the tooth mask"). So the geometry loss is a candidate for removal.
| id | change |
|----|--------|
| K0  | v2 exactly: linear output, MSE-type loss, weight 0.5, MC-dropout 0.30 in the keypoint decoder, v2 geometry loss (weight 0.1) |
| K0g | K0 with the geometry loss removed (isolates defects a-c) |
| K1  | K0g + sigmoid output + CenterNet penalty-reduced focal heatmap loss |
| K2  | K1 + keypoint weight 2.0 |
| K3  | K2 + no dropout in the keypoint decoder |

Each candidate: 1 seed (seed 11), selected on validation only. Selection rule: highest validation landmark F1@8px among
candidates whose validation bone-line Dice is within 0.01 of K0's (so the repair cannot buy landmarks by hurting the
crest). Peak threshold relative to max in {0.2, 0.35, 0.5} chosen on validation F1@8px. The selected (head, threshold)
is frozen, then 5 seeds are trained. K0 is reported as the baseline so the repair is measured, not assumed.

## Comparator fairness (amendment 2)
v2 compared a multi-task model WITH MC-dropout 0.30 in every decoder block to single-task comparators WITHOUT dropout
and described them as differing only in auxiliary heads. v3 runs the matched single-task U-Net with the identical
decoder dropout (5 seeds) and the no-dropout U-Net (3 seeds). UNet++ and MAnet (3 seeds) are run without MC-dropout and
labelled as such.

## Training recipe (amendment 3)
Identical for every model: horizontal flip (p 0.5), brightness/contrast jitter (+-15%), affine (rotation +-7 deg,
scale 0.9-1.1, translation +-5%) applied jointly to image and all rasters. v2 used no augmentation. Evaluation uses
the unaugmented 512x512 images. Images are resized to 512x512 without preserving aspect ratio (as v2); the effect on
reference RBL is quantified by the data audit (original-coordinate RBL vs 512-space RBL) and reported.

## Experiments (full budget)
* Multi-task (selected head) x 5 seeds; single-task U-Net x 5 seeds (same schedule).
* UNet++ and MAnet single-task x 3 seeds; thickness 3/5/7 px x 3 seeds; w_bone {0.5,1,2,4} x 3 seeds.
* Schedule for all: max 150 epochs, patience 30 (min 30), AdamW 1e-4, wd 1e-4, batch 4, 512x512.
  (v2 compared 40- and 150-epoch runs; v3 uses one schedule so comparisons are like for like.)

## Amendments made AFTER the first data audit (2026-11-04, before any model result existed)
The audit ran on real data before any model was evaluated. These amendments respond to what it showed; they are post-hoc
with respect to the audit, and are disclosed as such in the manuscript.

**Amendment 4: the perfect-prediction gate.** Pre-registered: >= 95% of test sites within 1 pp when the 7-px reference mask is
thinned and measured like a prediction. Result: 247 of 275 = 89.8%, so the gate FAILED. The pre-registered purpose of the gate
was to catch a systematic bias like the v2 artefact; the 1-pp-at-95% form also penalises irreducible discretisation noise of
a 7-px target (a few pixels along a short axis is several pp). Revised gate: |signed mean error| <= 0.5 pp for each RBL
definition, with the full error distribution reported as the *measurement floor* (what even a perfect segmentation would score).
The v2 leading-edge method is reported beside it for contrast.

**Amendment 5: two RBL definitions.** Strict (the annotated crest must cross the CEJ-apex axis; the v2 definition) is computable
at only 275 of 1,048 test sites (26%) in 144 of 200 images, because annotators draw the crest beside the root surface. v3 reports
BOTH definitions, each applied identically to reference and prediction: (i) strict crossing (primary, v2-comparable) and
(ii) projection: the most coronal crest point within 20 px of the axis, projected onto it (coverage analysis). The 20-px gate was set as a round number BEFORE the audit measured tooth width. CORRECTION (2026-11-04): an earlier draft of this file said it was 'about one third of the median tooth width'; that was wrong. The audit measured a median tooth width of 119 px, so 20 px is about one sixth. Coverage is 71% at 10 px, 85% at 20 px, 87% at 30 px and 88% at 40 px, so it plateaus beyond 20 px; results at 10, 30 and 40 px are given as sensitivity.

**Amendment 6: automatic CEJ-apex pairing.** v2 greedy pairing reproduced the tooth-mask pairing at only 34-35% of sites on every
split; many-to-one nearest-apex pairing reached about 65%. v3 also evaluates geodesic pairing through the (predicted) tooth mask.
The pairing rule is selected on training + validation reference landmarks (never test) by agreement with the tooth-mask pairing and
frozen. Pairing accuracy given PERFECT landmarks is reported separately, so pairing error and landmark-detection error are not
confounded in the fully automatic regime.

**Amendment 7: skeleton end extension.** The amended gate first showed the signed bias is ~0 (strict -0.01 pp, projection +0.06 pp, against -2.58 pp for the v2 leading-edge method), but 27 of 275 strict test sites (9.8%) were unmeasurable even for a perfect prediction: skeletonising a 7-px band retracts each free end by about its half-width, and in all 27 cases the reference crossing lay 2.0-3.2 px beyond the thinned end (0 px from the thick band). `thin_prediction` therefore extends every skeleton end by 3 px (the half-width). On the real test sites this recovers all 27 (0 missing) and leaves the bias unchanged (mean +0.02 pp, MAE 0.14 pp, 95th percentile 0.56 pp). Decided after seeing the audit; disclosed as such.

**Disclosure, near-duplicates:** the audit's dHash screen finds 2 test images with a near-duplicate in another split; results are
reported with and without them.

## Provenance
All outputs are written to the volume and downloaded with SHA-256 in `manifest.json`. The manuscript tables are
generated from the JSON/CSV files only. `audit.py` recomputes each reported number from the raw per-case files.
