"""Main manuscript text. Every number is computed from saved result files. Imported by build_all.py."""
from build_manuscript import *  # noqa

TITLE = ("What Segmentation Scores Miss in Automated Periapical Bone-Level Measurement: Measurement Coverage, "
         "Target Width and Boundary Calibration on a Public Benchmark")
dice_mt = comp["Multi-task (dropout 0.30)"]["dice"]; dice_st = comp["U-Net + dropout"]["dice"]
hd_mt = AGG["segmentation"]["multi-task"]["mean_bone_hd95"]; hd_st = AGG["segmentation"]["single-task U-Net (dropout)"]["mean_bone_hd95"]
msd_mt = AGG["segmentation"]["multi-task"]["mean_bone_msd"]; msd_st = AGG["segmentation"]["single-task U-Net (dropout)"]["mean_bone_msd"]
cl_mt = AGG["segmentation"]["multi-task"]["mean_bone_cldice"]
icc_A, mae_A, bias_A = R("A_p", "icc"), R("A_p", "mae"), R("A_p", "bias")
fail_A, fail_B, fail_C = R("A_p", "failure_pct"), R("B_p", "failure_pct"), R("C_p", "failure_pct")
icc_B, icc_C, mae_C, mae_B = R("B_p", "icc"), R("C_p", "icc"), R("C_p", "mae"), R("B_p", "mae")
SB = pd.read_csv(HERE / "tables" / "table_severity_bands.csv")
sb_mae = [float(v.split()[0]) for v in SB.mae_A_pp]
sb_wd = [float(v.split()[0]) for v in SB.window_dice]
lo_A, hi_A = np.mean([l[0] for l in LOA]), np.mean([l[1] for l in LOA])
strict_A = R("A", "icc"); strict_fail = R("A", "failure_pct")
# tolerance sensitivity of the "usable measurement" summary (all test sites; tolerance chosen post hoc, so 3 / 5 / 10 are shown)
YT = {tol: {reg: [usable(f"mt_s{s}", reg, tol) for s in SEEDS] for reg in ("A_p", "B_p", "C_p")} for tol in (3, 5, 10)}
N_AMBIG = int(pd.read_csv(HERE / "results" / "mt_s11" / "sites_scored.csv").ambiguous.sum())
PA = AUD["pairing_accuracy"]
GEO_TEST = 100 * PA["geodesic"]["Testing"]
GREEDY_TEST = 100 * PA["greedy"]["Testing"]
STRICT_PCT = 100 * N_STRICT / N_TEST_SITES
BIAS_BAND_EDGE = abs(FL["edge"]["mean"])
LMF1 = lambda k: f(LM[(k, 8)], 2)

# ================================================================================================ abstract
ABSTRACT = [
    ("Background", "Deep-learning studies of periapical radiographs usually report segmentation overlap, yet periodontal staging uses a derived radiographic bone-loss percentage (RBL%). Whether good segmentation yields a usable measurement is rarely tested end to end."),
    ("Methods", f"A ResNet-34 multi-task network (tooth, crestal bone, cemento-enamel junction [CEJ] and apex) was trained on the public DenPAR benchmark (1,000 periapical radiographs; fixed 650/150/200 split) with five seeds "
     f"and compared with single-task baselines under one recipe. The predicted crest was thinned and RBL% measured by the routine applied to the reference. "
     f"RBL% was evaluated with reference landmarks (regime A), nearest predicted landmarks (regime B) and fully automatic landmark pairing (regime C) on {N_PROJ} test sites"),
    ("Results", f"Crestal-bone Dice was {mean(dice_mt, 3)} (SD {np.std(dice_mt, ddof=1):.3f}) for the multi-task network and {mean(dice_st, 3)} (SD {np.std(dice_st, ddof=1):.3f}) for the single-task U-Net (p = {tests['mean_bone_dice']['welch_p']:.2f}). "
     f"Changing the crest target width from 3 to 7 px moved Dice by {TH_SPREAD:.2f}, against {ARCH_SPREAD:.3f} across architectures. With reference landmarks, ICC was {mean(icc_A, 2)} and {mean(Y['A_p'], 0)}% of sites were measured within 5 percentage points of the reference; "
     f"this fell to {mean(Y['B_p'], 0)}% with nearest predicted landmarks and {mean(Y['C_p'], 0)}% fully automatically, where {mean(fail_C, 0)}% of sites received no measurement. Error rose with severity. "
     f"Calibration error was {mean(CAL['all'], 3)} over the whole image and {mean(CAL['ref_band'], 3)} near the reference crest; predictive entropy was unrelated to error."),
    ("Conclusions", "On this benchmark, agreement among measured sites overstates what a fully automatic pipeline delivers, because measurement availability is the limiting factor, and Dice reflects target width more than architecture. "
     "Studies should report measurement availability, matched target width, seed variance and region-specific calibration."),
]
KEYWORDS = "periapical radiography; alveolar bone loss; image segmentation; measurement validation; calibration; deep learning"

# ================================================================================================ introduction
INTRO = [
    f"Periodontitis is among the most prevalent chronic diseases worldwide, and its burden is projected to grow with population ageing and tooth retention {CITE('kassebaum', 'tonetti2017')}. "
    f"Radiographic bone level is central to its assessment: the 2017 classification stages periodontitis partly by the proportion of root length lost, which is assessed on radiographs {CITE('tonetti', 'papapanou')}. "
    f"An automated, reproducible and auditable measurement of bone level is therefore an attractive target for decision support.",
    f"Deep-learning systems have been proposed for detecting or grading radiographic bone loss {CITE('krois', 'lee', 'chang')}, and at least one pipeline derives the bone-loss percentage itself by combining segmentation of bone, teeth and the "
    f"cemento-enamel junction (CEJ) with geometric post-processing {CITE('leect')}. A recent systematic review judged most studies in this field to be of intermediate quality and called for better reporting {CITE('khubrani')}. "
    f"Most studies report segmentation overlap or classification accuracy. Yet the quantity a clinician would act on is a number derived from several outputs that must agree: a crest segmentation, a CEJ and an apex that belong to the same tooth, and a rule that pairs them. "
    f"General guidance on validating image-analysis methods cautions that overlap metrics do not describe downstream performance and are sensitive to how the target is defined {CITE('reinke', 'maierhein')}.",
    "Three questions follow, and none has been answered quantitatively for periapical bone-level measurement. First, how often does a fully automatic pipeline return a measurement at all, and how does agreement among the sites it measures compare with agreement when reference landmarks are supplied? "
    "A missing measurement is a different failure from a wrong one, and agreement statistics computed only on measured sites hide it. Second, how much of the reported Dice for a thin structure such as the alveolar crest is attributable to the model, "
    "and how much to the width at which the crest is drawn as a training target? Third, is a calibration error computed over the whole image informative about confidence near the crest, where the clinical decision is made?",
    f"We address these questions on DenPAR, a public, annotated set of periapical radiographs {CITE('denpar')}. The contribution is evaluative rather than architectural: the multi-task network is a conventional shared-encoder design, "
    f"and we do not claim it as a new model. We compare it with three single-task baselines under one recipe, replicate the main comparison over five random seeds, apply one measurement routine identically to reference and prediction, "
    f"quantify what that routine returns for a perfect prediction, and follow an analysis protocol fixed before the final runs. Results are reported whether or not they favour the multi-task design. "
    f"No diagnosis, stage or grade is inferred, because the dataset contains no clinical periodontal data.",
]

# ================================================================================================ methods
METHODS = [
    ("Study design and reporting", [
        f"This is a retrospective, secondary analysis of a public dataset, with prespecified comparisons (Fig. 1). The analysis protocol was written and frozen before the final training runs; amendments made afterwards, "
        f"and the reason for each, are listed in the Supplementary Methods. Reporting was guided by the CLAIM checklist {CITE('claim')}. The study is not a clinical prediction-model study.",
    ]),
    ("Data", [
        f"DenPAR contains 1,000 periapical radiographs with per-tooth segmentation masks, crest polylines and CEJ and apex points, distributed with a fixed training/validation/test split of 650/150/200 images {CITE('denpar')}. "
        f"We used that split unchanged; the test set was evaluated once per trained model and played no role in any choice. The dataset contains no probing depth, attachment level, clinical stage, pixel size or patient identifiers, "
        f"so all measurements are relative (percentages). Images were resized to 512 x 512 pixels without preserving aspect ratio, identically for all models; the resulting change in RBL% has a 95th-percentile absolute value of "
        f"{AUD['resize_sensitivity_pp']['p95_abs']:.1f} points ({SUP('resize')}). A perceptual-hash screen found {len(AUD['near_duplicates']['test_image_ids'])} test images (identifiers {' and '.join(AUD['near_duplicates']['test_image_ids'])}) with a near-duplicate in another split; "
        f"they were retained in the primary analysis and excluded in a sensitivity analysis ({SUP('excl')}). Only a published, de-identified, openly available dataset was used.",
    ]),
    ("Measurement sites and reference RBL%", [
        f"A measurement site is one tooth with both a CEJ and an apex; a point was assigned to the tooth mask that contains it. This gave {AUD['sites_total']:,} sites overall and {N_TEST_SITES:,} in the test set ({N_AMBIG} test sites with an ambiguous point assignment were retained). "
        f"RBL% is 100 x (distance from the CEJ to the crest along the CEJ-apex axis) / (CEJ-apex distance), with the annotated polyline drawn as a one-pixel line as the reference crest. "
        f"Two definitions were fixed before any model result existed. The strict definition requires the crest to cross the axis; it is computable at {N_STRICT} test sites ({AUD['images_with_strict_site_test']} images; {STRICT_PCT:.0f}% of sites). "
        f"The projection definition takes the most coronal crest point within 20 px of the axis (about one sixth of the median tooth width of {AUD['tooth_width_px']['median']:.0f} px) and projects it onto the axis; it is computable at {N_PROJ} test sites (all 200 images) and is the primary definition. "
        f"Both are reported. Sites were grouped by reference RBL% using the thresholds of the 2017 staging framework {CITE('tonetti')} (below 15%, 15 to 33%, above 33%); no stage is assigned.",
    ]),
    ("Models", [
        f"The multi-task network shares an ImageNet-pretrained ResNet-34 encoder {CITE('resnet')} between three U-Net-style decoders {CITE('unet')}: tooth segmentation (Dice plus binary cross-entropy), "
        f"crestal-bone segmentation (Tversky-focal loss, weight 2 {CITE('tversky', 'focal')}) and CEJ/apex heatmaps (sigmoid output, focal heatmap loss {CITE('focal')}, weight 0.5). "
        f"Dropout of 0.30 follows every decoder block and remains active at test time for Monte Carlo sampling (20 passes) {CITE('gal')}. The network has 30,733,158 parameters. "
        f"Models were implemented in PyTorch 2.2.0 with segmentation_models_pytorch 0.5.0 and trained on an NVIDIA A10G GPU. The comparators were single-task networks trained with the crest loss only: a U-Net with the same dropout, a U-Net without dropout, "
        f"UNet++ {CITE('unetpp')} and MAnet {CITE('manet')}. UNet++ and MAnet were run without Monte Carlo dropout, so differences between them and the dropout models are not attributable to architecture alone.",
        f"Training used AdamW {CITE('adamw')} (learning rate 1e-4, weight decay 1e-4, halved on plateau), batch size 4, at most 150 epochs with early stopping (patience 30, minimum 30 epochs) and the checkpoint with the highest validation per-image crest Dice ({SUPF('curves')}). "
        f"Augmentation was identical for all models: horizontal flip (probability 0.5), brightness and contrast jitter of up to 15%, rotation within 7 degrees, scale 0.9 to 1.1 and shift within 5%, applied jointly to the image and all targets. "
        f"The crest target was a polyline drawn at 7 px (3 and 5 px in a sweep) and the crest loss weight was 2 (0.5, 1 and 4 in a sweep). Seeds were 11, 22, 33, 44 and 55 for the multi-task network and the single-task U-Net with dropout, and 11, 22 and 33 for every other comparator and sweep.",
        f"The landmark head was chosen on validation data only, among five candidates ({SUP('cand')}): a design with an auxiliary geometry loss, the same without it, and three heatmap variants. The rule was the highest validation F1 at an 8-px gate among candidates whose "
        f"validation crest Dice was within 0.01 of the baseline design; the relative peak threshold for decoding (0.2, 0.35 or 0.5 of the heatmap maximum) was chosen on the same data. The selected head ({SEL['head']}) uses a sigmoid output with a focal loss and no geometry loss. "
        f"The probability threshold for the crest was fixed at 0.5 in advance.",
    ]),
    ("RBL% from predictions and evaluation regimes", [
        f"The predicted crest probability was thresholded, skeletonised to a one-pixel centre line, and the ends were extended by 3 px to undo skeleton shortening. The same routine then measured the reference line and the thinned prediction. "
        f"Passing the 7-px reference mask through this pipeline returns the reference value with a mean difference of {FL['cross']['mean']:+.2f} points (strict) and {FL['proj']['mean']:+.2f} points (projection), "
        f"whereas measuring the same mask at the leading edge of the band gives {FL['edge']['mean']:+.2f} points ({SUP('floor')}). This is why predictions are thinned before measurement.",
        f"Three regimes were evaluated. In regime A, the reference CEJ and apex are combined with the predicted crest; it isolates the crest. In regime B, each reference site is given the nearest predicted CEJ and apex; this is an oracle regime because reference positions select among the predictions. "
        f"Regime C is automatic in producing and pairing landmarks: predicted CEJ and apex points are paired through the predicted tooth mask by geodesic distance. Reference positions are used only for scoring, to decide which reference site a predicted pair belongs to; "
        f"a pair is accepted only if both points lie within 16 px of the reference CEJ and apex of that site, and a site with no accepted pair counts as a failure. Regime C therefore measures end-to-end yield, not unconstrained automatic operation. "
        f"The pairing rule was chosen on training and validation data from five alternatives; with true landmarks it reproduces the tooth-mask pairing at {GEO_TEST:.0f}% of test sites, against {GREEDY_TEST:.0f}% for a greedy nearest-point rule ({SUP('pairing')}).",
    ]),
    ("Outcomes and statistical analysis", [
        f"Segmentation was scored per image (Dice, intersection over union, precision, recall); Dice was never pooled across batches or images. Boundary agreement used the 95th-percentile Hausdorff distance (HD95) and the mean surface distance (MSD), "
        f"both on mask boundaries {CITE('taha')}, and clDice for connectivity. Site-level segmentation was scored in a 64 x 64 px window centred on the reference crest point of each site. "
        f"Landmarks were matched one-to-one (Hungarian assignment) at 4, 8 and 16 px gates, with unmatched points counted against recall and precision ({SUP('lm')}). "
        f"RBL% agreement was summarised by absolute error, bias, 95% limits of agreement {CITE('bland')} and ICC(2,1) {CITE('shrout', 'koo')} with the McGraw-Wong analytic interval {CITE('mcgraw')} and an image-clustered bootstrap interval (2,000 resamples), "
        f"all computed on sites that received a measurement; the proportion of sites without a measurement is reported separately. Because agreement on measured sites omits those failures, we also report the percentage of all reference-computable sites whose measurement lies within 5 percentage points of the reference. "
        f"This tolerance was chosen after the analysis, as a descriptive summary, and 3 and 10 points are given for sensitivity ({SUP('tol')}). Failure rate across severity bands was tested with the Cochran-Armitage trend test {CITE('armitage')}.",
        f"Calibration was expected calibration error {CITE('guo')} for the crest probability in three regions: the whole image, a 15-px band around the reference crest, and a 15-px band around any pixel with probability above 0.1 (label-free). "
        f"Predictive uncertainty was the mean predictive entropy per image, related to per-image error (1 minus Dice) by Spearman correlation.",
        f"Seed-level comparisons used Welch and Mann-Whitney tests on five seeds per arm, which detect only large differences; seed-level values are therefore shown. Seed variance reflects training randomness only: all seeds share the same 200 test images, "
        f"whose sampling variability is represented by the image-clustered bootstrap intervals computed for each seed (we report their mean across seeds and do not pool them). No multiplicity correction was applied, and secondary comparisons are descriptive.",
    ]),
]

# ================================================================================================ results
SEG = dict(
    s1=(f"Across five seeds, the multi-task network reached a test crestal-bone Dice of {f(dice_mt, 3)} and the single-task U-Net with identical dropout {f(dice_st, 3)}. The difference of {tests['mean_bone_dice']['diff']:+.3f} was not distinguishable "
        f"(Welch p = {tests['mean_bone_dice']['welch_p']:.2f}; Mann-Whitney p = {tests['mean_bone_dice']['mw_p']:.2f}). Boundary measures did differ: HD95 was {hd_mt[0]:.1f} px (SD {hd_mt[1]:.1f}) against {hd_st[0]:.1f} px (SD {hd_st[1]:.1f}) "
        f"(Welch p = {tests['mean_bone_hd95']['welch_p']:.3f}; Mann-Whitney p = {tests['mean_bone_hd95']['mw_p']:.3f}) and MSD {msd_mt[0]:.1f} against {msd_st[0]:.1f} px (Welch p = {tests['mean_bone_msd']['welch_p']:.3f}; Mann-Whitney p = {tests['mean_bone_msd']['mw_p']:.3f}); "
        f"clDice was {cl_mt[0]:.3f} for the multi-task network. Tooth segmentation was accurate (Dice {f(TOOTH_DICE, 3)}). With no correction for multiplicity, the boundary differences should be read as suggestive."),
    s2=(f"The multi-task network, the single-task U-Net with and without dropout, and UNet++ lay within {ARCH_SPREAD:.3f} Dice of each other (Table 1; Fig. 2A). One MAnet run (seed 22) reached its best validation score at epoch {BEST_EP_MANET} and never improved, "
        f"giving a test Dice of {MAN_FAIL:.3f} while seeds 11 and 33 reached {comp['MAnet']['dice'][0]:.3f} and {comp['MAnet']['dice'][2]:.3f}; the run is reported, not replaced."),
    s3=(f"Target width mattered more. With the multi-task network, test Dice was {f(TH['t3'], 3)} at 3 px, {f(TH['t5'], 3)} at 5 px and {f(TH['t7'], 3)} at 7 px (three seeds each; {SUP('sweeps')}; {SUPF('sweepsfig')}), a range of {TH_SPREAD:.3f}, "
        f"about {TH_SPREAD / ARCH_SPREAD:.0f} times the {ARCH_SPREAD:.3f} spread among architectures and {TH_SPREAD / POOLED_SD:.0f} times the pooled seed SD ({POOLED_SD:.3f}). Because the target itself changes with width, these values describe different tasks and do not rank models. "
        f"Across crest loss weights of 0.5 to 4, including the reference weight of 2, mean test Dice varied by at most {np.ptp([np.mean([DONE(f'mt_w{w}_s{s}')['test']['mean_bone_dice'] for s in SEEDS[:3]]) for w in ('0.5', '1.0', '4.0')] + [np.mean(TH['t7'])]):.3f}."),
)
SEG["s4"] = (f"Representative test cases, selected at fixed percentiles of per-image Dice rather than by inspection, are shown in Fig. 3, with six further cases in {SUPF('cases')}. "
             f"Crest segments were generally predicted at the correct location, but short reference segments could be missed and, in the lowest-percentile case, a spurious segment appeared outside the alveolar region.")
LMTXT = (f"The selected head localised the CEJ and the apex with F1 at an 8-px gate of {LMF1('cej')} and {LMF1('apex')} (recall {mean(LMREC[('cej', 8)], 2)} and {mean(LMREC[('apex', 8)], 2)}); at a 16-px gate F1 was "
         f"{mean(LM[('cej', 16)], 2)} and {mean(LM[('apex', 16)], 2)} ({SUP('lm')}; {SUPF('lmfig')}). The candidate that retained an auxiliary geometry loss reached an 8-px F1 of 0.013 on validation data ({SUP('cand')}) and was not used.")
RBLTXT = [
    f"With reference landmarks and the predicted crest (regime A, projection definition; {N_PROJ} test sites), ICC(2,1) was {f(icc_A, 2)} (analytic 95% interval {np.mean([c[0] for c in ICC_AN]):.2f} to {np.mean([c[1] for c in ICC_AN]):.2f}; "
    f"clustered bootstrap {np.mean([c[0] for c in ICC_BS]):.2f} to {np.mean([c[1] for c in ICC_BS]):.2f}; mean across seeds), MAE {f(mae_A, 2)} percentage points, bias {f(bias_A, 2)} points and limits of agreement {lo_A:.1f} to {hi_A:.1f} points (Table 2; Fig. 4). "
    f"No measurement was produced at {mean(fail_A, 1)}% of sites, and {mean(Y['A_p'], 0)}% of all sites had a measurement within 5 points of the reference. Under the strict definition ({N_STRICT} sites), ICC was {f(strict_A, 2)} with {mean(strict_fail, 0)}% of sites unmeasured.",
    f"With the nearest predicted landmarks (regime B), ICC was {f(icc_B, 2)} and MAE {mean(mae_B, 1)} points, with {mean(Y['B_p'], 0)}% of sites within 5 points. In the fully automatic regime C, {mean(fail_C, 0)}% of sites (SD {np.std(fail_C, ddof=1):.0f}) had no measurement. "
    f"On the sites that did, ICC was {f(icc_C, 2)} and MAE {mean(mae_C, 1)} points, so agreement on measured sites looked as good as in regime A, while {mean(Y['C_p'], 0)}% of all sites carried a measurement within 5 points (Fig. 2B). "
    f"The same ordering held at tolerances of 3 and 10 points ({SUP('tol')}; {SUPF('tolfig')}). The single-task U-Net in regime A gave the same agreement as the multi-task network (ICC {f(R('A_p', 'icc', ST), 2)}; MAE {f(R('A_p', 'mae', ST), 2)}), as expected, since regime A depends only on the crest.",
]
SEVTXT = (f"Failure and error varied with reference bone loss (Fig. 2C and Fig. 5A; Table 3). In regime A, the share of unmeasured sites was {FAILRATE_A[0]:.1f}%, {FAILRATE_A[1]:.1f}% and {FAILRATE_A[2]:.1f}% across the three bands "
          f"(Cochran-Armitage trend p at most {max(TREND_A):.3f} in every seed), and MAE rose from {sb_mae[0]:.1f} to {sb_mae[1]:.1f} to {sb_mae[2]:.1f} points. Window Dice fell from {sb_wd[0]:.2f} to {sb_wd[2]:.2f}. "
          f"The Spearman correlation between reference RBL% and absolute error was {mean(SEV_RHO, 2)} (mean across seeds). In regime C, the unmeasured share was similar in every band ({FAILRATE_C[0]:.0f}%, {FAILRATE_C[1]:.0f}%, {FAILRATE_C[2]:.0f}%; "
          f"trend p between {min(TREND_C):.2f} and {max(TREND_C):.2f}), which places the loss of coverage in landmark detection and pairing rather than in the crest.")
CALTXT = (f"Expected calibration error was {f(CAL['all'], 4)} over all pixels, {f(CAL['ref_band'], 3)} in the 15-px band around the reference crest and {f(CAL['free_band'], 3)} in the label-free band (Table 4; Fig. 5B-D), "
          f"a {mean(RATIO_REF, 0)}-fold difference between the reference band and the whole image. Mean predictive entropy was unrelated to per-image error (Spearman rho {rng(UNC, 2)} across seeds).")
SENSTXT = ((f"Excluding the two near-duplicate test images changed regime A ICC from {mean(icc_A, 3)} to {mean([EXCL[s]['regime_A_p']['icc'] for s in EXCL], 3)} and MAE from {mean(mae_A, 2)} to {mean([EXCL[s]['regime_A_p']['mae'] for s in EXCL], 2)} points ({SUP('excl')}). " if EXCL else "") +
           f"Twelve sweep runs executed on two independent compute accounts agreed (largest difference in test Dice {dup_diff:.3f}; {SUP('dup')}).")

# ================================================================================================ discussion
DISCUSSION = [
    ("Principal findings", [
        f"In this seed-replicated evaluation on a public benchmark, a multi-task network matched a single-task U-Net in crestal-bone overlap, was modestly better in boundary distance, and produced a bone-level measurement of high agreement only when reference landmarks were supplied. "
        f"Three findings have implications beyond this model.",
    ]),
    ("Agreement on measured sites is not usable output", [
        f"With reference landmarks, the measurement agreed with the reference at ICC {mean(icc_A, 2)} and {mean(Y['A_p'], 0)}% of all sites were within 5 points. Fully automatic operation yielded an equally high ICC ({mean(icc_C, 2)}) on the {100 - np.mean(fail_C):.0f}% of sites it measured, "
        f"yet only {mean(Y['C_p'], 0)}% of all sites carried a measurement within 5 points. An agreement statistic reported without the availability statistic would have described the two regimes as equivalent. "
        f"For a clinician, a missing value and a wrong value call for different responses, and only the former can be detected without a reference; availability should therefore be reported as a primary outcome alongside agreement. "
        f"The loss of coverage was similar across severity bands, which points to landmark detection and pairing, not the crest, as the limiting component. Part of it is a property of the pairing rule, which reproduces the tooth-mask assignment at {GEO_TEST:.0f}% of test sites even with true landmarks.",
        f"Regime A, in which the CEJ and apex are supplied, resembles a semi-automatic workflow in which a clinician identifies the landmarks and the software measures the crest. The data here support this only as a hypothesis for prospective testing: "
        f"the reference landmarks are annotations rather than clinician clicks, and no reader study was performed.",
    ]),
    ("Dice for a thin structure depends on how the target is drawn", [
        f"Moving the crest width from 3 to 7 px changed Dice by {TH_SPREAD:.2f}, whereas replacing the architecture changed it by {ARCH_SPREAD:.3f}. That wider targets overlap more is arithmetically expected, and the result does not show that wider targets are better; "
        f"its value is the magnitude. The width effect is more than ten times the spread among architectures here, so published Dice values for crestal bone cannot be compared unless target width is stated and matched {CITE('reinke', 'maierhein')}. "
        f"Seed variability was small for the multi-task network (SD {np.std(dice_mt, ddof=1):.3f}) but larger for the single-task U-Net (SD {np.std(dice_st, ddof=1):.3f}), and one MAnet seed failed to train, so single-run rankings within this range are unreliable. "
        f"The modest absolute Dice should not be read as poor performance in isolation: the target is a thin line, and with one annotation set no inter-observer ceiling is available.",
    ]),
    ("Calibration and uncertainty are region-dependent", [
        f"Expected calibration error over the whole image ({mean(CAL['all'], 3)}) is dominated by background, which forms more than 99% of pixels; near the crest it was {mean(CAL['ref_band'], 3)}. "
        f"A whole-image figure would therefore have suggested well-calibrated crest probabilities. Monte Carlo dropout entropy did not rank images by error and would not serve as a rejection signal in this configuration. "
        f"Measurement artefacts can also masquerade as model behaviour: measuring a perfect prediction at the leading edge of a 7-px band rather than its centre line shifted RBL% by {BIAS_BAND_EDGE:.1f} points on average. "
        f"Studies that derive distances from thick predicted structures should report what a perfect prediction returns under their own measurement routine.",
    ]),
    ("Relation to prior work and what this study adds", [
        f"Lee et al. derived the bone-loss percentage from segmentation of bone, teeth and the CEJ and reported agreement with examiners and staging accuracy {CITE('leect')}; classification-based studies reported detection or staging accuracy {CITE('krois', 'lee', 'chang')}. "
        f"Those studies and ours differ in dataset, target (bone area compared with a thin crest line) and outcome, so their numbers are not comparable with ours, and we do not claim that our pipeline outperforms them. "
        f"What this study adds is a reproducible account, on a public dataset and over multiple seeds, of measurement availability, target-width sensitivity and region-specific calibration, and a worked example of a measurement floor, none of which depends on a new architecture.",
    ]),
]
LIMITS = [
    ("Design and data", [
        f"This is a single-dataset evaluation. DenPAR is one source with one annotation set and no inter-observer data; annotation uncertainty could not be quantified, and the agreement reported here cannot be compared with human reliability. No external validation was possible. "
        f"RBL% is relative: pixel size and clinical measurements are unavailable, so no conclusion about millimetre accuracy, staging, grading or clinical utility follows.",
    ]),
    ("Measurement definitions", [
        f"The strict definition, closest to conventional practice, is computable at only {STRICT_PCT:.0f}% of test sites; the primary projection definition (a 20-px lateral gate) is a modelling choice, and its values are not interchangeable with clinical RBL%. "
        f"Site construction from tooth masks and the geodesic pairing rule are imperfect even with true landmarks ({GEO_TEST:.0f}% correct on the test set), so part of the failure in regime C reflects the rule rather than the model. "
        f"Regime B uses reference positions to select predictions, and regime C uses them to score a pair; both are evaluation devices, not deployable procedures. The tolerance used for the usable-measurement summary was chosen after the analysis.",
    ]),
    ("Statistical and experimental design", [
        f"Comparators and sweeps used three seeds and the main comparison five, so only large differences are detectable; boundary-distance differences were not corrected for multiplicity. UNet++ and MAnet were run without Monte Carlo dropout, "
        f"and Dice at different target widths is not comparable between sweep arms. The landmark head and its decoding threshold were selected on a single validation seed. Seed variance does not capture test-set sampling variability, which is represented only by per-seed bootstrap intervals.",
    ]),
    ("Analysis history", [
        f"Four analysis decisions were taken after the first audit of the measurement code on the data and before any model result existed (Supplementary Methods); they concern measurement validity and do not use model performance. "
        f"The first compute account stopped before the final runs completed, so all final runs were restarted from scratch with the same code and seeds on a second account; twelve sweep runs were also run on a third account and agreed ({SUP('dup')}).",
    ]),
]
CONCLUSION = (f"On this public benchmark, segmentation overlap, agreement among measured sites and whole-image calibration each looked acceptable in isolation and each overstated what a fully automatic bone-level pipeline delivers: "
              f"{mean(Y['C_p'], 0)}% of sites received a measurement within 5 percentage points of the reference, compared with {mean(Y['A_p'], 0)}% when reference landmarks were supplied. "
              f"Studies of image-derived periodontal measurements should report measurement availability, state and match target width, measure seed variance, and evaluate calibration near the structure of interest, before segmentation scores are read as evidence of clinical measurement performance. "
              f"Prospective evaluation with clinical reference standards and multiple examiners is required before any use in practice.")
REPO_URL = "https://github.com/Pkr2180/opengeotrust-periosam-denpar"
DECL = [
    ("Ethics approval and consent", "Not applicable. The study analysed a previously published, de-identified, openly available dataset; no new data were collected from human participants, so ethical approval and informed consent were not required."),
    ("Data availability", f"The DenPAR dataset is openly available from Zenodo (https://doi.org/10.5281/zenodo.16645076; Rasnayaka et al., ref. {NUM['denpar']}). The per-run summaries, per-site and per-image result files and all tables and figures generated in this study are deposited in the code repository below."),
    ("Code availability", f"All code (training and evaluation library, analysis scripts, unit tests, the analysis protocol and the scripts that generate every table, figure and manuscript number) is available at {REPO_URL} (release tag manuscript-v1; module v3_rerun). "
                          f"The repository is public and released under the MIT licence."),
    ("Funding", "This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors."),
    ("Competing interests", "The author declares no competing interests."),
    ("Author contributions", "Pradeep Kumar Yadalam: conceptualisation, methodology, software, formal analysis, investigation, data curation, visualisation, writing, project administration. The author approved the final manuscript and is accountable for its content."),
    ("Declaration of generative AI use", "Claude (Anthropic), accessed through the Claude Code coding agent, was used to help write and debug analysis code, run the computations on cloud GPUs, and draft and edit the text. "
                        "The author directed the study, reviewed the code, outputs and text, verified every reference against PubMed or publisher records, and takes full responsibility for the content. "
                        "All numerical results in the manuscript are generated programmatically from saved result files. Figure 1 was drawn with plotting code, and no figure contains AI-generated imagery."),
]
