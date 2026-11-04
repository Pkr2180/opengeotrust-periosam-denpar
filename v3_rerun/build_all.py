"""Assemble all submission documents. Run: python build_all.py"""
import os
import re

from build_body import *  # noqa

TAB = HERE / "tables"
FIGS = HERE / "figures"


def csv(n):
    return pd.read_csv(TAB / n)


# ================================================================================ tables (main)
c1 = csv("table_comparators.csv")[["model", "n_seeds", "test_dice", "test_hd95", "test_cldice", "val_dice", "seeds_dice"]]
c1.columns = ["Model", "Seeds", "Test Dice", "Test HD95 (px)", "Test clDice", "Validation Dice", "Test Dice by seed"]
rr = csv("table_rbl_regimes.csv")
yl = {("projection", "A"): Y["A_p"], ("projection", "B"): Y["B_p"], ("projection", "C"): Y["C_p"]}
rr["Within 5 points (all sites, %)"] = [f(yl[(a, b)], 0) if (a, b) in yl else "" for a, b in zip(rr.definition, rr.regime)]
rr = rr[["definition", "regime", "n_ref", "failure_pct", "icc", "mae_pp", "bias_pp", "band_agreement", "Within 5 points (all sites, %)"]]
rr.columns = ["Definition", "Regime", "Sites", "No measurement (%)", "ICC(2,1)", "MAE (points)", "Bias (points)", "Band agreement", "Within 5 points (all sites, %)"]
sbt = csv("table_severity_bands.csv"); sbt.columns = ["Reference RBL band (%)", "Sites", "Images", "Window Dice", "Window clDice", "Line distance (px)", "MAE, regime A (points)"]
cal = csv("table_calibration.csv"); cal["region"] = cal["region"].map({"all": "Whole image", "ref_band": "Reference band", "free_band": "Label-free band"})
cal.columns = ["Region", "ECE", "Brier", "Positive rate"]

FLOAT = {
    "T1": lambda d: table(d, c1, "Table 1. Crestal-bone segmentation on the 200-image test set (per-image Dice; mean and SD across seeds).", size=8,
                          note="HD95, 95th-percentile Hausdorff distance on mask boundaries. All models: same encoder, crest loss, augmentation and schedule. UNet++ and MAnet were run without Monte Carlo dropout. One MAnet seed (22) did not train well and is included."),
    "T2": lambda d: table(d, rr, "Table 2. RBL% agreement in three regimes on the test set (mean and SD across five multi-task seeds).", size=7.5,
                          note="Regime A: reference landmarks; B: nearest predicted landmarks (oracle); B_gated: B with a 16-px gate; C: fully automatic landmark pairing. Agreement statistics use measured sites only; the last column uses all reference-computable sites. Points are percentage points of RBL%."),
    "F2": lambda d: figure(d, FIGS / "fig2_results.png", "Figure 2. A, test crestal-bone Dice for each model; dots are seeds and bars are means (MT, multi-task; +do, with dropout). B, ICC on measured sites against the percentage of sites without a measurement, one point per multi-task seed, for the three regimes. "
                           "C, site-level window Dice by reference severity band across seeds.", 16.5),
    "F3": lambda d: figure(d, FIGS / "fig3_cases.png", "Figure 3. Representative test radiographs (multi-task network, seed 11), chosen at the 90th, 50th and 10th percentiles of per-image crest Dice rather than by inspection. Left, reference crest (cyan), CEJ (blue circles) and apex (orange triangles). "
                           "Middle, predicted crest probability. Right, thinned prediction (red) over the reference crest, with predicted landmarks.", 14.5),
    "F4": lambda d: figure(d, FIGS / "fig4_agreement.png", "Figure 4. Agreement of RBL% with the reference (projection definition) for the multi-task seed with the median regime-A ICC (seed 11). A and C, regime A (reference landmarks); B and D, regime C (fully automatic). "
                           "Top, measured against reference RBL% with the line of identity. Bottom, Bland-Altman plots (solid line, bias; dotted lines, 95% limits of agreement). Only sites with a measurement are plotted; n is given in each panel.", 15.0),
    "F5": lambda d: figure(d, FIGS / "fig5_failure_calibration.png", "Figure 5. A, share of sites without a measurement by reference severity band in regime A and regime C (bars, mean across five seeds; dots, individual seeds). "
                           "B to D, reliability of the crest probability in the whole image, the reference band and the label-free band (one line per seed; ECE, mean across seeds); the dashed line is perfect calibration.", 16.5),
    "T3": lambda d: table(d, sbt, "Table 3. Site-level error by reference severity (projection definition, multi-task; mean and SD across seeds).", size=8,
                          note="Bands follow the 2017 staging thresholds for radiographic bone loss; no stage is assigned. Window metrics are computed in a 64 x 64 px window centred on the reference crest point."),
    "T4": lambda d: table(d, cal, "Table 4. Calibration of the crest probability in three regions (mean and SD across seeds).", size=8.5,
                          note="Whole image: all pixels. Reference band: within 15 px of the reference crest. Label-free band: within 15 px of any pixel with probability above 0.1. ECE, expected calibration error."),
}

# ================================================================================ main manuscript
d = new_doc()
t = d.add_paragraph(); r = t.add_run(TITLE); r.bold = True; r.font.size = Pt(15); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
a = d.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER
a.add_run("Pradeep Kumar Yadalam").bold = True
P(d, "Department of Periodontics, Saveetha Dental College and Hospitals, Saveetha Institute of Medical and Technical Sciences (SIMATS), Saveetha University, Chennai 600077, Tamil Nadu, India. "
     "Correspondence: pradeepkumar.sdc@saveetha.com", size=10)
H(d, "Abstract", 1)
for lead, txt in ABSTRACT:
    P(d, txt, bold_lead=lead + ".", align="j")
P(d, KEYWORDS, bold_lead="Keywords:")
n_words = sum(len(x.split()) for _, x in ABSTRACT)

H(d, "1. Introduction", 1)
for p in INTRO:
    P(d, p, align="j")
H(d, "2. Methods", 1)
for i, (h, paras) in enumerate(METHODS, 1):
    H(d, f"2.{i} {h}", 2)
    for p in paras:
        P(d, p, align="j")
    if i == 1:
        figure(d, FIGS / "fig1_design.png", "Figure 1. Study design. A, data. B, targets and training recipe shared by all models. C, multi-task network and matched comparators. "
               "D, RBL% measurement applied identically to reference and prediction, and the three evaluation regimes. E, evaluation. CEJ, cemento-enamel junction; "
               "HD95, 95th-percentile Hausdorff distance; ICC, intraclass correlation; ECE, expected calibration error.", 15.5)

H(d, "3. Results", 1)
H(d, "3.1 Segmentation and architecture comparison", 2)
for k in ("s1", "s2", "s3", "s4"):
    P(d, SEG[k], align="j")
FLOAT["F3"](d)
FLOAT["T1"](d)
H(d, "3.2 Landmark localisation", 2); P(d, LMTXT, align="j")
H(d, "3.3 RBL% agreement and measurement availability", 2)
for p in RBLTXT:
    P(d, p, align="j")
FLOAT["T2"](d); FLOAT["F4"](d)
H(d, "3.4 Severity", 2); P(d, SEVTXT, align="j")
FLOAT["T3"](d); FLOAT["F2"](d); FLOAT["F5"](d)
H(d, "3.5 Calibration and uncertainty", 2); P(d, CALTXT, align="j")
FLOAT["T4"](d)
H(d, "3.6 Sensitivity analyses", 2); P(d, SENSTXT, align="j")

H(d, "4. Discussion", 1)
for h, paras in DISCUSSION:
    H(d, h, 2)
    for p in paras:
        P(d, p, align="j")
H(d, "4.1 Limitations", 2)
for h, paras in LIMITS:
    for p in paras:
        P(d, p, bold_lead=h + ".", align="j")
H(d, "5. Conclusions", 1)
P(d, CONCLUSION, align="j")
H(d, "Declarations", 1)
for lead, txt in DECL:
    P(d, txt, bold_lead=lead + ".", align="j")
H(d, "References", 1)
for k, n in sorted(NUM.items(), key=lambda kv: kv[1]):
    p = d.add_paragraph(f"{n}. {REFD[k]}"); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
    for r in p.runs: r.font.size = Pt(10)
d.save(OUT / ("Manuscript.docx" if os.environ.get("BUILD_MAIN") else "Manuscript_generated.docx"))   # BUILD_MAIN=1 overwrites the hand-edited Manuscript.docx
print("manuscript saved; abstract words", n_words, "; references", len(NUM), "; uncited refs:", sorted(set(REFD) - set(NUM)))

# ================================================================================ supplement (numbered by first citation in the main text)
OLD = AUD["perfect_prediction_floor_test"]   # first thinning routine (before amendment 7)
OLD_OK = round(OLD["cross"]["share_within_1pp"] * OLD["cross"]["n"])
pa = AUD["pairing_accuracy"]
rz = AUD["resize_sensitivity_pp"]


def sup_lm(s_, n):
    lm = csv("table_landmarks.csv"); lm.columns = ["Landmark", "Gate (px)", "Recall", "Precision", "F1", "Mean radial error of matched points (px)"]
    table(s_, lm, f"Supplementary Table S{n}. Landmark localisation on the test set (one-to-one matching; mean and SD across five seeds).", size=8.5)


def sup_cand(s_, n):
    rows = []
    for k in ("K0", "K0g", "K1", "K2", "K3"):
        dd = json.loads((HERE / "inputs" / "cand" / f"cand_{k}_s11" / "DONE.json").read_text())
        v = dd["val"]; lmv = v.get("landmarks_cej", {}); lma = v.get("landmarks_apex", {})
        rows.append({"Candidate": k, "Validation crest Dice": f"{dd['train']['best_val_bone_dice']:.4f}", "Validation CEJ F1@8": f"{lmv.get('f1@8', float('nan')):.3f}",
                     "Validation apex F1@8": f"{lma.get('f1@8', float('nan')):.3f}", "Selected": "yes" if k == SEL["head"] else ""})
    table(s_, pd.DataFrame(rows), f"Supplementary Table S{n}. Landmark-head candidates (seed 11; validation data only).", size=8.5,
          note="K0: auxiliary geometry loss; K0g: K0 without geometry loss; K1: sigmoid output with focal heatmap loss; K2: K1 with doubled landmark weight; K3: K2 without landmark-decoder dropout. Rule: best validation F1@8 among candidates with validation Dice within 0.01 of K0.")


def sup_sweeps(s_, n):
    sw = csv("table_sweeps.csv"); sw.columns = ["Setting", "Seeds", "Validation Dice", "Test Dice", "Test HD95 (px)"]
    table(s_, sw, f"Supplementary Table S{n}. Target-width and crest-loss-weight sweeps (multi-task network; mean and SD across three seeds).", size=8.5,
          note="Dice values at different target widths describe different tasks and are not comparable as model quality.")


def sup_floor(s_, n):
    fl = pd.DataFrame([{"Definition": nm, "Sites": FL[k]["n"], "Mean difference (points)": f"{FL[k]['mean']:+.3f}", "SD": f"{FL[k]['sd']:.3f}",
                        "MAE": f"{FL[k]['mae']:.3f}", "95th percentile of |difference|": f"{FL[k]['p95_abs']:.3f}"}
                       for nm, k in (("Strict, thinned perfect prediction", "cross"), ("Projection, thinned perfect prediction", "proj"), ("Strict, leading-edge arm", "edge"))])
    table(s_, fl, f"Supplementary Table S{n}. Measurement floor: the 7-px reference mask passed through the prediction measurement pipeline (test set).", size=8.5,
          note=f"Reference-computable sites with no measurement for a perfect prediction: strict {FL['cross']['missing']} of {FL['cross']['n_ref']}; projection {FL['proj']['missing']} of {FL['proj']['n_ref']}.")


def sup_pairing(s_, n):
    pr = pd.DataFrame([{"Pairing rule": k, "Training (%)": f"{100 * v['Training']:.1f}", "Validation (%)": f"{100 * v['Validation']:.1f}", "Test (%)": f"{100 * v['Testing']:.1f}"} for k, v in pa.items()])
    table(s_, pr, f"Supplementary Table S{n}. Percentage of sites whose CEJ-apex pair equals the tooth-mask pairing, using reference landmarks.", size=8.5,
          note="The geodesic rule was selected on training and validation data only. many_x: many-to-one assignment with penalty weight x; greedy: nearest-point rule.")


def sup_excl(s_, n):
    ex = []
    for reg in ("A_p", "B_p", "C_p"):
        a0 = [MT[x][f"regime_{reg}"] for x in EXCL]; a1 = [EXCL[x][f"regime_{reg}"] for x in EXCL]
        ex.append({"Regime": reg[0], "ICC, all test images": f([x["icc"] for x in a0], 3), "ICC, excluding 2 images": f([x["icc"] for x in a1], 3),
                   "MAE, all": f([x["mae"] for x in a0], 2), "MAE, excluding": f([x["mae"] for x in a1], 2),
                   "No measurement %, all": f([x["failure_pct"] for x in a0], 1), "No measurement %, excluding": f([x["failure_pct"] for x in a1], 1)})
    table(s_, pd.DataFrame(ex), f"Supplementary Table S{n}. Sensitivity analysis excluding the two test images with near-duplicates in another split.", size=8,
          note="Excluded test images: {}. Mean and SD across five seeds; the exclusion analysis used 500 bootstrap resamples.".format(", ".join(AUD["near_duplicates"]["test_image_ids"])))


def sup_resize(s_, n):
    rows = [{"Quantity": "Measurable sites (all splits)", "Value": f"{rz['n']}"}, {"Quantity": "Mean change in RBL% after resizing (points)", "Value": f"{rz['mean']:+.3f}"},
            {"Quantity": "95th percentile of absolute change (points)", "Value": f"{rz['p95_abs']:.2f}"},
            {"Quantity": "Original aspect ratio (width/height), min / median / max", "Value": f"{AUD['aspect_ratio']['min']:.2f} / {AUD['aspect_ratio']['median']:.2f} / {AUD['aspect_ratio']['max']:.2f}"},
            {"Quantity": "Near-duplicate image pairs (all / crossing splits / involving test)", "Value": f"{AUD['near_duplicates']['pairs_total']} / {AUD['near_duplicates']['cross_split']} / {AUD['near_duplicates']['involving_test']}"}]
    table(s_, pd.DataFrame(rows), f"Supplementary Table S{n}. Effect of resizing to 512 x 512 px and near-duplicate screening.", size=8.5,
          note="Images were resized without preserving aspect ratio, identically for all models.")


def sup_tol(s_, n):
    rows = []
    for tol in (3, 5, 10):
        rows.append({"Tolerance (points)": tol, "Regime A (%)": f(YT[tol]["A_p"], 0), "Regime B (%)": f(YT[tol]["B_p"], 0), "Regime C (%)": f(YT[tol]["C_p"], 0)})
    table(s_, pd.DataFrame(rows), f"Supplementary Table S{n}. Percentage of all reference-computable test sites (projection definition) with a measurement within the stated tolerance of the reference.", size=8.5,
          note="Mean and SD across five multi-task seeds. The 5-point tolerance used in the main text was chosen after the analysis; 3 and 10 points show that the ordering of regimes does not depend on it.")


def sup_dup(s_, n):
    dp = pd.read_csv(TAB / "table_duplicate_runs.csv"); dp.columns = ["Run", "Test Dice, account A", "Test Dice, account B", "Difference"]
    for c in dp.columns[1:]:
        dp[c] = dp[c].map(lambda v: f"{v:+.4f}" if c == "Difference" else f"{v:.4f}")
    table(s_, dp, f"Supplementary Table S{n}. Twelve sweep runs executed on two independent compute accounts.", size=8.5,
          note="Identical configuration, code and seed. Small differences reflect non-deterministic GPU kernels.")


BUILD = dict(resize=sup_resize, excl=sup_excl, cand=sup_cand, floor=sup_floor, pairing=sup_pairing, lm=sup_lm, tol=sup_tol, sweeps=sup_sweeps, dup=sup_dup)
assert set(BUILD) == set(SUPN), (set(BUILD) ^ set(SUPN))

s = new_doc()
H(s, "Supplementary Material", 0)
P(s, TITLE, italic=True)
H(s, "Supplementary Methods: analysis protocol and amendments", 1)
P(s, "The analysis protocol was written and frozen before the final training runs (file PROTOCOL.md in the code repository). Its fixed elements were: per-image Dice only, never pooled; boundary distances computed on mask boundaries; "
     "one measurement routine for reference and prediction; tooth-mask-based sites; a gated fully automatic regime; the McGraw-Wong intraclass correlation with an image-clustered bootstrap; "
     "a landmark-head selection rule applied on validation data only; seeds 11, 22, 33, 44 and 55; a probability threshold of 0.5; and the rule that no result is dropped, re-seeded or re-run because it is unfavourable. "
     "The test split was touched once per final model.", align="j")
P(s, "Amendments 1 to 3 (before any training run). The candidate landmark-head set was fixed after code review found that an auxiliary geometry loss applied a softmax over all pixels of the landmark heatmaps, applied a second sigmoid to an already-sigmoid tooth probability, and penalised bone far from the tooth; "
     "a design without it was therefore added as a candidate. Comparators were required to carry the same decoder dropout as the multi-task network (single-task U-Net, five seeds), with a no-dropout U-Net, UNet++ and MAnet (three seeds each). "
     "All models share one augmentation and one schedule (at most 150 epochs, patience 30).", align="j")
P(s, "Amendments 4 to 7 (after the first audit of the measurement code on the data and before any model result existed). These respond to what the audit showed and are post hoc with respect to the audit; none uses model performance.", align="j")
P(s, f"Amendment 4, acceptance criterion for the measurement floor. The criterion fixed in advance was that at least 95% of strict test sites lie within 1 point when the 7-px reference mask is thinned and measured like a prediction. "
     f"The first version of the thinning routine gave {OLD_OK} of {N_STRICT} sites ({100 * OLD_OK / N_STRICT:.1f}%) and failed. Because a few pixels along a short axis amount to several points, the share-within-1-point form penalises irreducible discretisation noise; "
     f"it was replaced by a bias criterion (absolute signed mean error of at most 0.5 points for each definition), with the full error distribution reported as the measurement floor.", align="j")
P(s, f"Amendment 5, two RBL definitions. The strict definition (the annotated crest crosses the CEJ-apex axis) is computable at only {N_STRICT} of {N_TEST_SITES} test sites; the projection definition (most coronal crest point within 20 px of the axis) was added and is reported alongside it.", align="j")
P(s, f"Amendment 6, automatic CEJ-apex pairing. A greedy nearest-point rule agreed with the tooth-mask pairing at {GREEDY_TEST:.0f}% of test sites with true landmarks. Five alternatives were compared on training and validation data and the geodesic rule was selected "
     f"({100 * AUD['pairing_trainval_accuracy']['geodesic']:.0f}% on training plus validation; {GEO_TEST:.0f}% on test).", align="j")
P(s, f"Amendment 7, skeleton end extension. At {OLD['missing_cross']} of {N_STRICT} strict test sites, a perfect prediction produced no measurement because skeletonising a 7-px band shortens each free end by about its half-width. "
     f"Extending each skeleton end by 3 px recovered all of them ({FL['cross']['missing']} missing) and left the bias unchanged (mean {FL['cross']['mean']:+.2f}, MAE {FL['cross']['mae']:.2f}, 95th percentile {FL['cross']['p95_abs']:.2f} points).", align="j")
P(s, "Computation. The first compute account stopped before the final runs were complete. All final runs were restarted from scratch with identical code, configuration and seeds on a second account; the landmark-head candidate runs were completed on the first account. "
     "Twelve sweep runs were executed on both the second and a third account (Supplementary Table S{}).".format(SUPN["dup"]), align="j")
for key, n in sorted(SUPN.items(), key=lambda kv: kv[1]):
    BUILD[key](s, n)
SUPFIG = dict(
    curves=("figs1_training_curves.png", "Validation crest Dice per epoch for the five multi-task seeds (left) and the five single-task U-Net seeds with dropout (right). Stars mark the checkpoint with the highest validation Dice that was used for testing.", 16.0),
    sweepsfig=("figs2_sweeps.png", "Test crestal-bone Dice for each seed (dots) and the mean (bar) across the target-width sweep (A) and the crest-loss-weight sweep (B); three seeds per setting. Dice at different widths describes different targets and is not a ranking of models.", 16.0),
    cases=("figs3_more_cases.png", "Six further test radiographs (multi-task network, seed 11) chosen at the 97th, 80th, 65th, 35th, 20th and 3rd percentiles of per-image crest Dice. Reference crest in cyan, predicted centre line in red, predicted CEJ (blue circles) and apex (orange triangles) on each radiograph.", 15.0),
    lmfig=("figs4_landmarks.png", "Landmark localisation by seed: F1 against matching gate for the CEJ (solid) and apex (dashed) (A); recall (B) and precision (C) at the 8-px gate. Dots are seeds and bars are means.", 16.0),
    tolfig=("figs5_yield_tolerance.png", "A, percentage of all reference-computable test sites (projection definition) measured within a given tolerance of the reference, by regime (line, mean across five seeds; band, range). The dotted line marks the 5-point tolerance used in the main text. "
            "B, ICC on measured sites against the percentage of sites without a measurement, one point per seed and regime.", 16.0),
)
assert set(SUPFIG) == set(SUPFN), set(SUPFIG) ^ set(SUPFN)
H(s, "Supplementary Figures", 1)
for key, n in sorted(SUPFN.items(), key=lambda kv: kv[1]):
    fn, cap, w = SUPFIG[key]
    figure(s, FIGS / fn, f"Supplementary Fig. S{n}. {cap}", w)
s.save(OUT / "Supplementary_Material.docx")

# ================================================================================ title page, significance, highlights, cover letter
tp = new_doc()
H(tp, "Title Page", 0)
P(tp, TITLE, bold_lead="Title:")
P(tp, "Research article", bold_lead="Article type:")
P(tp, "Pradeep Kumar Yadalam, BDS, MDS, PhD", bold_lead="Author:")
P(tp, "Department of Periodontics, Saveetha Dental College and Hospitals, Saveetha Institute of Medical and Technical Sciences (SIMATS), Saveetha University, 162 Poonamallee High Road, Velappanchavadi, Chennai 600077, Tamil Nadu, India.", bold_lead="Affiliation:")
P(tp, "Pradeep Kumar Yadalam, pradeepkumar.sdc@saveetha.com", bold_lead="Corresponding author:")
P(tp, "This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.", bold_lead="Funding:")
P(tp, "The author declares no competing interests.", bold_lead="Competing interests:")
P(tp, f"Abstract {n_words} words.", bold_lead="Word counts:")
tp.save(OUT / "Title_Page.docx")

sos = (f"Automated measurement of radiographic bone loss from periapical radiographs is usually judged by segmentation overlap, which does not show whether a usable measurement is produced. "
       f"On a public benchmark of 1,000 radiographs we trained a multi-task network and three baselines over five seeds and measured bone loss identically on reference and prediction. "
       f"With reference landmarks, {mean(Y['A_p'], 0)}% of sites were measured within 5 percentage points of the reference; fully automatically, {mean(Y['C_p'], 0)}%, although agreement among measured sites remained high. "
       f"Dice changed {TH_SPREAD / ARCH_SPREAD:.0f} times more with crest target width than with architecture, and calibration error was {mean(RATIO_REF, 0)} times larger near the crest than over the whole image. "
       f"Studies of image-derived measurements should report measurement availability, matched target representation, seed variance and region-specific calibration.")
so = new_doc(); H(so, "Statement of Significance", 0); P(so, sos, align="j"); so.save(OUT / "Statement_of_Significance.docx")

HL = [f"Fully automatic bone-loss output: {mean(Y['C_p'], 0)}% of sites within 5 points",
      f"Reference landmarks give ICC {mean(icc_A, 2)}; automatic coverage is the limit",
      f"Target width moved Dice {TH_SPREAD / ARCH_SPREAD:.0f} times more than architecture",
      f"Calibration error {mean(CAL['all'], 3)} overall, {mean(CAL['ref_band'], 3)} near the crest",
      "Bone-loss errors and failures rise with radiographic severity"]
assert all(len(x) <= 85 for x in HL), [len(x) for x in HL]
hl = new_doc(); H(hl, "Highlights", 0)
for x in HL:
    hl.add_paragraph(x, style="List Bullet")
hl.save(OUT / "Highlights.docx")

cl = new_doc(); H(cl, "Cover Letter", 0)
for txt in [
    "Dear Editor,",
    f"Please consider the enclosed research article, \"{TITLE}\", for publication.",
    f"Radiographic bone level is central to periodontal staging, and several deep-learning systems have been proposed to measure or grade it. The manuscript asks what such systems actually deliver when the output is a measurement rather than a mask. "
    f"Using the public DenPAR benchmark, five seeds and a measurement routine applied identically to reference and prediction, it shows that the share of sites receiving a measurement within 5 percentage points of the reference is {mean(Y['A_p'], 0)}% with reference landmarks and {mean(Y['C_p'], 0)}% fully automatically, "
    f"that Dice depends more on the width of the drawn target than on architecture, and that whole-image calibration hides larger error near the bone crest. "
    f"The contribution is an evaluation, not a new architecture, and the results are reported whether or not they favour the multi-task design: it matched but did not exceed a single-task U-Net in overlap.",
    "The study used only a published, de-identified dataset and received no specific funding. All numbers in the manuscript are generated from saved result files, and the analysis protocol and its post-audit amendments are disclosed in the Supplementary Methods. "
    "The manuscript is not under consideration elsewhere. Claude (Anthropic) assisted with code, computation and drafting under the author's direction, as disclosed in the manuscript.",
    "Sincerely,", "Pradeep Kumar Yadalam, BDS, MDS, PhD", "Department of Periodontics, Saveetha Dental College and Hospitals, SIMATS, Chennai, India", "pradeepkumar.sdc@saveetha.com"]:
    P(cl, txt)
cl.save(OUT / "Cover_Letter.docx")

(OUT / "reference_verification.md").write_text(
    "# Reference verification (2026-11-04)\n\nPubMed (lookup by citation, then metadata fetch; DOI-to-PMID conversion for DOI-cited items): Kassebaum 25261053, Tonetti 2017 28419559, Tonetti 2018 29926952, Papapanou 29926951, Krois 31186466, "
    "Lee 29770240, Chang 32372049, Lee CT 34879437, Khubrani 39656957, DenPAR 41044117, Reinke 38347140, Maier-Hein 38347141, Taha 26263899, Zhou UNet++ 31841402, Lin focal loss 30040631, Shrout & Fleiss 18839484, Koo & Li 27330520, "
    "Bland & Altman 2868172, CLAIM 2024 38809149. All fields matched the PubMed record. Where PubMed gives an online-first date (UNet++ 2019, focal loss 2018, Lee CT 2021) the print volume year was used.\n\n"
    "Crossref (DOI resolved; title, authors, venue and year compared): Ronneberger U-Net 10.1007/978-3-319-24574-4_28; He ResNet 10.1109/CVPR.2016.90; McGraw & Wong 10.1037/1082-989X.1.1.30; "
    "Armitage 10.2307/3001775; Salehi Tversky loss 10.1007/978-3-319-67389-9_44; MAnet 10.1109/TGRS.2021.3093977 (first author Li R).\n\n"
    "arXiv API (title and authors confirmed): Gal & Ghahramani 1506.02142; Guo et al. 1706.04599; Loshchilov & Hutter 1711.05101. The proceedings venue and year (ICML 2016, ICML 2017, ICLR 2019) are stated from the "
    "authors' own arXiv listings and were not independently re-fetched from the proceedings sites.\n", encoding="utf-8")

# ================================================================================ order checks (citations, tables, figures, supplement)
def first_order(text, pat):
    seen = []
    for m in re.finditer(pat, text):
        k = m.group(1)
        if k not in seen:
            seen.append(k)
    return seen


md = Document(OUT / ("Manuscript.docx" if os.environ.get("BUILD_MAIN") else "Manuscript_generated.docx"))
body = []
for p in md.paragraphs:
    if p.text.startswith("References"):
        break
    if not re.match(r"^(Table|Figure) \d\.", p.text):      # skip the captions themselves
        body.append(p.text)
body_text = "\n".join(body)
ok = True
for nm, pat in (("tables", r"\bTable (\d)\b"), ("figures", r"\bFig(?:ure)?\. (\d)"), ("supplementary tables", r"Supplementary Table S(\d+)"), ("supplementary figures", r"Supplementary Fig\. S(\d+)")):
    order = first_order(body_text, pat)
    good = order == sorted(order, key=int)
    ok &= good
    print(f"first-citation order of {nm}: {order} -> {'OK' if good else 'OUT OF ORDER'}")
nums = []
for m in re.finditer(r"\[([\d,\-]+)\]", body_text):
    for part in m.group(1).split(","):
        lo, _, hi = part.partition("-")
        nums.extend(range(int(lo), int(hi or lo) + 1))
first = []
for n_ in nums:
    if n_ not in first:
        first.append(n_)
good = first == list(range(1, len(NUM) + 1))
ok &= good
print("reference numbers by first citation:", first[:40], "->", "OK" if good else "OUT OF ORDER / MISSING")
print("ALL ORDER CHECKS PASS" if ok else "ORDER CHECK FAILED")
print("all documents written to", OUT)
