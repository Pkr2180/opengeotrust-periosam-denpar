"""Build manuscript, supplement, title page, significance statement, highlights and cover letter from the saved result files.
Every number below is read from results/, tables/, results_excl/ or the audit json; nothing is typed by hand.
Usage: python build_manuscript.py   ->  submission/*.docx
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "submission"; OUT.mkdir(exist_ok=True)
RAW = HERE / "inputs" / "runs"            # per-run DONE.json summaries (copied from the compute volume)
AUD = json.loads((HERE / "inputs" / "audit" / "data_audit.json").read_text())   # pairing, coverage, resize, duplicates (floor: see FL)
SEL = json.loads((HERE / "inputs" / "selection.json").read_text())
AGG = json.loads((HERE / "tables" / "aggregate.json").read_text())
SEEDS = [11, 22, 33, 44, 55]


def load(run, base="results"):
    return json.loads((HERE / base / run / "analysis.json").read_text())


MT = {s: load(f"mt_s{s}") for s in SEEDS}
ST = {s: load(f"st_unet_do_s{s}") for s in SEEDS}
DONE = lambda r: json.loads((RAW / r / "DONE.json").read_text())


def ms(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)), float(np.nanstd(x, ddof=1))


def f(x, d=2):
    m, s = ms(x)
    return f"{m:.{d}f} (SD {s:.{d}f})"


def mean(x, d=2):
    return f"{np.nanmean(np.asarray(x, float)):.{d}f}"


def rng(x, d=2):
    x = np.asarray(x, float)
    return f"{x.min():.{d}f} to {x.max():.{d}f}"


# ----------------------------------------------------------------- derived quantities
def usable(run_dir, reg, tol=5.0):
    s = pd.read_csv(HERE / "results" / run_dir / "sites_scored.csv")
    ok = s.ref_rbl_p.notna()
    e = (s[reg] - s.ref_rbl_p).abs()
    return float((e[ok] <= tol).mean() * 100)


Y = {reg: [usable(f"mt_s{s}", reg) for s in SEEDS] for reg in ("A_p", "B_p", "C_p")}
Y["A_p_st"] = [usable(f"st_unet_do_s{s}", "A_p") for s in SEEDS]
R = lambda reg, key, d=MT: [d[s][f"regime_{reg}"][key] for s in SEEDS]
ICC_AN = [MT[s]["regime_A_p"]["icc_ci_analytic"] for s in SEEDS]
ICC_BS = [MT[s]["regime_A_p"]["icc_ci_cluster_bootstrap"] for s in SEEDS]
LOA = [MT[s]["regime_A_p"]["loa"] for s in SEEDS]
TREND_A = [MT[s]["failure_by_band_A_p"]["trend_p"] for s in SEEDS]
TREND_C = [MT[s]["failure_by_band_C_p"]["trend_p"] for s in SEEDS]
FAILRATE_A = np.mean([MT[s]["failure_by_band_A_p"]["rate"] for s in SEEDS], axis=0) * 100
FAILRATE_C = np.mean([MT[s]["failure_by_band_C_p"]["rate"] for s in SEEDS], axis=0) * 100
SEV_RHO = [MT[s]["regime_A_p"]["error_vs_severity_spearman"][0] for s in SEEDS]
RATIO_REF = [MT[s]["calibration_ratio_refband_over_all"] for s in SEEDS]
CAL = {k: [MT[s]["calibration"][k]["ece"] for s in SEEDS] for k in ("all", "ref_band", "free_band")}
UNC = AGG["uncertainty_spearman"]
tests = AGG["segmentation_tests"]
comp = AGG["comparators"]
TH = {k: [DONE(f"mt_{k}_s{s}")["test"]["mean_bone_dice"] for s in SEEDS[:3]] for k in ("t3", "t5")}
TH["t7"] = [DONE(f"mt_s{s}")["test"]["mean_bone_dice"] for s in SEEDS[:3]]
ARCH = {n: np.mean(v["dice"]) for n, v in comp.items() if n != "MAnet"}
POOLED_SD = float(np.sqrt(np.mean([np.var(v["dice"], ddof=1) for n, v in comp.items() if n != "MAnet"])))
ARCH_SPREAD = max(ARCH.values()) - min(ARCH.values())
TH_SPREAD = np.mean(TH["t7"]) - np.mean(TH["t3"])
EXCL = {s: load(f"mt_s{s}", "results_excl") for s in SEEDS if (HERE / "results_excl" / f"mt_s{s}" / "analysis.json").exists()}
FL = json.loads((HERE / "inputs" / "audit" / "floor_test.json").read_text())   # final thinning routine (test split)
SEGTAB = pd.read_csv(HERE / "tables" / "table_segmentation.csv")
LM = {(k, g): [DONE(f"mt_s{s}")["test"][f"landmarks_{k}"][f"f1@{g}"] for s in SEEDS] for k in ("cej", "apex") for g in (4, 8, 16)}
LMREC = {(k, g): [DONE(f"mt_s{s}")["test"][f"landmarks_{k}"][f"recall@{g}"] for s in SEEDS] for k in ("cej", "apex") for g in (4, 8, 16)}
dup_diff = AGG.get("duplicate_max_abs_diff")
MAN_FAIL = DONE("st_manet_s22")["test"]["mean_bone_dice"]
BEST_EP_MANET = DONE("st_manet_s22")["train"]["best_epoch"]
TONLY = {s: DONE(f"mt_s{s}")["test"] for s in SEEDS}
TOOTH_DICE = [TONLY[s]["mean_tooth_dice"] for s in SEEDS]
TOOTH_HD = [TONLY[s]["mean_tooth_hd95"] for s in SEEDS]
N_TEST_SITES = AUD["sites_per_split"]["Testing"]
N_STRICT = AUD["ref_computable_strict_per_split"]["Testing"]
N_PROJ = AUD["ref_computable_projection_per_split"]["Testing"]

# ----------------------------------------------------------------- docx helpers
FONT = "Times New Roman"


def new_doc(margins=2.2):
    d = Document()
    for s in d.sections:
        s.top_margin = s.bottom_margin = Cm(margins); s.left_margin = s.right_margin = Cm(margins)
    st = d.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(11)
    st.element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", FONT)
    st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.25
    return d


def H(d, text, lvl=1):
    p = d.add_paragraph(); r = p.add_run(text); r.bold = True
    r.font.size = Pt({0: 15, 1: 13, 2: 11.5}[lvl]); r.font.name = FONT
    p.paragraph_format.space_before = Pt(10 if lvl else 0); p.paragraph_format.keep_with_next = True
    return p


def P(d, text, bold_lead=None, italic=False, align=None, size=None):
    p = d.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead + " "); r.bold = True
    r = p.add_run(text); r.italic = italic
    if size: r.font.size = Pt(size)
    if align == "j": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def table(d, df, caption, widths=None, size=8.5, note=None):
    cp = d.add_paragraph(); r = cp.add_run(caption); r.bold = True; r.font.size = Pt(10); cp.paragraph_format.keep_with_next = True
    t = d.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""; run = cell.paragraphs[0].add_run(str(c)); run.bold = True; run.font.size = Pt(size)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; run = cells[i].paragraphs[0].add_run("" if (isinstance(v, float) and np.isnan(v)) else str(v)); run.font.size = Pt(size)
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    for row in t.rows:   # keep each row on one page
        trPr = row._tr.get_or_add_trPr(); el = OxmlElement('w:cantSplit'); trPr.append(el)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    if note:
        n = d.add_paragraph(); rr = n.add_run(note); rr.font.size = Pt(8.5); rr.italic = True
    d.add_paragraph()
    return t


def figure(d, path, caption, width=16.5):
    d.add_picture(str(path), width=Cm(width)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER; d.paragraphs[-1].paragraph_format.keep_with_next = True
    cp = d.add_paragraph(); r = cp.add_run(caption); r.font.size = Pt(9.5)
    return cp


# ----------------------------------------------------------------- references (all verified: see reference_verification.md)
REFS = [
    ("kassebaum", "Kassebaum NJ, Bernabe E, Dahiya M, Bhandari B, Murray CJL, Marcenes W. Global burden of severe periodontitis in 1990-2010: a systematic review and meta-regression. J Dent Res. 2014;93(11):1045-1053. doi:10.1177/0022034514552491. PMID 25261053."),
    ("tonetti2017", "Tonetti MS, Jepsen S, Jin L, Otomo-Corgel J. Impact of the global burden of periodontal diseases on health, nutrition and wellbeing of mankind: a call for global action. J Clin Periodontol. 2017;44(5):456-462. doi:10.1111/jcpe.12732. PMID 28419559."),
    ("leect", "Lee CT, Kabir T, Nelson J, et al. Use of the deep learning approach to measure alveolar bone level. J Clin Periodontol. 2022;49(3):260-269. doi:10.1111/jcpe.13574. PMID 34879437."),
    ("khubrani", "Khubrani YH, Thomas D, Slator PJ, White RD, Farnell DJJ. Detection of periodontal bone loss and periodontitis from 2D dental radiographs via machine learning and deep learning: systematic review employing APPRAISE-AI and meta-analysis. Dentomaxillofac Radiol. 2025;54(2):89-108. doi:10.1093/dmfr/twae070. PMID 39656957."),
    ("tonetti", "Tonetti MS, Greenwell H, Kornman KS. Staging and grading of periodontitis: framework and proposal of a new classification and case definition. J Periodontol. 2018;89 Suppl 1:S159-S172. doi:10.1002/JPER.18-0006. PMID 29926952."),
    ("papapanou", "Papapanou PN, Sanz M, Buduneli N, et al. Periodontitis: consensus report of workgroup 2 of the 2017 World Workshop on the Classification of Periodontal and Peri-Implant Diseases and Conditions. J Periodontol. 2018;89 Suppl 1:S173-S182. doi:10.1002/JPER.17-0721. PMID 29926951."),
    ("krois", "Krois J, Ekert T, Meinhold L, et al. Deep learning for the radiographic detection of periodontal bone loss. Sci Rep. 2019;9(1):8495. doi:10.1038/s41598-019-44839-3. PMID 31186466."),
    ("lee", "Lee JH, Kim DH, Jeong SN, Choi SH. Diagnosis and prediction of periodontally compromised teeth using a deep learning-based convolutional neural network algorithm. J Periodontal Implant Sci. 2018;48(2):114-123. doi:10.5051/jpis.2018.48.2.114. PMID 29770240."),
    ("chang", "Chang HJ, Lee SJ, Yong TH, et al. Deep learning hybrid method to automatically diagnose periodontal bone loss and stage periodontitis. Sci Rep. 2020;10(1):7531. doi:10.1038/s41598-020-64509-z. PMID 32372049."),
    ("denpar", "Rasnayaka S, Leuke Bandara D, Jayasundara A, et al. DenPAR: annotated intra-oral periapical radiographs dataset for machine learning. Sci Data. 2025;12(1):1615. doi:10.1038/s41597-025-05906-9. PMID 41044117."),
    ("reinke", "Reinke A, Tizabi MD, Baumgartner M, et al. Understanding metric-related pitfalls in image analysis validation. Nat Methods. 2024;21(2):182-194. doi:10.1038/s41592-023-02150-0. PMID 38347140."),
    ("maierhein", "Maier-Hein L, Reinke A, Godau P, et al. Metrics reloaded: recommendations for image analysis validation. Nat Methods. 2024;21(2):195-212. doi:10.1038/s41592-023-02151-z. PMID 38347141."),
    ("taha", "Taha AA, Hanbury A. Metrics for evaluating 3D medical image segmentation: analysis, selection, and tool. BMC Med Imaging. 2015;15:29. doi:10.1186/s12880-015-0068-x. PMID 26263899."),
    ("unet", "Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. In: Navab N, Hornegger J, Wells WM, Frangi AF, eds. Medical Image Computing and Computer-Assisted Intervention - MICCAI 2015. Lecture Notes in Computer Science, vol 9351. Cham: Springer; 2015:234-241. doi:10.1007/978-3-319-24574-4_28."),
    ("unetpp", "Zhou Z, Rahman Siddiquee MM, Tajbakhsh N, Liang J. UNet++: redesigning skip connections to exploit multiscale features in image segmentation. IEEE Trans Med Imaging. 2020;39(6):1856-1867. doi:10.1109/TMI.2019.2959609. PMID 31841402."),
    ("manet", "Li R, Zheng S, Zhang C, et al. Multiattention network for semantic segmentation of fine-resolution remote sensing images. IEEE Trans Geosci Remote Sens. 2022;60:1-13. doi:10.1109/TGRS.2021.3093977."),
    ("resnet", "He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016:770-778. doi:10.1109/CVPR.2016.90."),
    ("focal", "Lin TY, Goyal P, Girshick R, He K, Dollar P. Focal loss for dense object detection. IEEE Trans Pattern Anal Mach Intell. 2020;42(2):318-327. doi:10.1109/TPAMI.2018.2858826. PMID 30040631."),
    ("tversky", "Salehi SSM, Erdogmus D, Gholipour A. Tversky loss function for image segmentation using 3D fully convolutional deep networks. In: Wang Q, Shi Y, Suk HI, Suzuki K, eds. Machine Learning in Medical Imaging. MLMI 2017. Lecture Notes in Computer Science, vol 10541. Cham: Springer; 2017:379-387. doi:10.1007/978-3-319-67389-9_44."),
    ("adamw", "Loshchilov I, Hutter F. Decoupled weight decay regularization. arXiv:1711.05101. 2017. Published at ICLR 2019."),
    ("gal", "Gal Y, Ghahramani Z. Dropout as a Bayesian approximation: representing model uncertainty in deep learning. arXiv:1506.02142. 2015. Published in Proceedings of the 33rd International Conference on Machine Learning (ICML), 2016."),
    ("guo", "Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. arXiv:1706.04599. 2017. Published in Proceedings of the 34th International Conference on Machine Learning (ICML), 2017."),
    ("shrout", "Shrout PE, Fleiss JL. Intraclass correlations: uses in assessing rater reliability. Psychol Bull. 1979;86(2):420-428. doi:10.1037//0033-2909.86.2.420. PMID 18839484."),
    ("mcgraw", "McGraw KO, Wong SP. Forming inferences about some intraclass correlation coefficients. Psychol Methods. 1996;1(1):30-46. doi:10.1037/1082-989X.1.1.30."),
    ("koo", "Koo TK, Li MY. A guideline of selecting and reporting intraclass correlation coefficients for reliability research. J Chiropr Med. 2016;15(2):155-163. doi:10.1016/j.jcm.2016.02.012. PMID 27330520."),
    ("bland", "Bland JM, Altman DG. Statistical methods for assessing agreement between two methods of clinical measurement. Lancet. 1986;1(8476):307-310. PMID 2868172."),
    ("armitage", "Armitage P. Tests for linear trends in proportions and frequencies. Biometrics. 1955;11(3):375-386. doi:10.2307/3001775."),
    ("claim", "Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell. 2024;6(4):e240300. doi:10.1148/ryai.240300. PMID 38809149."),
]
REFD = dict(REFS)
NUM = {}
SUPN = {}


def SUP(key):
    """Supplementary Tables are numbered in order of first citation in the main text."""
    SUPN.setdefault(key, len(SUPN) + 1)
    return f"Supplementary Table S{SUPN[key]}"



SUPFN = {}


def SUPF(key):
    """Supplementary Figures are numbered in order of first citation in the main text."""
    SUPFN.setdefault(key, len(SUPFN) + 1)
    return f"Supplementary Fig. S{SUPFN[key]}"


def CITE(*keys):
    """Numbered in order of first use in the main text (Vancouver)."""
    for k in keys:
        assert k in REFD, k
        NUM.setdefault(k, len(NUM) + 1)
    nums = sorted(NUM[k] for k in keys)
    out, i = [], 0
    while i < len(nums):   # collapse runs 1,2,3 -> 1-3
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}-{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return "[" + ",".join(out) + "]"
