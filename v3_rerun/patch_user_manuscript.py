"""Apply the generator's text changes (new figure citations) and the new figures to the hand-edited Word manuscript,
keeping the author's formatting. Usage: python patch_user_manuscript.py <hand-edited.docx> <generated.docx> <out.docx>"""
import copy
import difflib
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm

HERE = Path(__file__).resolve().parent
src, gen, out = sys.argv[1:4]
U, G = Document(src), Document(gen)
FIG = {"Figure 3.": ("fig3_cases.png", 14.5), "Figure 4.": ("fig4_agreement.png", 15.0), "Figure 5.": ("fig5_failure_calibration.png", 16.5)}


def nonempty(d):
    return [p for p in d.paragraphs if p.text.strip()]


def set_text(p, text):
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


u, g = nonempty(U), nonempty(G)
ut, gt = [p.text.strip() for p in u], [p.text.strip() for p in g]
fig2_cap = next(p for p in u if p.text.startswith("Figure 2."))
body_tpl = next(p for p in u if p.text.startswith("Target width mattered more"))
sm = difflib.SequenceMatcher(None, ut, gt, autojunk=False)
n_set = n_ins = 0
inserts = []
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal":
        continue
    if tag == "replace" and (i2 - i1) <= (j2 - j1):
        for k in range(i2 - i1):          # edited paragraphs keep their position and formatting
            set_text(u[i1 + k], gt[j1 + k]); n_set += 1
        if (j2 - j1) > (i2 - i1):         # extra new paragraphs follow the edited ones
            inserts.append((i2, list(range(j1 + (i2 - i1), j2))))
    elif tag == "insert":
        inserts.append((i1, list(range(j1, j2))))
    else:
        raise SystemExit(f"unexpected difference {tag} u[{i1}:{i2}] g[{j1}:{j2}]: {ut[i1:i2][:1]} -> {gt[j1:j2][:1]}")

for i1, js in inserts:
    anchor = u[i1]                       # insert before this paragraph (keeps order); tables follow their caption paragraph
    for j in js:
        text = gt[j]
        key = next((k for k in FIG if text.startswith(k)), None)
        tpl = fig2_cap if key else body_tpl
        newp = copy.deepcopy(tpl._p)
        anchor._p.addprevious(newp)
        from docx.text.paragraph import Paragraph
        np_ = Paragraph(newp, anchor._parent)
        set_text(np_, text)
        if key:                           # picture paragraph goes above its caption
            fn, w = FIG[key]
            pic = U.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER; pic.paragraph_format.keep_with_next = True
            pic.add_run().add_picture(str(HERE / "figures" / fn), width=Cm(w))
            newp.addprevious(pic._p)
        np_.paragraph_format.keep_together = True
        n_ins += 1
U.save(out)
print(f"set {n_set} paragraphs, inserted {n_ins} paragraphs ({len(FIG)} figures) -> {out}")
