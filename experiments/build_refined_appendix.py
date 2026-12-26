"""Append the Sec. 4.6 controller-selection results to the refined IEEE-style manuscript
as an appendix, matching its geometry (US Letter, LiberationSerif, two-column) and
merging with pypdf. Original pages are left byte-identical."""
import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "paper" / "Refined_FedDRL_RSMA_Manuscript.pdf"
OUT = HERE / "paper" / "Refined_FedDRL_RSMA_Manuscript_with_selection_results.pdf"
NEW = HERE / "paper" / "_selection_appendix.pdf"

# ---------------- data ----------------
BENCH = HERE / "results" / "benchmarks"

def pipe_rows(md_text):
    return [l for l in md_text.splitlines() if l.startswith("|")]

default_rows = pipe_rows((BENCH / "selection_table_default.md").read_text(encoding="utf-8"))
default_rows = default_rows[2:]  # drop header + separator

d = json.loads((BENCH / "selection_v2.json").read_text(encoding="utf-8"))
de = json.loads((BENCH / "selection_v2_edge.json").read_text(encoding="utf-8"))

def mf(tag, rule, field):
    vals = [v[rule][field] for k, v in d.items()
            if k.startswith(f"{tag}__") and rule in v and field in v[rule]]
    return sum(vals) / len(vals)

edge_rows = []
for k, v in de.items():
    sc, op, s = k.split("__")
    bo, orc, base = v.get("batched-oracle", {}), v.get("oracle", {}), v.get("baseline", {})
    edge_rows.append((sc, op, base.get("utility"), orc.get("delta_u"),
                      bo.get("headroom"), bo.get("latency_ms")))
scen_ops = sorted({(r[0], r[1]) for r in edge_rows})
edge_summary = []
for sc, op in scen_ops:
    rows = [r for r in edge_rows if r[0] == sc and r[1] == op]
    n = len(rows)
    edge_summary.append([f"{sc} ({op})",
                         f"{sum(r[2] for r in rows)/n:+.3f}",
                         f"{sum(r[3] for r in rows)/n:+.3f}",
                         f"{100*sum(r[4] for r in rows)/n:.0f}%",
                         f"{sum(r[5] for r in rows)/n:.1f}"])

lat_or = mf("default", "oracle", "latency_ms")
lat_bo = mf("default", "batched-oracle", "latency_ms")
thr_w1 = mf("default", "windowed-W1", "thrashing")
thr_w16 = mf("default", "windowed-W16", "thrashing")
fir = mf("default", "subset", "firing_rate")
lat_sub = mf("default", "subset", "latency_ms")

# ---------------- PDF ----------------
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, NextPageTemplate, PageBreak)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FONT = "Times-Roman"
for cand in [r"C:\Windows\Fonts\LiberationSerif-Regular.ttf",
             r"C:\Windows\Fonts\LibertinusSerif-Regular.otf"]:
    if Path(cand).exists():
        pdfmetrics.registerFont(TTFont("LibSerif", cand))
        FONT = "LibSerif"
        break
else:
    try:
        pdfmetrics.registerFont(TTFont("TimesNewRoman", r"C:\Windows\Fonts\times.ttf"))
        FONT = "TimesNewRoman"
    except Exception:
        FONT = "Times-Roman"

PAGE_W, PAGE_H = letter
ML = MR = 0.75 * inch
TOP = 1.0 * inch
BOT = 0.85 * inch
GUT = 0.25 * inch
COL_W = (PAGE_W - ML - MR - GUT) / 2.0
BODY = 8.8

st_body = ParagraphStyle("body", fontName=FONT, fontSize=BODY, leading=BODY + 1.6,
                         alignment=TA_JUSTIFY, spaceAfter=5)
st_head = ParagraphStyle("head", fontName=FONT, fontSize=10.5, leading=13,
                         spaceAfter=7, textColor=colors.HexColor("#1a2e4a"))
st_sub = ParagraphStyle("sub", fontName=FONT, fontSize=9.6, leading=12,
                        spaceBefore=4, spaceAfter=5, textColor=colors.HexColor("#1a2e4a"))
st_cap = ParagraphStyle("cap", fontName=FONT, fontSize=7.2, leading=8.8, spaceBefore=6,
                        spaceAfter=3, alignment=TA_CENTER, textColor=colors.HexColor("#333333"))
st_cell = ParagraphStyle("cell", fontName=FONT, fontSize=6.6, leading=7.6, alignment=TA_CENTER)
st_cellL = ParagraphStyle("cellL", fontName=FONT, fontSize=6.6, leading=7.6)

HEADER = "H. Houssam \u2014 Search- and Learning-Augmented Inference for Federated DRL"

def on_page(canv, doc):
    canv.saveState()
    canv.setFont(FONT, 7.6)
    canv.setFillColor(colors.HexColor("#444444"))
    canv.drawString(ML, PAGE_H - 0.55 * inch, HEADER)
    canv.drawRightString(PAGE_W - MR, PAGE_H - 0.55 * inch, str(canv.getPageNumber() + 9))
    canv.setStrokeColor(colors.HexColor("#999999"))
    canv.setLineWidth(0.4)
    canv.line(ML, PAGE_H - 0.62 * inch, PAGE_W - MR, PAGE_H - 0.62 * inch)
    canv.restoreState()

doc = BaseDocTemplate(str(NEW), pagesize=letter, leftMargin=ML, rightMargin=MR,
                      topMargin=TOP, bottomMargin=BOT,
                      title="Controller-Selection Harness Evaluation")
f_full = Frame(ML, BOT, PAGE_W - ML - MR, PAGE_H - TOP - BOT, id="full")
f_l = Frame(ML, BOT, COL_W, PAGE_H - TOP - BOT, id="L")
f_r = Frame(ML + COL_W + GUT, BOT, COL_W, PAGE_H - TOP - BOT, id="R")
doc.addPageTemplates([PageTemplate(id="full", frames=[f_full], onPage=on_page),
                      PageTemplate(id="two", frames=[f_l, f_r], onPage=on_page)])

def data_table(rows, widths, header_bold=True):
    tbl = Table(rows, colWidths=widths, repeatRows=1)
    style = [("FONT", (0, 0), (-1, -1), FONT, 6.6),
             ("ALIGN", (1, 0), (-1, -1), "CENTER"),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa5b1")),
             ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#5a6673")),
             ("TOPPADDING", (0, 0), (-1, -1), 1.6),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
             ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
             ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f6")])]
    if header_bold:
        style += [("FONT", (0, 0), (-1, 0), FONT, 6.6),
                  ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce4ec")),
                  ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#5a6673"))]
    tbl.setStyle(TableStyle(style))
    return tbl

story = []
FW = PAGE_W - ML - MR
story.append(Paragraph("APPENDIX: INFERENCE-TIME CONTROLLER-SELECTION RESULTS", st_head))
story.append(Paragraph("This appendix completes Sec. VII with the controller-selection harness "
    "evaluation. At every visited slot the harness scores each controller tier\u2014greedy "
    "rollout (the baseline inference policy), budget-limited A* (80 nodes), and full A* "
    "best-first search (300 nodes, heuristic h(n) = max<sub>a</sub> Q(s<sub>n</sub>, a))\u2014"
    "for one step in a separate deep copy of the environment, so the live state is never "
    "mutated (state-hash verified, serial and batched). A selection rule then picks the tier "
    "to execute. All entries are mean \u00b1 95% CI over 15 seeds (42\u201356) with paired "
    "episodes under the three objective regimes of Sec. IV (T: throughput, E: energy, "
    "F: freshness). Because cross-batch retraining with identical nominal seeds proved "
    "non-reproducible (torch CPU multithreading), every rule rolls out identical frozen "
    "checkpoints per seed; all comparisons are strictly paired. Headroom is the per-episode "
    "fraction of the pure-utility oracle\u2019s gain over the baseline, clamped to [0, 1]; "
    "absolute \u0394U is reported in the public per-seed records. A rule is <i>practical</i> "
    "if it has an operating point with \u226570% headroom at &lt;20 ms/slot effective latency.", st_body))

story.append(Paragraph(
    "TABLE III. Controller-selection suite on the default scenario (K = 4 uRLLC + 4 eMBB, "
    "30\u2013120 km/h), 15 seeds. U(T)/U(E)/U(F): episode utility under the three weight "
    "regimes. Lat.: mean counterfactual-evaluation wall clock per slot; decimated rules "
    "(suffix -k) sense every k-th slot and act the last vote in between. Headroom: clamped "
    "oracle headroom T/E/F. p<sub>holm</sub>: minimum Holm-corrected Wilcoxon p vs. baseline "
    "across regimes. Firing: trigger-firing rate of the subset rule (target band 0.1\u20130.5).", st_cap))

hdr = ["Rule", "U (T)", "U (E)", "U (F)", "Lat (ms)", "Thrash", "Headroom T/E/F", "p (holm)", "Firing"]
tbl3 = [hdr]
for line in default_rows:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    tbl3.append(cells)
w3 = [0.135, 0.105, 0.105, 0.105, 0.075, 0.065, 0.19, 0.075, 0.145]
story.append(data_table(tbl3, [w * FW for w in w3]))

story.append(NextPageTemplate("two"))
story.append(PageBreak())
story.append(Paragraph("Controller selection under a latency price", st_sub))
story.append(Paragraph(
    f"The per-slot oracle attains \u0394U = +0.119 (T), +0.068 (E), +0.124 (F) over the "
    f"baseline at {lat_or:.0f} ms/slot. Pricing latency in the oracle, "
    f"u*(t) = argmax<sub>u</sub> [V&#770;(u; s(t)) \u2212 \u03bb<sub>lat</sub> T(u)], collapses "
    f"it to always-greedy for \u03bb<sub>lat</sub> \u2265 0.5 (headroom 9/9/3% at 0.5, 2/2/0% "
    f"at 1.0; Holm p = 0.068 vs. baseline, statistically indistinguishable from greedy); "
    f"\u03bb = 0.01 keeps 100/100/76% at the same ~100 ms. We therefore report the collapse "
    f"as the finding: per-slot all-tier trials are unjustifiable under any utility-meaningful "
    f"latency price, and the latency axis must come from sensing decimation rather than "
    f"pricing. Adding the one-step \u03b3Q bootstrap to the counterfactual scores "
    f"(oracle_q) changes nothing\u2014100% headroom in every regime\u2014confirming at the "
    f"selection layer that one-step value bootstrapping cannot extend the planning horizon. "
    f"Thrashing falls from {thr_w1:.2f} switches/slot at W = 1 to {thr_w16:.2f} at W = 16.", st_body))

story.append(Paragraph("Practicality frontier", st_sub))
story.append(Paragraph(
    "Table IV lists the only operating points meeting the practicality bar. The k = 8-decimated "
    "EMA-advantage vote is practical under throughput and energy; three k = 8 variants qualify "
    "under energy alone. Freshness has no practical rule: its decisions are per-slot reactive, "
    "so decimation forfeits freshness headroom monotonically (k = 1: 19\u201331%, k = 4: "
    "9\u201321%, k = 8: 4\u201320%), and even undecimated voting recovers only 13\u201331% at "
    "~99 ms/slot. The regime-aware weight-aware window (freshness \u2192 W = 1, else W = 8) "
    "matches the best static window on T/E and lifts freshness headroom from 13\u201319% to 31% "
    "at equal latency, strictly dominating static-W voting under freshness.", st_body))

story.append(Paragraph(
    "TABLE IV. Practical operating points (\u226570% oracle headroom at &lt;20 ms/slot).", st_cap))
tbl4 = [["Rule", "Latency (ms)", "Headroom T / E / F", "Practical under"],
        ["ema-k8", "8.3", "71% / 84% / 7%", "throughput + energy"],
        ["ema-k4", "17.7", "68% / 85% / 15%", "energy"],
        ["weight-aware-k8", "8.9", "55% / 70% / 20%", "energy"],
        ["windowed-W4-k8", "9.0", "55% / 71% / 4%", "energy"]]
story.append(data_table(tbl4, [0.28 * COL_W, 0.2 * COL_W, 0.3 * COL_W, 0.22 * COL_W]))
story.append(Spacer(1, 6))

story.append(Paragraph("Subset trial and batched evaluation", st_sub))
story.append(Paragraph(
    f"The trigger-based subset rule (greedy utility &lt; 0, belief-EMA error, or AoI-slope "
    f"trigger; untrialed tiers predicted by an MLP head fit on counterfactual warmup traces) "
    f"auto-tunes its thresholds per regime to the mandated firing band and achieves "
    f"firing \u2248 {fir:.2f} on the default scenario, recovering 47/40/48% (T/E/F) headroom "
    f"at {lat_sub:.0f} ms/slot\u2014the best freshness recovery short of the oracle. The batched "
    f"evaluator scores every candidate schedule of all three tiers in one vectorized "
    f"physical-layer pass over the shared channel state. Reaching exact equivalence with the "
    f"serial path required three fixes: counterfactual values must be the pure weighted "
    f"objective returned by environment execution (not the penalized Eq. (44) reward); the "
    f"tier-internal terminal choice must mirror the A* penalized reward; and actor outputs "
    f"must be computed with single-row calls bitwise-identical to the serial path\u2014a batched "
    f"matmul\u2019s ~1e\u22126 rounding is amplified by the frozen calibration anchors (span "
    f"floor 1e\u22126) and flips freshness tier picks. With these fixes the batched oracle "
    f"matches the serial oracle\u2019s utility exactly (trajectory-equal at the 1.1e\u221216 fp "
    f"floor; identical tier picks on every slot) at "
    f"{lat_bo:.1f} ms/slot, a {lat_or/lat_bo:.1f}\u00d7 cut approaching max<sub>u</sub> T(u) "
    f"instead of \u03a3<sub>u</sub> T(u).", st_body))

story.append(Paragraph("Analysis questions", st_sub))
story.append(Paragraph(
    "First, per-slot counterfactual argmax does <i>not</i> reproduce the freshness myopia of "
    "single-slot terminal scoring (Table I): the oracle improves over the baseline under "
    "freshness weights as well, because argmax picks the least-bad tier per slot instead of "
    "committing every slot to a myopic plan\u2014a reportable contrast between scoring a single "
    "committed plan and choosing among plans per slot. Second, the \u03b3Q bootstrap leaves "
    "selection-layer utilities unchanged (see above). Third, the latency-priced oracle "
    "collapses to greedy for \u03bb \u2265 0.5, so no deployable all-tier trial density "
    "satisfies the 0.125 ms mini-slot budget; only decimated voting or the trigger-based "
    "subset rule operate below 20 ms/slot.", st_body))

story.append(NextPageTemplate("full"))
story.append(PageBreak())
story.append(Paragraph(
    "TABLE V. Edge-case summary (8 scenarios \u00d7 throughput/freshness \u00d7 15 seeds): "
    "baseline utility, oracle \u0394U, and batched-oracle headroom and latency. The full "
    "352-row per-rule matrix (22 rules \u00d7 16 scenario-regime cells) and all per-seed "
    "records are public in the artifact repository (RESULTS.md, selection_v2_edge.json).", st_cap))
tbl5 = [["Scenario (op)", "Baseline U", "Oracle \u0394U", "Batched headroom", "Batched lat (ms)"]] + edge_summary
w5 = [0.34, 0.16, 0.16, 0.18, 0.16]
story.append(data_table(tbl5, [w * FW for w in w5]))
story.append(Spacer(1, 8))
story.append(Paragraph(
    "Degradation across edge cases is graceful. The batched oracle keeps 100% headroom by "
    "construction (it is trajectory-equal to the serial oracle) at 30\u2013120 ms/slot depending "
    "on scenario load, and k-decimated EMA voting keeps 53\u201386% headroom at 15\u201331 "
    "ms/slot on the overload scenarios (K = 16, 180 km/h). Under freshness weights the "
    "oracle\u2019s absolute gain shrinks (\u0394U \u2248 +0.01\u2026+0.05) and most rules become "
    "statistically indistinguishable from baseline (Holm p \u2192 1.0): on edge cases "
    "freshness is only winnable at near-oracle trial density, which the latency budget rarely "
    "permits\u2014quantifying, at n = 15, the freshness\u2013latency tension that Sec. VIII "
    "identifies as the harness\u2019s main limitation.", st_body))

doc.build(story)

# ---------------- merge ----------------
reader = PdfReader(str(SRC))
n_orig = len(reader.pages)
writer = PdfWriter()
for p in reader.pages:
    writer.add_page(p)
for p in PdfReader(str(NEW)).pages:
    writer.add_page(p)
with open(OUT, "wb") as f:
    writer.write(f)
print(f"[appendix] {n_orig} original pages + {len(PdfReader(str(NEW)).pages)} appendix pages -> {OUT.name}")
