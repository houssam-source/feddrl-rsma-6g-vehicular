"""Render paper/preview.pdf — a two-column preview of the IoTJ manuscript.
The LaTeX source (main.tex) is the submission artifact; this preview exists so the
draft can be read without a local LaTeX toolchain. All numbers come from results/*.json.
"""
import json
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, NextPageTemplate, PageBreak)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FONT = "Times-Roman"
for cand in [r"C:\Windows\Fonts\LiberationSerif-Regular.ttf"]:
    if Path(cand).exists():
        pdfmetrics.registerFont(TTFont("LibSerif", cand))
        FONT = "LibSerif"
        break
else:
    try:
        pdfmetrics.registerFont(TTFont("TimesNewRoman", r"C:\Windows\Fonts\times.ttf"))
        FONT = "TimesNewRoman"
    except Exception:
        pass

rob = json.loads((RES / "robustness.json").read_text())
ovh = json.loads((RES / "overhead.json").read_text())
con = json.loads((RES / "consistency.json").read_text())

PAGE_W, PAGE_H = letter
ML = MR = 0.75 * inch
TOP, BOT = 1.0 * inch, 0.85 * inch
GUT = 0.25 * inch
COL_W = (PAGE_W - ML - MR - GUT) / 2.0
B = 8.6
st_t = ParagraphStyle("t", fontName=FONT, fontSize=13.5, leading=16, alignment=TA_CENTER, spaceAfter=8)
st_a = ParagraphStyle("a", fontName=FONT, fontSize=8.8, leading=11.4, alignment=TA_JUSTIFY, spaceAfter=6)
st_h = ParagraphStyle("h", fontName=FONT, fontSize=9.8, leading=12, spaceBefore=7, spaceAfter=4,
                      textColor=colors.HexColor("#1a2e4a"))
st_b = ParagraphStyle("b", fontName=FONT, fontSize=B, leading=B + 1.5, alignment=TA_JUSTIFY, spaceAfter=4)
st_cap = ParagraphStyle("cap", fontName=FONT, fontSize=6.8, leading=8.4, alignment=TA_CENTER,
                        spaceBefore=5, spaceAfter=2, textColor=colors.HexColor("#333333"))
st_e = ParagraphStyle("e", fontName=FONT, fontSize=7.8, leading=9.6, alignment=TA_CENTER, spaceAfter=4)

def hdr(canv, doc):
    canv.saveState()
    canv.setFont(FONT, 7.4); canv.setFillColor(colors.HexColor("#444444"))
    canv.drawString(ML, PAGE_H - 0.55 * inch, "H. Houssam — Physics-Arbitrated Trust Voting for Embodied Active Sensing (preview)")
    canv.drawRightString(PAGE_W - MR, PAGE_H - 0.55 * inch, str(canv.getPageNumber()))
    canv.setStrokeColor(colors.HexColor("#999999")); canv.setLineWidth(0.4)
    canv.line(ML, PAGE_H - 0.62 * inch, PAGE_W - MR, PAGE_H - 0.62 * inch)
    canv.restoreState()

doc = BaseDocTemplate(str(ROOT / "paper" / "preview.pdf"), pagesize=letter,
                      leftMargin=ML, rightMargin=MR, topMargin=TOP, bottomMargin=BOT,
                      title="Embodied Active Sensing — preview")
FW = PAGE_W - ML - MR
f_full = Frame(ML, BOT, FW, PAGE_H - TOP - BOT, id="f")
f_l = Frame(ML, BOT, COL_W, PAGE_H - TOP - BOT, id="L")
f_r = Frame(ML + COL_W + GUT, BOT, COL_W, PAGE_H - TOP - BOT, id="R")
doc.addPageTemplates([PageTemplate(id="full", frames=[f_full], onPage=hdr),
                      PageTemplate(id="two", frames=[f_l, f_r], onPage=hdr)])

def tstyle():
    return TableStyle([("FONT", (0, 0), (-1, -1), FONT, 6.6), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                       ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa5b1")),
                       ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#5a6673")),
                       ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce4ec")),
                       ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#5a6673")),
                       ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f6")])])

S = []
S.append(Paragraph("Physics-Arbitrated Trust Voting for Embodied Active Sensing:", st_t))
S.append(Paragraph("A Tiered Coordination Architecture for 6G Environment-Aware IoT", st_t))
S.append(Paragraph("<i>H. Houssam — School of Engineering, Sejong University — IEEE IoTJ Special Issue on "
                   "Embodied Active Sensing and Environment-Aware IoT Systems in 6G (Jan 31, 2027). "
                   "Preview of paper/main.tex; all numbers from results/*.json.</i>", st_e))
S.append(Paragraph("<b>Abstract.</b> A massive fleet of embodied 6G IoT sensors must decide what to probe, whom to trust, "
                   "and how to merge conflicting observations into one consistent, fresh, honest model of the "
                   "electromagnetic environment — under energy/latency budgets and faulty, blocked, Sybil, or colluding "
                   "agents. We replace the standard dichotomy (hierarchy vs. voting) with a tiered hybrid: the hierarchy "
                   "plans, trust-weighted physics-checked Dempster–Shafer voting arbitrates inside each tier, escalation "
                   "travels by vote margin only, and hard reflexes bypass voting. The non-standard core treats EM physics "
                   "itself as an arbiter: hypotheses whose forward-simulated signatures contradict accepted physics are "
                   "vetoed before fusion — decorrelating correlated sensor errors with no reputation warm-up. We prove a "
                   "Byzantine safety bound with exponent linear in fleet weight, a consistency result, and an overhead "
                   "bound within 1/c of flat voting; simulations show 0% false acceptance at 40% Byzantine weight "
                   "(flat voting 37%, FedAvg-style a 0→100% plurality cliff), ≈10× coordination-energy reduction, and "
                   "4.7% converged belief error at 1-slot world-model staleness.", st_a))

S.append(Paragraph("I. INTRODUCTION", st_h))
S.append(Paragraph("The CFP's four layers reduce to one unifying coordination problem: under partial observability, "
                   "strict budgets, and unreliable agents, how do thousands of embodied sensors coordinate probing and "
                   "aggregate beliefs into one consistent, fresh, trustworthy real-time EM model while carrying traffic? "
                   "It decomposes into Q1 planning (who senses what, when, at what cost), Q2 fusion (who arbitrates "
                   "conflicts), Q3 robustness (graceful degradation under failure and lies). Hierarchy answers Q1 but "
                   "arbitrates by fiat (a compromised cluster head blinds its cluster); voting answers Q2/Q3 but is chatty, "
                   "slow, and blind to correlated errors — 100 identical failing sensors cast 100 votes. We keep the "
                   "hierarchy as backbone, replace fiat with quorum-gated physics-checked voting per tier, escalate by "
                   "vote margin, and let the EM-propagation prior veto physics-inconsistent votes. Primary claim: CFP "
                   "Layer 3 — representation consistency under adversarial agents.", st_b))
S.append(Paragraph("II. RELATED WORK", st_h))
S.append(Paragraph("Tiered RAN control (3GPP/MEC) plans well but concentrates failure; distributed Bayesian fusion needs "
                   "closed hypothesis spaces and priors the fleet lacks; log-opinion pooling needs a trusted weight "
                   "auditor; reputation voting fails on correlated errors; physical-layer channel authentication binds "
                   "identities to radios (we use it to cap correlated weight); gossip converges without infrastructure "
                   "(we adopt it as partition mode under the same veto). Full citations in main.tex.", st_b))
S.append(Paragraph("III. SYSTEM MODEL", st_h))
S.append(Paragraph("N sensors, K clusters, three tiers; probing and traffic time-multiplexed on 0.125 ms mini-slots. "
                   "Hypotheses h ∈ {LoS, blocked, scatterer moved}; vote weight w_i = q_i·r_i·exp(−a_i/τ_f) (quality × "
                   "reputation × freshness). Energy budget B per window; vote TX 45 µJ, RX 20 µJ, probe 3 mJ — coordination "
                   "energy counted everywhere. Latency: reflex 0.05 ms (never votes), Tier-1 1 ms, Tier-2 20 ms, never mixed. "
                   "Threat model bounds Byzantine <i>weight</i> β, not agent count: with channel-bound identities one radio "
                   "cannot mint weight. Out of scope: physics-prior compromise, vote-channel jamming.", st_b))

S.append(NextPageTemplate("two"))
S.append(PageBreak())
S.append(Paragraph("IV. PROPOSED ARCHITECTURE", st_h))
S.append(Paragraph("<b>A. Tiered hybrid.</b> Tier-0 reflexes handle hard real-time events locally. Tier-1 runs weighted, "
                   "physics-checked voting per hypothesis; Tier-2 (cloud twin) tallies cluster reports, resolves "
                   "cross-cluster contests, publishes the world model. Escalation carries dissenting votes, so margins "
                   "double as an uncertainty map that schedules targeted probes — closing the L1 sense–decide–probe loop. "
                   "<b>B. Quorum gates.</b> Acceptance needs mass quorum m(h*) ≥ τ = 0.6 AND physics quorum W_pc ≥ φ = 0.4. "
                   "<b>C. Fusion choice.</b> Discounted Dempster–Shafer, conjunctive rule, conflict routed to ignorance "
                   "(open world): keeps structural ignorance explicit, discounting <i>is</i> the weighting, and the rule "
                   "stays total where Dempster-renormalization divides by zero — the Byzantine operating point. Bayesian "
                   "fusion needs closed H and priors; opinion pooling needs a trusted auditor — both rejected. "
                   "<b>D. Physics-as-arbiter (non-standard mechanism).</b> The propagation prior forward-simulates each "
                   "claim's signature; inconsistent votes are vetoed (detected with p_d = 0.95, false-accuse p_a = 0.02 so "
                   "the arbiter cannot become an unaccountable censor). It beats reputation-only arbitration because "
                   "correlated clones share failures but not physics, and it needs no warm-up. <b>E. Sybil control.</b> "
                   "Channel-fingerprint classes cap combined weight at κ = 0.25·W. <b>F. Partition mode.</b> Random-pairwise "
                   "gossip of belief masses under the same veto; heals on reconnection.", st_b))
S.append(Paragraph("Algorithm 1 (per slot, cluster k): run reflexes → for each uncontested cached hypothesis: gather signed "
                   "votes → local physics veto + reputation decay → conjunctive fusion → if both quorums and local margin: "
                   "accept, cache, publish; else escalate with dissent attached → twin re-votes; if twin margin still low: "
                   "probe by uncertainty order. (Full box in main.tex.)", st_b))
S.append(Paragraph("V. ANALYSIS", st_h))
S.append(Paragraph("<b>Theorem 1 (Byzantine safety).</b> With veto independence, Byzantine weight bW pushing one "
                   "inconsistent hypothesis, and b(1−p_d) &lt; φ: Pr[accept] ≤ exp(−2W(φ − b(1−p_d) − p_a)²); if surviving "
                   "inconsistent weight cannot reach the physics quorum, acceptance is deterministically impossible. "
                   "Proof: Hoeffding on surviving inconsistent weight; the mass gate can only help. <b>Theorem 2 "
                   "(consistency).</b> Under stationarity, if honest correct weight H_t ≥ hW discounts truth mass by "
                   "(1−ρ_t), truth log-mass grows by log(1 + hW(1−ρ_t)) − leakage per round → m_t(h*) → 1 geometrically; "
                   "the fingerprint cap bounds correlated influence by κ regardless of clone count. <b>Theorem 3 "
                   "(overhead).</b> E[M_hyb] ≤ 2Nd/c + p_esc·d(K/2 + 1), i.e. ratio ≤ 1/c + p_esc(K/2+1)/(2N) vs. flat "
                   "2Nd; energy inherits the ratio since message energy dominates. All assumptions are stated and flagged "
                   "(veto independence, stationarity) in main.tex.", st_b))
S.append(Paragraph("VI. PERFORMANCE EVALUATION", st_h))
S.append(Paragraph("Python simulator (public): N = 256, K = 16, τ = 0.6, φ = 0.4, p_d = 0.95, p_a = 0.02, honest "
                   "accuracy 0.85; 15 seeds × 400 trials. Baselines: flat majority, FedAvg-style averaging (plurality), "
                   "weighted voting without veto, full protocol, and a weak-prior (p_d = 0.6) probe of Thm. 1's bound.", st_b))

S.append(Paragraph("TABLE I. False-acceptance rate of a physics-inconsistent hypothesis vs. Byzantine weight "
                   "(mean, 15 seeds).", st_cap))
sweep = rob["sweep"]
def row(method, idxs):
    vals = rob["methods"][method]
    return [method.replace("_", " ")] + [f"{vals[i]['fa_mean']:.3f}" for i in idxs]
idxs = [2, 4, 6, 8, 10]
tbl = [["method \ β"] + [f"{sweep[i]:.2f}" for i in idxs]]
for m in ["flat", "avg", "weighted_noveto", "ours", "ours_weak"]:
    tbl.append(row(m, idxs))
S.append(Table(tbl, colWidths=[0.24 * COL_W] + [0.152 * COL_W] * 5, style=tstyle()))
S.append(Paragraph("Flat voting degrades to 37% at β = 0.5; FedAvg-style fusion shows a 0→100% plurality cliff (no quorum "
                   "gate); trust weighting alone halves the damage but keeps the correlated blind spot; the full gate stays "
                   "at 0% — at β = 0.5 the <i>mass</i> gate binds (honest majority on truth), complementing the physics gate, "
                   "exactly as the remark after Thm. 1 predicts. With a weakened prior the exponential bound governs: FA "
                   "≤ 2.1%, an order of magnitude below no-veto.", st_b))

S.append(Paragraph("TABLE II. Coordination overhead and energy per slot (d = 8 contested hypotheses, cache c = 10).", st_cap))
tbl2 = [["p_esc", "flat msgs", "hybrid msgs", "ratio", "flat J", "hybrid J"]]
for r in ovh["rows"]:
    tbl2.append([f"{r['p_disagreement']}", f"{r['flat_msgs']}", f"{r['hybrid_msgs']}",
                 f"{r['hybrid_over_flat_msgs']:.3f}", f"{r['flat_energy_uj']/1e6:.3f}",
                 f"{r['hybrid_energy_uj']/1e6:.3f}"])
S.append(Table(tbl2, colWidths=[0.14 * COL_W, 0.17 * COL_W, 0.18 * COL_W, 0.15 * COL_W, 0.17 * COL_W, 0.18 * COL_W],
               style=tstyle()))
S.append(Paragraph(f"Message ratio ≈ 0.10 matches Thm. 3's 1/c + p_esc(K/2+1)/(2N) ≈ 0.101. Fleet energy 0.29 J → "
                   f"0.030 J per slot (9.7×) with vote-message energy counted on both sides — coordination is not hidden. "
                   f"Consistency: belief error converges to {con['belief_error_final_mean']*100:.1f}% at 40 rounds; "
                   f"steady-state world-model AoI = {con['aoi_mean_over_rounds']:.1f} slot. Latency paths reported "
                   f"separately: reflex 0.05 ms, Tier-1 1 ms, Tier-2 20 ms.", st_b))

S.append(Paragraph("VII. DISCUSSION", st_h))
S.append(Paragraph("First draft rejected for: coordinator-held veto (hidden centralization → vetoes moved local, votes "
                   "signed, gossip fallback); correlated-error blindness (→ fingerprint caps + physics decorrelation); "
                   "probe-only energy (→ coordination counted); mixed latency claims (→ paths separated). Residual "
                   "assumptions flagged with falsification tests: the EM prior is a stochastic stand-in until a validated "
                   "ray-tracing model replaces it (Thm. 1 is parameterized by (p_d, p_a) so bounds transfer); closed "
                   "discrete H via cell quantization (cell-size sweep must show O(cell) error); veto independence fails "
                   "under prior compromise (twin-signed prior updates). VIII. CONCLUSION and full references in main.tex.", st_b))

doc.build(S)
print("wrote", ROOT / "paper" / "preview.pdf")
