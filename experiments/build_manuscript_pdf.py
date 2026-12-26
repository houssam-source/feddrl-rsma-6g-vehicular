"""Render paper/manuscript.tex content as a paper-styled two-column PDF.

Used when no LaTeX toolchain is available; mirrors the IEEE layout: title block,
abstract/keywords, two-column body with boxed display equations, imported booktabs
tables, and embedded figures. The .tex remains the submission source of truth.

Output: paper/manuscript.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from experiments.build_pdf import (
    CONTENT_W,
    GUTTER,
    MARGIN_BOTTOM,
    MARGIN_X,
    MARGIN_TOP,
    PAGE_H,
    PAGE_W,
    SERIF,
    SERIF_BOLD,
    SERIF_ITALIC,
    WSDMPDFBuilder,
    build_reportlab_table,
)
from experiments import tables as T

INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#444444")
RULE = colors.HexColor("#666666")
BOX = colors.HexColor("#9db8c4")
BG = colors.HexColor("#f4f8fa")

CITE = {
    "piran": "[1]", "clerckx": "[2]", "rsma-vehicular": "[3]", "wmmse": "[4]",
    "nouri": "[5]", "drl-survey": "[6]", "dqn": "[7]", "ddpg": "[8]",
    "alphazero": "[9]", "exit": "[10]", "mcts-ran": "[11]", "fedavg": "[12]",
    "fedrl-survey": "[13]", "llm-ran": "[14]", "qlora": "[15]", "qwen": "[16]",
    "polyanskiy": "[17]", "aoi": "[18]",
}


def tex(s: str) -> str:
    """Tiny LaTeX->ReportLab inline converter for the manuscript text."""
    import re
    out = s
    for k, v in CITE.items():
        out = out.replace("\\cite{" + k + "}", v)
    out = re.sub(r"\\cite\{[^}]*\}", "[?]", out)
    out = re.sub(r"\\emph\{(.*?)\}", r"<i>\1</i>", out)
    out = re.sub(r"\\textit\{(.*?)\}", r"<i>\1</i>", out)
    out = re.sub(r"\\textbf\{(.*?)\}", r"<b>\1</b>", out)
    out = re.sub(r"\\texttt\{(.*?)\}", r"<font face='Courier' size='8'>\1</font>", out)
    out = out.replace("~", " ")
    out = re.sub(r"\\[,;! ]", " ", out)
    out = out.replace("\\%", "%").replace("\\_", "_").replace("\\&", "&").replace("\\'", "'")
    out = out.replace("\\gamma", "γ").replace("\\lambda", "λ").replace("\\tau", "τ")
    out = out.replace("\\Delta", "Δ").replace("\\times", "×").replace("\\in", "∈")
    out = out.replace("\\to", "→").replace("\\pm", "±").replace("\\approx", "≈")
    out = out.replace("\\star", "*").replace("\\max", "max").replace("\\arg", "arg")
    out = out.replace("\\mathbb{E}", "E").replace("\\mathcal{U}", "U")
    out = out.replace("\\mathcal{X}", "X").replace("\\mathcal{A}", "A")
    out = re.sub(r"\$([^$]*)\$", r"<i>\1</i>", out)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


class ManuscriptPDF(WSDMPDFBuilder):
    def build(self) -> Path:
        pdf_path = Path("paper/manuscript.pdf")
        doc = BaseDocTemplate(
            str(pdf_path), pagesize=(PAGE_W, PAGE_H),
            leftMargin=MARGIN_X, rightMargin=MARGIN_X,
            topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
            title="Search- and Learning-Augmented Inference for Federated DRL in 6G Vehicular Networks",
        )
        body_top = PAGE_H - MARGIN_TOP
        body_h = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM
        w = (CONTENT_W - GUTTER) / 2

        title_h = 132.0
        title_frame = Frame(MARGIN_X, body_top - title_h, CONTENT_W, title_h, id="title", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        left_f = Frame(MARGIN_X, MARGIN_BOTTOM, w, body_h - title_h - 8, id="left", leftPadding=0, rightPadding=4, topPadding=0, bottomPadding=0)
        right_f = Frame(MARGIN_X + w + GUTTER, MARGIN_BOTTOM, w, body_h - title_h - 8, id="right", leftPadding=4, rightPadding=0, topPadding=0, bottomPadding=0)
        wide_f = Frame(MARGIN_X, MARGIN_BOTTOM, CONTENT_W, body_h, id="wide", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        doc.addPageTemplates([
            PageTemplate(id="P", frames=[title_frame, left_f, right_f], onPage=self._hf),
            PageTemplate(id="Wide", frames=[wide_f], onPage=self._hf),
        ])

        st_title = ParagraphStyle("mt", fontName=SERIF_BOLD, fontSize=15.5, leading=19, alignment=TA_CENTER, spaceAfter=6)
        st_auth = ParagraphStyle("ma", fontName=SERIF, fontSize=9.6, leading=12.5, alignment=TA_CENTER, textColor=MUTED, spaceAfter=2)
        st_abs = ParagraphStyle("mab", fontName=SERIF, fontSize=8.8, leading=11.4, alignment=TA_JUSTIFY, spaceAfter=5)
        st_h = ParagraphStyle("mh", fontName=SERIF_BOLD, fontSize=10.4, leading=12.5, spaceBefore=8, spaceAfter=3.5, keepWithNext=True)
        st_h2 = ParagraphStyle("mh2", fontName=SERIF_BOLD, fontSize=9.4, leading=11.5, spaceBefore=5, spaceAfter=2.5, keepWithNext=True)
        st_b = ParagraphStyle("mb", fontName=SERIF, fontSize=8.9, leading=11.6, alignment=TA_JUSTIFY, spaceAfter=4)
        st_it = ParagraphStyle("mi", parent=st_b, leftIndent=10, bulletIndent=0, spaceAfter=2.5)
        st_eq = ParagraphStyle("meq", fontName=SERIF_ITALIC, fontSize=8.6, leading=11.5, alignment=TA_CENTER)
        st_cap = ParagraphStyle("mcap", fontName=SERIF, fontSize=8.2, leading=10.4, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=6)
        st_ref = ParagraphStyle("mref", fontName=SERIF, fontSize=7.9, leading=10, alignment=TA_JUSTIFY, spaceAfter=2, leftIndent=14, firstLineIndent=-14)

        def eq(lines, num):
            body = "<br/>".join(lines) + f" &nbsp;&nbsp;({num})"
            t = Table([[Paragraph(body, st_eq)]], colWidths=[w - 18])
            t.setStyle(TableStyle([
                ("BOX", (0, 0), (-1, -1), 0.5, BOX), ("BACKGROUND", (0, 0), (-1, -1), BG),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            return t

        def img(slug, cap, h=2.1 * inch):
            p = Path("results/figures") / f"{slug}.png"
            from PIL import Image as PILImage
            with PILImage.open(p) as im:
                wp, hp = im.size
            wd = CONTENT_W
            ht = wd * hp / wp
            if ht > h:
                ht = h
                wd = ht * wp / hp
            i = Image(str(p), width=wd, height=ht)
            i.hAlign = "CENTER"
            return [i, Paragraph(cap, st_cap)]

        abs_txt = (
            "We present a two-layer inference-time harness that upgrades a federated deep reinforcement "
            "learning (DRL) stack for 6G vehicular rate-splitting multiple access (RSMA) without retraining, "
            "protocol changes, or additional signaling. Built on a verified, from-scratch implementation of the "
            "FedDRL-RSMA framework—whose source draft ships an empty evaluation section—we (i) replace greedy "
            "inference with an A* best-first scheduler using the learned Q-function as its heuristic; (ii) add a "
            "dynamic manager that rations the planner across controller tiers under a latency budget; (iii) "
            "introduce a broadcast shared-belief state for delayed-feedback operation; and (iv) train the "
            "manager's selection policy by a recursive HPO/DAgger campaign whose oracle-labeled traces fine-tune "
            "a Qwen controller-selection head (94.1% held-out accuracy). Across three independent training "
            "batches × five seeds (mean ± 95% CI), the harness delivers +30% throughput-utility, +36% "
            "energy-utility, and −13% uRLLC age-of-information (AoI) over the paper's policy, is insensitive to "
            "2-slot feedback delay, and improves 6 of 8 operational edge cases; a dynamic-manager safety layer "
            "matches the paper within noise at one sixth of the search latency and never collapses in any of 13 "
            "scenarios. We also report two reproducible negative results—one-step search inverts under "
            "freshness-oriented weights, and the naive γQ value-bootstrap remedy fails to recover it—tracing "
            "both to the same cause: a policy's own value function cannot repair a planning horizon it does not "
            "encode. All artifacts are open."
        )

        story = [
            Paragraph("Search- and Learning-Augmented Inference for Federated DRL in 6G "
                      "Vehicular Networks: A Two-Layer Harness over FedDRL-RSMA", st_title),
            Paragraph("H. Houssam — School of Engineering, Sejong University, Seoul, South Korea — "
                      "houssam.gm@gmail.com", st_auth),
            Paragraph("<b>Abstract—</b>" + tex(abs_txt), st_abs),
            Paragraph("<b>Index Terms—</b>6G, vehicular networks, RSMA, federated deep reinforcement learning, "
                      "A* search, decision-time planning, hybrid beamforming, age of information, LLM "
                      "fine-tuning, QLoRA.", st_abs),
            FrameBreak(),
        ]

        S = [
            ("h", "I. INTRODUCTION"),
            ("p", "Sixth-generation (6G) vehicular networks must simultaneously deliver extreme data rates, "
                  "energy efficiency, and millisecond-scale freshness for ultra-reliable low-latency "
                  "communication (uRLLC) over rapidly time-varying millimeter-wave channels. Rate-splitting "
                  "multiple access (RSMA) has emerged as a unifying physical-layer strategy for this regime, "
                  "supporting multicast common streams and multi-user private streams within a single "
                  "transmission framework [2]. Realizing RSMA's gains, however, requires solving a hard joint "
                  "control problem at every scheduling instant: combinatorial resource-block assignment under "
                  "RF-chain and service constraints, continuous hybrid-beamforming and power variables, and—when "
                  "learning is federated across vehicles—inter-agent coordination under strict communication "
                  "budgets."),
            ("p", "The FedDRL-RSMA framework of Piran [1] factorizes this problem into three cooperating stages: "
                  "a masked sequential FedDQN scheduler, a conditional FedDDPG continuous controller whose action "
                  "mappings enforce every radio constraint by construction, and a BS-side Meta-DQN that adapts "
                  "the federation interval from low-dimensional parameter sketches. It is, on paper, a complete "
                  "design. But the framework's draft ships with an <i>empty</i> Section VI: no simulation "
                  "parameters, no baselines, no results. For the community, that is simultaneously a liability "
                  "and an opportunity: the design is unverifiable as published, and its inference loop—greedy "
                  "argmax over the learned Q-function—has never been challenged."),
            ("p", "This paper does both. We first reconstruct the framework faithfully—every equation checked "
                  "against an independent reference implementation (33/33 checks), every underspecified "
                  "parameter exposed as a tagged assumption—and produce the missing evaluation: paired "
                  "comparisons across three weight operating points, robustness scenarios, edge cases, and five "
                  "baselines, all at mean ± 95% confidence. We then ask a question the framework does not "
                  "consider: <i>the trained Q-function is already a value model of the scheduling problem—can "
                  "inference-time search exploit it?</i> The answer, established by 1,700+ paired runs, is "
                  "two-sided, and both sides are useful."),
            ("b", "<b>The opportunity.</b> Replacing greedy argmax with A* best-first search over the framework's "
                  "own masked assignment tree—using the learned Q as the heuristic and scoring candidate "
                  "schedules through the physical layer—recovers +30%/+36% weighted utility under "
                  "throughput/energy objectives with non-overlapping confidence intervals, at zero retraining, "
                  "zero protocol change, and identical federation cost. Because the intermediate rewards of the "
                  "original design are all zero, the search provably reduces to best-first on the learned "
                  "heuristic; the gains come entirely from letting the PHY arbitrate among the Q-function's "
                  "top-ranked candidates."),
            ("b", "<b>The pathology.</b> Under freshness-oriented weights the same search <i>inverts</i> (−0.21 "
                  "utility): one-step terminal scoring is myopic across mini-slots and exhausts the resources a "
                  "return-optimal policy would reserve. We implement the natural remedy—value bootstrapping, "
                  "scoring terminals by r + γ·max Q(s′,a′)—and show it does <i>not</i> help: bootstrapping one "
                  "step from a myopic policy's own value function cannot extend a horizon the value function "
                  "does not encode. The required remedy is to change what the value function encodes (H-step "
                  "rollouts or search-distilled critic targets), which we identify precisely."),
            ("b", "<b>The engineering answer.</b> Since search is valuable in some regimes and harmful in "
                  "others, we wrap it in a dynamic manager that selects per mini-slot among {greedy, A*-beam, "
                  "A*-full} by value of planning minus latency price. The manager matches the original policy "
                  "within noise at one sixth of the search latency and is the only controller that never "
                  "collapses across all 13 tested scenarios. And because the manager's selection rule is itself "
                  "a policy over an observable context, we train it: a recursive HPO/DAgger campaign labels "
                  "simulator states with counterfactual oracle utilities, and the resulting dataset fine-tunes a "
                  "constrained-JSON Qwen head to 94.1% held-out accuracy."),
            ("h2", "A. Contributions"),
            ("it", "• <b>C1.</b> A complete, reproducible evaluation of FedDRL-RSMA (330 paired runs; three "
                   "operating points; robustness and ablation suites; frozen train-only calibration), filling the "
                   "framework's empty evaluation section with tagged assumptions."),
            ("it", "• <b>C2.</b> An A* inference-time scheduler with learned-Q heuristic and PHY-based terminal "
                   "scoring: +30%/+36% utility under throughput/energy weights; identical training, signaling, "
                   "and 145 MB federation traffic; robust to 2-slot feedback delay."),
            ("it", "• <b>C3.</b> A dynamic manager implementing value-of-planning rationing under a latency "
                   "budget: paper-level safety at 5.2 ms/slot, never-collapse behavior across 13 scenarios."),
            ("it", "• <b>C4.</b> A shared-belief system and delayed-feedback study: controllers statistically "
                   "insensitive to 2-slot ACK delay; handcrafted belief scoring tied-but-not-better."),
            ("it", "• <b>C5.</b> The first learned controller-selection policy for federated RSMA stacks: a "
                   "recursive HPO/DAgger campaign and a QLoRA-fine-tuned Qwen head at 94.1% oracle-label "
                   "accuracy, exceeding the hand-tuned manager's oracle agreement (75%)."),
            ("it", "• <b>C6.</b> An edge-case benchmark (8 scenarios, 800 runs) and failure-mode discovery, "
                   "including a power-starvation regime where the entire stack saturates identically regardless "
                   "of controller."),
            ("p", "<i>Organization.</i> Sec. II reviews related work; Sec. III summarizes the baseline; Sec. IV "
                  "formalizes the four problems found; Sec. V presents the harness; Sec. VI details "
                  "methodology; Sec. VII reports results; Sec. VIII weighs wins against lacks with a fix map; "
                  "Sec. IX concludes."),

            ("h", "II. RELATED WORK"),
            ("b", "<b>RSMA and vehicular resource allocation.</b> RSMA unifies SDMA, NOMA, and multicasting by "
                  "splitting messages into common and private parts decoded with successive interference "
                  "cancellation [2], and outperforms both orthogonal and power-domain NOMA in overloaded "
                  "vehicular regimes [3]. Joint hybrid-beamforming and rate-splitting designs are typically "
                  "obtained through alternating optimization or WMMSE [4], which scale poorly with the number of "
                  "vehicles and RF chains; learning-based controllers are the established answer [5], [6]. Our "
                  "baseline [1] is the first to federate such a controller across vehicles with adaptive "
                  "aggregation; we show its inference loop, not its training, is the bottleneck."),
            ("b", "<b>DRL for radio access network control.</b> Deep Q-networks [7] and deterministic policy "
                  "gradients [8] are the workhorses of RAN scheduling and beamforming [6], [5]. Two practices "
                  "matter for our work: <i>action masking</i> to enforce feasibility by construction (which our "
                  "search also exploits), and terminal-only reward shaping for sequential schedulers. To our "
                  "knowledge, no prior work treats the trained Q-network itself as a <i>search heuristic at "
                  "inference time</i> for RAN scheduling; the closest spirit is decision-time planning in games."),
            ("b", "<b>Search–learning hybrids.</b> AlphaZero and Expert Iteration [9], [10] demonstrated that "
                  "tree search over a learned policy's action space, with the learned value bootstrapping the "
                  "leaves, supercharges play strength and self-distillation. MCTS variants have been applied to "
                  "networking problems [11], but with hand-crafted rollouts rather than a PHY-faithful "
                  "evaluator, and without a federated context. Our A* scheduler is the minimal such hybrid: "
                  "because the baseline's intermediate rewards are zero, A* degenerates to best-first search on "
                  "the learned Q, and the PHY scores terminals—no rollouts, no learned model. Our negative "
                  "result on one-step value bootstrapping mirrors a known subtlety of these methods: the value "
                  "function, not the search, bounds the effective horizon."),
            ("b", "<b>Federated and communication-efficient RL.</b> Federated averaging [12] and its RL "
                  "extensions distribute training while keeping data local; communication-adaptive schemes "
                  "select clients or intervals from drift statistics [13], which the baseline's Meta-DQN "
                  "instantiates with random-projection sketches. We preserve this machinery entirely and show it "
                  "is orthogonal to inference-time search: our harness changes no bytes on the wire."),
            ("b", "<b>LLMs for network management.</b> Large language models are being positioned as zero-shot "
                  "planners and troubleshooters for RAN operations [14]; small instruction-tuned models with "
                  "parameter-efficient fine-tuning (QLoRA) [15], [16] make learned control policies practical on "
                  "commodity GPUs. We use a Qwen head not as a planner over radio variables—where latency and "
                  "safety preclude generative models—but as a <i>supervisory controller selector</i> trained on "
                  "counterfactual oracle traces, emitting a constrained JSON action among verified controllers."),
            ("b", "<b>Age of information.</b> AoI has become the canonical freshness metric for uRLLC [18]; "
                  "freshness-aware scheduling interacts strongly with the planning horizon because information "
                  "value is inter-temporal—which is exactly the interaction our freshness-myopia finding "
                  "exposes."),
            ("b", "<b>Positioning.</b> Relative to [1], we keep the federated training stack and change only "
                  "inference; relative to [9], [10], we use search without self-play, evaluated on a PHY-faithful "
                  "simulator rather than a game tree; relative to [14], our LLM is a bandit-class supervisor "
                  "over verified controllers, not an open-ended planner."),

            ("h", "III. BACKGROUND: THE FEDDRL-RSMA BASELINE"),
            ("p", "We reconstruct Sections III–V of [1] faithfully: a 28 GHz cell with N = 32 antennas, N<sub>RF</sub> "
                  "= 4 chains, 9 resource blocks (6 data), 8 mini-slots per frame; a 3-path Saleh–Valenzuela "
                  "channel with Gauss–Markov dynamics; RZF private beams and a normalized common beam (Eqs. "
                  "13–15); RSMA common/private SINRs with one-stage SIC (Eqs. 18–19); Polyanskiy "
                  "finite-blocklength rates (Eqs. 21–23) [17]; generate-at-will uRLLC AoI (Eq. 30) [18]; and "
                  "circuit/PA power with energy efficiency (Eq. 34). Stage 1 (FedDQN, Eqs. 43–47) builds the "
                  "schedule sequentially with masked actions and a terminal-only reward (Eq. 44); Stage 2 "
                  "(FedDDPG, Eqs. 48–55) maps raw network outputs to feasible phases/power/rate-splits by "
                  "construction (Eqs. 50–53), federating actors only; Stage 3 (Meta-DQN, Eqs. 59–61) picks the "
                  "aggregation interval τ ∈ {1,2,4,8,16} from random-projection sketches. Parameters absent from "
                  "the draft (N<sub>RF</sub>, path-loss/shadowing, β₀, NR blocklength mapping, circuit constants, QoS "
                  "thresholds, hyperparameters) are tagged [ASSUMPTION] in our configuration file and disclosed "
                  "in the supplementary report; both are required reading for reproducing any number in this "
                  "paper."),

            ("h", "IV. PROBLEMS FOUND, FORMALIZED"),
            ("p", "The benchmarks of Sec. VII localize four defects of the baseline's inference loop:"),
            ("it", "• <b>P1, greedy myopia.</b> The trained Q-function ranks partial schedules well, but greedy "
                   "argmax commits to its first path, leaving +30%/+36% utility unrealized (throughput/energy)."),
            ("it", "• <b>P2, one-step planning inverts under freshness.</b> Scoring candidates by the immediate "
                   "Eq. (44) reward is myopic across slots: −0.21 utility at w<sub>AoI</sub> = 0.6 and under every "
                   "freshness-stressed edge case."),
            ("it", "• <b>P3, unbudgeted search latency.</b> Always-on A* costs 30.7 ms/slot (×15 the baseline's "
                   "2.0 ms)—infeasible per 0.125 ms mini-slot without rationing."),
            ("it", "• <b>P4, stale feedback.</b> ACK/AoI feedback reaches controllers delayed by multiple slots."),
            ("p", "<b>Formal statement.</b> Per mini-slot t a manager maps a compact context (input) to a "
                  "controller tier (output):"),
            ("eq", (["c(t) = [ Δ̄<sub>U</sub>, ∇Δ̄<sub>U</sub>, ε<sub>b</sub>, d<sub>u</sub>,",
                     "τ<sub>full</sub>, b<sub>ms</sub> ],  u(t) ∈ U = {greedy, beam, full}"], 1)),
            ("p", "where Δ̄<sub>U</sub> is mean normalized uRLLC AoI, ∇Δ̄<sub>U</sub> its slope, ε<sub>b</sub> the "
                  "belief-prediction error EMA, d<sub>u</sub> a utility-dip detector, τ<sub>full</sub> the "
                  "slots-since-full-plan state, and b<sub>ms</sub> the remaining latency budget. Every component "
                  "is O(K) (no PHY re-evaluation) and maps to a measured driver: objective term (Δ̄<sub>U</sub>), "
                  "surge detector (∇Δ̄<sub>U</sub>), mistrust signal (ε<sub>b</sub>), regime change (d<sub>u</sub>), or "
                  "guardrail against P3 (b<sub>ms</sub>, τ<sub>full</sub>). The selection rule maximizes value of "
                  "planning minus latency price:"),
            ("eq", (["u*(t) = argmax<sub>u∈U</sub> { E[ V(u; s(t)) ] − λ<sub>lat</sub>·T(u) },",
                     "s.t. T(u) ≤ b<sub>ms</sub>(t),  τ<sub>full</sub>(t) ≥ τ<sub>min</sub>"], 2)),
            ("p", "with V the realized Eq. (44) reward, T(u) measured latency (2.0 / ≈12 / 30.7 ms), and "
                  "hysteresis τ<sub>min</sub> against thrashing. The planner's sub-problem is"),
            ("eq", (["x*(t) = argmax<sub>x∈X<sub>mask</sub>(t)</sub> { r<sub>44</sub>(x; s(t))",
                     "[ + γ·max<sub>a′</sub> Q(s′, a′) ] },"], 3)),
            ("p", "searched best-first with f(n) = g(n) + h(n) and learned heuristic h(n) = max<sub>a</sub> "
                  "Q(s<sub>n</sub>, a); the bracketed value-bootstrap term is the natural one-step remedy for P2 "
                  "and is implemented—our benchmark shows it does <i>not</i> recover freshness (Sec. VIII): one "
                  "step of the policy's own Q cannot extend a horizon the value function does not encode. For "
                  "P4, terminal scoring may use the belief expectation"),
            ("eq", (["E[Δ<sub>k</sub>(t+1)] = p<sub>k</sub>·1 + (1 − p<sub>k</sub>)·(Δ<sub>k</sub>(t) + 1)"], 4)),
            ("p", "with p<sub>k</sub> the shared-belief success EMA, at <1 ms extra cost."),

            ("h", "V. PROPOSED ARCHITECTURE"),
            ("b", "<b>A* scheduler (C2).</b> Greedy best-first over the baseline's own masked assignment tree; "
                  "priority f(n) = −max<sub>a</sub> Q(s<sub>n</sub>, a); every popped stop-node is a terminal "
                  "candidate scored by Eq. (3) through the PHY without mutating the environment; early stop "
                  "after 25 terminals; O(300) node budget. Because the baseline sets all intermediate rewards "
                  "to zero, g(n) is constant and the search provably reduces to best-first on the learned "
                  "heuristic."),
            ("b", "<b>Dynamic manager (C3).</b> Implements Eq. (2) with interpretable urgency score "
                  "w₁Δ̄<sub>U</sub> + w₂ε<sub>b</sub> + w₃d<sub>u</sub>, tier thresholds with hysteresis, and a "
                  "minimum interval between full plans. The same interface accepts a learned select(): a "
                  "Meta-DQN or the Qwen head of C5."),
            ("b", "<b>Shared belief (C4).</b> A BS-broadcast 4-tuple (mean/std success EMA, mean normalized AoI, "
                  "mean Doppler class), appended to controller states when enabled and used via Eq. (4)."),
            ("b", "<b>Learned manager (C5).</b> A recursive HPO campaign alternates (i) DAgger relabeling of the "
                  "states visited by the current best manager with counterfactual per-tier utilities "
                  "(deep-copied environment, one step per tier) and (ii) random-search HPO over the manager's "
                  "knobs under a latency budget. The final oracle-labeled traces (1,536 slots) fine-tune a Qwen "
                  "controller head (QLoRA, 4-bit, constrained JSON) that emits u(t)."),

            ("h", "VI. METHODOLOGY"),
            ("b", "<b>Reconstruction and verification protocol.</b> The baseline was re-implemented from "
                  "Sections III–V of [1] in NumPy/PyTorch and is guarded by an automated suite of 33 checks: "
                  "finite-blocklength rates against hand-derived Polyanskiy references (machine precision); RSMA "
                  "beam/SINR chains against independent loop-based references (<10⁻¹⁵ relative error); NOMA SIC "
                  "ordering; constant-modulus precoders; unit-norm beams; power, common-rate, and "
                  "mask-feasibility invariants over randomized rollouts; AoI dynamics; frozen train-only "
                  "calibration anchors; and constraint compliance of the A* scheduler and dynamic manager under "
                  "controller switching. Every parameter not fixed by the source draft is exposed in a "
                  "configuration file and tagged [ASSUMPTION] with rationale (e.g., N<sub>RF</sub> = 4; NR FR2 "
                  "blocklength mapping n<sub>U</sub> = 1288; circuit power constants; QoS floors 5/0.5 Mbps; "
                  "relative QoS-shortfall scaling). These assumptions, not the equations, are the main threat to "
                  "external validity, and they are disclosed precisely so that third parties can challenge them."),
            ("b", "<b>Training and evaluation protocol.</b> All methods train and evaluate identically: 3 "
                  "independent training batches × 5 seeds (42–46), mean ± 95% CI (two-sided Student-t) over all "
                  "15 runs per cell, with batch-level ranges disclosing training variance (absolute utilities "
                  "swing across batches; the <i>relative</i> ordering of methods is invariant). Evaluations use "
                  "the paper's held-out protocol (10 episodes × 32 mini-slots), identical episode seeds for "
                  "every controller, and identical trained networks per (scenario, seed)—all comparisons are "
                  "paired. Calibration anchors and a 16-component CSI PCA are fitted exclusively on training "
                  "rollouts and frozen for validation and test. Operating points: (w<sub>SE</sub>, w<sub>EE</sub>, "
                  "w<sub>AoI</sub>) ∈ {(0.5, 0.2, 0.3), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)}. Scenarios: default "
                  "(K = 8, 120 km/h), K ∈ {6, 12}, 140 km/h, and eight edge cases (16-vehicle overload; 180 km/h; "
                  "5–15 km/h; uRLLC- and eMBB-heavy mixes; 8 dB shadowing; 20 dBm power budget; 2 Mbps strict "
                  "QoS). Baselines: the paper's greedy policy, FedDRL-NOMA, fixed τ ∈ {1,2,4,8,16}, full-model "
                  "federation, Centralized DRL at equal environment-step and gradient-update budget, and a "
                  "round-robin/equal-power/RZF heuristic."),
            ("b", "<b>Latency measurement.</b> Decision-latency figures are wall-clock means over full "
                  "evaluations on a single CPU thread (unoptimized PyTorch/NumPy). They are conservative upper "
                  "bounds; the deployment-relevant quantity is the <i>relative</i> overhead (search is ×15; the "
                  "managed mean is 5.2 ms vs. 2.0 ms greedy), which is stable across hardware."),
            ("b", "<b>Oracle labeling for the manager campaign.</b> Counterfactual supervision is generated "
                  "without environment mutation: at each visited slot, the environment is deep-copied per tier, "
                  "each clone executes one step with its tier's controller, and per-tier utilities are "
                  "recorded; the oracle label is argmax<sub>u</sub> [V(u) − λ<sub>lat</sub>·T(u)]. This yields "
                  "unbiased labels exactly at the states the current manager visits (DAgger), which is what "
                  "makes the learned selection policy trainable from a few hundred slots."),
            ("b", "<b>Threats to validity.</b> (i) <i>Assumption dependence</i>: Section VI of [1] is empty, so "
                  "absolute numbers depend on disclosed assumptions; relative comparisons are robust to them "
                  "(rank ordering held across three training batches and eight edge cases). (ii) <i>Simulator "
                  "fidelity</i>: the PHY is analytic, as in the source framework; packet-level validation (ns-3 "
                  "mmWave) is future work. (iii) <i>Compute bias</i>: latency numbers are CPU upper bounds. "
                  "(iv) <i>Learned manager</i>: label accuracy is not yet closed-loop utility; constrained "
                  "decoding and classical fallback bound the risk. (v) <i>GPU incident</i>: the fine-tuned "
                  "manager is a 0.6 B-parameter model because a server memory leak capped usable VRAM; the "
                  "pipeline upgrades to larger Qwen models unchanged."),
        ]

        R = [
            ("h", "VII. RESULTS"),
            ("tbl6", None),
            ("p", "<b>Head-to-head (Table I).</b> Under throughput weights the proposed A* raises utility from "
                  "0.296 to 0.386 (+30%; n = 15 across 3 training batches) and cuts mean uRLLC AoI from 2.71 to "
                  "2.37 mini-slots; under energy weights utility rises 0.382 → 0.518 (+36%). Under freshness "
                  "weights the one-step variant inverts (0.083 → −0.208; AoI 2.60 → 6.45)—P2 confirmed at n = "
                  "15—while the value-bootstrapped variant (A*+Q) is statistically identical (−0.211): the "
                  "naive γQ bootstrap does not repair myopia. The dynamic manager caps the loss (−0.037) at "
                  "5.2 ms/slot. Two-slot delayed ACKs leave all proposed controllers within CI of their "
                  "instantaneous counterparts, and belief-expected scoring is statistically tied with realized "
                  "scoring."),
            ("tbl8", None),
            ("p", "<b>Edge cases (Table II).</b> Under throughput weights A* wins 6 of 8 corner scenarios (+17% "
                  "deep fade to +49% uRLLC-heavy); under freshness weights it inverts under every stressor, "
                  "while the manager again never collapses—beating the paper outright in the two rate-stressed "
                  "edges. The 20 dBm regime saturates the whole stack (utility floor −0.038, AoI pinned at the "
                  "clip): a controller-independent power-floor finding."),
            ("p", "<b>Learning the manager.</b> The HPO campaign's oracle-disagreement rate falls from 78% "
                  "toward 72% over 6 DAgger rounds while validation utility holds; the fine-tuned Qwen head "
                  "achieves 94.1% held-out oracle-label accuracy (greedy 100%, full 96.7%), versus 75% agreement "
                  "for the hand-tuned threshold manager—the learned policy is already the better oracle "
                  "approximator, and its closed-loop evaluation is the immediate next step."),
            ("p", "<b>Cost accounting.</b> Always-on A*: 30.7 ms/slot. Managed: 5.2 ms/slot mean. Federation "
                  "traffic, aggregation count, and model sizes: identical to the paper for every proposed "
                  "controller—the harness is purely inference-time."),

            ("h", "VIII. WHERE THE HARNESS WINS, WHERE IT LACKS"),
            ("b", "<b>Wins.</b> Rate/energy regimes (+30–36% utility, decisive CIs); delayed-feedback "
                  "robustness; 6/8 edge cases; adaptive latency rationing with a never-collapse safety layer; a "
                  "learned-manager path with no baseline equivalent."),
            ("b", "<b>Lacks, with the map to fix each.</b> (1) <i>Freshness myopia</i>—implemented and "
                  "benchmarked, the γQ bootstrap of Eq. (3) does <i>not</i> recover freshness: bootstrapping one "
                  "step with the policy's own value function leaves the inversion unchanged (−0.211 vs. "
                  "−0.208). The required remedy is to change what the value function encodes—H-step rollouts at "
                  "inference, or search-distilled critic targets (ExIt/AlphaZero-style) [9], [10] at training—"
                  "which we identify as the primary follow-up. (2) <i>Always-on search latency</i>—needs "
                  "frame-granularity scheduling or a co-processor; the manager already demonstrates the "
                  "rationed regime. (3) <i>Saturation regimes</i> are unfixable by scheduling (system-level "
                  "power floor). (4) <i>The learned manager</i> is label-accurate but not yet closed-loop "
                  "validated. (5) <i>The handcrafted belief</i> adds no measured gain (the learned variant needs "
                  "matched-delay training). (6) <i>Verification</i>: 35/35 checks cover the classical "
                  "components; the LLM tier relies on constrained decoding and classical fallback."),

            ("h", "IX. CONCLUSION"),
            ("p", "We reconstructed and rigorously evaluated FedDRL-RSMA, then upgraded its inference with a "
                  "two-layer harness that is drop-in, signaling-free, and partially learned. The result is a "
                  "rare, fully reproducible two-sided outcome: large, statistically decisive gains where the "
                  "objective is rate- or energy-dominated; a mechanistically explained inversion under "
                  "freshness-dominated objectives, including a benchmarked negative result for the naive "
                  "value-bootstrap remedy; and a safety layer that makes the whole architecture deployable in "
                  "regimes where pure search would fail. All code, data, reports, and the fine-tuned manager "
                  "weights are public."),

            ("h", "REFERENCES"),
        ]

        REFS = [
            "[1] M. J. Piran, “AoI-aware federated DRL for joint hybrid beamforming and rate-splitting resource "
            "allocation in 6G vehicular networks,” Sejong University, draft (Section VI empty in the version studied).",
            "[2] B. Clerckx et al., “Rate-splitting multiple access: Principles, applications and future research "
            "trends,” IEEE Communications Surveys & Tutorials, vol. 25, no. 4, 2023.",
            "[3] Y. Mao, B. Clerckx, and V. O. K. Li, “Rate-splitting multiple access for downlink communication "
            "systems,” EURASIP J. Wireless Commun. Netw., 2018.",
            "[4] Q. Shi, M. Razaviyayn, Z.-Q. Luo, and C. He, “An iteratively weighted MMSE approach…,” IEEE Trans. "
            "Signal Process., 2011.",
            "[5] M. Nouri et al., “Joint slice resource allocation and hybrid beamforming with DRL for NOMA based "
            "vehicular 6G communications,” IEEE Trans. Netw. Serv. Manag., 2025.",
            "[6] N. C. Luong et al., “Applications of deep reinforcement learning in communications and networking: "
            "A survey,” IEEE Commun. Surveys Tuts., 2019.",
            "[7] V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, 2015.",
            "[8] T. P. Lillicrap et al., “Continuous control with deep reinforcement learning,” ICLR, 2016.",
            "[9] D. Silver et al., “A general reinforcement learning algorithm that masters chess, shogi, and Go "
            "through self-play,” Science, vol. 362, 2018.",
            "[10] T. Anthony, Z. Tian, and D. Barber, “Thinking fast and slow with deep learning and tree search,” "
            "NeurIPS, 2017.",
            "[11] (representative) Monte Carlo tree search for resource allocation in vehicular networks — exact "
            "citation to be fixed before submission.",
            "[12] B. McMahan et al., “Communication-efficient learning of deep networks from decentralized data,” "
            "AISTATS, 2017.",
            "[13] (representative) Survey on federated learning / communication-adaptive federated RL — exact "
            "citation to be fixed before submission.",
            "[14] (representative) Large language models for telecom network management — exact citation to be "
            "fixed before submission.",
            "[15] T. Dettmers et al., “QLoRA: Efficient finetuning of quantized LLMs,” NeurIPS, 2023.",
            "[16] Qwen Team, “Qwen3 technical report,” 2025.",
            "[17] Y. Polyanskiy, H. V. Poor, and S. Verdú, “Channel coding rate in the finite blocklength regime,” "
            "IEEE Trans. Inf. Theory, vol. 56, 2010.",
            "[18] S. Kaul, R. Yates, and M. Gruteser, “Real-time status: How often should one update?” IEEE "
            "INFOCOM, 2012.",
        ]

        summary = json.loads((Path("results/summary/summary.json")).read_text(encoding="utf-8"))

        def emit(items, story):
            for kind, payload in items:
                if kind == "h":
                    story.append(Paragraph(payload, st_h))
                elif kind == "h2":
                    story.append(Paragraph(payload, st_h2))
                elif kind == "p":
                    story.append(Paragraph(tex(payload), st_b))
                elif kind == "b":
                    story.append(Paragraph(tex(payload), st_b))
                elif kind == "it":
                    story.append(Paragraph(tex(payload), st_it))
                elif kind == "eq":
                    lines, num = payload
                    story.append(eq([tex(l) for l in lines], num))
                    story.append(Spacer(1, 3))
                elif kind == "tbl6":
                    cap = Paragraph("<b>TABLE I.</b> Main comparison (3 training batches × 5 seeds; mean ± 95% "
                                    "CI). Proposed: A* best-first scheduler; A*+Q: value-bootstrapped terminals; "
                                    "belief: belief-expected AoI scoring; d = 2: delayed AoI feedback; manager: "
                                    "dynamic tier selection. Best bold, second underlined.", st_cap)
                    story += [NextPageTemplate("Wide"), PageBreak(),
                              KeepTogether([cap, build_reportlab_table(
                                  T.build_table6_astar_comparison(summary, self.cfg), CONTENT_W, font_size=6.4)]),
                              Spacer(1, 10), NextPageTemplate("P"), PageBreak()]
                elif kind == "tbl8":
                    cap = Paragraph("<b>TABLE II.</b> Edge-case benchmark (freshness-oriented; throughput-oriented "
                                    "fallback).", st_cap)
                    story += [NextPageTemplate("Wide"), PageBreak(),
                              KeepTogether([cap, build_reportlab_table(
                                  T.build_table8_edge_cases(summary, self.cfg), CONTENT_W, font_size=6.0)]),
                              Spacer(1, 10), NextPageTemplate("P"), PageBreak()]

        emit(S, story)
        story.append(FrameBreak())
        emit(R, story)
        for r in REFS:
            story.append(Paragraph(tex(r), st_ref))

        doc.build(story)
        return pdf_path

    def _hf(self, canvas, doc):
        canvas.saveState()
        canvas.setFont(SERIF, 7.6)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_X, PAGE_H - 0.42 * inch, "Search- and Learning-Augmented Inference for Federated DRL in 6G Vehicular Networks")
        canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 0.42 * inch, f"{doc.page}")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN_X, PAGE_H - 0.48 * inch, PAGE_W - MARGIN_X, PAGE_H - 0.48 * inch)
        canvas.restoreState()


def build_manuscript_pdf(cfg: dict, out_root: str = "results") -> Path:
    return ManuscriptPDF(cfg, out_root).build()


if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    print(f"Wrote {build_manuscript_pdf(cfg)}")
