"""Generate docs/architecture_compare.png - paper architecture vs. proposed extension."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("docs")
OUT.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(12.2, 6.6), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")

C_PAPER = "#dceef5"
C_NEW = "#fdeacc"
C_BELIEF = "#efe3f5"
C_QWEN = "#e8d5f0"
C_EDGE = "#33475b"


def box(x, y, w, h, text, fc, fs=8.2, bold=False, ec=C_EDGE, lw=1.1):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                       fc=fc, ec=ec, lw=lw)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1a1a1a", linespacing=1.35)


def arrow(x1, y1, x2, y2, color=C_EDGE, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                        lw=1.1, color=color, linestyle=ls, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


ax.text(50, 56.6, "Paper Architecture (Piran, FedDRL-RSMA)  vs.  Proposed Extension (this work)",
        ha="center", fontsize=12.5, fontweight="bold", color="#1a1a1a")

# ---------------- Left: paper ----------------
ax.text(24, 53.6, "PAPER — 3-stage FedDRL-RSMA", ha="center", fontsize=9.5, fontweight="bold", color="#0b5563")
box(6, 40, 36, 10, "STAGE 1 — FedDQN\nsequential masked RB scheduling\nterminal reward Eq. (44), FedAvg (47)", C_PAPER)
box(6, 26, 36, 10, "STAGE 2 — FedDDPG\ncontinuous phases/power/common-rate\nfeasible by construction (50-53)", C_PAPER)
box(6, 12, 36, 10, "STAGE 3 — Meta-DQN (BS)\nadaptive aggregation tau from sketches\nreward = dJ_val - comm costs (61)", C_PAPER)
box(6, 1.5, 36, 7, "PHY: hybrid RZF beams, RSMA SINRs + SIC,\nfinite-blocklength rates, AoI, power/EE", "#f2f2f2", fs=7.6)
arrow(24, 40, 24, 36.5)
arrow(24, 26, 24, 22.5)
arrow(24, 12, 24, 9)

ax.text(24, 48.6, "inference: greedy argmax (1 forward/step)", ha="center", fontsize=7.4,
        style="italic", color="#444444")

# ---------------- Right: proposed ----------------
ax.text(75, 53.6, "PROPOSED — two-layer harness (this work)", ha="center", fontsize=9.5, fontweight="bold", color="#b03a48")
box(56, 40, 40, 10, "A* SCHEDULER  (agents/astar.py)\nbest-first over the Stage-1 tree, h = learned Q\nterminals scored by true Eq. (44) reward\n(optional belief-expected AoI)", C_NEW, bold=False, fs=7.8)
box(56, 26, 40, 10, "DYNAMIC MANAGER  (agents/manager.py)\nper-slot urgency -> greedy | A*-beam | A*-full\nhysteresis + rate limits;  4.2 ms/slot mean\n[learnable: Meta-DQN or Qwen LoRA select()]", C_NEW, fs=7.8)
box(56, 12, 40, 10, "SHARED BELIEF  (agents/belief.py)\nBS-broadcast success EMA + AoI/Doppler stats\nbelief-expected terminal scoring\n(+4-dim state augmentation)", C_BELIEF, fs=7.8)
box(56, 1.5, 40, 7, "QWEN LoRA MANAGER (supervisory, deploy/)\nQLoRA on oracle-labeled traces: 94.1% label acc.\n(Qwen3-0.6B now; 14B/30B-A3B after GPU reset)", C_QWEN, fs=7.4)
arrow(76, 40, 76, 36.5)
arrow(76, 26, 76, 22.5)
arrow(76, 12, 76, 9, ls="--")

# center divider + measured deltas
ax.plot([50, 50], [1, 52], ls=":", color="#999999", lw=1.2)
ax.text(50.9, 45.5, "identical training,\nfederation & signaling", fontsize=7.2, ha="left",
        style="italic", color="#555555",
        bbox=dict(fc="white", ec="none", pad=1.5))
ax.text(50.9, 30, "inference-time only:\nno retraining,\nno protocol change", fontsize=7.2, ha="left",
        style="italic", color="#555555",
        bbox=dict(fc="white", ec="none", pad=1.5))

# delta annotations on left boxes
ax.text(42.4, 45, "+33% util. (T)\n+29% util./EE (E)", fontsize=7.2, ha="left", color="#1a7a4a", fontweight="bold")
ax.text(42.4, 31, "-88% util. (F)\nmyopia (1-step)", fontsize=7.2, ha="left", color="#b03a48", fontweight="bold")
ax.text(42.4, 17, "caps F loss to -31%\nnever collapses", fontsize=7.2, ha="left", color="#1a7a4a", fontweight="bold")

fig.tight_layout()
fig.savefig(OUT / "architecture_compare.png", bbox_inches="tight", dpi=200)
fig.savefig(OUT / "architecture_compare.pdf", bbox_inches="tight")
print("wrote docs/architecture_compare.png / .pdf")
