"""Generate docs/architecture.png - block diagram of the FedDRL-RSMA + A* system."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("docs")
OUT.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=200)
ax.set_xlim(0, 100)
ax.set_ylim(0, 56)
ax.axis("off")

C_BS = "#dceef5"
C_VEH = "#e8f4e4"
C_ASTAR = "#fdeacc"
C_META = "#efe3f5"
C_EDGE = "#33475b"


def box(x, y, w, h, text, fc, fs=8.6, bold=False, ec=C_EDGE):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                       fc=fc, ec=ec, lw=1.1)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1a1a1a", linespacing=1.35)


def arrow(x1, y1, x2, y2, text="", fs=7.2, style="-|>", color=C_EDGE, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                        lw=1.2, color=color, linestyle=ls, shrinkA=2, shrinkB=2)
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.1, text, ha="center", fontsize=fs,
                color="#444444", style="italic")


# Title
ax.text(50, 54.2, "FedDRL-RSMA for 6G Vehicular Networks  +  A* Inference-Time Scheduler",
        ha="center", fontsize=12.5, fontweight="bold", color="#1a1a1a")

# Vehicles
for i, (yy, lbl) in enumerate([(42.5, "Vehicle 1 (uRLLC)"), (33.5, "Vehicle 2 (uRLLC)"),
                               (24.5, "Vehicle 7 (eMBB)"), (15.5, "Vehicle 8 (eMBB)")]):
    box(2, yy, 17, 6.5, lbl + "\nlocal DQN + actor\ncritic stays local", C_VEH, fs=7.6)

# BS core
box(30, 30, 26, 22, "STAGE 1 — FedDQN (RB scheduling)\nsequential masked assignments\n"
                    "state: z_CSI, speeds, AoI, x^(m), p_rem\nreward: Eq. (44) terminal only",
    C_BS, fs=8.0, bold=False)
box(30, 8, 26, 18, "STAGE 2 — FedDDPG (continuous)\nphases / power / common-rate\n"
                   "feasible by construction (Eqs. 50-53)\nactor-only federation",
    C_BS, fs=8.0)

# A* wrapper
box(64, 30, 30, 22, "A* SCHEDULER (this repo)\nbest-first over the Stage-1 tree\n"
                    "h = learned DQN Q-value\nterminals scored by true Eq. (44) reward\n"
                    "(optional: belief-expected AoI)", C_ASTAR, fs=8.0, bold=True)

# PHY
box(64, 8, 30, 18, "PHY: hybrid beams (RZF, Eq. 13)\nRSMA SINRs + one-stage SIC (18-19)\n"
                   "finite-blocklength rates (21-23)\nAoI update (30) / power & EE (34)",
    "#f2f2f2", fs=8.0)

# Meta-DQN
box(30, 47.5 - 45.9, 26, 0.1, "", "#ffffff", fs=1)  # no-op spacer
box(64, 47.0, 30, 6.0, "STAGE 3 — Meta-DQN (at BS): adaptive tau from sketches", C_META, fs=7.8)

# Arrows
arrow(19, 45.7, 30, 44.5, "sketches + counts")
arrow(19, 27.5, 30, 16.5, "local actor")
arrow(56, 41, 64, 41, "schedule tree")
arrow(79, 30, 79, 26.5, "x* (best schedule)")
arrow(56, 17, 64, 17, "a_raw")
arrow(79, 8, 40, 8 - 2.2, "utility / AoI feedback", fs=7.0)
ax.texts[-1].set_position((58, 4.4))
arrow(40, 30, 40, 26.5, "x(t)")
arrow(30, 41, 19, 41, "global Q-net (FedAvg)", fs=7.0)
arrow(30, 14, 19, 14, "global actor (FedAvg)", fs=7.0)

fig.tight_layout()
fig.savefig(OUT / "architecture.png", bbox_inches="tight", dpi=200)
fig.savefig(OUT / "architecture.pdf", bbox_inches="tight")
print("wrote docs/architecture.png / .pdf")
