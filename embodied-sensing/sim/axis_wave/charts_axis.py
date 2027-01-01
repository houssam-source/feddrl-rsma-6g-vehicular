"""Charts for AXIS_WAVE_RESULTS.md — all data read from results/axis_wave/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "axis_wave"
FIGS = RES / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "figure.dpi": 160, "axes.spines.top": False,
                     "axes.spines.right": False})


def j(name):
    return json.loads((RES / name).read_text())


def fig_v1():
    d = j("v1.json")
    res = [r["residual"] for r in d.get("residuals", [])] or [d["residual_max_overall"]]
    edge = d["edge_residuals"]
    vals = res + list(edge.values())
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    ax.semilogy(np.arange(len(vals)), np.maximum(vals, 1e-18), ".")
    ax.axhline(1e-9, color="r", ls="--", lw=1, label="gate 1e-9")
    ax.set_xlabel("pattern index (random then edge cases)")
    ax.set_ylabel("max |mass_AWHS - mass_flat|")
    ax.legend()
    ax.set_title("V1 fusion identity residuals")
    fig.tight_layout()
    fig.savefig(FIGS / "v1_residual.png")
    plt.close(fig)


def fig_v2():
    d = j("v2.json")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    betas = sorted({c["beta"] for c in d["cells"]})
    styles = [("scatter", "fleet", "o-"), ("scatter", "line", "s-"),
              ("one_line", "fleet", "^--"), ("one_line", "line", "v--"),
              ("multi_line", "fleet", "P-"), ("multi_line", "line", "X--")]
    for geom, cap, stl in styles:
        ys = [next(c["fa"] for c in d["cells"] if c["geometry"] == geom
                   and c["cap"] == cap and c["beta"] == b) for b in betas]
        ax.plot(betas, ys, stl, ms=4, lw=1.2, label=f"{geom}/{cap}")
    ax.set_xlabel("Byzantine weight beta")
    ax.set_ylabel("false-acceptance rate (AWHS)")
    ax.legend(fontsize=6, ncol=2)
    ax.set_title("V2 FA vs beta by attack geometry x cap")
    fig.tight_layout()
    fig.savefig(FIGS / "v2_fa.png")
    plt.close(fig)


def fig_v3():
    d = j("v3.json")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    pds = sorted({c["p_detect"] for c in d["cells"]})
    for mode in ("flat", "awhs"):
        for cap in ("line", "fleet", "none"):
            ys = [next((c["fa"] for c in d["cells"] if c["mode"] == mode
                        and c["cap"] == cap and c["p_detect"] == p), np.nan) for p in pds]
            ax.plot(pds, ys, "o-", ms=4, lw=1.1, label=f"{mode}/{cap}")
    ax.set_xlabel("detector reliability p_detect")
    ax.set_ylabel("FA at beta=0.4")
    ax.legend(fontsize=6, ncol=2)
    ax.set_title("V3 weak-prior interaction (E8 extension)")
    fig.tight_layout()
    fig.savefig(FIGS / "v3_fa.png")
    plt.close(fig)


def fig_v4():
    d = j("v4.json")
    rows = d["traffic"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 2.2))
    names = [r["scheme"] for r in rows]
    a1.bar(names, [r["msgs_per_frame"] for r in rows], color=["#c0504d", "#6a9a29", "#1f4e79"])
    a1.set_ylabel("messages/frame")
    a1.set_title("V4 traffic", fontsize=8)
    a2.bar(names, [r["energy_uj"] for r in rows], color=["#c0504d", "#6a9a29", "#1f4e79"])
    a2.set_ylabel("energy uJ/frame")
    a2.set_title("V4 energy", fontsize=8)
    for a in (a1, a2):
        a.tick_params(axis="x", labelsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGS / "v4_traffic.png")
    plt.close(fig)


def fig_v5():
    d = j("v5.json")
    r = d["rows"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 2.2))
    a1.bar(["gated", "ungated"], [r["gated"]["pushes_per_episode"],
                                   r["ungated"]["pushes_per_episode"]],
           color=["#1f4e79", "#c0504d"])
    a1.set_ylabel("summary pushes / episode")
    a1.set_title("V5 push volume", fontsize=8)
    a2.bar(["gated", "ungated"], [r["gated"]["mean_staleness_rounds"],
                                  r["ungated"]["mean_staleness_rounds"]],
           color=["#1f4e79", "#c0504d"])
    a2.set_ylabel("staleness (rounds)")
    a2.set_title("V5 staleness cost", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "v5_push.png")
    plt.close(fig)


def fig_v6():
    d = j("v6.json")
    rows = d["rows"]
    ths = sorted({r["theta_3db"] for r in rows})
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for mode, col in (("beam", "#1f4e79"), ("omni", "#c0504d")):
        e = [next(r["energy_per_push_uJ"] for r in rows if r["mode"] == mode
                  and r["theta_3db"] == t) for t in ths]
        ax.plot(ths, e, "o-", color=col, label=mode)
    ax.set_xlabel("beamwidth theta_3dB (deg)")
    ax.set_ylabel("energy per delivered push (uJ)")
    ax.legend()
    ax.set_title("V6 beam vs omni sensitivity")
    fig.tight_layout()
    fig.savefig(FIGS / "v6_beam.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_v1, fig_v2, fig_v3, fig_v4, fig_v5, fig_v6):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # noqa: BLE001
            print("skip", f.__name__, repr(e))
