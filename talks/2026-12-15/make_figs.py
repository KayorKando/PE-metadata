"""Figures of the 2026-12-15 advisor deck (talks/2026-12-15/figs/).

Inputs are the *_data.csv files next to the figures; their numbers are copied from the
project docs claude/claude-relabel-results-biorxiv-2026-12-15.md (drift) and
claude/icl-results-2026-12-15.md (ICL). Run: python talks/2026-12-15/make_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIGS = Path(__file__).resolve().parent / "figs"
FG, MUT, SPINE = "white", "#C8C8C8", "#858585"
T5, FT = "#E8A35C", "#73E2E6"

plt.rcParams.update({
    "figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
    "text.color": FG, "axes.labelcolor": FG, "axes.titlecolor": FG,
    "xtick.color": MUT, "ytick.color": MUT, "xtick.labelcolor": MUT, "ytick.labelcolor": MUT,
    "axes.edgecolor": SPINE, "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "axes.titleweight": "normal", "axes.titlelocation": "left",
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def drift():
    # Blind-attribute mean JSD, round 0 and last round, bioRxiv eps 4, Qwen vs Claude labels (5-seed means).
    d = pd.read_csv(FIGS / "drift_qwen_vs_claude_data.csv")
    style = {"t5": (T5, "-", "o", "t5"), "ft": (FT, "-", "o", "ft"),
             "Aug-PE": (T5, "--", "s", "Aug-PE"), "Aug-PE+ft": (FT, "--", "s", "Aug-PE+ft")}
    fig, axes = plt.subplots(1, 2, figsize=(2.8, 1.95), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, ann in zip(axes, ["Qwen", "Claude"]):
        sub = d[d.annotator == ann]
        for arm, (c, ls, mk, lab) in style.items():
            r = sub[sub.arm == arm].iloc[0]
            ax.plot([0, 1], [r.blind_jsd_round0, r.blind_jsd_last], color=c, ls=ls, marker=mk, ms=4, lw=1.4)
            if ann == "Claude":
                ax.text(1.12, r.blind_jsd_last, lab, color=c, va="center", ha="left", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["0", "last"])
        ax.set_xlim(-0.2, 1.2); ax.set_title(f"{ann} labels")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("blind JSD to real")
    axes[0].set_ylim(0.05, 0.38); axes[0].set_yticks([0.1, 0.2, 0.3])
    axes[1].tick_params(labelleft=False)
    fig.supxlabel("round", x=0.55, y=0.0, va="top", fontsize=9.5)
    fig.savefig(FIGS / "drift_qwen_vs_claude.png")
    plt.close(fig)


def icl():
    # ICL autocomplete, ft - t5 gain by target-position bucket (retr), whole vs cut demos; 95% t-intervals, n = 5.
    q = pd.read_csv(FIGS / "icl_ft_minus_t5_by_position_data.csv")
    order = ["0-31", "32-63", "64-127", "128-255", "256-511"]
    ser = {"whole": ("#D8D8D8", "o", -0.1, "whole demos", (3.0, -6.3)),
           "cut256": ("#E58FD0", "s", +0.1, "cut to\n256 tokens", (2.0, 12.6))}
    fig, ax = plt.subplots(figsize=(2.95, 2.05))
    ax.axvspan(-0.5, 1.5, color="#2a2a2a", lw=0, zorder=0)
    ax.axhline(0, color=SPINE, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for key, (c, mk, dx, lab, (lx, ly)) in ser.items():
        s = q[q.demos == key].set_index("target_positions").loc[order]
        x = [i + dx for i in range(len(order))]
        ax.errorbar(x, s.ft_minus_t5_gain * 1e3, yerr=s.ci95_halfwidth * 1e3, color=c, marker=mk, ms=4,
                    lw=1.1, capsize=0, elinewidth=1.1, zorder=3)
        ax.text(lx, ly, lab, color=c, va="center", ha="center", fontsize=9)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(["0", "32", "64", "128", "256–511"])
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(-7.5, 16)
    ax.set_xlabel("target position bucket, from token")
    ax.set_ylabel("ft − t5 gain\n(10$^{-3}$ nats/token)")
    ax.text(0.5, -5.4, "all demos\ncover this", color=MUT, ha="center", va="center", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(FIGS / "icl_ft_minus_t5_by_position.png")
    plt.close(fig)


if __name__ == "__main__":
    drift()
    icl()
