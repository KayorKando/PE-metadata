"""Figures for the 2026-11-17 results. Run after an.py, from the repo root:

    python figures/results-2026-11-17/figs.py

Figure -> the CSV with its numbers (all next to this file):
  attr_start_end.{png,pdf}   attr_levels.csv
  attr_rounds.{png,pdf}      attr_rounds.csv
  ftt5_rounds.{png,pdf}      ftt5_rounds.csv
  lenmatch_vs_n.{png,pdf}    lenmatch_points.csv, lenmatch_fit.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
                     "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white"})
BLUE, ORANGE, AQUA, RED, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#0b0b0b", "#52514e"
BLIND = {"word_count", "sample_size", "dominant_data_type"}


def name(a):
    return f"{a} (blind)" if a in BLIND else a


def save(fig, stem):
    for x in ("png", "pdf"):
        fig.savefig(HERE / f"{stem}.{x}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------- A. start and end of every attribute, Aug-PE vs MAPLE (9 rounds each) ----------
L = pd.read_csv(HERE / "attr_levels.csv").sort_values("augpe_r9").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.6, 4.8))
for i, r in L.iterrows():
    for dy, a0, a1, col in ((+0.17, r.augpe_r0, r.augpe_r9, RED), (-0.17, r.mapleinf_r0, r.mapleinf_r9, BLUE)):
        ax.plot([a0, a1], [i + dy, i + dy], color=col, lw=2.2, solid_capstyle="butt", zorder=2)
        ax.plot([a0], [i + dy], "o", ms=6, mfc="white", mec=col, mew=1.6, zorder=3)
        ax.plot([a1], [i + dy], ">" if a1 >= a0 else "<", ms=7.5, color=col, mec="white", mew=0.6, zorder=4)
ax.set_yticks(range(len(L)))
ax.set_yticklabels([name(a) for a in L.attribute])
ax.set_xlim(0, 0.68)
ax.set_ylim(-0.6, len(L) - 0.4)
ax.grid(axis="y", visible=False)
ax.set_xlabel("JSD vs the real test set (lower = better)")
ax.legend(handles=[Line2D([0], [0], color=RED, lw=2.2, label="Aug-PE, ε = 4 (no metadata anywhere)"),
                   Line2D([0], [0], color=BLUE, lw=2.2, label="MAPLE, ε = ∞ (metadata prompts, AIM start)"),
                   Line2D([0], [0], ls="", marker="o", ms=6, mfc="white", mec=MUTED, mew=1.6, label="round 0"),
                   Line2D([0], [0], ls="", marker=">", ms=7, color=MUTED, label="round 9")],
          frameon=False, fontsize=8, loc="lower right")
ax.set_title("Same vote (sentence-t5), different starts: where each attribute goes in 9 rounds\n"
             "mean over 5 seeds; the two runs differ in ε (the only 9-round MAPLE runs are ε = ∞)",
             loc="left", fontsize=9.5)
save(fig, "attr_start_end")

# ---------- B. every attribute per round ----------
A = pd.read_csv(HERE / "attr_rounds.csv")
order = ["word_count", "dominant_data_type", "sample_size", "research_goal", "experimental_approach",
         "primary_research_area", "model_organism", "research_focus_scale", "disease_mention"]
G = [("Aug-PE eps4", RED, "o", "-", RED, "Aug-PE, ε = 4"),
     ("MAPLE-t5 eps4", BLUE, "s", "-", BLUE, "MAPLE (t5 vote), ε = 4"),
     ("MAPLE-t5 epsinf", BLUE, "s", "--", "white", "MAPLE (t5 vote), ε = ∞")]
fig, axes = plt.subplots(3, 3, figsize=(11, 8.4))
for ax, a in zip(axes.ravel(), order):
    for g, col, mk, ls, mfc, lab in G:
        d = A[(A.group == g) & (A.metric == f"jsd_{a}")].sort_values("round")
        ax.errorbar(d["round"], d["mean"], yerr=d["sd"], color=col, marker=mk, ms=4.5, lw=1.8, ls=ls, capsize=2,
                    mfc=mfc, mec=col if mfc == "white" else "white", mew=1.0 if mfc == "white" else 0.6, label=lab)
    ax.set_title(name(a), fontsize=9.5, loc="left")
    ax.set_xticks([-1, 0, 2, 4, 6, 8])
    ax.set_xticklabels(["prior", "0", "2", "4", "6", "8"])
for ax in axes[-1]:
    ax.set_xlabel("PE round (prior = Aug-PE pool before any vote)")
for ax in axes[:, 0]:
    ax.set_ylabel("JSD vs real test set")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Per-attribute JSD over rounds, sentence-t5 vote, λ = 0 (mean ± sd over 5 seeds; y-axes differ)", fontsize=10.5, y=0.985)
fig.tight_layout(rect=(0, 0, 1, 0.94))
save(fig, "attr_rounds")

# ---------- C. eps 4: ft sentence-t5 at two learning rates vs the other vote embeddings ----------
F = pd.read_csv(HERE / "ftt5_rounds.csv")
S = [("maple", BLUE, "o", "-", 2.0, True, "sentence-t5, not fine-tuned"),
     ("maple-fts1", ORANGE, None, "-", 0.9, False, "ft BiomedBERT, embedder seeds 1 and 2"),
     ("maple-fts2", ORANGE, None, "-", 0.9, False, None),
     ("maple-ft", ORANGE, "s", "-", 2.0, True, "ft BiomedBERT, embedder seed 0"),
     ("maple-ftt5", AQUA, "^", "--", 2.0, True, "ft sentence-t5, lr 2e-5"),
     ("maple-ftt5_lr1e-4", AQUA, "^", "-", 2.0, True, "ft sentence-t5, lr 1e-4")]
panels = [("jsd_blind_mean", "blind-attribute JSD (lower = better)"),
          ("mauve", "MAUVE, sentence-t5 features (the t5 vote's own space)"),
          ("mauve_gpt2-large", "MAUVE, gpt2-large features (no arm votes with it)")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (y, t) in zip(axes, panels):
    for arm, col, mk, ls, lw, bars, lab in S:
        d = F[F.arm == arm].sort_values("round")
        if bars:
            ax.errorbar(d["round"], d[f"{y}_mean"], yerr=d[f"{y}_std"], color=col, marker=mk, ms=5, lw=lw, ls=ls,
                        capsize=2, mec="white", mew=0.6, label=lab)
        else:
            ax.plot(d["round"], d[f"{y}_mean"], color=col, lw=lw, ls=ls, label=lab)
    ax.set_title(t, fontsize=9, loc="left")
    ax.set_xlabel("PE round")
    ax.set_xticks(range(5))
ends = F[F["round"] == 4].set_index("arm")["jsd_blind_mean_mean"]          # direct labels, first panel only
for arm, lab, dy in [("maple", "t5", 0), ("maple-ftt5", "ft-t5, lr 2e-5", 0), ("maple-ftt5_lr1e-4", "ft-t5, lr 1e-4", 0),
                     ("maple-ft", "ft BiomedBERT", -0.004)]:
    axes[0].annotate(lab, (4, ends[arm] + dy), xytext=(7, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center")
axes[0].set_xlim(-0.2, 5.15)
h, l = axes[0].get_legend_handles_labels()
k = [l.index(x) for x in ["sentence-t5, not fine-tuned", "ft BiomedBERT, embedder seed 0",
                          "ft BiomedBERT, embedder seeds 1 and 2", "ft sentence-t5, lr 2e-5", "ft sentence-t5, lr 1e-4"]]
fig.legend([h[i] for i in k], [l[i] for i in k], loc="upper center", ncol=5, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 0.93))
fig.suptitle("ε = 4, λ = 0: every vote embedding (mean ± sd over 5 PE seeds)", fontsize=10.5, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.9))
save(fig, "ftt5_rounds")

# ---------- D. length-matched MAUVE against the number of rows it was scored on ----------
P = pd.read_csv(HERE / "lenmatch_points.csv")
fit = pd.read_csv(HERE / "lenmatch_fit.csv")
c = fit[fit.kind == "ols"].set_index("term").coef
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(6.8, 4.4))
xs = np.geomspace(25, 520, 60)
for fam, col, mk, lab in [("t5", BLUE, "o", "sentence-t5 vote"), ("ft", ORANGE, "s", "fine-tuned vote (all ft arms)")]:
    g = P[P.family == fam]
    ax.scatter(g.lenmatch_n * np.exp(rng.normal(0, 0.035, len(g))), g["mauve_gpt2-large-lenmatch"], s=17, color=col,
               marker=mk, alpha=0.5, linewidths=0, label=lab)
    ax.plot(xs, c["intercept"] + c["log_n"] * np.log(xs) + c["ft_family"] * (fam == "ft"), color=col, lw=2)
    hl = g[(g.eps == "eps4.0") & (g["round"] == 4)]
    ax.scatter(hl.lenmatch_n, hl["mauve_gpt2-large-lenmatch"], s=46, facecolors="none", edgecolors=INK, marker=mk, linewidths=1.1)
ax.set_xscale("log")
ax.set_xticks([27, 50, 100, 200, 500])
ax.set_xticklabels(["27", "50", "100", "200", "500"])
ax.minorticks_off()
ax.set_ylim(0, 1.0)
ax.set_xlabel("rows scored after length matching (n, log scale; 500 is the cap)")
ax.set_ylabel("length-matched MAUVE (gpt2-large)")
ax.set_xlim(20, 650)
ax.annotate("ε = 4, last round,\nt5 vote: n = 27", (27, 0.405), xytext=(21.5, 0.2), fontsize=8, color=INK, va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("ε = 4, last round,\nft arms: n = 240–500", (430, 0.30), xytext=(190, 0.07), fontsize=8, color=INK, va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("Length-matched MAUVE follows the number of rows scored\n"
             f"one point per run × round (305); lines: fit on log n, ft offset {c['ft_family']:+.2f}",
             loc="left", fontsize=9)
save(fig, "lenmatch_vs_n")
print("figures written:", sorted(p.name for p in HERE.glob("*.png")))
