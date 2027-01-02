"""Figures for the 2026-12-01 advisor talk (python talks/2026-12-01/make_figs.py).

Same light style and arm colours as talks/2026-11-24/make_figs.py, drawn at slide size (body 14.2 cm = 5.6 in wide).
Inputs: the numbers printed on Nano5 by quota_sweep/check_ablations.py (/work/kando1014/check-2026-11-30.txt) and
quota_sweep/check_mauve_clean.py (/work/kando1014/check-mauve-2026-11-30.txt): means over 5 seeds per round
(ft + quota lambda 1: 2 seeds). They are typed in below and written out as the CSV behind each figure.
Outputs in talks/2026-12-01/figs/:
  wc_rounds.png      word_count JSD per round, t5 / ft / ftwc, bioRxiv and OpenReview, eps 4
  augpe_blind.png    blind-attribute JSD per round, Aug-PE (t5 vote) vs Aug-PE + ft vote, eps 4
  mauve_spaces.png   bioRxiv eps 4: MAUVE per round in the t5 vote's space, gte (cleaned), SPECTER2 (cleaned)
  frontier.png       bioRxiv eps 4, last round: blind JSD vs gte MAUVE (cleaned) for every arm
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
SURF, INK, MUTED, GRID, NOTE = "#fcfcfb", "#0b0b0b", "#898781", "#e6e5e1", "#52514e"
COL = {"t5": "#2a78d6", "ft": "#eb6834", "ftwc": "#1baf7a", "ftt5": "#1baf7a", "quota": "#eda100",
       "augpe": "#e87ba4"}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 3.2,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
DPI = 300


def long(dataset, metric, arms, rows):
    """rows: one list per round, values in the order of arms (None = no value)."""
    return [dict(dataset=dataset, metric=metric, arm=a, round=r, value=v)
            for r, vals in enumerate(rows) for a, v in zip(arms, vals) if v is not None]


# ---------- 1. word_count JSD per round (check_ablations, eps 4) ----------
W = pd.DataFrame(
    long("bioRxiv", "jsd_word_count", ["t5", "ft", "ftwc"],
         [[0.214, 0.373, 0.208], [0.165, 0.267, 0.092], [0.326, 0.197, 0.078], [0.430, 0.145, 0.084],
          [0.488, 0.113, 0.089]])
    + long("OpenReview", "jsd_word_count", ["t5", "ft", "ftwc"],
           [[0.234, 0.316, 0.260], [0.173, 0.171, 0.138], [0.274, 0.138, 0.152], [0.352, 0.153, 0.178],
            [0.406, 0.181, 0.195]]))
W.to_csv(OUT / "wc_rounds_data.csv", index=False)
LAB = {"t5": "t5 vote", "ft": "ft vote", "ftwc": "ft + word-count head"}
MK = {"t5": "o", "ft": "s", "ftwc": "^"}
fig, axes = plt.subplots(1, 2, figsize=(3.05, 1.75), sharey=True)
for ax, ds in zip(axes, ["bioRxiv", "OpenReview"]):
    for a in ["t5", "ft", "ftwc"]:
        s = W[(W.dataset == ds) & (W.arm == a)]
        ax.plot(s["round"], s["value"], color=COL[a], marker=MK[a], label=LAB[a])
    ax.set_title(ds, color=INK, pad=3)
    ax.set_xlabel("PE round", labelpad=1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("word_count JSD ↓")
axes[0].set_ylim(0, 0.52)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01), handlelength=1.6, columnspacing=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=0.5)
fig.savefig(OUT / "wc_rounds.png", dpi=DPI)
plt.close(fig)

# ---------- 2. Aug-PE blind JSD per round (check_ablations, eps 4, T = 9) ----------
A = pd.DataFrame(
    long("bioRxiv", "jsd_blind_mean", ["augpe", "augpe-ft"],
         [[0.317, 0.260], [0.325, 0.230], [0.334, 0.211], [0.340, 0.201], [0.347, 0.192], [0.345, 0.187],
          [0.348, 0.183], [0.350, 0.180], [0.350, 0.176], [0.352, 0.175]])
    + long("OpenReview", "jsd_blind_mean", ["augpe", "augpe-ft"],
           [[0.218, 0.219], [0.230, 0.220], [0.247, 0.224], [0.258, 0.229], [0.269, 0.235], [0.276, 0.240],
            [0.284, 0.244], [0.290, 0.248], [0.295, 0.252], [0.297, 0.256]]))
A.to_csv(OUT / "augpe_blind_data.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(5.6, 1.4), sharey=True)
for ax, ds in zip(axes, ["bioRxiv", "OpenReview"]):
    for a, lab, col, mk in [("augpe", "Aug-PE (t5 vote)", COL["t5"], "o"), ("augpe-ft", "Aug-PE + ft vote", COL["ft"], "s")]:
        s = A[(A.dataset == ds) & (A.arm == a)]
        ax.plot(s["round"], s["value"], color=col, marker=mk, label=lab)
    ax.set_title(ds, color=INK, pad=3)
    ax.set_xlabel("PE round", labelpad=1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("blind JSD ↓")
axes[0].set_ylim(0.15, 0.37)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), handlelength=1.8, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.85), w_pad=0.8)
fig.savefig(OUT / "augpe_blind.png", dpi=DPI)
plt.close(fig)

# ---------- 3. MAUVE per round in three spaces (check_mauve_clean section 4, bioRxiv eps 4) ----------
arms = ["t5", "ft", "augpe", "augpe-ft"]
M = pd.DataFrame(
    long("bioRxiv", "mauve_t5_loop", arms,
         [[0.591, 0.494, 0.204, 0.165], [0.754, 0.660, 0.329, 0.273], [0.749, 0.703, 0.413, 0.352],
          [0.716, 0.709, 0.444, 0.396], [0.719, 0.684, 0.541, 0.441], [None, None, 0.553, 0.469],
          [None, None, 0.577, 0.490], [None, None, 0.565, 0.478], [None, None, 0.610, 0.521],
          [None, None, 0.616, 0.514]])
    + long("bioRxiv", "mauve_gte_clean", arms,
           [[0.546, 0.574, 0.108, 0.121], [0.676, 0.698, 0.157, 0.212], [0.656, 0.758, 0.174, 0.250],
            [0.622, 0.769, 0.177, 0.304], [0.631, 0.751, 0.213, 0.318], [None, None, 0.209, 0.356],
            [None, None, 0.222, 0.355], [None, None, 0.246, 0.346], [None, None, 0.222, 0.384],
            [None, None, 0.227, 0.388]])
    + long("bioRxiv", "mauve_specter2_clean", arms,
           [[0.615, 0.663, 0.201, 0.190], [0.667, 0.792, 0.304, 0.338], [0.649, 0.785, 0.356, 0.444],
            [0.637, 0.799, 0.388, 0.501], [0.627, 0.790, 0.410, 0.511], [None, None, 0.468, 0.570],
            [None, None, 0.455, 0.585], [None, None, 0.473, 0.637], [None, None, 0.501, 0.643],
            [None, None, 0.506, 0.652]]))
M.to_csv(OUT / "mauve_spaces_data.csv", index=False)
STY = {"t5": ("MAPLE init, t5 vote", COL["t5"], "-", "o"), "ft": ("MAPLE init, ft vote", COL["ft"], "-", "s"),
       "augpe": ("Aug-PE, t5 vote", COL["t5"], "--", "o"), "augpe-ft": ("Aug-PE, ft vote", COL["ft"], "--", "s")}
fig, axes = plt.subplots(1, 3, figsize=(5.6, 1.55), sharey=True)
for ax, (m, title) in zip(axes, [("mauve_t5_loop", "sentence-t5 (the t5 vote's space)"),
                                 ("mauve_gte_clean", "gte-base, cleaned"), ("mauve_specter2_clean", "SPECTER2, cleaned")]):
    for a in arms:
        s = M[(M.metric == m) & (M.arm == a)]
        lab, col, ls, mk = STY[a]
        ax.plot(s["round"], s["value"], color=col, ls=ls, marker=mk, label=lab, mfc=SURF if ls == "--" else col)
    ax.set_title(title, color=INK, pad=3)
    ax.set_xlabel("PE round", labelpad=1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("MAUVE ↑")
axes[0].set_ylim(0, 0.85)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), handlelength=2.0, columnspacing=1.1)
fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.5)
fig.savefig(OUT / "mauve_spaces.png", dpi=DPI)
plt.close(fig)

# ---------- 4. blind JSD vs gte MAUVE, last round (check_mauve_clean section 2, bioRxiv eps 4) ----------
F = pd.DataFrame([
    dict(arm="t5", group="t5", lam=0.0, n=5, blind=0.283, gte_clean=0.631),
    dict(arm="t5 + quota 0.25", group="t5+quota", lam=0.25, n=5, blind=0.234, gte_clean=0.692),
    dict(arm="t5 + quota 0.5", group="t5+quota", lam=0.5, n=5, blind=0.181, gte_clean=0.670),
    dict(arm="t5 + quota 0.75", group="t5+quota", lam=0.75, n=5, blind=0.142, gte_clean=0.661),
    dict(arm="t5 + quota 1", group="t5+quota", lam=1.0, n=5, blind=0.130, gte_clean=0.540),
    dict(arm="ft", group="ft", lam=0.0, n=5, blind=0.086, gte_clean=0.751),
    dict(arm="ft + quota 0.5", group="ft+quota", lam=0.5, n=5, blind=0.084, gte_clean=0.771),
    dict(arm="ft + quota 1", group="ft+quota", lam=1.0, n=2, blind=0.117, gte_clean=0.622),
    dict(arm="ft, embedder seed 1", group="fts", lam=0.0, n=5, blind=0.093, gte_clean=0.753),
    dict(arm="ft, embedder seed 2", group="fts", lam=0.0, n=5, blind=0.097, gte_clean=0.734),
    dict(arm="ft + word-count head", group="ftwc", lam=0.0, n=5, blind=0.086, gte_clean=0.715),
    dict(arm="ft sentence-t5 (lr 1e-4)", group="ftt5", lam=0.0, n=5, blind=0.120, gte_clean=0.690),
])
F.to_csv(OUT / "frontier_data.csv", index=False)
fig, ax = plt.subplots(figsize=(2.75, 2.25))
q = F[F.group.isin(["t5", "t5+quota"])].sort_values("lam")
ax.plot(q.blind, q.gte_clean, color=COL["t5"], marker="o")
for _, r in q.iterrows():
    ax.annotate(f"{r.lam:g}", (r.blind, r.gte_clean), xytext=(3, 3), textcoords="offset points", fontsize=6,
                color=NOTE)
ax.text(0.205, 0.718, "t5 vote + quota λ", color=COL["t5"], fontsize=6.5)
fq = F[F.group.isin(["ft", "ft+quota"])].sort_values("lam")
ax.plot(fq.blind, fq.gte_clean, color=COL["ft"], marker="s")
for _, r in fq.iterrows():
    if r.lam > 0:
        ax.annotate(f"{r.lam:g}" + (" (2 seeds)" if r.n < 5 else ""), (r.blind, r.gte_clean),
                    xytext=(-13, 1) if r.lam < 1 else (4, -3), textcoords="offset points", fontsize=6, color=NOTE)
ax.text(0.103, 0.585, "ft vote + quota λ", color=COL["ft"], fontsize=6.5)
fs = F[F.group == "fts"]
ax.scatter(fs.blind, fs.gte_clean, color=COL["ft"], marker="s", s=9, facecolors=SURF, zorder=3)
ax.text(0.101, 0.742, "embedder seeds 1, 2", color=NOTE, fontsize=6)
for g, mk, lab, dx, dy in [("ftwc", "^", "ft + word-count head", 0.005, -0.004), ("ftt5", "D", "ft sentence-t5", 0.005, 0.004)]:
    r = F[F.group == g].iloc[0]
    ax.scatter([r.blind], [r.gte_clean], color=COL["ftwc"], marker=mk, s=12, zorder=3)
    ax.text(r.blind + dx, r.gte_clean + dy, lab, color=COL["ftwc"], fontsize=6, zorder=4,
            bbox=dict(fc=SURF, ec="none", pad=0.4, alpha=0.9))
ax.set_xlabel("blind-attribute JSD ↓", labelpad=1)
ax.set_ylabel("MAUVE, gte cleaned ↑")
ax.set_xlim(0.06, 0.30)
ax.set_ylim(0.5, 0.8)
fig.tight_layout()
fig.savefig(OUT / "frontier.png", dpi=DPI)
plt.close(fig)
print("figures written to", OUT)
