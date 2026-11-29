"""Figures for the 2026-11-24 advisor talk (run from the repo root: python talks/2026-11-24/make_figs.py).

Light style of figures/openreview-results-2026-11-20/figs.py, drawn at slide size: the slide body is 14.2 cm
(5.6 in) wide, so each figure's width in inches is the width it takes on the slide and its font sizes are the
sizes seen on the slide. Every figure is written with the CSV behind it.
Inputs:
  figures/openreview-results-2026-11-20/fig1_drift_curves_data.csv, fig2_per_attribute_eps4_data.csv,
      fig3_text_form_data.csv, text_stats_by_round.csv                 (OpenReview runs, 2026-11-20)
  figures/ntp-results-2026-11-24/arms.csv, position.csv              (figures/ntp-results-2026-11-24/analysis.py)
Outputs in talks/2026-11-24/figs/:
  or_blind.png      OpenReview: blind-attribute JSD per round, every eps
  or_attrs.png      OpenReview, eps 4: per-attribute JSD, round 0 and round 4
  or_form.png       OpenReview, eps 4: length, bold and headings of the survivors per round
  ntp_tokens.png    NTP accuracy against training tokens: MAPLE's protocol (2,000 texts) and 410k tokens
  ntp_position.png  NTP accuracy difference to the t5 vote by position of the predicted token
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
OR = REPO / "figures/openreview-results-2026-11-20"
NTP = REPO / "figures/ntp-results-2026-11-24"

SURF, INK, MUTED, GRID, NOTE = "#fcfcfb", "#0b0b0b", "#898781", "#e6e5e1", "#52514e"
ARMS = {"t5": ("t5 vote", "#2a78d6", "o"), "ft": ("ft vote", "#eb6834", "s"),
        "ftt5": ("ft vote (sentence-t5)", "#1baf7a", "^"), "quota": ("t5 + quota λ=0.5", "#eda100", "D"),
        "quota0.5": ("t5 + quota λ=0.5", "#eda100", "D"), "quota1": ("t5 + quota λ=1", "#9467bd", "P"),
        "augpe": ("Aug-PE", "#e87ba4", "v"), "pool": ("round-0 pool, no vote", MUTED, "X")}
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 3.2,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
DPI = 300

# ---------- OpenReview: blind-attribute drift, 4 eps (full slide width) ----------
S = pd.read_csv(OR / "fig1_drift_curves_data.csv", dtype={"eps": str})
EPS = [("4.0", "ε = 4  (T = 4)"), ("2.0", "ε = 2  (T = 4)"), ("1.0", "ε = 1  (T = 2)"), ("inf", "ε = ∞  (T = 9)")]
keep = S[S.arm.isin(["t5", "ft", "ftt5", "quota", "augpe"])]
keep[["eps", "arm", "round", "n", "jsd_blind_mean_mean", "jsd_blind_mean_std"]].to_csv(OUT / "or_blind_data.csv",
                                                                                         index=False)
fig, axes = plt.subplots(1, 4, figsize=(5.6, 1.5), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 0.6, 0.45, 1.1]))
for ax, (e, et) in zip(axes, EPS):
    for a in ["augpe", "t5", "quota", "ftt5", "ft"]:
        s = keep[(keep.eps == e) & (keep.arm == a)].sort_values("round")
        if not len(s):
            continue
        lab, col, mk = ARMS[a]
        m, sd = s["jsd_blind_mean_mean"], s["jsd_blind_mean_std"]
        ax.fill_between(s["round"], m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.plot(s["round"], m, color=col, marker=mk, label=lab)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(et, color=INK, pad=3)
    ax.set_xlabel("PE round", labelpad=1)
axes[0].set_ylabel("blind-attribute JSD ↓")
h, lab = axes[0].get_legend_handles_labels()
order = [lab.index(ARMS[a][0]) for a in ["t5", "ft", "ftt5", "quota", "augpe"]]
fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.01),
           handlelength=1.8, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.6)
fig.savefig(OUT / "or_blind.png", dpi=DPI)
plt.close(fig)

# ---------- OpenReview, eps 4: per-attribute JSD (half slide) ----------
D2 = pd.read_csv(OR / "fig2_per_attribute_eps4_data.csv")
attrs = [("word_count", "word count *"), ("primary_strength", "strength *"), ("primary_weakness", "weakness *"),
         ("area", "area †"), ("recommendation", "recommendation †"), ("novelty_assessment", "novelty"),
         ("primary_contribution_type", "contribution type"), ("reviewer_tone", "tone"),
         ("clarity_and_presentation_quality", "clarity"), ("actionability_of_feedback", "actionability")]
arms2 = ["t5", "ft", "quota", "augpe"]
D2[D2.arm.isin(arms2) & D2.attribute.isin([a for a, _ in attrs])].to_csv(OUT / "or_attrs_data.csv", index=False)
fig, ax = plt.subplots(figsize=(3.0, 2.5))
y = np.arange(len(attrs))[::-1]
t0 = D2[D2.arm == "t5"].set_index("attribute").round0_mean
ax.scatter([t0[a] for a, _ in attrs], y, marker="|", s=60, color=INK, zorder=2, label="round 0 (t5 vote)")
for o, a in zip(np.linspace(-0.24, 0.24, len(arms2)), arms2):
    lab, col, mk = ARMS[a]
    d = D2[D2.arm == a].set_index("attribute")
    ax.errorbar([d.loc[at, "round4_mean"] for at, _ in attrs], y + o, xerr=[d.loc[at, "round4_sd"] for at, _ in attrs],
                fmt=mk, color=col, ms=3.4, elinewidth=0.8, capsize=0, label=lab + ", round 4", zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([t for _, t in attrs])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("JSD to the real test set (Qwen labels) ↓", labelpad=1)
ax.legend(loc="lower center", bbox_to_anchor=(0.32, 1.0), ncol=2, handletextpad=0.3, columnspacing=0.8)
fig.text(0.99, 0.005, "* blind   † class of the vote", fontsize=6, color=NOTE, ha="right")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(OUT / "or_attrs.png", dpi=DPI)
plt.close(fig)

# ---------- OpenReview, eps 4: form of the survivors (most of the slide width) ----------
T3 = pd.read_csv(OR / "fig3_text_form_data.csv", dtype={"eps": str})
real = pd.read_csv(OR / "text_stats_by_round.csv")
real = real[real.arm == "real"].iloc[0]
panels = [("words_mean", "mean length (words)"), ("share_markdown_bold", "share with **bold**"),
          ("share_markdown_heading", "share with # headings")]
T3[(T3.eps == "4.0")].to_csv(OUT / "or_form_data.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(5.0, 1.5))
for ax, (k, kt) in zip(axes, panels):
    for a in ["t5", "ft", "ftt5", "quota", "augpe"]:
        lab, col, mk = ARMS[a]
        s = T3[(T3.eps == "4.0") & (T3.arm == a)].sort_values("round")
        ax.plot(s["round"], s[f"{k}_mean"], color=col, marker=mk, label=lab)
    ax.axhline(real[k], color=MUTED, ls="--", lw=0.9)
    ax.annotate("real", (9, real[k]), xytext=(0, 2), textcoords="offset points", ha="right", va="bottom",
                fontsize=6, color=NOTE)
    ax.set_title(kt, color=INK, pad=3)
    ax.set_xlabel("PE round", labelpad=1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="center left", bbox_to_anchor=(0.995, 0.5), handlelength=1.6)
fig.tight_layout(w_pad=0.8)
fig.savefig(OUT / "or_form.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# ---------- NTP: accuracy against training tokens (left part of a slide) ----------
A = pd.read_csv(NTP / "arms.csv")
pts = A[(A.stage.isin(["last", "ref"])) & (A.arm != "real")].copy()
pts["tokens_k"] = pts.n_train_tokens / 1000
pts[["variant", "stage", "arm", "n", "n_train_texts", "n_train_tokens", "epochs", "ntp_acc", "ntp_acc_sd"]].to_csv(
    OUT / "ntp_tokens_data.csv", index=False)
fig, ax = plt.subplots(figsize=(3.35, 2.25))
ax.axvline(410, color=MUTED, ls=":", lw=0.9)
for a in ["t5", "quota0.5", "quota1", "ft", "augpe", "pool"]:
    lab, col, mk = ARMS[a]
    g = pts[pts.arm == a].set_index("variant")
    ax.plot([g.loc["full", "tokens_k"], g.loc["tok", "tokens_k"]], [g.loc["full", "ntp_acc"], g.loc["tok", "ntp_acc"]],
            color=col, lw=0.7, alpha=0.6)
    ax.errorbar(g.loc["full", "tokens_k"], g.loc["full", "ntp_acc"], yerr=g.loc["full", "ntp_acc_sd"], fmt=mk,
                color=col, ms=4.5, label=lab, zorder=3)
    ax.errorbar(g.loc["tok", "tokens_k"], g.loc["tok", "ntp_acc"], yerr=g.loc["tok", "ntp_acc_sd"], fmt=mk,
                color=col, mfc=SURF, mew=1.1, ms=4.5, zorder=3)
ax.set_xlabel("training tokens (thousands)", labelpad=1)
ax.set_ylabel("next-token accuracy", labelpad=1)
ax.set_ylim(0.267, 0.302)
ax.text(418, 0.3005, "filled: 2,000 texts   hollow: 410k tokens", fontsize=6, color=NOTE, va="center")
ax.legend(loc="lower right", ncol=2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
fig.tight_layout()
fig.savefig(OUT / "ntp_tokens.png", dpi=DPI)
plt.close(fig)

# ---------- NTP: difference to t5 by token position (most of the slide width) ----------
P = pd.read_csv(NTP / "position.csv")
P = P[(P.stage == "last") & P.arm.isin(["ft", "quota0.5", "quota1", "augpe"])]
P.to_csv(OUT / "ntp_position_data.csv", index=False)
POS = ["0-127", "128-255", "256-383", "384-511"]
REACH = [2000, 1980, 1455, 543]          # test texts with a predicted token in each bucket (NTP.md)
fig, axes = plt.subplots(1, 2, figsize=(5.1, 1.85), sharey=True)
for ax, (v, title) in zip(axes, [("full", "MAPLE's protocol (2,000 texts)"), ("tok", "410k training tokens")]):
    ax.axhline(0, color=INK, lw=0.7)
    for o, a in zip([-0.15, -0.05, 0.05, 0.15], ["ft", "quota0.5", "quota1", "augpe"]):
        lab, col, mk = ARMS[a]
        s = P[(P.variant == v) & (P.arm == a)].set_index("position").loc[POS]
        ax.errorbar(np.arange(4) + o, s.d_t5, yerr=s.d_t5_ci, fmt=mk + "-", color=col, lw=1.1, elinewidth=0.8,
                    capsize=0, label=lab)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{p}\n({r:,})" for p, r in zip(POS, REACH)], fontsize=6)
    ax.set_title(title, color=INK, pad=3)
axes[0].set_ylabel("accuracy − t5 vote", labelpad=1)
fig.supxlabel("position of the predicted token (number of test texts reaching it)", fontsize=6.5, y=0.02)
axes[1].legend(loc="lower center", ncol=2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
fig.tight_layout(w_pad=0.8)
fig.savefig(OUT / "ntp_position.png", dpi=DPI)
plt.close(fig)
print("ok:", sorted(p.name for p in OUT.iterdir()))
