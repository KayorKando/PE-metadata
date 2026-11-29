"""Figures for the OpenReview runs (2026-11-20). Data behind each figure is written next to it as CSV."""
import os, sys
import numpy as np, pandas as pd, matplotlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load import load

OUT = os.path.dirname(os.path.abspath(__file__))
SURF, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#898781", "#e6e5e1"
ARMS = {"t5": ("MAPLE, t5 vote", "#2a78d6", "o"), "ft": ("MAPLE, ft vote (SciBERT)", "#eb6834", "s"),
        "ftt5": ("MAPLE, ft vote (sentence-t5)", "#1baf7a", "^"), "quota": ("MAPLE, t5 vote + quota λ=0.5", "#eda100", "D"),
        "augpe": ("Aug-PE", "#e87ba4", "v")}
EPS = [("inf", "ε = ∞"), ("4.0", "ε = 4"), ("2.0", "ε = 2"), ("1.0", "ε = 1")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})

R = load()
S = R.groupby(["eps", "arm", "round"]).agg(**{f"{k}_{s}": (k, s) for k in
      ["jsd_blind_mean", "jsd_other_mean", "jsd_label_mean", "jsd_word_count", "mauve_t5", "mauve_gte"] for s in ("mean", "std")},
      n=("seed", "count")).reset_index()
S.to_csv(f"{OUT}/fig1_drift_curves_data.csv", index=False)

# ---------- figure 1: drift curves ----------
rows = [("jsd_blind_mean", "JSD, blind attributes ↓"), ("jsd_other_mean", "JSD, other attributes ↓"),
        ("mauve_t5", "MAUVE, sentence-t5 ↑"), ("mauve_gte", "MAUVE, gte ↑")]
fig, axes = plt.subplots(len(rows), len(EPS), figsize=(12, 9.2), sharey="row", sharex="col")
for j, (e, et) in enumerate(EPS):
    for i, (k, kt) in enumerate(rows):
        ax = axes[i, j]
        for a, (lab, col, mk) in ARMS.items():
            s = S[(S.eps == e) & (S.arm == a)].sort_values("round")
            if not len(s):
                continue
            ax.fill_between(s["round"], s[f"{k}_mean"] - s[f"{k}_std"], s[f"{k}_mean"] + s[f"{k}_std"], color=col, alpha=0.15, lw=0)
            ax.plot(s["round"], s[f"{k}_mean"], color=col, lw=2, marker=mk, ms=4.5, label=lab)
        if i == 0:
            ax.set_title(et, fontsize=10, color=INK)
        if j == 0:
            ax.set_ylabel(kt)
        if i == len(rows) - 1:
            ax.set_xlabel("PE round")
handles, labels = axes[0, 1].get_legend_handles_labels()
from matplotlib.ticker import MaxNLocator
for ax in axes.flat:
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
fig.suptitle("OpenReview: attribute drift and MAUVE per PE round (mean ± sd over 5 seeds; blind = word_count, primary_weakness, primary_strength)",
             y=0.995, fontsize=10, color=INK)
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=5, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(f"{OUT}/fig1_drift_curves.png", dpi=170)
plt.close(fig)

# ---------- figure 2: per-attribute JSD at the last round, eps 4 ----------
attrs = [("word_count", "word count *"), ("primary_strength", "primary strength *"), ("primary_weakness", "primary weakness *"),
         ("keywords_group_1", "keywords 1"), ("keywords_group_2", "keywords 2"), ("keywords_group_3", "keywords 3"),
         ("area", "area †"), ("recommendation", "recommendation †"), ("novelty_assessment", "novelty ‡"),
         ("primary_contribution_type", "contribution type ‡"), ("reviewer_tone", "reviewer tone ‡"),
         ("clarity_and_presentation_quality", "clarity ‡"), ("actionability_of_feedback", "actionability ‡")]
E4 = R[R.eps == "4.0"]
last = E4.loc[E4.groupby(["arm", "seed"])["round"].idxmax()]
r4 = E4[(E4["round"] == 4)]
rows2 = []
for a in ARMS:
    for at, _ in attrs:
        g = last[last.arm == a][f"jsd_{at}"]; g4 = r4[r4.arm == a][f"jsd_{at}"]; g0 = E4[(E4.arm == a) & (E4["round"] == 0)][f"jsd_{at}"]
        rows2.append(dict(arm=a, attribute=at, round0_mean=g0.mean(), round4_mean=g4.mean(), round4_sd=g4.std(),
                          last_mean=g.mean(), last_sd=g.std(), last_round=int(last[last.arm == a]["round"].max())))
D2 = pd.DataFrame(rows2); D2.to_csv(f"{OUT}/fig2_per_attribute_eps4_data.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 6.4))
y = np.arange(len(attrs))[::-1]
off = np.linspace(-0.3, 0.3, len(ARMS))
t0 = D2[D2.arm == "t5"].set_index("attribute").round0_mean
ax.scatter([t0[at] for at, _ in attrs], y, marker="|", s=160, color=MUTED, zorder=2, label="round 0 (MAPLE, t5 vote)")
for o, (a, (lab, col, mk)) in zip(off, ARMS.items()):
    d = D2[D2.arm == a].set_index("attribute")
    x = [d.loc[at, "round4_mean"] for at, _ in attrs]; xe = [d.loc[at, "round4_sd"] for at, _ in attrs]
    ax.errorbar(x, y + o, xerr=xe, fmt=mk, color=col, ms=5, elinewidth=1, capsize=0, label=lab + " (round 4)", zorder=3)
ax.set_yticks(y); ax.set_yticklabels([t for _, t in attrs])
ax.set_xlabel("JSD to the real test set (Qwen labels on both sides) ↓")
ax.set_title("ε = 4, round 4, per attribute (mean ± sd over 5 seeds)", fontsize=10, color=INK)
ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.text(0.01, 0.005, "* blind (quota target)   † class of the vote (area × recommendation)   ‡ not in the generation metadata",
         fontsize=7.5, color="#52514e")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(f"{OUT}/fig2_per_attribute_eps4.png", dpi=170)
plt.close(fig)

# ---------- figure 3: text form over rounds, eps 4 ----------
T = pd.read_csv(f"{OUT}/text_stats_by_round.csv")
real = T[T.arm == "real"].iloc[0]
T = T[T.arm != "real"].copy()
T["arm"] = T.arm.map({"maple": "t5", "maple-ft": "ft", "maple-ftt5": "ftt5", "qwen": "quota", "augpe": "augpe"})
T3 = T.groupby(["eps", "arm", "round"])[["words_mean", "share_over_800", "share_markdown_bold", "share_markdown_heading"]].agg(["mean", "std"])
T3.columns = [f"{a}_{b}" for a, b in T3.columns]; T3 = T3.reset_index()
T3.to_csv(f"{OUT}/fig3_text_form_data.csv", index=False)
panels = [("words_mean", "mean length (words)"), ("share_markdown_bold", "share of texts with **bold**"),
          ("share_markdown_heading", "share of texts with # headings")]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (k, kt) in zip(axes, panels):
    for a, (lab, col, mk) in ARMS.items():
        s = T3[(T3.eps == "4.0") & (T3.arm == a)].sort_values("round")
        ax.plot(s["round"], s[f"{k}_mean"], color=col, lw=2, marker=mk, ms=4.5, label=lab)
    ax.axhline(real[k], color=MUTED, ls="--", lw=1.2)
    ax.annotate("real test set", (ax.get_xlim()[1], real[k]), xytext=(-4, 4), textcoords="offset points", ha="right",
                fontsize=7.5, color="#52514e")
    ax.set_title(kt, fontsize=10, color=INK); ax.set_xlabel("PE round")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
axes[0].legend(fontsize=7.5, frameon=False)
fig.suptitle("ε = 4: form of the survivors per round (mean over 5 seeds)", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_text_form_eps4.png", dpi=170)
plt.close(fig)
print("ok")
