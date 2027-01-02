"""Figures for the external talk (talks/2026-12-19-external/deck.typ), dark style, drawn at their size on the slides.

Inputs (paths from the repo root):
  figures/results-2026-11-17/all_rounds.csv                       PE runs on Nano5 (bioRxiv; Qwen labels)
  results/nano5-2026-11-05/eps4.0/check/knn_recall_per_repeat.csv  k-NN agreement of the vote embeddings
The four Claude-label numbers in annotators.png are copied from the 12/15 advisor deck (Nano5 claude_full/analysis/).
The gte MAUVE numbers in side_effects.png come from talks/2026-12-01/figs/frontier_data.csv (Nano5 check-mauve).

Usage: python make_figs.py [--root REPO_ROOT] [--out FIG_DIR]
Each figure is saved as PNG (400 dpi) with a <name>_data.csv beside it.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, default=HERE.parents[1])
p.add_argument("--out", type=Path, default=HERE / "figs")
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

C_T5, C_Q, C_FT, C_OTH, CUE = "#C8C8C8", "#F0A04B", "#73E2E6", "#8C8C8C", "#8A8A8A"
NAMES = {"word_count": "word count", "sample_size": "sample size", "dominant_data_type": "data type",
         "model_organism": "organism", "research_goal": "research goal", "research_focus_scale": "focus scale",
         "primary_research_area": "research area", "experimental_approach": "approach", "disease_mention": "disease"}
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left",
    "savefig.dpi": 400, "savefig.bbox": "tight",
    "figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
    "text.color": "white", "axes.labelcolor": "white", "axes.edgecolor": "#9A9A9A", "axes.titlecolor": "white",
    "xtick.color": "#9A9A9A", "ytick.color": "#9A9A9A", "xtick.labelcolor": "#D8D8D8", "ytick.labelcolor": "#D8D8D8",
    "legend.labelcolor": "white"})

df = pd.read_csv(args.root / "figures/results-2026-11-17/all_rounds.csv")
df["lam"] = df["lam"].astype(float)
r = np.arange(5)


def arm(eps, a, lam):
    return df[(df.eps == eps) & (df.arm == a) & (df.lam == lam)]


def per_round(a, l, col, eps="eps4.0"):
    g = arm(eps, a, l).groupby("round")[col]
    m, s, n = g.mean(), g.std(ddof=1), g.count()
    return m.values, (stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)).values, n.values


def cue(ax, text, loc):
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, color=CUE)


def save(fig, name, data):
    fig.savefig(args.out / f"{name}.png")
    plt.close(fig)
    data.to_csv(args.out / f"{name}_data.csv", index=False)


# slide 4: drift under the original vote
m, hh, _ = per_round("maple", 0.0, "mauve")
mb, hb, _ = per_round("maple", 0.0, "jsd_blind_mean")
mo, ho, _ = per_round("maple", 0.0, "jsd_other_mean")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.11, 1.65), gridspec_kw=dict(wspace=0.55))
a1.fill_between(r, m - hh, m + hh, color=C_T5, alpha=0.2, lw=0)
a1.plot(r, m, color=C_T5, marker="o", ms=3.5, lw=1.6)
a1.set(xlabel="PE round", ylabel="MAUVE", xticks=r, ylim=(0.5, 0.85))
a1.set_title("Quality score")
cue(a1, "↑ higher = better", "lower right")
a2.fill_between(r, mb - hb, mb + hb, color="white", alpha=0.2, lw=0)
a2.plot(r, mb, color="white", marker="o", ms=3.5, lw=1.6)
a2.fill_between(r, mo - ho, mo + ho, color=C_OTH, alpha=0.3, lw=0)
a2.plot(r, mo, color=C_OTH, marker="s", ms=3, lw=1.3, ls="--")
a2.set(xlabel="PE round", ylabel="Gap to real data (JSD)", xticks=r, ylim=(0, 0.32))
a2.set_title("Attribute gap")
a2.text(4.25, mb[-1], "data type,\nsample size,\nword count", color="white", va="center", fontsize=8.5)
a2.text(4.25, mo[-1], "6 other\nattributes", color="#B0B0B0", va="center", fontsize=8.5)
cue(a2, "↓ lower = better", "upper left")
save(fig, "drift_t5", pd.DataFrame(dict(round=r, mauve=m, mauve_ci95=hh, blind_jsd=mb, blind_ci95=hb,
                                        other_jsd=mo, other_ci95=ho)))

# slides 5 and 8: k-NN agreement
k = pd.read_csv(args.root / "results/nano5-2026-11-05/eps4.0/check/knn_recall_per_repeat.csv")
kk = k.groupby(["attribute", "arm"]).knn_kappa.mean().unstack()
order = kk["t5"].sort_values().index.tolist()
blind3 = order[:3]
y = np.arange(len(order))[::-1]
for name, with_ft, h in [("knn_t5", False, 2.05), ("knn_t5_ft", True, 1.7)]:
    fig, ax = plt.subplots(figsize=(2.03, h))
    ax.axhspan(y[2] - 0.5, y[0] + 0.5, color="#2B2B2B", lw=0, zorder=0)
    handles = []
    if with_ft:
        for yi, a in zip(y, order):
            ax.plot([kk.loc[a, "t5"], kk.loc[a, "normsoftmax"]], [yi, yi], color="#6A6A6A", lw=1, zorder=1)
        h_ft = ax.scatter(kk.loc[order, "normsoftmax"], y, color=C_FT, marker="^", s=22, zorder=3, label="fine-tuned")
    h_t5 = ax.scatter(kk.loc[order, "t5"], y, color=C_T5, marker="o", s=18, zorder=3, label="original")
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[a] for a in order])
    for t, a in zip(ax.get_yticklabels(), order):
        if a in blind3:
            t.set_fontweight("bold")
            t.set_color("white")
    ax.set_xlim(-0.03, 0.78)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xlabel("k-NN agreement κ")
    ax.text(0.76, y[1], "blind", color="#B0B0B0", fontsize=8, ha="right", va="center")
    if with_ft:
        ax.legend(handles=[h_t5, h_ft], loc="lower left", fontsize=8, handletextpad=0.2, borderaxespad=0.2,
                  labelspacing=0.3)
    cols = ["t5", "normsoftmax"] if with_ft else ["t5"]
    save(fig, name, kk.loc[order, cols].reset_index().assign(blind=lambda d: d.attribute.isin(blind3)))

# slide 10: the two fixes
ARMS = [("original", "maple", 0.0, C_T5, "o"), ("quota (λ = 0.5)", "classifier", 0.5, C_Q, "s"),
        ("fine-tuned", "maple-ft", 0.0, C_FT, "^")]
attrs3 = ["word_count", "dominant_data_type", "sample_size"]
rows = []
fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.66, 1.45), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.85))
for lab, a, l, c, mk in ARMS:
    mm, h2, n = per_round(a, l, "jsd_blind_mean")
    a1.fill_between(r, mm - h2, mm + h2, color=c, alpha=0.2, lw=0)
    a1.plot(r, mm, color=c, marker=mk, ms=3.5, lw=1.6)
    a1.text(4.25, mm[-1], lab.replace(" (", "\n("), color=c, va="center", fontsize=8.5)
    d = arm("eps4.0", a, l)
    d = d[d["round"] == 4]
    for at in attrs3:
        x = d[f"jsd_{at}"]
        rows.append(dict(arm=lab, attribute=at, round=4, jsd=x.mean(),
                         ci95=stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)), n=len(x)))
    for t in r:
        rows.append(dict(arm=lab, attribute="blind_mean", round=t, jsd=mm[t], ci95=h2[t], n=n[t]))
R = pd.DataFrame(rows)
a1.set(xlabel="PE round", ylabel="Blind-attribute gap (JSD)", xticks=r, ylim=(0, 0.32))
a1.set_title("Mean of the 3 blind attributes")
cue(a1, "↓ lower = better", "upper left")
for i, (lab, a, l, c, mk) in enumerate(ARMS):
    s = R[(R.arm == lab) & (R.attribute != "blind_mean")].set_index("attribute").loc[attrs3]
    a2.errorbar(np.arange(3) + (i - 1) * 0.22, s.jsd, yerr=s.ci95, fmt=mk, color=c, ms=4, lw=1, capsize=0,
                label=lab.split(" (")[0])
a2.set_xticks(range(3))
a2.set_xticklabels(["word\ncount", "data\ntype", "sample\nsize"])
a2.set(ylabel="Gap at round 4", ylim=(0, 0.62), yticks=[0, 0.2, 0.4, 0.6], xlim=(-0.5, 2.5))
a2.set_title("Each blind attribute")
a2.legend(loc="upper right", fontsize=8, handletextpad=0.1, borderaxespad=0.0, labelspacing=0.25)
save(fig, "fixes_rounds", R)

# slide 11: Qwen vs Claude labels
q_t5 = per_round("maple", 0.0, "jsd_blind_mean")[0]
q_ft = per_round("maple-ft", 0.0, "jsd_blind_mean")[0]
D = pd.DataFrame([
    dict(annotator="Qwen2.5-7B", vote="original", round0=q_t5[0], last_round=q_t5[4], source="all_rounds.csv"),
    dict(annotator="Qwen2.5-7B", vote="fine-tuned", round0=q_ft[0], last_round=q_ft[4], source="all_rounds.csv"),
    dict(annotator="Claude Haiku 5.5", vote="original", round0=0.134, last_round=0.264,
         source="12/15 deck, claude_full/analysis"),
    dict(annotator="Claude Haiku 5.5", vote="fine-tuned", round0=0.177, last_round=0.092,
         source="12/15 deck, claude_full/analysis"),
])
fig, axs = plt.subplots(1, 2, figsize=(2.12, 2.05), sharey=True, gridspec_kw=dict(wspace=0.18))
for ax, ann, ttl in zip(axs, ["Qwen2.5-7B", "Claude Haiku 5.5"], ["Qwen labels", "Claude labels"]):
    for vote, c, mk in [("original", C_T5, "o"), ("fine-tuned", C_FT, "^")]:
        rr = D[(D.annotator == ann) & (D.vote == vote)].iloc[0]
        ax.plot([0, 1], [rr["round0"], rr["last_round"]], color=c, marker=mk, ms=4, lw=1.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["round 0", "last"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_title(ttl)
axs[0].set(ylabel="Blind-attribute gap (JSD)", ylim=(0, 0.32))
axs[1].text(1.38, D.iloc[2]["last_round"], "original", color=C_T5, va="center", fontsize=8.5)
axs[1].text(1.38, D.iloc[3]["last_round"], "fine-tuned", color=C_FT, va="center", fontsize=8.5)
save(fig, "annotators", D)
# slide 13: blind gap per round at each ε (T = 2 at ε 1, 4 at ε 2 and 4, 9 at ε ∞)
EPS = ["eps1.0", "eps2.0", "eps4.0", "epsinf"]
ELAB = {"eps1.0": "ε = 1", "eps2.0": "ε = 2", "eps4.0": "ε = 4", "epsinf": "ε = ∞"}
rows = []
for e in EPS:
    for a, lab in [("maple", "original"), ("maple-ft", "fine-tuned")]:
        g = arm(e, a, 0.0).groupby("round").jsd_blind_mean
        m_, s_, n_ = g.mean(), g.std(ddof=1), g.count()
        for t in m_.index:
            rows.append(dict(eps=e, vote=lab, round=int(t), blind_jsd=m_[t],
                             ci95=stats.t.ppf(0.975, n_[t] - 1) * s_[t] / np.sqrt(n_[t]), n=n_[t]))
E = pd.DataFrame(rows)
fig = plt.figure(figsize=(5.4, 1.75))
gs = fig.add_gridspec(1, 4, width_ratios=[0.8, 1.1, 1.1, 2.0], wspace=0.08)
axs = [fig.add_subplot(gs[0, 0])]
axs += [fig.add_subplot(gs[0, i], sharey=axs[0]) for i in (1, 2, 3)]
for ax, e in zip(axs, EPS):
    for lab, c, mk in [("original", C_T5, "o"), ("fine-tuned", C_FT, "^")]:
        d = E[(E.eps == e) & (E.vote == lab)]
        ax.fill_between(d["round"], d.blind_jsd - d.ci95, d.blind_jsd + d.ci95, color=c, alpha=0.2, lw=0)
        ax.plot(d["round"], d.blind_jsd, color=c, marker=mk, ms=3, lw=1.5)
        if e == "epsinf":
            ax.text(9.5, d.blind_jsd.iloc[-1], lab, color=c, va="center", fontsize=8.5)
    L = E[E.eps == e]["round"].max()
    ax.set_xticks(range(0, L + 1, 1 if L <= 4 else 3))
    ax.set_xlim(-0.4, L + 0.4)
    ax.set_title(ELAB[e])
    if ax is not axs[0]:
        ax.tick_params(labelleft=False)
axs[0].set(ylim=(0, 0.33), yticks=[0, 0.1, 0.2, 0.3], ylabel="Blind-attribute gap (JSD)")
x0, x1 = axs[0].get_position().x0, axs[3].get_position().x1
fig.text((x0 + x1) / 2, -0.07, "PE round", ha="center", va="top", fontsize=9)
cue(axs[3], "↓ lower = better", "lower left")
save(fig, "eps_rounds", E)

# slide 14: other attributes per round, and gte MAUVE vs blind gap at ε 4 (quota λ sweep, fine-tuned vote)
rows = []
for lab, a, l, c, mk in ARMS:
    m_, h_, n_ = per_round(a, l, "jsd_other_mean")
    rows += [dict(arm=lab, round=t, other_jsd=m_[t], ci95=h_[t], n=n_[t]) for t in r]
O = pd.DataFrame(rows)
O.to_csv(args.out / "side_effects_other_data.csv", index=False)
# gte MAUVE (last round, markdown stripped) per arm, from the 12/01 deck's frontier data (computed on Nano5, check-mauve-2026-11-30)
prev = pd.read_csv(args.root / "talks/2026-12-01/figs/frontier_data.csv").set_index("arm")
PTS = [("original", "maple", 0.0, "t5"), ("original", "classifier", 0.25, "t5 + quota 0.25"),
       ("original", "classifier", 0.5, "t5 + quota 0.5"), ("original", "classifier", 0.75, "t5 + quota 0.75"),
       ("original", "classifier", 1.0, "t5 + quota 1"), ("fine-tuned", "maple-ft", 0.0, "ft"),
       ("fine-tuned", "classifier-ft", 0.5, "ft + quota 0.5"), ("fine-tuned", "classifier-ft", 1.0, "ft + quota 1")]
rows = []
for vote, a, l, key in PTS:
    x = arm("eps4.0", a, l).query("round == 4").jsd_blind_mean
    rows.append(dict(vote=vote, lam=l, csv_arm=a, blind_jsd=x.mean(), n=len(x), mauve_gte=prev.loc[key, "gte_clean"]))
FR = pd.DataFrame(rows)
FR["mauve_source"] = "talks/2026-12-01/figs/frontier_data.csv (gte_clean)"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.2, 1.85), gridspec_kw=dict(width_ratios=[0.9, 1.35], wspace=0.95))
for lab, a, l, c, mk in ARMS:
    d = O[O.arm == lab]
    a1.fill_between(d["round"], d.other_jsd - d.ci95, d.other_jsd + d.ci95, color=c, alpha=0.2, lw=0)
    a1.plot(d["round"], d.other_jsd, color=c, marker=mk, ms=3.5, lw=1.5)
    a1.text(4.25, d.other_jsd.iloc[-1], lab.replace(" (", "\n("), color=c, va="center", fontsize=8.5)
a1.set(xlabel="PE round", ylabel="Gap, 6 other attributes", xticks=r, ylim=(0.06, 0.13), yticks=[0.06, 0.08, 0.10, 0.12])
a1.set_title("Other attributes")
cue(a1, "↓ lower = better", "lower left")
t5c, ftc = FR[FR.vote == "original"], FR[FR.vote == "fine-tuned"]
a2.plot(t5c.blind_jsd, t5c.mauve_gte, color=C_Q, lw=1.3, zorder=1)
a2.plot(ftc.blind_jsd, ftc.mauve_gte, color=C_FT, lw=1.3, zorder=1)
a2.scatter(t5c.blind_jsd[1:], t5c.mauve_gte[1:], color=C_Q, marker="s", s=16, zorder=2)
a2.scatter(t5c.blind_jsd[:1], t5c.mauve_gte[:1], color=C_T5, marker="o", s=20, zorder=3)
a2.scatter(ftc.blind_jsd[:1], ftc.mauve_gte[:1], color=C_FT, marker="^", s=26, zorder=3)
a2.scatter(ftc.blind_jsd[1:], ftc.mauve_gte[1:], facecolor="black", edgecolor=C_FT, marker="s", s=16, lw=1, zorder=2)
lab_t5 = {0.0: (0.006, 0.0, "left", "0"), 0.25: (0.0, 0.017, "center", "0.25"), 0.5: (0.0, 0.017, "center", "0.5"),
          0.75: (0.006, -0.016, "left", "0.75"), 1.0: (0.007, 0.0, "left", "1")}
for _, q_ in t5c.iterrows():
    dx, dy, ha, s_ = lab_t5[q_.lam]
    a2.text(q_.blind_jsd + dx, q_.mauve_gte + dy, s_, color=C_Q if q_.lam > 0 else C_T5, fontsize=8, ha=ha, va="center")
lab_ft = {0.0: (-0.007, -0.004, "right", "0"), 0.5: (0.007, 0.014, "left", "0.5"), 1.0: (-0.007, 0.0, "right", "1")}
for _, q_ in ftc.iterrows():
    dx, dy, ha, s_ = lab_ft[q_.lam]
    a2.text(q_.blind_jsd + dx, q_.mauve_gte + dy, s_, color=C_FT, fontsize=8, ha=ha, va="center")
a2.text(0.305, 0.565, "original vote\n+ quota λ", color=C_Q, fontsize=8.5, ha="right", va="center")
a2.text(0.138, 0.775, "fine-tuned vote\n+ quota λ", color=C_FT, fontsize=8.5, ha="left", va="center")
a2.set(xlim=(0.055, 0.31), xticks=[0.1, 0.2, 0.3], ylim=(0.5, 0.83), yticks=[0.5, 0.6, 0.7, 0.8],
       xlabel="Blind gap (JSD) ↓", ylabel="MAUVE (gte) ↑")
a2.set_title("MAUVE–JSD frontier")
save(fig, "side_effects", FR)
(args.out / "side_effects_data.csv").rename(args.out / "side_effects_frontier_data.csv")

print("saved to", args.out)
