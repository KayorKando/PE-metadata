"""2026-11-17 analysis: Aug-PE drift vs MAPLE, ftt5 lr 1e-4, length-matched MAUVE sample sizes.

Run from the repo root:  python figures/results-2026-11-17/an.py
Reads results/nano5-2026-11-16/ (rsync of Nano5, without round_*.csv). Writes the CSVs next to this file:
  all_rounds.csv          every run x round (lambda = 0 and the rest), Aug-PE included (method = augpe)
  attr_rounds.csv         mean / sd / n per method x round x attribute (Aug-PE eps 4, MAPLE t5 eps 4 and eps inf)
  attr_levels.csv         per attribute: first round, round 4, last round of each method, and the change
  vote_only_step.csv      Aug-PE: prior (random 2,000 of the pool) -> round 0 (top-K of the same pool), paired by seed
  ftt5_rounds.csv         eps 4, lambda 0: every vote embedding per round
  ftt5_paired.csv         eps 4, lambda 0, last round: arm - t5 and arm - ft BiomedBERT, paired by seed
  lenmatch_n.csv          length-matched gpt2-large MAUVE with the number of rows it was scored on
  lenmatch_fit.csv        MAUVE ~ 1 + log n + [ft family], cluster-robust by run; arm means inside n bins
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as T

HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "results" / "nano5-2026-11-16"
ATTRS = ["primary_research_area", "model_organism", "experimental_approach", "dominant_data_type",
         "research_focus_scale", "disease_mention", "sample_size", "research_goal", "word_count"]
BLIND = ["word_count", "sample_size", "dominant_data_type"]


def extra_mauve(d):
    ex = {}
    for g in d.glob("mauve_*.jsonl"):
        lm = g.stem.endswith("-lenmatch")
        for l in g.read_text().splitlines():
            if not l.strip():
                continue
            e = json.loads(l)
            x = ex.setdefault(e["round"], {})
            x.update({k: v for k, v in e.items() if k.startswith("mauve_")})
            if lm:
                x.update(lenmatch_n=e.get("n"), lenmatch_n_matched=e.get("n_matched"),
                         lenmatch_covered=e.get("test_mass_covered"))
    return ex


def load():
    rows = []
    for f in R.glob("eps*/*/lam*/metrics.jsonl"):
        m = re.match(r"lam([0-9.]+)(?:_seed(\d+))?$", f.parent.name)
        ex = extra_mauve(f.parent)
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            r.update(ex.get(r["round"], {}))
            r.update(method="maple", eps=f.parent.parent.parent.name, arm=f.parent.parent.name,
                     lam=float(m.group(1)), seed=int(m.group(2) or 0))
            rows.append(r)
    for f in R.glob("augpe/eps*/seed*/metrics.jsonl"):
        s = int(f.parent.name[4:])
        ex = extra_mauve(f.parent)
        base = dict(method="augpe", eps=f.parent.parent.name, arm="augpe", lam=0.0, seed=s)
        p = json.loads((f.parent / "prior_metrics.json").read_text())
        rows.append({**p, "round": -1, **base})
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            r.update(ex.get(r["round"], {}))
            r.update(base)
            rows.append(r)
    D = pd.DataFrame(rows)
    return D.groupby(["method", "eps", "arm", "lam", "seed", "round"], sort=False).tail(1).reset_index(drop=True)


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    return x.mean(), (T.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan), n


def main():
    D = load()
    D.to_csv(HERE / "all_rounds.csv", index=False)
    Z = D[D.lam == 0]

    # ---------- 1. Aug-PE vs MAPLE (t5 vote), per attribute ----------
    groups = {"Aug-PE eps4": Z[(Z.method == "augpe") & (Z.eps == "eps4.0")],
              "MAPLE-t5 eps4": Z[(Z.arm == "maple") & (Z.eps == "eps4.0")],
              "MAPLE-t5 epsinf": Z[(Z.arm == "maple") & (Z.eps == "epsinf")]}
    keys = [f"jsd_{a}" for a in ATTRS] + ["jsd_blind_mean", "jsd_other_mean", "jsd_mean", "mauve", "mauve_gpt2-large"]
    out = []
    for name, g in groups.items():
        for k in keys:
            if k not in g:
                continue
            s = g.groupby("round")[k].agg(["mean", "std", "count"]).reset_index()
            s = s[s["count"] > 0]
            out += [dict(group=name, metric=k, round=int(r["round"]), mean=r["mean"], sd=r["std"], n=int(r["count"]))
                    for _, r in s.iterrows()]
    A = pd.DataFrame(out)
    A.to_csv(HERE / "attr_rounds.csv", index=False)

    def val(group, metric, rnd):
        x = A[(A.group == group) & (A.metric == metric) & (A["round"] == rnd)]
        return float(x["mean"].iloc[0]) if len(x) else np.nan

    lev = []
    for a in ATTRS:
        k = f"jsd_{a}"
        row = dict(attribute=a, blind=a in BLIND,
                   augpe_prior=val("Aug-PE eps4", k, -1), augpe_r0=val("Aug-PE eps4", k, 0),
                   augpe_r4=val("Aug-PE eps4", k, 4), augpe_r9=val("Aug-PE eps4", k, 9),
                   maple4_r0=val("MAPLE-t5 eps4", k, 0), maple4_r4=val("MAPLE-t5 eps4", k, 4),
                   mapleinf_r0=val("MAPLE-t5 epsinf", k, 0), mapleinf_r4=val("MAPLE-t5 epsinf", k, 4),
                   mapleinf_r9=val("MAPLE-t5 epsinf", k, 9))
        # paired change round 0 -> last round, per method
        for name, last, tag in [("Aug-PE eps4", 9, "augpe"), ("MAPLE-t5 eps4", 4, "maple4"), ("MAPLE-t5 epsinf", 9, "mapleinf")]:
            g = groups[name]
            p = g.pivot_table(index="seed", columns="round", values=k)
            m, c, n = ci(p[last] - p[0])
            row.update({f"{tag}_change": m, f"{tag}_change_ci95": c})
        lev.append(row)
    LV = pd.DataFrame(lev)
    LV.to_csv(HERE / "attr_levels.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    print("== per attribute levels ==")
    print(LV.round(3).to_string(index=False))

    # vote-only step in Aug-PE: prior -> round 0
    g = groups["Aug-PE eps4"]
    vo = []
    for k in [f"jsd_{a}" for a in ATTRS] + ["jsd_blind_mean", "jsd_other_mean", "mauve"]:
        p = g.pivot_table(index="seed", columns="round", values=k)
        m, c, n = ci(p[0] - p[-1])
        vo.append(dict(metric=k, prior=p[-1].mean(), round0=p[0].mean(), change=m, ci95=c, n=n))
    VO = pd.DataFrame(vo)
    VO.to_csv(HERE / "vote_only_step.csv", index=False)
    print("== Aug-PE vote-only step (prior -> round 0) ==")
    print(VO.round(4).to_string(index=False))
    pk = [c for c in g.columns if c.startswith("jsd_prior_")]
    print("== Aug-PE distance to the LLM prior per round (mean over seeds) ==")
    print(g[g["round"] >= 0].groupby("round")[["jsd_prior_word_count", "jsd_prior_dominant_data_type", "jsd_prior_sample_size",
                                                "jsd_prior_research_goal", "jsd_prior_blind_mean", "jsd_prior_other_mean"]].mean().round(3).to_string())

    # ---------- 2. ftt5 lr 1e-4 ----------
    E = Z[(Z.eps == "eps4.0") & (Z.method == "maple")]
    arms = ["maple", "maple-ftt5", "maple-ftt5_lr1e-4", "maple-ft", "maple-fts1", "maple-fts2"]
    mk = ["jsd_blind_mean", "jsd_other_mean", "jsd_mean", "mauve", "mauve_gpt2-large"] + [f"jsd_{a}" for a in ATTRS]
    Fr = (E[E.arm.isin(arms)].groupby(["arm", "round"])[mk].agg(["mean", "std"]))
    Fr.columns = [f"{a}_{b}" for a, b in Fr.columns]
    Fr = Fr.reset_index()
    Fr.to_csv(HERE / "ftt5_rounds.csv", index=False)
    print("== eps 4, lambda 0, per round ==")
    print(Fr.pivot(index="round", columns="arm", values="jsd_blind_mean_mean")[arms].round(4).to_string())
    last = E[E["round"] == 4]
    pr = []
    for arm in arms[1:]:
        for base in ["maple", "maple-ft"]:
            if arm == base:
                continue
            a = last[last.arm == arm].set_index("seed"); b = last[last.arm == base].set_index("seed")
            s = a.index.intersection(b.index)
            for k in mk:
                m, c, n = ci(a.loc[s, k] - b.loc[s, k])
                pr.append(dict(arm=arm, minus=base, metric=k, mean=m, ci95=c, n=n))
    P = pd.DataFrame(pr)
    P.to_csv(HERE / "ftt5_paired.csv", index=False)
    show = P[P.metric.isin(["jsd_blind_mean", "jsd_other_mean", "mauve", "mauve_gpt2-large", "jsd_word_count",
                            "jsd_dominant_data_type", "jsd_sample_size", "jsd_research_goal"])]
    print("== paired differences at round 4 ==")
    print(show.assign(cell=[f"{m:+.3f}±{c:.3f}" for m, c in zip(show["mean"], show.ci95)])
          .pivot_table(index=["arm", "minus"], columns="metric", values="cell", aggfunc="first").to_string())
    print("== last round absolute (mean over seeds) ==")
    print(last[last.arm.isin(arms)].groupby("arm")[["jsd_blind_mean", "jsd_other_mean", "mauve", "mauve_gpt2-large",
                                                     "jsd_word_count", "jsd_dominant_data_type", "jsd_sample_size",
                                                     "jsd_research_goal"]].mean().loc[arms].round(4).to_string())

    # ---------- 3. length-matched MAUVE and its sample size ----------
    L = Z[(Z.method == "maple") & Z["mauve_gpt2-large-lenmatch"].notna()].copy()
    L["family"] = np.where(L.arm == "maple", "t5", "ft")
    S = L.groupby(["eps", "arm", "round"]).agg(mauve_lenmatch_mean=("mauve_gpt2-large-lenmatch", "mean"),
                                               mauve_lenmatch_sd=("mauve_gpt2-large-lenmatch", "std"),
                                               n_mean=("lenmatch_n", "mean"), n_min=("lenmatch_n", "min"),
                                               n_max=("lenmatch_n", "max"), n_matched_mean=("lenmatch_n_matched", "mean"),
                                               runs=("seed", "count")).reset_index()
    S.to_csv(HERE / "lenmatch_n.csv", index=False)
    L[["eps", "arm", "family", "seed", "round", "mauve_gpt2-large-lenmatch", "mauve_gpt2-large", "lenmatch_n",
       "lenmatch_n_matched", "lenmatch_covered"]].to_csv(HERE / "lenmatch_points.csv", index=False)
    y = L["mauve_gpt2-large-lenmatch"].values
    X = np.column_stack([np.ones(len(L)), np.log(L.lenmatch_n), (L.family == "ft").astype(float)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    cl = (L.eps + "/" + L.arm + "/" + L.seed.astype(str)).values
    meat = np.zeros((3, 3))
    for c in np.unique(cl):
        u = X[cl == c].T @ res[cl == c]
        meat += np.outer(u, u)
    G = len(np.unique(cl))
    se = np.sqrt(np.diag(XtXi @ meat @ XtXi * G / (G - 1)))
    fit = [dict(kind="ols", term=t_, coef=c_, se_cluster=s_, rows=len(L), clusters=G,
                r2=1 - res.var() / y.var(), corr_mauve_logn=np.corrcoef(y, X[:, 1])[0, 1])
           for t_, c_, s_ in zip(["intercept", "log_n", "ft_family"], b, se)]
    L["nbin"] = pd.cut(L.lenmatch_n, [0, 40, 80, 130, 250, 499, 500], labels=["<=40", "41-80", "81-130", "131-250", "251-499", "500"])
    for (nb, fam), g2 in L.groupby(["nbin", "family"], observed=True):
        fit.append(dict(kind="bin", term=f"n {nb} / {fam}", coef=g2["mauve_gpt2-large-lenmatch"].mean(),
                        se_cluster=g2["mauve_gpt2-large-lenmatch"].std(), rows=len(g2)))
    pd.DataFrame(fit).to_csv(HERE / "lenmatch_fit.csv", index=False)
    print("== length-matched MAUVE ==")
    print(pd.DataFrame(fit).round(4).to_string(index=False))
    print(S[S.eps == "eps4.0"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
