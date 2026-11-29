import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.dirname(os.path.abspath(__file__))
from scipy import stats
from load import load
R = load()
R.to_csv(f"{OUT}/runs_by_round.csv", index=False)
KEYS = ["jsd_blind_mean", "jsd_other_mean", "jsd_label_mean", "jsd_mean", "mauve_t5", "mauve_gte"]
EPS_ORDER = ["inf", "4.0", "2.0", "1.0"]; ARMS = ["t5", "ft", "ftt5", "quota", "augpe"]

def ci(x):
    x = np.asarray(x, float); n = len(x)
    h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return x.mean(), h, n

last = R.loc[R.groupby(["eps", "arm", "seed"])["round"].idxmax()]
first = R[R["round"] == 0]
rows = []
for (eps, arm), g in last.groupby(["eps", "arm"]):
    f = first[(first.eps == eps) & (first.arm == arm)].set_index("seed")
    l = g.set_index("seed")
    for k in KEYS:
        d = (l[k] - f[k]).dropna()
        m, h, n = ci(d)
        rows.append(dict(eps=eps, arm=arm, metric=k, round0=f[k].mean(), last=l[k].mean(), last_sd=l[k].std(),
                         last_round=int(g["round"].iloc[0]), change=m, change_ci95=h, n=n))
C = pd.DataFrame(rows)
C.to_csv(f"{OUT}/change_round0_to_last.csv", index=False)

def paired(a, b, eps, rnd=None):
    A = R[(R.eps == eps) & (R.arm == a)]; B = R[(R.eps == eps) & (R.arm == b)]
    if rnd is None:
        A = A.loc[A.groupby("seed")["round"].idxmax()]; B = B.loc[B.groupby("seed")["round"].idxmax()]
    else:
        A, B = A[A["round"] == rnd], B[B["round"] == rnd]
    M = A.set_index("seed")[KEYS + [c for c in R.columns if c.startswith("jsd_") and c not in KEYS]].join(
        B.set_index("seed")[KEYS + [c for c in R.columns if c.startswith("jsd_") and c not in KEYS]], rsuffix="_ref")
    out = []
    for k in [c for c in M.columns if not c.endswith("_ref")]:
        m, h, n = ci((M[k] - M[k + "_ref"]).dropna())
        out.append(dict(comparison=f"{a} - {b}", eps=eps, round="last" if rnd is None else rnd, metric=k, diff=m, ci95=h, n=n,
                        value=M[k].mean(), ref=M[k + "_ref"].mean()))
    return out
P = []
for e in EPS_ORDER:
    P += paired("ft", "t5", e)
P += paired("ftt5", "t5", "4.0") + paired("quota", "t5", "4.0") + paired("augpe", "t5", "4.0", rnd=4)
P = pd.DataFrame(P)
P.to_csv(f"{OUT}/paired_differences.csv", index=False)

pd.set_option("display.width", 220)
fmt = lambda v: f"{v:.3f}"
print("=== round 0 -> last, mean over 5 seeds; change with 95% CI (paired by seed)")
for k in KEYS:
    T = C[C.metric == k].copy()
    T["txt"] = T.apply(lambda r: f"{r.round0:.3f}->{r.last:.3f} ({r.change:+.3f}±{r.change_ci95:.3f})", axis=1)
    print("\n", k); print(T.pivot(index="eps", columns="arm", values="txt").reindex(EPS_ORDER)[[a for a in ARMS if a in T.arm.unique()]].fillna("").to_string())
print("\n=== paired differences (last round; augpe at round 4)")
S = P[P.metric.isin(KEYS)].copy()
S["txt"] = S.apply(lambda r: f"{r['diff']:+.3f}±{r.ci95:.3f}", axis=1)
print(S.pivot_table(index=["comparison", "eps"], columns="metric", values="txt", aggfunc="first")[KEYS].to_string())
