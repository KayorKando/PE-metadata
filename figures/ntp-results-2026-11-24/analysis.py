"""NTP results (Nano5, 2026-11-23): tables behind the talk of 2026-11-24.

Reads results/nano5-ntp/ntp (downstream/ntp.py output) and the Qwen-labelled test set. Writes, next to this file:
  arms.csv            per arm x variant x round: mean / sd over PE seeds of ntp_acc, loss, train texts, tokens, epochs,
                      and the paired difference to the t5 vote (maple, lambda 0) with the 95% t-interval
  position.csv        accuracy per predicted-token position bucket, and its paired difference to t5
  positions_0_255.csv accuracy over positions 0-255 only (trained by every variant, len256 included), paired to t5
  tail_head.csv       per Qwen attribute (and bioRxiv category): accuracy on tail / head test texts, the paired
                      difference to t5 in each, and (tail diff - head diff) with its 95% t-interval
Tail classes: tail_classes() of downstream/summarize_ntp.py (smallest classes summing to <= 20 % of the test set,
each >= 10 test texts). 'rare' texts are left out of both groups.
    python figures/ntp-results-2026-11-24/analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from downstream.summarize_ntp import class_groups  # noqa: E402

ROOT = REPO / "results/nano5-ntp/ntp"
TEST = REPO / "results/nano5-2026-11-16/test_ref_qwen.csv"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
ARM = {("maple", 0.0): "t5", ("maple-ft", 0.0): "ft", ("classifier", 0.5): "quota0.5", ("classifier", 1.0): "quota1",
       ("augpe", None): "augpe", ("real", None): "real", ("pool_eps4.0", None): "pool"}
POS = ["0-127", "128-255", "256-383", "384-511"]


def arm_of(r):
    lam = None if pd.isna(r["lam"]) else float(r["lam"])
    return ARM.get((r["arm"], lam), f"{r['arm']}{'' if lam is None else lam}")


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    return (x.mean(), x.std(ddof=1) if n > 1 else np.nan,
            T975.get(n - 1, 1.96) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan, n)


runs = []
for f in sorted(ROOT.rglob("result.json")):
    r = json.loads(f.read_text())
    r["dir"] = f.parent
    runs.append(r)
R = pd.DataFrame(runs)
R["name"] = R.apply(arm_of, axis=1)
R["variant"] = R["variant"].str.replace(r"tok\d+", "tok", regex=True)
R["stage"] = np.where(R.kind == "csv", "ref", np.where(R.is_last, "last", "round0"))
R = R[(R.kind == "csv") | R.is_last | (R["round"] == 0)]
pt = {d: pd.read_csv(d / "per_text.csv").sort_values("idx").reset_index(drop=True) for d in R.dir}
test = pd.read_csv(TEST)
groups = {c: class_groups(test[c].astype(str)) for c in ["category"] + [c for c in test if c.startswith("ref_")
                                                                         and c != "ref_word_count"]}


def acc(p, mask=None):
    p = p if mask is None else p[mask]
    return p.n_correct.sum() / p.n_tokens.sum()


rows, prow, trow = [], [], []
for (variant, stage), g in R.groupby(["variant", "stage"]):
    base = g[g.name == "t5"].set_index("seed")
    for name, a in g.groupby("name"):
        a = a.set_index("seed")
        m = {k: ci(a[k]) for k in ["ntp_acc", "loss", "n_train_texts", "n_train_tokens", "epochs", "final_train_loss"]}
        row = dict(variant=variant, stage=stage, arm=name, round=a["round"].iloc[0], n=len(a),
                   **{f"{k}": v[0] for k, v in m.items()}, **{f"{k}_sd": v[1] for k, v in m.items()})
        common = a.index.intersection(base.index)
        if name != "t5" and len(common) and stage != "ref":
            d = ci(a.loc[common, "ntp_acc"] - base.loc[common, "ntp_acc"])
            row.update(d_t5=d[0], d_t5_ci=d[2], d_t5_n=d[3])
        rows.append(row)
        for b, pos in enumerate(POS):
            v = {s: pt[a.loc[s, "dir"]][f"c{b}"].sum() / pt[a.loc[s, "dir"]][f"k{b}"].sum() for s in a.index}
            pr = dict(variant=variant, stage=stage, arm=name, position=pos, acc=np.mean(list(v.values())))
            if name != "t5" and len(common) and stage != "ref":
                vb = {s: pt[base.loc[s, "dir"]][f"c{b}"].sum() / pt[base.loc[s, "dir"]][f"k{b}"].sum() for s in common}
                d = ci([v[s] - vb[s] for s in common])
                pr.update(d_t5=d[0], d_t5_ci=d[2])
            prow.append(pr)
        if name == "t5" or not len(common) or stage == "ref":
            continue
        for attr, gr in groups.items():
            tail, head = gr == "tail", gr == "head"
            dt = [acc(pt[a.loc[s, "dir"]], tail) - acc(pt[base.loc[s, "dir"]], tail) for s in common]
            dh = [acc(pt[a.loc[s, "dir"]], head) - acc(pt[base.loc[s, "dir"]], head) for s in common]
            at = np.mean([acc(pt[a.loc[s, "dir"]], tail) for s in common])
            ah = np.mean([acc(pt[a.loc[s, "dir"]], head) for s in common])
            c1, c2, c3 = ci(dt), ci(dh), ci(np.subtract(dt, dh))
            trow.append(dict(variant=variant, stage=stage, arm=name, attribute=attr.replace("ref_", ""),
                             n_tail=int(tail.sum()), n_head=int(head.sum()), acc_tail=at, acc_head=ah,
                             d_tail=c1[0], d_tail_ci=c1[2], d_head=c2[0], d_head_ci=c2[2],
                             tail_minus_head=c3[0], tail_minus_head_ci=c3[2], n=c3[3]))

# accuracy over positions 0-255 only (the positions every variant trains on, len256 included)
w255 = []
for (variant, stage), g in R.groupby(["variant", "stage"]):
    base = g[g.name == "t5"].set_index("seed")
    for name, a in g.groupby("name"):
        a = a.set_index("seed")
        v = {s: (pt[a.loc[s, "dir"]][["c0", "c1"]].values.sum() / pt[a.loc[s, "dir"]][["k0", "k1"]].values.sum())
             for s in a.index}
        row = dict(variant=variant, stage=stage, arm=name, n=len(v), acc_0_255=np.mean(list(v.values())),
                   acc_0_255_sd=np.std(list(v.values()), ddof=1) if len(v) > 1 else np.nan)
        common = a.index.intersection(base.index)
        if name != "t5" and len(common) and stage != "ref":
            vb = {s: (pt[base.loc[s, "dir"]][["c0", "c1"]].values.sum() / pt[base.loc[s, "dir"]][["k0", "k1"]].values.sum())
                  for s in common}
            d = ci([v[s] - vb[s] for s in common])
            row.update(d_t5=d[0], d_t5_ci=d[2])
        w255.append(row)
pd.DataFrame(w255).to_csv(HERE / "positions_0_255.csv", index=False)

A, P, T = pd.DataFrame(rows), pd.DataFrame(prow), pd.DataFrame(trow)
A.to_csv(HERE / "arms.csv", index=False)
P.to_csv(HERE / "position.csv", index=False)
T.to_csv(HERE / "tail_head.csv", index=False)
pd.set_option("display.width", 250)
print(A[["variant", "stage", "arm", "n", "n_train_texts", "n_train_tokens", "epochs", "final_train_loss", "ntp_acc",
         "ntp_acc_sd", "d_t5", "d_t5_ci"]].round(4).to_string())
print(P[P.stage == "last"].round(4).to_string())
print(T[(T.stage == "last") & T.arm.isin(["ft", "quota0.5"])][["variant", "arm", "attribute", "n_tail", "d_tail",
      "d_tail_ci", "d_head", "d_head_ci", "tail_minus_head", "tail_minus_head_ci"]].round(4).to_string())
