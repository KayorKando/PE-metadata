"""Cleaned third-party MAUVE (gte / SPECTER2, quota_sweep/mauve_rescore.py --clean) across every run on Nano5.

    python quota_sweep/check_mauve_clean.py --out /work/$USER/check-mauve-2026-12-01 | tee /work/$USER/check-mauve-2026-12-01.txt

Reads /work/$USER/PE-metadata (bioRxiv) and /work/$USER/PE-openreview: quota_sweep/eps{4.0,2.0,1.0,inf}/<family>/lam*/
and augpe[-ft]/eps4.0/seed*/. Prints (1) coverage, (2) last-round means per eps x arm, (3) paired differences against
the arm's base (same eps, same seed), (4) eps-4 curves over rounds, (5) markdown form of test set and survivors.
With --out it writes the rows behind the tables: runs.csv (every run x round, all metrics), last_round_means.csv,
paired.csv. Columns: blind / other = jsd_blind_mean / jsd_other_mean (Qwen labels); t5_loop = in-loop MAUVE on
sentence-t5 (the t5 vote's own space); gpt2L, gte_raw = older third-party MAUVE without cleaning; gte_clean,
sp2_clean = format-cleaned MAUVE with gte-base-en-v1.5 / SPECTER2 base; words = mean words of the last-round survivors.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 400)
WORK = os.environ.get("WORK_ROOT", f"/work/{os.environ.get('USER', '')}")
DATA = {"bioRxiv": f"{WORK}/PE-metadata", "OpenReview": f"{WORK}/PE-openreview"}
EPS = ["4.0", "2.0", "1.0", "inf"]
SHOW = {"jsd_blind_mean": "blind", "jsd_other_mean": "other", "mauve": "t5_loop", "mauve_gpt2-large": "gpt2L",
        "mauve_gte-base-en-v1.5": "gte_raw", "mauve_gte-base-en-v1.5-clean": "gte_clean",
        "mauve_specter2_base-clean": "sp2_clean"}
MAIN = ["blind", "other", "t5_loop", "gpt2L", "gte_raw", "gte_clean", "sp2_clean", "words"]
DIFF = ["blind", "other", "t5_loop", "gpt2L", "gte_raw", "gte_clean", "sp2_clean"]


# ---------------- loading ----------------
def read_run(d):
    R = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "metrics.jsonl")) if l.strip()])
    R = R.drop_duplicates("round", keep="last")
    for g in sorted(glob.glob(os.path.join(d, "mauve_*.jsonl"))):
        E = pd.DataFrame([json.loads(l) for l in open(g) if l.strip()])
        if E.empty or "round" not in E:
            continue
        E = E.drop_duplicates("round", keep="last")
        keep = ["round"] + [c for c in E.columns if c.startswith("mauve_")]
        if g.endswith("-clean.jsonl"):
            keep += [c for c in E.columns if c.endswith("_raw") and c not in R.columns]
        R = R.merge(E[keep], on="round", how="left")
    return R


def mean_words(path):
    try:
        t = pd.read_csv(path, usecols=["text"])["text"].astype(str)
        return float(t.str.split().str.len().mean())
    except (FileNotFoundError, ValueError, KeyError):
        return np.nan


def run_frame(d, **info):
    R = read_run(d)
    for k, v in info.items():
        R[k] = v
    R["done"] = os.path.exists(os.path.join(d, "DONE"))
    t = R["round"].max()
    R["words"] = np.nan
    R.loc[R["round"] == t, "words"] = mean_words(os.path.join(d, f"round_{t}.csv"))
    return R


def load_dataset(name, D):
    parts = []
    for e in EPS:
        for d in sorted(glob.glob(f"{D}/quota_sweep/eps{e}/*/lam*")):
            m = re.fullmatch(r"lam([0-9.]+)(?:_seed(\d+))?", os.path.basename(d))
            if m and os.path.exists(os.path.join(d, "metrics.jsonl")):
                parts.append(run_frame(d, dataset=name, eps=e, family=os.path.basename(os.path.dirname(d)),
                                       lam=float(m.group(1)), seed=int(m.group(2) or 0)))
    for fam in ["augpe", "augpe-ft"]:
        for d in sorted(glob.glob(f"{D}/{fam}/eps4.0/seed*")):
            m = re.fullmatch(r"seed(\d+)", os.path.basename(d))
            if m and os.path.exists(os.path.join(d, "metrics.jsonl")):
                parts.append(run_frame(d, dataset=name, eps="4.0", family=fam, lam=0.0, seed=int(m.group(1))))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ---------------- arms and bases ----------------
def arm_name(fam, lam):
    if fam.startswith("augpe"):
        return fam
    if fam.startswith("maple"):
        v = fam[len("maple-"):] if fam != "maple" else "t5"
        return v if lam == 0 else f"{v} lam{lam:g}"
    ann, _, v = fam.partition("-")
    return f"{v or 't5'}+quota({ann}) lam{lam:g}"


def base_family(fam):
    """The lambda-0 family an arm is paired with: every maple-<v> and t5+quota -> maple (t5); <v>+quota -> maple-<v>."""
    if fam == "maple" or fam == "augpe":
        return None
    if fam == "augpe-ft":
        return "augpe"
    if fam.startswith("maple"):
        return "maple"
    _, _, v = fam.partition("-")
    return f"maple-{v}" if v else "maple"


def order_key(arm):
    first = ["t5", "ft", "ftwc", "ftt5", "ftt5_lr1e-4", "fts1", "fts2"]
    if arm in first:
        return (0, first.index(arm), arm)
    if arm.startswith("augpe"):
        return (3, 0, arm)
    return (1 if "quota" not in arm else 2, 0, arm)


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "-"
    if len(x) == 1:
        return f"{x[0]:+.3f} (n=1)"
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.3f}±{h:.3f}" + ("" if len(x) == 5 else f" (n={len(x)})")


def form(texts):
    n = max(len(texts), 1)
    return {"bold": sum("**" in t for t in texts) / n,
            "heading": sum(bool(re.search(r"(?m)^#+ ", t)) for t in texts) / n}


# ---------------- main ----------------
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None, help="dir for the CSVs behind the tables (optional)")
args = ap.parse_args()

parts = [load_dataset(n, D) for n, D in DATA.items() if os.path.isdir(D)]
R = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
if R.empty:
    raise SystemExit("no runs found")
DS_ORDER = [d for d in DATA if d in set(R.dataset)]
R = R.rename(columns=SHOW)
R = R.rename(columns={c: "form_" + c[:-4] for c in R.columns if c.endswith("_raw") and c not in ("gte_raw",)})
R["arm"] = [arm_name(f, l) for f, l in zip(R["family"], R["lam"])]
cols = [c for c in MAIN if c in R.columns]
dcols = [c for c in DIFF if c in R.columns]
last = R[R["round"] == R.groupby(["dataset", "eps", "family", "lam", "seed"])["round"].transform("max")]

# (1) coverage
print("=" * 30, "(1) coverage", "=" * 30)
nd = last[~last.done]
print(f"runs: {len(last)}, not DONE: {len(nd)}" + (f" -> {sorted(set(nd.dataset + ' eps' + nd.eps + ' ' + nd.arm))}" if len(nd) else ""))
for c, want in [("gte_clean", lambda x: True),
                ("sp2_clean", lambda x: (x.dataset == "bioRxiv") & (x.eps == "4.0")
                 & (x.family.str.startswith("maple") | x.family.str.startswith("augpe")))]:
    if c not in R.columns:
        print(f"{c}: no runs have it")
        continue
    W = R[R.done & want(R)]
    miss = W[W[c].isna()]
    print(f"{c}: {W[c].notna().sum()} of {len(W)} expected (run x round) scored"
          + ("" if miss.empty else f"; missing in {sorted(set(miss.dataset + ' eps' + miss.eps + ' ' + miss.arm))}"))

# (2) last-round means
print("\n" + "=" * 30, "(2) last round, mean over seeds (n = seeds)", "=" * 30)
M = last.groupby(["dataset", "eps", "arm"])[cols].mean()
M["n"] = last.groupby(["dataset", "eps", "arm"]).size()
M = M.reset_index()
M["_o"] = [(EPS.index(e), order_key(a)) for e, a in zip(M.eps, M.arm)]
M["_d"] = M.dataset.map(DS_ORDER.index)
M = M.sort_values(["_d", "_o"]).drop(columns=["_o", "_d"])
for ds, g in M.groupby("dataset", sort=False):
    print(f"\n-- {ds}")
    print(g.drop(columns="dataset").set_index(["eps", "arm"]).dropna(axis=1, how="all").round(3).to_string())

# (3) paired differences against the base arm
print("\n" + "=" * 30, "(3) paired by seed: arm - base (same eps), mean ± 95% t-interval", "=" * 30)
rows = []
for (ds, e, fam, lam), g in last.groupby(["dataset", "eps", "family", "lam"]):
    b = base_family(fam)
    if b is None:
        continue
    B = last[(last.dataset == ds) & (last.eps == e) & (last.family == b) & (last.lam == 0)].set_index("seed")
    A = g.set_index("seed")
    s = A.index.intersection(B.index)
    if len(s) == 0:
        continue
    row = {"dataset": ds, "eps": e, "pair": f"{arm_name(fam, lam)} - {arm_name(b, 0)}"}
    for c in dcols:
        row[c] = ci(A.loc[s, c] - B.loc[s, c])
        row[c + "_mean"] = float(np.nanmean(A.loc[s, c] - B.loc[s, c])) if (A.loc[s, c] - B.loc[s, c]).notna().any() else np.nan
    rows.append(row)
P = pd.DataFrame(rows)
if not P.empty:
    P["_o"] = [(EPS.index(e), order_key(p.split(" - ")[0])) for e, p in zip(P.eps, P.pair)]
    P["_d"] = P.dataset.map(DS_ORDER.index)
    P = P.sort_values(["_d", "_o"]).drop(columns=["_o", "_d"])
    for ds, g in P.groupby("dataset", sort=False):
        print(f"\n-- {ds}")
        show = g.set_index(["eps", "pair"])[dcols]
        show = show.loc[:, (show != "-").any()]
        print(show.to_string())

# (4) eps-4 curves over rounds
print("\n" + "=" * 30, "(4) eps 4, mean over seeds by round", "=" * 30)
for ds in DS_ORDER:
    C = R[(R.dataset == ds) & (R.eps == "4.0") & (R.lam == 0) & R.family.isin(["maple", "maple-ft", "augpe", "augpe-ft"])]
    ms = [x for x in ["blind", "t5_loop", "gte_clean", "sp2_clean"] if x in C.columns and C[x].notna().any()]
    if C.empty or not ms:
        continue
    T = C.pivot_table(index="round", columns="arm", values=ms, aggfunc="mean")
    T = T[[(m, a) for m in ms for a in ["t5", "ft", "augpe", "augpe-ft"] if (m, a) in T.columns]]
    print(f"\n-- {ds} (columns: metric / arm)")
    print(T.round(3).to_string())

# (5) markdown form
print("\n" + "=" * 30, "(5) markdown form: share of texts with bold / headings", "=" * 30)
fcols = [c for c in R.columns if c.startswith("form_")]
for ds, D in DATA.items():
    try:
        tt = pd.read_csv(f"{D}/quota_sweep/test_ref_qwen.csv", usecols=["text"])["text"].astype(str).tolist()
        f = form(tt)
        print(f"\n-- {ds}: test set bold {f['bold']:.3f}, heading {f['heading']:.3f}")
    except (FileNotFoundError, ValueError):
        print(f"\n-- {ds}: test set not readable")
    L = last[(last.dataset == ds) & (last.eps == "4.0") & (last.lam == 0)]
    if fcols and not L.empty:
        print("survivors, last round, eps 4 (before cleaning):")
        F = L.groupby("arm")[fcols].mean()
        print(F.loc[sorted(F.index, key=order_key)].dropna(how="all").round(3).to_string())

if args.out:
    os.makedirs(args.out, exist_ok=True)
    R.to_csv(os.path.join(args.out, "runs.csv"), index=False)
    M.to_csv(os.path.join(args.out, "last_round_means.csv"), index=False)
    if not P.empty:
        P.to_csv(os.path.join(args.out, "paired.csv"), index=False)
    print(f"\nCSVs in {args.out}")
