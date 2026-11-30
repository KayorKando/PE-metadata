"""Check the ablation runs on Nano5: ftwc (all content attributes + word count) and Aug-PE + ft vote, next to the
t5 / ft baselines at eps 4, plus the embedders' val kappa and any third-party MAUVE (mauve_<tag>.jsonl) found.

    python quota_sweep/check_ablations.py --out /work/$USER/check-2026-11-30 | tee /work/$USER/check-2026-11-30.txt
Reads /work/$USER/PE-metadata (bioRxiv) and /work/$USER/PE-openreview (OpenReview). Prints tables; with --out it
also writes the rows behind them (<dataset>_<study>_runs.csv: one row per arm x seed x round, all metrics).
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
pd.set_option("display.max_rows", 200)
WORK = os.environ.get("WORK_ROOT", f"/work/{os.environ.get('USER', '')}")
DATA = {"bioRxiv": f"{WORK}/PE-metadata", "OpenReview": f"{WORK}/PE-openreview"}
SUMMARY = ["jsd_blind_mean", "jsd_other_mean", "jsd_mean", "jsd_word_count", "mauve"]
NOT_ATTR = {"jsd_mean", "jsd_blind_mean", "jsd_other_mean", "jsd_label_mean"}
FORM = ["bold_raw", "heading_raw"]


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
            keep += [c for c in FORM if c in E.columns and c not in R.columns]
        R = R.merge(E[keep], on="round", how="left")
    return R


def mean_words(path):
    try:
        t = pd.read_csv(path, usecols=["text"])["text"].astype(str)
        return float(t.str.split().str.len().mean())
    except (FileNotFoundError, ValueError, KeyError):
        return np.nan


def lam0_runs(fam_dir):
    out = {}
    for d in glob.glob(os.path.join(fam_dir, "lam0*")):
        m = re.fullmatch(r"lam0(?:\.0)?(?:_seed(\d+))?", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "metrics.jsonl")):
            out[int(m.group(1) or 0)] = d
    return out


def seed_runs(root):
    out = {}
    for d in glob.glob(os.path.join(root, "seed*")):
        m = re.fullmatch(r"seed(\d+)", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "metrics.jsonl")):
            out[int(m.group(1))] = d
    return out


def load(arms):
    parts = []
    for arm, runs in arms.items():
        for s, d in sorted(runs.items()):
            R = read_run(d)
            R["arm"], R["seed"], R["done"] = arm, s, os.path.exists(os.path.join(d, "DONE"))
            t = R["round"].max()
            R["words"] = np.nan
            R.loc[R["round"] == t, "words"] = mean_words(os.path.join(d, f"round_{t}.csv"))
            parts.append(R)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "-"
    if len(x) == 1:
        return f"{x[0]:+.3f} (n=1)"
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.3f} ± {h:.3f}" + ("" if len(x) == 5 else f" (n={len(x)})")


def report(title, R, pairs, trend=("jsd_blind_mean", "jsd_word_count", "mauve")):
    print(f"\n{'=' * 16} {title} {'=' * 16}")
    if R.empty:
        print("no runs found")
        return
    order = list(dict.fromkeys(R["arm"]))
    st = R.groupby(["arm", "seed"]).agg(T=("round", "max"), done=("done", "first")).reset_index()
    for a in order:
        g = st[st.arm == a]
        print(f"runs {a}: {len(g)} seeds {sorted(g.seed)}, {int(g.done.sum())} DONE, last round {sorted(int(x) for x in g['T'].unique())}")
    last = R[R["round"] == R.groupby(["arm", "seed"])["round"].transform("max")]
    mcols = sorted(c for c in R.columns if c.startswith("mauve_"))
    cols = [c for c in SUMMARY + mcols + ["words"] if c in last.columns]
    print("\n-- last round, mean over seeds (words = mean words of the survivors)")
    print(last.groupby("arm")[cols].mean().reindex(order).round(3).to_string())
    rows = []
    for a, b in pairs:
        A, B = last[last.arm == a].set_index("seed"), last[last.arm == b].set_index("seed")
        s = A.index.intersection(B.index)
        if len(s):
            rows.append({"pair": f"{a} - {b}", **{c: ci(A.loc[s, c] - B.loc[s, c]) for c in cols}})
    if rows:
        print("\n-- paired by seed, mean ± 95% t-interval (JSD < 0 = closer to the real data)")
        print(pd.DataFrame(rows).set_index("pair").to_string())
    attrs = [c for c in last.columns
             if c.startswith("jsd_") and c not in NOT_ATTR and not c.startswith(("jsd_gemini_", "jsd_prior_"))]
    print("\n-- per-attribute JSD, last round, mean over seeds")
    print(last.groupby("arm")[attrs].mean().reindex(order).T.round(3).to_string())
    for c in trend:
        if c in R.columns:
            print(f"\n-- {c} by round, mean over seeds")
            print(R.pivot_table(index="round", columns="arm", values=c, aggfunc="mean")
                  .reindex(columns=order).round(3).to_string())
    f = [c for c in FORM if c in last.columns]
    if f:
        print("\n-- form share of survivors before cleaning, last round")
        print(last.groupby("arm")[f].mean().reindex(order).round(3).to_string())


def kappas(d):
    f = os.path.join(d, "train_log.json")
    if not os.path.exists(f):
        return None
    h = json.load(open(f))
    e = [x for x in h.get("stage2", []) if x.get("epoch") == h.get("best_epoch")]
    k = dict(e[0]["val_kappa"]) if e else {}
    content = [v for a, v in k.items() if a != "word_count"]
    k["content_mean"] = float(np.nanmean(content)) if content else np.nan
    k["best_epoch"] = h.get("best_epoch")
    k["train_s"] = h.get("train_seconds")
    return k


def embedders(D):
    E = {"ft": f"{D}/vote_embedding/eps4.0/normsoftmax", "ftwc": f"{D}/vote_embedding/eps4.0/normsoftmax-wc"}
    for d in sorted(glob.glob(f"{D}/vote_embedding/augpe-eps4.0/seed*/normsoftmax")):
        E["augpe-" + d.split("/")[-2]] = d
    K = {n: kappas(d) for n, d in E.items()}
    missing = [n for n, k in K.items() if k is None]
    K = {n: k for n, k in K.items() if k is not None}
    print("\n-- embedders: val kappa per attribute at the best epoch (pool split)")
    if missing:
        print("no train_log.json:", ", ".join(missing))
    if K:
        print(pd.DataFrame(K).round(3).to_string())


def prior_check(D):
    diffs = []
    for d in sorted(glob.glob(f"{D}/augpe-ft/eps4.0/seed*")):
        a, b = f"{D}/augpe/eps4.0/{os.path.basename(d)}/prior_metrics.json", f"{d}/prior_metrics.json"
        if os.path.exists(a) and os.path.exists(b):
            pa, pb = json.load(open(a)), json.load(open(b))
            ks = [k for k in pa if k.startswith("jsd_") and k in pb]
            diffs.append(max((abs(pa[k] - pb[k]) for k in ks), default=np.nan))
    if diffs:
        print(f"\nAug-PE round-0 pool, t5 vs ft arm (should be the same pool): max |JSD diff| per seed {np.round(diffs, 4).tolist()}")
    else:
        print("\nAug-PE round-0 pool check: prior_metrics.json missing in one of the arms")


ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None, help="dir for the CSVs behind the tables (optional)")
args = ap.parse_args()
if args.out:
    os.makedirs(args.out, exist_ok=True)


def save(R, name, study):
    if args.out and not R.empty:
        R.to_csv(os.path.join(args.out, f"{name}_{study}_runs.csv"), index=False)


for name, D in DATA.items():
    if not os.path.isdir(D):
        print(f"\n(no {D})")
        continue
    print(f"\n\n######## {name} ({D}) ########")
    tw = mean_words(f"{D}/quota_sweep/test_ref_qwen.csv")
    print(f"test set mean words: {tw:.0f}" if not np.isnan(tw) else "test set mean words: (no text column)")
    q = f"{D}/quota_sweep/eps4.0"
    R = load({"t5": lam0_runs(f"{q}/maple"), "ft": lam0_runs(f"{q}/maple-ft"), "ftwc": lam0_runs(f"{q}/maple-ftwc")})
    report(f"{name} eps4: ftwc ablation (MAPLE init, lambda 0)", R, [("ftwc", "ft"), ("ftwc", "t5"), ("ft", "t5")])
    save(R, name, "ftwc")
    A = load({"augpe": seed_runs(f"{D}/augpe/eps4.0"), "augpe-ft": seed_runs(f"{D}/augpe-ft/eps4.0")})
    report(f"{name} eps4: Aug-PE + ft vote (no MAPLE init)", A, [("augpe-ft", "augpe")])
    save(A, name, "augpe-ft")
    prior_check(D)
    embedders(D)
