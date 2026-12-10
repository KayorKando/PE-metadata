"""Small second-annotator check (advisor, 2026-11-24: a small API validation first, the full rerun for the paper).

Question: does ft - t5 on the content attributes keep its sign when survivors and test texts are labelled by
Gemini (gemini-2.5-flash-lite, MAPLE's annotator, MAPLE's prompt) instead of Qwen? Qwen is circular for the ft
arm: its labels of the round-0 pool trained the ft embedder, and it scores the JSD.

Design (one dataset per call; PE_DATASET picks bioRxiv or OpenReview):
  arms     t5 = maple/, ft = maple-ft/ (lambda = 0, MAPLE's selection), under --root (e.g. quota_sweep/eps4.0)
  runs     seeds 0-4: lam0 (seed 0), lam0_seed<s>; finished runs only (DONE); their last round
  sample   --n 500 survivors per run (without replacement, rng seed 1000 + s), --n_test 1,000 test texts (rng 0)
  labels   Gemini: one call per text (annotate_gemini.py). Qwen: the label already stored for that row
           (round CSV eval_<a>, test reference ref_<a>), so both annotators see the same rows.
  metric   JSD = MAPLE's compute_category_jsd (JS distance, vote_correction.jsd), survivors vs the test sample,
           per attribute; failed annotations are left out. word_count is measured, not annotated: not here.
  pairing  ft - t5 per seed (same seed, same test sample); mean, 95 % t interval over seeds.
  floor    real vs real: 20 random 500 / 500 splits of the test sample, per annotator.
JSD grows as n shrinks, so these levels are above the full-size ones in metrics.jsonl; t5 and ft have the same
n, so the difference is fair. Blind / other means: the blind content attributes of the run (cells.json).

Steps:
  1. python annotator_check/gemini_pilot.py sample  --root $PE_DATA/quota_sweep/eps4.0 \
         --test_ref $PE_DATA/quota_sweep/test_ref_qwen.csv --out $PE_DATA/gemini_pilot/eps4.0
  2. python annotate_gemini.py --csv $PE_DATA/gemini_pilot/eps4.0/sample.csv --maple_dir $PE_DATA/MAPLE \
         --out $PE_DATA/gemini_pilot/eps4.0/sample_gemini.csv          (--limit 20 first: access + token check)
  3. python annotator_check/gemini_pilot.py analyze --out $PE_DATA/gemini_pilot/eps4.0
     -> jsd.csv (per arm, seed, attribute, annotator), paired.csv, floor.csv, agreement.csv, PILOT.md
Claude instead of Gemini (annotate_claude.py, same output format):
  analyze --out <dir> --annotated sample_claude.csv --name claude
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from blindness.schema import DATASET, SCHEMA, clean_labels  # noqa: E402
from vote_correction import MISSING, jsd  # noqa: E402

CONTENT = list(SCHEMA)


# ---------------- 1. sample ----------------
def run_dir(root, arm_dir, seed):
    return Path(root) / arm_dir / ("lam0" if seed == 0 else f"lam0_seed{seed}")


def last_round(d):
    """Last finished round of a finished run (DONE + one metrics line per round); None if not finished."""
    if not (d / "DONE").exists() or not (d / "metrics.jsonl").exists():
        return None
    t = len((d / "metrics.jsonl").read_text().splitlines()) - 1
    return t if (d / f"round_{t}.csv").exists() else None


def run_blind(d):
    try:
        return [a for a in json.loads((d / "cells.json").read_text())["blind"] if a in CONTENT]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return None


def sample(args):
    arms = dict(a.split("=", 1) for a in args.arms)
    rows, blind, info = [], None, []
    for arm, sub in arms.items():
        for s in args.seeds:
            d = run_dir(args.root, sub, s)
            t = last_round(d)
            if t is None:
                print(f"skip {d} (not finished)")
                continue
            blind = blind or run_blind(d)
            df = pd.read_csv(d / f"round_{t}.csv")
            n = min(args.n, len(df))
            idx = np.sort(np.random.default_rng(1000 + s).choice(len(df), n, replace=False))
            part = pd.DataFrame({"kind": "survivor", "arm": arm, "seed": s, "run": str(d.relative_to(args.root)),
                                 "round": t, "row": idx, "text": df["text"].astype(str).to_numpy()[idx]})
            for a in CONTENT:
                part[f"qwen_{a}"] = df[f"eval_{a}"].astype(str).to_numpy()[idx] if f"eval_{a}" in df else MISSING
            rows.append(part)
            info.append({"arm": arm, "seed": s, "run": part["run"].iloc[0], "round": t, "n_survivors": len(df), "n": n})
    if not rows:
        sys.exit(f"no finished run under {args.root} for {arms}")
    test = pd.read_csv(args.test_ref)
    n_test = min(args.n_test, len(test))
    idx = np.sort(np.random.default_rng(0).choice(len(test), n_test, replace=False))
    tp = pd.DataFrame({"kind": "test", "arm": "real", "seed": -1, "run": "test", "round": -1, "row": idx,
                       "text": test["text"].astype(str).to_numpy()[idx]})
    for a in CONTENT:
        tp[f"qwen_{a}"] = test[f"ref_{a}"].astype(str).to_numpy()[idx] if f"ref_{a}" in test else MISSING
    csv_lab = clean_labels(test.iloc[idx].reset_index(drop=True), [a for a in CONTENT if a in test])
    for a in CONTENT:       # labels shipped with the test CSV (MAPLE's Gemini labels; OpenReview area / rating: real)
        tp[f"csv_{a}"] = csv_lab[a] if a in csv_lab else MISSING
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    allrows = pd.concat(rows + [tp], ignore_index=True)
    allrows.to_csv(out / "sample.csv", index=False)
    meta = {"dataset": DATASET, "root": str(args.root), "test_ref": str(args.test_ref), "arms": arms,
            "seeds": args.seeds, "n": args.n, "n_test": n_test, "blind": blind or [], "runs": info}
    (out / "sample.json").write_text(json.dumps(meta, indent=2))
    words = allrows["text"].str.split().str.len()
    print(f"{len(allrows)} texts -> {out / 'sample.csv'} ({len(info)} runs x <= {args.n} survivors + {n_test} test; "
          f"mean {words.mean():.0f} words). Next: annotate_gemini.py --csv {out / 'sample.csv'} "
          f"--out {out / 'sample_gemini.csv'}")


# ---------------- 3. analyze ----------------
def gemini_labels(df):
    """map_<a> -> schema-cleaned labels; MISSING where the call failed (all map_ empty)."""
    m = df[[f"map_{a}" for a in CONTENT]].rename(columns=lambda c: c[4:])
    failed = m.isna().all(axis=1).to_numpy()
    lab = clean_labels(m, CONTENT)
    return {a: np.where(failed, MISSING, lab[a]).astype(object) for a in CONTENT}, failed


def t_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan"), len(x)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))), len(x)


def kappa(a, b):
    ok = (a != MISSING) & (b != MISSING)
    if ok.sum() < 2 or len(set(a[ok]) | set(b[ok])) < 2:
        return float("nan"), int(ok.sum())
    return float(cohen_kappa_score(a[ok], b[ok])), int(ok.sum())


def analyze(args):
    out = Path(args.out)
    meta = json.loads((out / "sample.json").read_text())
    name = args.name                         # the second annotator: gemini (annotate_gemini.py) or claude
    annotators = ("qwen", name)
    df = pd.read_csv(out / args.annotated, keep_default_na=False, na_values=[""])
    blind = [a for a in meta["blind"] if a in CONTENT]
    other = [a for a in CONTENT if a not in blind]
    gem, failed = gemini_labels(df)
    lab = {name: gem, "qwen": {a: df[f"qwen_{a}"].astype(str).to_numpy().astype(object) for a in CONTENT}}
    is_test = (df["kind"] == "test").to_numpy()

    # JSD per run, attribute, annotator
    recs = []
    for (arm, seed), g in df[~is_test].groupby(["arm", "seed"]):
        i = g.index.to_numpy()
        for ann in annotators:
            for a in CONTENT:
                recs.append({"arm": arm, "seed": int(seed), "annotator": ann, "attribute": a,
                             "jsd": jsd(lab[ann][a][i], lab[ann][a][is_test]),
                             "n": int(np.sum(lab[ann][a][i] != MISSING))})
    J = pd.DataFrame(recs)
    for mname, attrs in [("blind_mean", blind), ("other_mean", other), ("all_mean", CONTENT)]:
        if attrs:
            m = J[J.attribute.isin(attrs)].groupby(["arm", "seed", "annotator"], as_index=False)["jsd"].mean()
            J = pd.concat([J, m.assign(attribute=mname, n=np.nan)], ignore_index=True)
    J.to_csv(out / "jsd.csv", index=False)

    # ft - t5 per seed
    arms = list(meta["arms"])
    base, comp = arms[0], arms[1]
    P = []
    W = J.pivot_table(index=["annotator", "attribute", "seed"], columns="arm", values="jsd").reset_index()
    for (ann, a), g in W.groupby(["annotator", "attribute"]):
        d = (g[comp] - g[base]).to_numpy()
        mean, hw, n = t_ci(d)
        P.append({"annotator": ann, "attribute": a, "comparison": f"{comp} - {base}", "mean": mean, "ci95": hw,
                  "n_seeds": n, f"{base}_mean": float(g[base].mean()), f"{comp}_mean": float(g[comp].mean())})
    P = pd.DataFrame(P)
    P.to_csv(out / "paired.csv", index=False)

    # floor: real vs real, random halves of the test sample
    rng = np.random.default_rng(0)
    ti = np.flatnonzero(is_test)
    F = []
    for r in range(args.floor_splits):
        perm = rng.permutation(ti)
        h1, h2 = perm[: len(perm) // 2], perm[len(perm) // 2:]
        for ann in annotators:
            for a in CONTENT:
                F.append({"split": r, "annotator": ann, "attribute": a, "jsd": jsd(lab[ann][a][h1], lab[ann][a][h2])})
    F = pd.DataFrame(F).groupby(["annotator", "attribute"], as_index=False)["jsd"].mean()
    F.to_csv(out / "floor.csv", index=False)

    # agreement: second annotator vs Qwen on each set; second annotator vs the labels shipped with the test CSV
    A = []
    sets = [("test", is_test)] + [(f"survivors {arm}", (df["arm"] == arm).to_numpy() & ~is_test) for arm in arms]
    for sname, msk in sets:
        for a in CONTENT:
            k, n = kappa(gem[a][msk], lab["qwen"][a][msk])
            A.append({"set": sname, "pair": f"{name} vs qwen", "attribute": a, "kappa": k, "n": n})
    for a in CONTENT:
        if f"csv_{a}" in df:
            k, n = kappa(gem[a][is_test], df.loc[is_test, f"csv_{a}"].astype(str).to_numpy().astype(object))
            A.append({"set": "test", "pair": f"{name} vs csv labels", "attribute": a, "kappa": k, "n": n})
    A = pd.DataFrame(A)
    A.to_csv(out / "agreement.csv", index=False)

    usage = usage_totals(out / (args.annotated + ".jsonl"))
    (out / "PILOT.md").write_text(report(meta, P, F, A, base, comp, blind, other, failed, is_test, usage, args, name))
    print((out / "PILOT.md").read_text())


def usage_totals(cache):
    """Token totals over the annotate_gemini.py / annotate_claude.py cache (lines with a 'usage' field)."""
    tot, n = {}, 0
    if not Path(cache).exists():
        return None
    for line in Path(cache).read_text().splitlines():
        u = json.loads(line).get("usage")
        if u:
            n += 1
            for k, v in u.items():
                tot[k] = tot.get(k, 0) + (v or 0)
    return {"rows_with_usage": n, **tot} if n else None


def _isnan(x):
    return x is None or x != x


def sgn(x):
    return "—" if _isnan(x) else f"{x:+.3f}"


def num(x, d=3):
    return "—" if _isnan(x) else f"{x:.{d}f}"


def pm(m, h):
    return sgn(m) + ("" if _isnan(h) else f" ± {h:.3f}")


def report(meta, P, F, A, base, comp, blind, other, failed, is_test, usage, args, name="gemini"):
    Name = name.capitalize()
    L = [f"# {Name} check, {meta['dataset']}: {comp} - {base}, last round", "",
         f"Runs: {len(meta['runs'])} ({', '.join(sorted({r['arm'] for r in meta['runs']}))}; seeds "
         f"{sorted({r['seed'] for r in meta['runs']})}), {meta['n']} survivors each; test sample {meta['n_test']}. "
         f"Failed {Name} calls: {int(failed[~is_test].sum())} survivors, {int(failed[is_test].sum())} test "
         f"(left out). Blind content attributes: {', '.join(blind) or 'none'}.", "",
         f"## 1. {comp} - {base} in JSD (negative = {comp} closer to real), mean over seeds ± 95 % CI", "",
         f"| attribute | Qwen | {Name} | same sign | floor Qwen / {Name} |", "|---|---|---|---|---|"]
    fl = {(r.annotator, r.attribute): r.jsd for r in F.itertuples()}
    order = blind + other + ["blind_mean", "other_mean", "all_mean"]
    for a in order:
        q = P[(P.annotator == "qwen") & (P.attribute == a)]
        g = P[(P.annotator == name) & (P.attribute == a)]
        if q.empty or g.empty:
            continue
        q, g = q.iloc[0], g.iloc[0]
        same = "yes" if np.sign(q["mean"]) == np.sign(g["mean"]) else "**no**"
        star = " *" if a in blind else ""
        floor = (f"{fl[('qwen', a)]:.3f} / {fl[(name, a)]:.3f}" if ("qwen", a) in fl else "")
        L.append(f"| {a}{star} | {pm(q['mean'], q['ci95'])} | {pm(g['mean'], g['ci95'])} | {same} | {floor} |")
    h = meta["n_test"] // 2
    L += ["", f"\\* blind. Floor: JSD between two random halves of the test sample ({h} / {meta['n_test'] - h}), mean "
          f"of {args.floor_splits} splits (both sides smaller than in the arms, so a little higher than their floor).", "",
          f"## 2. Agreement (Cohen's kappa, {Name} vs Qwen per set)", "", "| attribute | " + " | ".join(
              f"{s}" for s in A[A.pair == f"{name} vs qwen"]["set"].unique()) + f" | {Name} vs test CSV labels |",
          "|---|" + "---|" * (A[A.pair == f"{name} vs qwen"]["set"].nunique() + 1)]
    for a in CONTENT:
        cells = [num(r.kappa, 2) for r in A[(A.pair == f"{name} vs qwen") & (A.attribute == a)].itertuples()]
        c = A[(A.pair == f"{name} vs csv labels") & (A.attribute == a)]
        L.append(f"| {a} | " + " | ".join(cells) + f" | {num(c.iloc[0].kappa, 2) if len(c) else '—'} |")
    same = ("same model and prompt, temperature 1.0, so this is the run-to-run agreement" if name == "gemini"
            else f"a different annotator from {Name}, so this is cross-annotator agreement")
    L += ["", f"Test CSV labels: MAPLE's Gemini labels (bioRxiv: {same}); OpenReview: area and recommendation are the "
          "real fields, the others MAPLE's labels from its own prompt.", ""]
    if usage:
        n = usage["rows_with_usage"]
        pin, pout = usage.get("prompt", 0), usage.get("output", 0) + usage.get("thoughts", 0)
        cost = usage["usd"] if "usd" in usage else pin / 1e6 * args.price_in + pout / 1e6 * args.price_out
        L += ["## 3. Tokens", "",
              f"{n} texts: input {pin:,} ({pin / n:.0f} per call), output {usage.get('output', 0):,} "
              f"({usage.get('output', 0) / n:.0f} per call), thinking {usage.get('thoughts', 0):,}. "
              + (f"Cache reads {usage.get('cache_read', 0):,} of the input tokens. " if "cache_read" in usage else "")
              + ("Price as billed (batch, cache): " if "usd" in usage else
                 f"At ${args.price_in} / ${args.price_out} per 1M: ") + f"${cost:.2f} (≈ NT${cost * 33:.0f}).", ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--root", required=True, help="run tree, e.g. $PE_DATA/quota_sweep/eps4.0")
    s.add_argument("--test_ref", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--arms", nargs="+", default=["t5=maple", "ft=maple-ft"], help="name=dir; first is the baseline")
    s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--n_test", type=int, default=1000)
    a = sub.add_parser("analyze")
    a.add_argument("--out", required=True)
    a.add_argument("--floor_splits", type=int, default=20)
    a.add_argument("--annotated", default="sample_gemini.csv", help="labelled sample in --out (map_<a> columns)")
    a.add_argument("--name", default="gemini", help="second annotator's name in the outputs (gemini, claude)")
    a.add_argument("--price_in", type=float, default=0.10, help="USD per 1M input tokens (2.5-flash-lite)")
    a.add_argument("--price_out", type=float, default=0.40, help="USD per 1M output + thinking tokens")
    args = p.parse_args(argv)
    sample(args) if args.cmd == "sample" else analyze(args)


if __name__ == "__main__":
    main()
