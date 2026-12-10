"""Full Claude relabel for the paper (after the pilot of 2026-12-10): export the texts of every run, then score them.

One dataset per call (PE_DATASET unset = bioRxiv, openreview = OpenReview). Only annotate_claude.py needs internet.
Runs: $PE_DATA/quota_sweep/eps<e>/<family>/lam<lambda>[_seed<s>]/ and $PE_DATA/augpe[-ft]/eps<e>/seed<s>/, finished
ones only (DONE; every round of metrics.jsonl that has its round_<t>.csv).

  export   unique texts of the chosen rounds (--rounds last | first_last | middle | all) of every run, plus the full
           test set -> <out>/texts_<tag>.csv (tid, kind, text). tid = "t" + 16 hex digits of sha1(text): the join key.
           Texts already in another texts_*.csv of <out>, or labelled in a --skip_labelled file (e.g. the pilot's
           sample_claude.csv), are left out, so a later export (e.g. --rounds middle) only adds new texts.
  (then)   annotate_claude.py count / submit / status / fetch: texts_<tag>.csv -> claude_<tag>.csv
  analyze  JSD per run x round x attribute under Qwen (the stored eval_<a> / ref_<a> labels) and Claude (every
           --labels file: annotate_claude.py output with map_<a> columns, joined by tid, or by text if it has no tid),
           both against the full test set. Claude JSD only for run x rounds with >= --min_coverage of the survivors
           sent to Claude; failed calls (refusals, bad JSON) count as sent and are left out of the distribution.
           -> <out>/analysis/: jsd_rounds.csv, coverage.csv, paired.csv, curves.csv, agreement.csv, floor.csv,
              failures.csv, failed_labels.csv, metrics_check.csv, REPORT.md

Means as in the loop's metrics.jsonl (quota_pe.py, augpe_pe.py): blind = the run's blind attributes (cells.json, else
the dataset default or $PE_DATA/blind.json; bioRxiv's include word_count), other = the rest minus the label
attributes (OpenReview area, recommendation -> label_mean), all = every attribute. word_count is measured from the
text, so it is the same under both annotators; *_content means leave it out. REPORT section 1 checks the Qwen numbers
recomputed here against metrics.jsonl. Pairs: arm - base, same eps, same seed, last round (bases as
quota_sweep/check_mauve_clean.py: every maple-<v> and t5 + quota -> maple; <v> + quota -> maple-<v>; augpe-ft ->
augpe), plus ftwc - ft. Verdict per pair: an annotator "sees" a difference when its 95 % t-interval over seeds excludes 0.
"""
import argparse
import fnmatch
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import pe_data  # noqa: E402
from blindness.schema import DATASET, FALLBACK, SCHEMA, clean_labels, word_count_bin  # noqa: E402
from vote_correction import MISSING, jsd  # noqa: E402

CONTENT = list(SCHEMA)
ATTRS = CONTENT + ["word_count"]
LABEL_ATTRS = list(pe_data.LABEL_ATTRS)
EPS = ["4.0", "2.0", "1.0", "inf"]
ANN = ("qwen", "claude")
EXTRA_PAIRS = [("maple-ftwc", "maple-ft")]             # ablation (1) also against the ft vote
CURVE_FAMILIES = ["maple", "maple-ft", "augpe", "augpe-ft"]
MEANS = ["blind_mean", "other_mean"] + (["label_mean"] if LABEL_ATTRS else []) + \
        ["all_mean", "blind_content_mean", "other_content_mean"]
METRIC_KEYS = {"blind_mean": "jsd_blind_mean", "other_mean": "jsd_other_mean", "label_mean": "jsd_label_mean",
               "all_mean": "jsd_mean"}
DETAIL = ["ft - t5", "augpe-ft - augpe", "ftwc - ft"]


# ---------------- runs (arm names and bases as quota_sweep/check_mauve_clean.py) ----------------
def arm_name(fam, lam):
    if fam.startswith("augpe"):
        return fam
    if fam.startswith("maple"):
        v = fam[len("maple-"):] if fam != "maple" else "t5"
        return v if lam == 0 else f"{v} lam{lam:g}"
    ann, _, v = fam.partition("-")
    return f"{v or 't5'}+quota({ann}) lam{lam:g}"


def base_family(fam):
    if fam in ("maple", "augpe"):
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


def metrics_of(d):
    rows = [json.loads(l) for l in open(d / "metrics.jsonl") if l.strip()]
    return {int(r["round"]): r for r in rows if "round" in r}          # later lines win (resumed runs)


def default_blind(data):
    if pe_data.DEFAULT_BLIND:
        return list(pe_data.DEFAULT_BLIND)
    p = Path(data) / "blind.json"
    return list(json.loads(p.read_text())["blind"]) if p.exists() else []


def find_runs(data, eps=None, families=None):
    """Finished runs under data, as dicts (path, run, eps, family, lam, seed, arm, rounds, metrics, blind)."""
    data = Path(data)
    cands = []
    for e in EPS:
        for d in sorted(data.glob(f"quota_sweep/eps{e}/*/lam*")):
            m = re.fullmatch(r"lam([0-9.]+)(?:_seed(\d+))?", d.name)
            if m and d.is_dir():
                cands.append((d, e, d.parent.name, float(m.group(1)), int(m.group(2) or 0)))
        for d in sorted(data.glob(f"augpe*/eps{e}/seed*")):
            m = re.fullmatch(r"seed(\d+)", d.name)
            if m and d.is_dir():
                cands.append((d, e, d.parent.parent.name, 0.0, int(m.group(1))))
    runs, skipped, fallback = [], [], None
    for d, e, fam, lam, seed in cands:
        if eps and e not in eps or families and not any(fnmatch.fnmatch(fam, f) for f in families):
            continue
        rounds = []
        if (d / "DONE").exists() and (d / "metrics.jsonl").exists():
            M = metrics_of(d)
            rounds = sorted(t for t in M if (d / f"round_{t}.csv").exists())
        if not rounds:
            skipped.append(str(d.relative_to(data)))
            continue
        try:
            blind = json.loads((d / "cells.json").read_text())["blind"]
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            fallback = default_blind(data) if fallback is None else fallback
            blind = fallback
        runs.append({"path": d, "run": str(d.relative_to(data)), "eps": e, "family": fam, "lam": lam, "seed": seed,
                     "arm": arm_name(fam, lam), "rounds": rounds, "metrics": M,
                     "blind": [a for a in blind if a in ATTRS]})
    if skipped:
        print(f"skipped {len(skipped)} unfinished runs: {', '.join(skipped[:6])}{' ...' if len(skipped) > 6 else ''}")
    return runs


def pick_rounds(rounds, which):
    if which == "last":
        return rounds[-1:]
    if which == "first_last":
        return sorted({rounds[0], rounds[-1]})
    if which == "middle":
        return rounds[1:-1]
    return list(rounds)


def test_ref(args):
    return Path(args.test_ref or Path(args.data) / "quota_sweep" / "test_ref_qwen.csv")


# ---------------- texts and labels ----------------
def tid_of(texts):
    return np.array(["t" + hashlib.sha1(str(t).encode("utf-8")).hexdigest()[:16] for t in texts], dtype=object)


def read_cols(path, want):
    """Columns of `want` that the CSV has; read like the loop does (default NA handling, then str)."""
    want = set(want)
    df = pd.read_csv(path, usecols=lambda c: c in want)
    for c in df.columns:
        df[c] = df[c].astype(str)
    return df


def categories(a):
    return sorted(set(SCHEMA[a]) | {FALLBACK[a], MISSING})


def load_labels(paths, chunk=200_000):
    """Claude labels by tid from annotate_claude.py outputs: one row per tid, one categorical column per content
    attribute (MISSING where the call failed) and ok (labels parsed). Later files win, but a failed row never
    replaces a labelled one."""
    frames, maps = [], [f"map_{a}" for a in CONTENT]
    for k, p in enumerate(paths):
        cols = pd.read_csv(p, nrows=0).columns
        if any(c not in cols for c in maps):
            sys.exit(f"{p}: no map_<attribute> columns of {DATASET} (annotate_claude.py output? PE_DATASET?)")
        key = "tid" if "tid" in cols else "text"
        for ch in pd.read_csv(p, usecols=[key] + maps, dtype=str, keep_default_na=False, na_values=[""],
                              chunksize=chunk):
            m = ch[maps].rename(columns=lambda c: c[4:])
            ok = ~m.isna().all(axis=1).to_numpy()
            tid = ch["tid"].to_numpy(object) if key == "tid" else tid_of(ch["text"].fillna("nan"))
            f = pd.DataFrame({"tid": tid, "ok": ok, "file": k})
            for a in CONTENT:
                v = clean_labels(m, [a])[a].astype(object)
                v[~ok] = MISSING
                f[a] = pd.Categorical(v, categories=categories(a))
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["ok", "file"] + CONTENT).rename_axis("tid")
    L = pd.concat(frames, ignore_index=True)
    return L.sort_values(["ok", "file"], kind="stable").drop_duplicates("tid", keep="last").set_index("tid")


class Store:
    """Fast lookup of Claude labels for arrays of tids."""
    def __init__(self, L):
        self.L, self.n = L, len(L)
        self.ok = L["ok"].to_numpy(bool)
        if self.n:
            self.codes = {a: L[a].cat.codes.to_numpy() for a in CONTENT}
            self.cats = {a: np.asarray(L[a].cat.categories, dtype=object) for a in CONTENT}
        else:
            self.codes = {a: np.zeros(0, int) for a in CONTENT}
            self.cats = {a: np.array([MISSING], dtype=object) for a in CONTENT}

    def get(self, tids):
        """dict attribute -> labels (MISSING where failed or not sent), sent mask, failed mask."""
        idx = self.L.index.get_indexer(tids) if self.n else np.full(len(tids), -1)
        sent = idx >= 0
        lab = {}
        for a in CONTENT:
            v = np.full(len(tids), MISSING, dtype=object)
            v[sent] = self.cats[a][self.codes[a][idx[sent]]]
            lab[a] = v
        ok = np.zeros(len(tids), bool)
        ok[sent] = self.ok[idx[sent]]
        return lab, sent, sent & ~ok


# ---------------- export ----------------
def cmd_export(args):
    """Streams: each round CSV is read, its new texts appended to the output, so memory holds tids, not texts."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.rounds
    target = out / f"texts_{tag}.csv"
    runs = find_runs(args.data, args.eps, args.families)
    if not runs:
        sys.exit(f"no finished runs under {args.data}")
    earlier = set()
    for p in sorted(out.glob("texts_*.csv")):
        if p.name != target.name:
            earlier |= set(pd.read_csv(p, usecols=["tid"], dtype=str)["tid"])
    seen = set(earlier)
    if args.skip_labelled:
        L = load_labels(args.skip_labelled)
        seen |= set(L.index[L["ok"].to_numpy(bool)])
    mine, c = set(), Counter()
    per_fam = Counter()
    tmp = target.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        def emit(texts, kind):
            df = pd.DataFrame({"tid": tid_of(texts), "kind": kind, "text": texts}).drop_duplicates("tid")
            df = df[~df["tid"].isin(mine)]
            mine.update(df["tid"])
            new = df[~df["tid"].isin(seen)]
            seen.update(new["tid"])
            new.to_csv(fh, header=c["rows_written"] == 0 and c["header"] == 0, index=False)
            c["header"] = 1
            c[f"new_{kind}"] += len(new)
            c["words"] += int(new["text"].str.split().str.len().sum())
            c["rows_written"] += len(new)
            return len(texts)
        for r in runs:
            for t in pick_rounds(r["rounds"], args.rounds):
                n = emit(read_cols(r["path"] / f"round_{t}.csv", ["text"])["text"].to_numpy(object), "survivor")
                c["texts"] += n
                c["run_rounds"] += 1
                per_fam[r["family"]] += n
        c["texts"] += emit(read_cols(test_ref(args), ["text"])["text"].to_numpy(object), "test")
    tmp.replace(target)
    n_new = c["new_survivor"] + c["new_test"]
    info = {"dataset": DATASET, "data": str(args.data), "rounds": args.rounds, "eps": args.eps,
            "families": args.families, "runs": len(runs), "run_rounds": c["run_rounds"], "texts": c["texts"],
            "unique": len(mine), "in_earlier_exports": len(mine & earlier), "left_out_total": len(mine) - n_new,
            "new": n_new, "new_survivors": c["new_survivor"], "new_test": c["new_test"],
            "mean_words_new": c["words"] / n_new if n_new else 0.0, "survivor_texts_by_family": dict(per_fam)}
    (out / f"export_{tag}.json").write_text(json.dumps(info, indent=2))
    fams = Counter(r["family"] for r in runs)
    print(f"{DATASET}: {len(runs)} finished runs ({', '.join(f'{f} {n}' for f, n in sorted(fams.items()))})\n"
          f"rounds '{args.rounds}': {c['run_rounds']} run x rounds, {c['texts']:,} texts with the test set, "
          f"{len(mine):,} unique; {len(mine) - n_new:,} already exported or labelled\n"
          f"-> {target}: {n_new:,} texts ({c['new_survivor']:,} survivors, {c['new_test']:,} test; "
          f"mean {info['mean_words_new']:.0f} words)\n"
          f"next: annotate_claude.py count --csv {target} --out {out / f'claude_{tag}.csv'}  (cost estimate)")


# ---------------- analysis helpers ----------------
def jsd_or_nan(a, b):
    if not np.any(a != MISSING) or not np.any(b != MISSING):
        return float("nan")
    return jsd(a, b)


def add_means(J, blind):
    def mean(attrs):
        return float(np.mean([J[a] for a in attrs])) if attrs else float("nan")
    other = [a for a in ATTRS if a not in blind and a not in LABEL_ATTRS]
    out = {"blind_mean": mean(blind), "other_mean": mean(other), "all_mean": mean(ATTRS),
           "blind_content_mean": mean([a for a in blind if a != "word_count"]),
           "other_content_mean": mean([a for a in other if a != "word_count"])}
    if LABEL_ATTRS:
        out["label_mean"] = mean(LABEL_ATTRS)
    return out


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
    return float(cohen_kappa_score(a[ok].astype(str), b[ok].astype(str))), int(ok.sum())


def sig(m, h):
    if m != m or h != h:
        return 0
    return int(np.sign(m)) if abs(m) > h else 0


def verdict(qm, qh, cm, ch):
    if cm != cm:
        return "no Claude labels"
    sq, sc = sig(qm, qh), sig(cm, ch)
    word = lambda s: "better" if s < 0 else "worse"          # noqa: E731  (lower JSD = closer to real)
    if sq and sq == sc:
        return f"both {word(sq)}"
    if sq and sc:
        return "opposite"
    if sq:
        return f"Qwen only {word(sq)}"
    if sc:
        return f"Claude only {word(sc)}"
    return "neither"


SHORT = {"both better": "both ↓", "both worse": "both ↑", "opposite": "**opposite**", "neither": "—",
         "Qwen only better": "Q only ↓", "Qwen only worse": "Q only ↑", "Claude only better": "C only ↓",
         "Claude only worse": "C only ↑", "no Claude labels": "no C"}


def pm(m, h):
    if m != m:
        return "—"
    return f"{m:+.3f}" + ("" if h != h else f"±{h:.3f}")


# ---------------- analyze ----------------
def cmd_analyze(args):
    out = Path(args.out) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.data, args.eps, args.families)
    if not runs:
        sys.exit(f"no finished runs under {args.data}")
    probe = pd.read_csv(runs[0]["path"] / f"round_{runs[0]['rounds'][0]}.csv", nrows=0).columns
    if f"eval_{CONTENT[0]}" not in probe:
        sys.exit(f"{runs[0]['path']}: no eval_{CONTENT[0]} column: wrong PE_DATASET ({DATASET}) for {args.data}?")
    print(f"loading Claude labels from {len(args.labels)} file(s) ...", flush=True)
    store = Store(load_labels(args.labels))

    tref = test_ref(args)
    test = read_cols(tref, ["text"] + [f"ref_{a}" for a in CONTENT])
    raw = pd.read_csv(tref, usecols=lambda c: c in set(CONTENT))          # labels shipped with the test CSV
    csv_lab = clean_labels(raw, [a for a in CONTENT if a in raw.columns])
    t_tid = tid_of(test["text"])
    t_claude, t_sent, t_failed = store.get(t_tid)
    test_ok = t_sent.mean() >= args.min_coverage
    lab_t = {"qwen": {a: test[f"ref_{a}"].to_numpy(object) for a in CONTENT}, "claude": t_claude}
    wc_t = word_count_bin(test["text"]).astype(object)
    if not test_ok:
        print(f"WARNING: only {t_sent.mean():.1%} of the test set has Claude labels: no Claude JSD at all")

    recs, cov, checks, fail_rows = [], [], [], []
    last_lab = []                                     # last round labels for kappa: (eps, arm, {qwen, claude})
    base_cnt = {a: Counter() for a in CONTENT}        # Qwen labels of all survivors sent to Claude
    fail_cnt = {a: Counter() for a in CONTENT}        # ... and of those whose Claude call failed
    for k, r in enumerate(runs):
        for t in r["rounds"]:
            df = read_cols(r["path"] / f"round_{t}.csv", ["text"] + [f"eval_{a}" for a in CONTENT])
            n = len(df)
            q = {a: df[f"eval_{a}"].to_numpy(object) if f"eval_{a}" in df else np.full(n, MISSING, object)
                 for a in CONTENT}
            c, sent, failed = store.get(tid_of(df["text"]))
            wc = word_count_bin(df["text"]).astype(object)
            is_last = t == r["rounds"][-1]
            key = {"eps": r["eps"], "family": r["family"], "lam": r["lam"], "arm": r["arm"], "seed": r["seed"],
                   "round": t, "is_last": is_last}
            covered = bool(test_ok and n and sent.mean() >= args.min_coverage)
            cov.append({**key, "run": r["run"], "n": n, "sent": int(sent.sum()), "failed": int(failed.sum()),
                        "claude_jsd": covered})
            Jq = {a: jsd_or_nan(q[a], lab_t["qwen"][a]) for a in CONTENT}
            Jq["word_count"] = jsd_or_nan(wc, wc_t)
            Js = {"qwen": {**Jq, **add_means(Jq, r["blind"])}}
            if covered:
                Jc = {a: jsd_or_nan(c[a], lab_t["claude"][a]) for a in CONTENT}
                Jc["word_count"] = Jq["word_count"]
                Js["claude"] = {**Jc, **add_means(Jc, r["blind"])}
            for ann, J in Js.items():
                for attr, v in J.items():
                    recs.append({**key, "annotator": ann, "attribute": attr, "jsd": v,
                                 "n": int(np.sum((q if ann == "qwen" else c).get(attr, wc) != MISSING))})
            m = r["metrics"].get(t, {})
            for attr in ATTRS:
                if f"jsd_{attr}" in m:
                    checks.append({"run": r["run"], "round": t, "key": f"jsd_{attr}", "stored": m[f"jsd_{attr}"],
                                   "here": Js["qwen"][attr]})
            for attr, mk in METRIC_KEYS.items():
                if mk in m and attr in Js["qwen"]:
                    checks.append({"run": r["run"], "round": t, "key": mk, "stored": m[mk], "here": Js["qwen"][attr]})
            if sent.any():
                for a in CONTENT:
                    base_cnt[a].update(q[a][sent])
                    fail_cnt[a].update(q[a][failed])
            if failed.any():
                fail_rows.append({**key, "run": r["run"], "failed": int(failed.sum()), "sent": int(sent.sum())})
            if is_last and covered:
                last_lab.append((r["eps"], r["arm"], {"qwen": q, "claude": c}))
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(runs)} runs", flush=True)

    J = pd.DataFrame(recs)
    C = pd.DataFrame(cov)
    K = pd.DataFrame(checks)
    if not K.empty:
        K["absdiff"] = (K["stored"].astype(float) - K["here"].astype(float)).abs()
    P = paired(J)
    CU = curves(J, args.curve_eps)
    A = agreement(lab_t, csv_lab, t_sent, last_lab)
    F = floor(lab_t, wc_t, test_ok, args.floor_splits)
    FR = pd.DataFrame(fail_rows)
    FL = failed_labels(base_cnt, fail_cnt)
    for name, df in [("jsd_rounds", J), ("coverage", C), ("metrics_check", K), ("paired", P), ("curves", CU),
                     ("agreement", A), ("floor", F), ("failures", FR), ("failed_labels", FL)]:
        df.to_csv(out / f"{name}.csv", index=False)
    info = {"data": str(args.data), "labels": [str(p) for p in args.labels], "n_labels": store.n,
            "n_labels_failed": int((~store.ok).sum()), "test": str(tref), "n_test": len(test),
            "test_sent": int(t_sent.sum()), "test_failed": int(t_failed.sum()), "runs": len(runs),
            "min_coverage": args.min_coverage}
    md = report(info, J, C, K, P, CU, A, F, FR, FL, args)
    (out / "REPORT.md").write_text(md)
    print(md)
    print(f"\nCSVs and REPORT.md in {out}")


def paired(J):
    L = J[J["is_last"]]
    if L.empty:
        return pd.DataFrame()
    groups = {k: g.set_index("seed")["jsd"] for k, g in L.groupby(["eps", "family", "lam", "annotator", "attribute"])}
    fams = set(map(tuple, L[["eps", "family", "lam"]].drop_duplicates().to_numpy()))
    pairs = [(e, f, lam, base_family(f), 0.0) for e, f, lam in fams if base_family(f)]
    pairs += [(e, f, 0.0, b, 0.0) for f, b in EXTRA_PAIRS for e in EPS if (e, f, 0.0) in fams]
    rows = []
    for e, f, lam, b, bl in pairs:
        if (e, b, bl) not in fams:
            continue
        for attr in ATTRS + MEANS:
            row = {"eps": e, "pair": f"{arm_name(f, lam)} - {arm_name(b, bl)}", "family": f, "lam": lam, "base": b,
                   "attribute": attr}
            for ann in ANN:
                A, B = groups.get((e, f, lam, ann, attr)), groups.get((e, b, bl, ann, attr))
                m, h, n = t_ci((A - B).dropna()) if A is not None and B is not None else (np.nan, np.nan, 0)
                row.update({f"{ann}_mean": m, f"{ann}_ci95": h, f"{ann}_seeds": n})
            row["verdict"] = verdict(row["qwen_mean"], row["qwen_ci95"], row["claude_mean"], row["claude_ci95"])
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    P = pd.DataFrame(rows)
    P["_o"] = [(EPS.index(e), order_key(p.split(" - ")[0]), p) for e, p in zip(P.eps, P.pair)]
    return P.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)


def curves(J, eps):
    C = J[(J.eps == eps) & (J.lam == 0) & J.family.isin(CURVE_FAMILIES) & J.attribute.isin(MEANS)]
    rows = []
    for (fam, arm, ann, attr, t), g in C.groupby(["family", "arm", "annotator", "attribute", "round"]):
        m, h, n = t_ci(g["jsd"])
        rows.append({"eps": eps, "family": fam, "arm": arm, "annotator": ann, "attribute": attr, "round": t,
                     "mean": m, "ci95": h, "seeds": n})
    return pd.DataFrame(rows)


def agreement(lab_t, csv_lab, t_sent, last_lab):
    rows = []
    for a in CONTENT:
        k, n = kappa(lab_t["claude"][a], lab_t["qwen"][a])
        rows.append({"set": "test", "pair": "claude vs qwen", "attribute": a, "kappa": k, "n": n})
        if a in csv_lab:
            cl = csv_lab[a].astype(object)
            for ann in ANN:
                k, n = kappa(lab_t[ann][a], cl)
                rows.append({"set": "test", "pair": f"{ann} vs test csv", "attribute": a, "kappa": k, "n": n})
    by = {}
    for e, arm, lab in last_lab:
        by.setdefault((e, arm), []).append(lab)
    for (e, arm), labs in by.items():
        for a in CONTENT:
            qa = np.concatenate([x["qwen"][a] for x in labs])
            ca = np.concatenate([x["claude"][a] for x in labs])
            k, n = kappa(ca, qa)
            rows.append({"set": f"last round eps{e} {arm}", "pair": "claude vs qwen", "attribute": a, "kappa": k,
                         "n": n})
    return pd.DataFrame(rows)


def floor(lab_t, wc_t, test_ok, splits):
    rng = np.random.default_rng(0)
    n = len(wc_t)
    acc = {}
    for _ in range(splits):
        p = rng.permutation(n)
        h1, h2 = p[: n // 2], p[n // 2:]
        for ann in ANN:
            if ann == "claude" and not test_ok:
                continue
            for a in ATTRS:
                v = wc_t if a == "word_count" else lab_t[ann][a]
                acc.setdefault((ann, a), []).append(jsd_or_nan(v[h1], v[h2]))
    return pd.DataFrame([{"annotator": ann, "attribute": a, "jsd": float(np.nanmean(v)), "splits": len(v)}
                         for (ann, a), v in acc.items()])


def failed_labels(base_cnt, fail_cnt):
    rows = []
    for a in CONTENT:
        nb, nf = sum(base_cnt[a].values()), sum(fail_cnt[a].values())
        if not nf:
            continue
        for v, c in fail_cnt[a].most_common():
            rows.append({"attribute": a, "qwen_label": v, "failed": c, "share_failed": c / nf,
                         "share_all": base_cnt[a][v] / max(nb, 1)})
    return pd.DataFrame(rows)


# ---------------- report ----------------
def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def report(info, J, C, K, P, CU, A, F, FR, FL, args):
    L = [f"# Claude relabel, {DATASET}", "",
         f"Data `{info['data']}`; Claude labels from {len(info['labels'])} file(s): {info['n_labels']:,} texts "
         f"({info['n_labels_failed']:,} failed calls). Test set: {info['n_test']:,} texts, {info['test_sent']:,} with "
         f"Claude labels ({info['test_failed']} failed). Runs: {info['runs']}; run x rounds: {len(C)}, with Claude "
         f"JSD: {int(C['claude_jsd'].sum()) if len(C) else 0} (needs >= {info['min_coverage']:.0%} of the survivors "
         f"sent). JSD against the full test set; lower = closer to real.", ""]

    L += ["## 1. Check: Qwen JSD recomputed here vs metrics.jsonl", ""]
    if K.empty:
        L += ["No stored values to compare.", ""]
    else:
        bad = K[K["absdiff"] > 1e-6]
        L += [f"{len(K):,} stored values, max |difference| {K['absdiff'].max():.2e}; {len(bad)} differ by > 1e-6"
              + (" (labels, rounds or blind lists do not match the loop: read metrics_check.csv)" if len(bad) else
                 " (the pipeline here reproduces the loop's numbers)."), ""]

    L += ["## 2. Coverage", ""]
    if len(C):
        g = C.groupby(["eps", "arm"])
        cv = pd.DataFrame({"runs": g["seed"].nunique(), "run_rounds": g.size(), "with_claude": g["claude_jsd"].sum(),
                           "last_with_claude": C[C.is_last].groupby(["eps", "arm"])["claude_jsd"].sum(),
                           "failed": g["failed"].sum(), "sent": g["sent"].sum()}).fillna(0).reset_index()
        cv["_o"] = [(EPS.index(e), order_key(a)) for e, a in zip(cv.eps, cv.arm)]
        cv = cv.sort_values("_o")
        L += [table(["eps", "arm", "runs", "run x rounds", "with Claude", "last round with Claude", "failed / sent"],
                    [[r.eps, r.arm, int(r.runs), int(r.run_rounds), int(r.with_claude), int(r.last_with_claude),
                      f"{int(r.failed)} / {int(r.sent):,}"] for r in cv.itertuples()]), ""]

    L += ["## 3. Last round: arm - base, paired by seed (mean ± 95 % t-interval)", "",
          "Each cell: Qwen / Claude, then the verdict. ↓ = arm closer to real, ↑ = farther; \"both\" = both intervals "
          "exclude 0 in the same direction; \"Q only\" / \"C only\" = only that annotator's interval excludes 0; "
          "— = neither. Means as metrics.jsonl (word_count included where it belongs).", ""]
    if len(P):
        head = ["eps", "pair", "seeds"] + [m.replace("_mean", "") for m in MEANS[:-2]]
        rows = []
        for (e, pair), g in P.groupby(["eps", "pair"], sort=False):
            g = g.set_index("attribute")
            cells = []
            for m in MEANS[:-2]:
                x = g.loc[m]
                cells.append(f"{pm(x.qwen_mean, x.qwen_ci95)} / {pm(x.claude_mean, x.claude_ci95)} "
                             f"{SHORT.get(x.verdict, x.verdict)}")
            rows.append([e, pair, int(g.loc["all_mean"].qwen_seeds)] + cells)
        L += [table(head, rows), ""]
        L += ["Content-only means (no word_count):", ""]
        rows = []
        for (e, pair), g in P.groupby(["eps", "pair"], sort=False):
            g = g.set_index("attribute")
            rows.append([e, pair] + [f"{pm(g.loc[m].qwen_mean, g.loc[m].qwen_ci95)} / "
                                     f"{pm(g.loc[m].claude_mean, g.loc[m].claude_ci95)} "
                                     f"{SHORT.get(g.loc[m].verdict, g.loc[m].verdict)}" for m in MEANS[-2:]])
        L += [table(["eps", "pair", "blind (content)", "other (content)"], rows), ""]

    L += ["## 4. Per attribute, selected pairs (last round)", ""]
    fl = F.pivot_table(index="attribute", columns="annotator", values="jsd") if len(F) else pd.DataFrame()
    detail = args.detail or DETAIL
    shown = 0
    for (e, pair), g in (P.groupby(["eps", "pair"], sort=False) if len(P) else []):
        if pair not in detail:
            continue
        shown += 1
        rows = []
        for x in g[g.attribute.isin(ATTRS)].itertuples():
            f = (f"{fl.loc[x.attribute, 'qwen']:.3f} / {fl.loc[x.attribute, 'claude']:.3f}"
                 if x.attribute in fl.index and "claude" in fl.columns else "—")
            rows.append([x.attribute, pm(x.qwen_mean, x.qwen_ci95), pm(x.claude_mean, x.claude_ci95),
                         SHORT.get(x.verdict, x.verdict), f])
        L += [f"**eps {e}: {pair}**", "", table(["attribute", "Qwen", "Claude", "verdict", "floor Q / C"], rows), ""]
    if not shown:
        L += ["None of the selected pairs has a finished last round.", ""]

    L += [f"## 5. eps {args.curve_eps} over rounds (mean over seeds)", ""]
    if len(CU):
        for attr in [m for m in MEANS[:-2] if m in set(CU.attribute)]:
            W = CU[CU.attribute == attr].pivot_table(index="round", columns=["arm", "annotator"], values="mean")
            cols = [(a, n) for a in ["t5", "ft", "augpe", "augpe-ft"] for n in ANN if (a, n) in W.columns]
            if not cols:
                continue
            W = W[cols]
            L += [f"**{attr}**", "", table(["round"] + [f"{a} {n[0].upper()}" for a, n in cols],
                                           [[t] + [("—" if v != v else f"{v:.3f}") for v in row]
                                            for t, row in zip(W.index, W.to_numpy())]), ""]
    else:
        L += ["No runs.", ""]

    L += ["## 6. Agreement (Cohen's kappa)", ""]
    if len(A):
        T = A[A.set == "test"].pivot_table(index="attribute", columns="pair", values="kappa")
        cols = [c for c in ["claude vs qwen", "claude vs test csv", "qwen vs test csv"] if c in T.columns]
        L += ["Test set. Test CSV labels: bioRxiv = MAPLE's Gemini labels; OpenReview = the real area / recommendation "
              "fields, MAPLE's Gemini labels for the rest.", "",
              table(["attribute"] + cols, [[a] + [("—" if T.loc[a, c] != T.loc[a, c] else f"{T.loc[a, c]:.2f}")
                                                  for c in cols] for a in CONTENT if a in T.index]), ""]
        S = A[A.set.str.startswith(f"last round eps{args.curve_eps} ")]
        if len(S):
            S = S.assign(arm=S.set.str.replace(f"last round eps{args.curve_eps} ", "", regex=False))
            W = S.pivot_table(index="attribute", columns="arm", values="kappa")
            arms = sorted(W.columns, key=order_key)
            L += [f"Survivors, last round, eps {args.curve_eps}, Claude vs Qwen:", "",
                  table(["attribute"] + arms, [[a] + [("—" if W.loc[a, c] != W.loc[a, c] else f"{W.loc[a, c]:.2f}")
                                                      for c in arms] for a in CONTENT if a in W.index]), ""]

    L += ["## 7. Floor: JSD between random halves of the full test set", ""]
    if len(F):
        L += [table(["attribute", "Qwen", "Claude"],
                    [[a] + [("—" if a not in fl.index or n not in fl.columns else f"{fl.loc[a, n]:.3f}") for n in ANN]
                     for a in ATTRS]), ""]

    L += ["## 8. Failed Claude calls (refusals, unparsable answers)", ""]
    if len(FR):
        tot_f, tot_s = int(C["failed"].sum()), int(C["sent"].sum())
        by = FR[FR.is_last].groupby(["eps", "arm"])["failed"].sum().reset_index()
        L += [f"{tot_f:,} of {tot_s:,} survivor texts sent ({tot_f / max(tot_s, 1):.2%}); test set "
              f"{info['test_failed']}. Last round by arm: "
              + (", ".join(f"eps{r.eps} {r.arm} {int(r.failed)}" for r in by.itertuples()) or "none") + ".", ""]
        if len(FL):
            FL = FL.assign(ratio=FL.share_failed / FL.share_all.clip(lower=1e-9))
            top = FL[FL.failed >= 3].sort_values("ratio", ascending=False).groupby("attribute").head(1)
            L += ["Most over-represented Qwen label among the failed texts, per attribute (share among failed vs "
                  "among all texts sent):", "",
                  table(["attribute", "Qwen label", "failed", "share failed", "share all"],
                        [[r.attribute, r.qwen_label, int(r.failed), f"{r.share_failed:.1%}", f"{r.share_all:.1%}"]
                         for r in top.itertuples()]), ""]
    else:
        L += ["None among the survivors.", ""]
    return "\n".join(L)


# ---------------- main ----------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("export", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--data", required=True, help="$PE_DATA, e.g. /work/$USER/PE-metadata")
        s.add_argument("--out", required=True, help="relabel folder, e.g. $PE_DATA/claude_full")
        s.add_argument("--test_ref", default=None, help="default: <data>/quota_sweep/test_ref_qwen.csv")
        s.add_argument("--eps", nargs="+", default=None, choices=EPS, help="only these eps (default: all)")
        s.add_argument("--families", nargs="+", default=None,
                       help="only these run families (glob patterns: maple maple-ft 'augpe*'; default: all)")
        if name == "export":
            s.add_argument("--rounds", choices=["last", "first_last", "middle", "all"], default="first_last")
            s.add_argument("--tag", default=None, help="file name tag (default: the --rounds value)")
            s.add_argument("--skip_labelled", nargs="+", default=None,
                           help="annotated CSVs whose labelled texts need no new call (e.g. the pilot's)")
        else:
            s.add_argument("--labels", nargs="+", required=True, help="annotate_claude.py outputs (map_<a> columns)")
            s.add_argument("--min_coverage", type=float, default=0.99)
            s.add_argument("--curve_eps", default="4.0", choices=EPS)
            s.add_argument("--floor_splits", type=int, default=20)
            s.add_argument("--detail", nargs="+", default=None, help=f"pairs shown per attribute (default {DETAIL})")
    args = p.parse_args(argv)
    {"export": cmd_export, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
