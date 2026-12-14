"""Collect the results of downstream/icl_autocomplete.py: <root>/**/result.json and per_text.csv, against
<root>/zeroshot (the same test texts, no demos).

Per run (one demo set, one mode, one random seed), over the kept test texts. Every run scores the same tokens of the
same texts as the zeroshot run, so text length does not bias a comparison; it only sets the weights when tokens are
pooled. The gain is therefore taken per position of the target token first:
  gain_b     per bucket b of target positions (0-31, 32-63, 64-127, 128-255, 256-511, 512+): (sum nll_zeroshot -
             sum nll) / tokens, over the texts that reach the bucket (grouping "position" in icl_groups.csv)
  gain       the main number: mean of gain_b over target positions 0-255, each position weighted equally
             (buckets weighted by their width), each text weighted equally within a position. Adding long texts
             does not move weight between positions. Nats per target token that the demos save (> 0: they help).
  gain_tok   robustness: all target tokens pooled (long texts weigh more, late positions weigh more)
  gain_text  robustness: mean over texts of each text's gain per token (every text weighs the same)
  nll        NLL per target token;  acc = top-1 hits / target tokens;  d_acc = acc - acc of zeroshot
  frac_pos   share of test texts whose own gain is above 0
  sim_top1   mean cosine of each query to its nearest text of the set (coverage of the set; the same in both modes)
  sim_used   mean cosine of the demos shown;  demos, demo_tokens: per prompt
  rho_sim    Spearman correlation over test texts of the per-text gain and sim_used (do nearer demos help more?)
  metadata coverage (where the set has the labels of the run's --meta_source, any mode): meta_dist_top1 = Hamming
             distance of a query to its nearest set text by metadata, share_exact = share of queries with at least one
             set text of the same label profile, meta_n_exact = such texts per query, meta_dist_used = distance of the
             demos shown
A demo set run with several random seeds (mode rand) gets the mean over them. A "setting" is (tree, arm, lambda,
round, variant); variant = the demo tag (retr-<retriever>-b<B>m<M>k<K>, rand-b<B>m<M>k<K>). One more variant is
derived per demo set: <retr-<retriever>|meta-<source>>-minus-rand-<b..>, the retr (meta) gain minus the rand gain of
the same set (what nearness by text (by metadata) adds over in-domain text).

Written to --out (default: <root>):
  icl_runs.csv      every run as one row, with the metrics above
  icl_settings.csv  per setting: mean, sd and n over PE seeds (csv sets: over sample seeds)
  icl_paired.csv    paired differences to the baseline (--baseline, lambda 0: the t5 vote), same PE seed, same
                    variant, as summarize_ntp.paired (Aug-PE: "last vs last" and by round)
  icl_groups.csv    gain, nll, acc inside groups of the test set (category, ref_<attr> tail / head / rare, length),
                    with the paired difference to the baseline
  ICL.md            the main tables

    python downstream/summarize_icl.py --root $PE_DATA/icl_ac/Llama-3.1-8B_p64_c1024 \\
        --test_ref $PE_DATA/quota_sweep/test_ref_qwen.csv
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from downstream.icl_autocomplete import TGT_EDGES, bucket_names  # noqa: E402
from downstream.summarize_ntp import (arm_name, fmt, md_table, paired, per_set, pm, settings,  # noqa: E402
                                      test_groups)

METRICS = ["gain", "gain_tok", "gain_text", "nll", "acc", "d_acc", "frac_pos", "sim_top1", "sim_used", "rho_sim",
           "meta_dist_top1", "share_exact", "meta_n_exact", "meta_dist_used",
           "demos", "demo_tokens"]
GMETRICS = ["gain", "nll", "acc", "sim_top1"]
PAIRED = ["gain", "gain_tok", "gain_text", "acc", "sim_top1", "sim_used"]
MAIN_UPTO = 256                     # the main gain averages target positions 0 .. MAIN_UPTO - 1


def spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return float("nan")
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def bucket_widths(upto=MAIN_UPTO, edges=TGT_EDGES):
    """Width of each target-position bucket inside positions 0 .. upto - 1 (0 for buckets beyond)."""
    lo, hi = np.array([0, *edges]), np.array([*edges, np.inf])
    return np.clip(np.minimum(hi, upto) - lo, 0, None)


def bucket_gains(pt, z, nb=len(TGT_EDGES) + 1):
    """gain_b per bucket: (zeroshot NLL - NLL) / tokens over the texts that reach it (NaN where no token)."""
    k = np.array([pt[f"k_b{b}"].sum() for b in range(nb)], float)
    d = np.array([z[f"nll_b{b}"].sum() - pt[f"nll_b{b}"].sum() for b in range(nb)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k > 0, d / k, np.nan), k


def main_gain(pt, z):
    """Mean of gain_b over target positions 0 .. MAIN_UPTO - 1, buckets weighted by width (buckets with no token
    left out and the rest re-weighted)."""
    g, _ = bucket_gains(pt, z)
    w = bucket_widths()
    ok = (w > 0) & ~np.isnan(g)
    return float((w[ok] * g[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")


def run_metrics(pt, z):
    """Metrics of one run from its per-text rows pt and the zeroshot rows z (same idx, any subset of texts)."""
    tok = pt.n_cont.sum()
    gain_i = (z.nll.to_numpy() - pt.nll.to_numpy()) / pt.n_cont.to_numpy()
    return dict(gain=main_gain(pt, z), gain_tok=float((z.nll.sum() - pt.nll.sum()) / tok),
                gain_text=float(gain_i.mean()), nll=float(pt.nll.sum() / tok),
                acc=float(pt.n_correct.sum() / tok), d_acc=float((pt.n_correct.sum() - z.n_correct.sum()) / tok),
                frac_pos=float((gain_i > 0).mean()), sim_top1=float(pt.sim_top1.mean()),
                sim_used=float(pt.sim_used.mean()), rho_sim=spearman(gain_i, pt.sim_used.to_numpy(float)),
                demos=float(pt.n_demos.mean()), demo_tokens=float(pt.demo_tokens.mean()),
                **meta_cov(pt), n_test_texts=int(len(pt)), n_target_tokens=int(tok))


def meta_cov(pt):
    """Metadata coverage from the meta_* per-text columns (NaN where the run had no labels)."""
    if "meta_dist_top1" not in pt or pt.meta_dist_top1.isna().all():
        return dict(meta_dist_top1=np.nan, share_exact=np.nan, meta_n_exact=np.nan, meta_dist_used=np.nan)
    return dict(meta_dist_top1=float(pt.meta_dist_top1.mean()), share_exact=float((pt.meta_n_exact > 0).mean()),
                meta_n_exact=float(pt.meta_n_exact.mean()), meta_dist_used=float(pt.meta_dist_used.mean()))


def load(root):
    rows, z = [], None
    for f in sorted(Path(root).rglob("result.json")):
        r = json.loads(f.read_text())
        r["dir"] = str(f.parent)
        if r["kind"] == "zeroshot":
            z = r
        else:
            rows.append(r)
    R = pd.DataFrame(rows)
    if len(R):
        R["lam"] = pd.to_numeric(R["lam"], errors="coerce")
        R["round"] = pd.to_numeric(R["round"], errors="coerce")
    return R, z


def budget_of(variant):
    m = re.search(r"b\d+m\d+k\d+(?:-clean)?$", variant)
    return m.group(0) if m else None


def relevance(S, cols=("gain", "gain_tok", "gain_text", "acc")):
    """Per demo set: retr (and meta) minus rand of the same budget (variant <retr-..|meta-..>-minus-rand-<budget>)."""
    by = ["tree", "arm", "lam", "round", "seed", "kind", "budget"]
    S = S.assign(budget=S.variant.map(budget_of))
    near, rand = S[S.variant.str.match(r"(retr|meta)-")], S[S.variant.str.startswith("rand-")]
    d = near.merge(rand[by + list(cols)], on=by, suffixes=("", "_rand"))
    if d.empty:
        return d
    for c in cols:
        d[c] = d[c] - d[c + "_rand"]
    d["variant"] = d.variant.str.replace(r"-b\d+m\d+k\d+(?:-clean)?$", "", regex=True) + "-minus-rand-" + d.budget
    return d[["tree", "arm", "lam", "round", "variant", "seed", "kind", "is_last", *cols]]


def report(R, z, ST, P, G, baseline, root, cfg):
    L = [f"# ICL autocomplete ({root})", "",
         f"LLM `{cfg.get('llm_tag')}`; query = first {cfg.get('prefix_tokens')} tokens of a real test text, target = "
         f"the rest, at most {cfg.get('cont_tokens')} tokens (at least {cfg.get('min_cont')}); {cfg.get('n_kept')} of "
         f"{cfg.get('n_test')} test texts kept. Zero-shot: NLL {z['nll_per_token']:.4f} nats/token, top-1 acc "
         f"{z['acc']:.4f}.",
         "", f"`gain` = zero-shot NLL minus NLL, nats per target token (> 0: the demos help), averaged over target "
         f"positions 0–{MAIN_UPTO - 1} with each position weighted equally (`gain_tok`: all tokens pooled; "
         "`gain_text`: every text weighted equally). ± after a mean = sd over "
         f"PE seeds; Δ = paired difference to `{baseline}` λ0 (t5 vote), same PE seed, ± = half-width of the 95% "
         "t-interval. `sim_top1` = cosine of a query to its nearest set text (coverage). "
         "`...-minus-rand-...` = retr (meta) gain minus rand gain of the same set (what nearness adds).", ""]
    if R.variant.str.startswith("meta-").any():
        L += ["`meta-<source>`: demos nearest by metadata (Hamming distance, ties at random). The query's labels "
              "describe the whole test text, target included: compare sets within meta, not meta with retr "
              "(prefix only).", ""]
    pe = ST[ST.kind == "pe"]

    def delta(r, cmp, metric="gain"):
        if P.empty:
            return ""
        p = P[(P.tree == r.tree) & (P.arm == r.arm) & (P.variant == r.variant) & (P.metric == metric)
              & (P.comparison == cmp) & ((P.lam == r.lam) | (P.lam.isna() & pd.isna(r.lam))) & (P["round"] == r["round"])]
        return "" if p.empty else f"{p['diff'].iloc[0]:+.4f} ± {fmt(p.ci95.iloc[0])} (n={p.n.iloc[0]})"

    def g(r, c, nd=3):
        return fmt(r[c], nd) if c in r and not pd.isna(r[c]) else ""

    for title, sel in [("Last round", pe[pe.is_last]), ("Round 0", pe[(pe["round"] == 0) & ~pe.is_last])]:
        for (eps, variant), gr in sel.assign(eps=sel.tree.str.split("/").str[-1]).groupby(["eps", "variant"]):
            rows = []
            for _, r in gr.sort_values(["tree", "arm", "lam"]).iterrows():
                base_tree = ((pe.tree == r.tree) & (pe.arm == baseline) & (pe.lam == 0)).any()
                cmp = f"round {int(r['round'])}" if base_tree else ("last vs last" if r.is_last else f"round {int(r['round'])}")
                rows.append([arm_name(r), int(r["round"]), int(r.n), pm(r.gain, r.gain_sd), delta(r, cmp),
                             g(r, "gain_tok", 4), delta(r, cmp, "gain_tok"), g(r, "gain_text", 4), delta(r, cmp, "gain_text"),
                             pm(r.acc, r.get("acc_sd"), 4), g(r, "sim_top1"), delta(r, cmp, "sim_top1"),
                             g(r, "sim_used"), g(r, "frac_pos", 2), g(r, "rho_sim", 2), g(r, "demos", 1),
                             g(r, "demo_tokens", 0)])
            L += [f"## {title}, {eps}, `{variant}`", "",
                  md_table(["arm", "round", "seeds", "gain", "Δ gain", "gain_tok", "Δ gain_tok", "gain_text",
                            "Δ gain_text", "acc", "sim_top1", "Δ sim_top1", "sim_used", "frac_pos", "rho_sim", "demos",
                            "demo tokens"], rows), ""]
    ref = ST[ST.kind == "csv"]
    if len(ref):
        rows = [[r.arm, r.variant, int(r.n), pm(r.gain, r.gain_sd), pm(r.acc, r.get("acc_sd"), 4), g(r, "sim_top1"),
                 g(r, "sim_used"), g(r, "frac_pos", 2), g(r, "demos", 1)]
                for _, r in ref.sort_values(["arm", "variant"]).iterrows()]
        L += ["## Reference demo sets (random rows of a CSV; ± = sd over sample seeds)", "",
              md_table(["set", "variant", "samples", "gain", "acc", "sim_top1", "sim_used", "frac_pos", "demos"], rows), ""]
    cov = pe[pe.is_last & pe.variant.str.startswith("meta-") & ~pe.variant.str.contains("minus")]
    if len(cov):
        rows = [[r.variant, arm_name(r), int(r.n), pm(r.gain, r.gain_sd), delta(r, "last vs last" if r.tree.startswith("augpe")
                 else f"round {int(r['round'])}"), g(r, "share_exact"), g(r, "meta_n_exact", 1), g(r, "meta_dist_top1", 2),
                 g(r, "meta_dist_used", 2)] for _, r in cov.sort_values(["variant", "tree", "arm", "lam"]).iterrows()]
        L += ["## Metadata coverage (mode meta, last round)", "",
              "`share_exact` = share of queries with at least one set text of the same label profile; `exact / query` = "
              "such texts per query; distances = number of attributes that differ.", "",
              md_table(["variant", "arm", "seeds", "gain", "Δ gain", "share_exact", "exact / query", "dist nearest",
                        "dist demos"], rows), ""]
    if len(R) and R.n_near_dup.fillna(0).sum() > 0:
        d = R[R.n_near_dup > 0].groupby("demo_set").n_near_dup.max().sort_values(ascending=False).head(10)
        L += ["## Near copies (sim_top1 ≥ 0.95): demo sets that may hold a test text", "",
              md_table(["demo set", "queries"], [[k, int(v)] for k, v in d.items()]), ""]
    if len(G):
        pos = G[(G.kind == "pe") & G.is_last & (G.grouping == "position")]
        order = {n: i for i, n in enumerate(bucket_names())}
        for (eps, variant), gr in pos.assign(eps=pos.tree.str.split("/").str[-1]).groupby(["eps", "variant"]):
            rows = []
            for _, r in gr.assign(o=gr.group.map(order)).sort_values(["o", "tree", "arm", "lam"]).iterrows():
                d = "" if pd.isna(r.get("d_gain")) else f"{r['d_gain']:+.4f} ± {fmt(r['ci95_gain'])}"
                rows.append([r.group, int(r.n_test_texts), arm_name(r), pm(r.gain, r.gain_sd), d])
            L += [f"## By target position: last round, {eps}, `{variant}`", "",
                  "Gain on the target tokens at these positions (0 = first token after the prefix), over the test "
                  "texts that reach them.", "",
                  md_table(["target positions", "test texts", "arm", "gain", "Δ gain"], rows), ""]
        last = G[(G.kind == "pe") & G.is_last & G.variant.str.match(r"(retr|meta)-") & ~G.variant.str.contains("minus")
                 & (G.grouping != "position")]
        for (eps, variant), gr in last.assign(eps=last.tree.str.split("/").str[-1]).groupby(["eps", "variant"]):
            rows = []
            for _, r in gr.sort_values(["grouping", "group", "tree", "arm", "lam"]).iterrows():
                d = "" if pd.isna(r.get("d_gain")) else f"{r['d_gain']:+.4f} ± {fmt(r['ci95_gain'])}"
                rows.append([r.grouping, r.group, int(r.n_test_texts), arm_name(r), pm(r.gain, r.gain_sd), d,
                             g(r, "sim_top1")])
            L += [f"## Inside groups of the test set: last round, {eps}, `{variant}`", "",
                  md_table(["grouping", "group", "test texts", "arm", "gain", "Δ gain", "sim_top1"], rows), ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True, help="output root of downstream/icl_autocomplete.py")
    p.add_argument("--test_ref", required=True, help="the test CSV of the runs, with category / ref_<attr> columns")
    p.add_argument("--out", default=None)
    p.add_argument("--baseline", default="maple", help="arm of the t5 vote (its lambda = 0 runs)")
    p.add_argument("--min_group", type=int, default=10, help="a tail class needs this many test texts")
    args = p.parse_args(argv)
    root, out = Path(args.root), Path(args.out or args.root)
    cfg = json.loads((root / "config.json").read_text()) if (root / "config.json").exists() else {}
    R, zres = load(root)
    if zres is None:
        sys.exit(f"no zeroshot/result.json under {root}: the baseline of every gain is missing")
    if R.empty:
        sys.exit(f"no demo-set runs under {root}")
    if R.test_sha.nunique() != 1 or R.test_sha.iloc[0] != zres["test_sha"]:
        sys.exit(f"the runs under {root} do not share one test set with the zeroshot run")
    Z = pd.read_csv(Path(zres["dir"]) / "per_text.csv").set_index("idx")
    test = pd.read_csv(args.test_ref)
    if cfg.get("max_test"):
        test = test.iloc[:cfg["max_test"]]
    groups = test_groups(test, args.min_group)

    rows, grows = [], []
    for r in R.itertuples():
        pt = pd.read_csv(Path(r.dir) / "per_text.csv")
        if sorted(pt.idx) != sorted(Z.index):
            sys.exit(f"{r.dir}: other test texts than the zeroshot run")
        z = Z.loc[pt.idx].reset_index()
        rows.append(dict(dir=r.dir, **run_metrics(pt, z)))
        base = {k: getattr(r, k) for k in ["tree", "arm", "lam", "round", "variant", "seed", "kind", "is_last"]}
        for name, gv in groups.items():
            lab = gv[pt.idx.to_numpy()]
            for val in pd.unique(lab):
                sel = lab == val
                m = run_metrics(pt[sel].reset_index(drop=True), z[sel].reset_index(drop=True))
                grows.append(dict(base, grouping=name, group=val, **{c: m[c] for c in GMETRICS},
                                  n_test_texts=m["n_test_texts"]))
        gb, kb = bucket_gains(pt, z)
        for b, name in enumerate(bucket_names()):
            if kb[b] == 0:
                continue
            reach = pt[f"k_b{b}"] > 0
            grows.append(dict(base, grouping="position", group=name, gain=float(gb[b]),
                              nll=float(pt[f"nll_b{b}"].sum() / kb[b]), acc=float(pt[f"c_b{b}"].sum() / kb[b]),
                              sim_top1=float(pt.sim_top1[reach].mean()), n_test_texts=int(reach.sum())))
    R = R.merge(pd.DataFrame(rows), on="dir", suffixes=("_json", ""))
    S = per_set(R, METRICS)
    S = pd.concat([S, relevance(S)], ignore_index=True)
    ST = settings(S, METRICS)
    P = paired(S, PAIRED, args.baseline)

    G = pd.DataFrame()
    if grows:
        GR = pd.DataFrame(grows)
        GS = per_set(GR, GMETRICS + ["n_test_texts"], extra=("grouping", "group"))
        G = settings(GS, GMETRICS, extra=("grouping", "group"))
        G = G.merge(GS.groupby(["grouping", "group"])[["n_test_texts"]].first().reset_index(), on=["grouping", "group"])
        GP = paired(GS, GMETRICS, args.baseline, extra=("grouping", "group"))
        if len(GP):             # one row per setting and group: the comparison of the main tables
            is_base_tree = GP.tree.isin(S[(S.arm == args.baseline) & (S.lam == 0)].tree.unique())
            GP = GP[is_base_tree | (GP.comparison == "last vs last") | ~GP.is_last]
            on = ["tree", "arm", "lam", "variant", "round", "grouping", "group"]
            for m in GMETRICS:
                sub = GP[GP.metric == m].drop_duplicates(on)[on + ["diff", "ci95"]]
                G = G.merge(sub.rename(columns={"diff": f"d_{m}", "ci95": f"ci95_{m}"}), on=on, how="left")

    out.mkdir(parents=True, exist_ok=True)
    R.drop(columns=["dir"]).to_csv(out / "icl_runs.csv", index=False)
    ST.to_csv(out / "icl_settings.csv", index=False)
    P.to_csv(out / "icl_paired.csv", index=False)
    G.to_csv(out / "icl_groups.csv", index=False)
    (out / "ICL.md").write_text(report(R, zres, ST, P, G, args.baseline, args.root, cfg))
    print(f"{len(R)} runs, {len(ST)} settings -> {out}/ICL.md, icl_runs.csv, icl_settings.csv, icl_paired.csv, "
          "icl_groups.csv")


if __name__ == "__main__":
    main()
