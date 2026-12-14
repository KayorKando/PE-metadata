"""PMC step 4: DP metadata with AIM, as MAPLE does for bioRxiv / OpenReview (MAPLE repo, aim/workplace_biorxiv.py),
on the ground-truth (Claude) labels of the PMC private set (MAPLE ships no PMC AIM metadata and no PMC workplace script).

Budget as MAPLE: the (eps, delta = 1/n) target in zCDP, AIM gets 0.1 rho (privacy.aim_rho), the PE votes the other
0.9 (pe_data.EPS_SETTINGS["pmc"]); n = the private set size (240,294), also the number of AIM rows (MAPLE:
num_records=len(df)). Rows whose annotation failed (label_ok = False, e.g. a refusal) are left out of AIM's input; a
filter that looks only at the record itself keeps neighbouring datasets neighbouring, so the accounting is unchanged.
word_count as MAPLE's bioRxiv script: clipped to [50, 650] and rounded to 50 (the generator's max_tokens = 1024
cannot write much longer texts).

Needs MAPLE's aim/ code and mbi 1.0.0 (env /work/$USER/envs/aim, made by pmc/nano5_setup.sh). CPU only:
    python pmc/run_aim.py --maple_dir $PE_DATA/MAPLE --eps 4.0 2.0 1.0
writes $PE_DATA/MAPLE/pmc/pmc_train_metadata_aim_eps<eps>_(1,9).csv and a .json with rho, n, seconds and the
total-variation distance of every one-way marginal to the private labels (a quick sanity check, not a privacy output).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PE_DATASET", "pmc")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import privacy  # noqa: E402
from blindness.schema import DATASET, FALLBACK, SCHEMA  # noqa: E402

WC_MIN, WC_MAX = 50.0, 650.0


def wc_bins(word_count):
    return np.round(np.clip(np.asarray(word_count, dtype=float), WC_MIN, WC_MAX) / 50) * 50


def domain_values():
    """Possible values per attribute: the schema options (+ the fallback when it is not an option, so an unparsed
    label stays in the domain) and the word-count bins 50, 100, ..., 650."""
    vals = {a: list(opts) + ([FALLBACK[a]] if FALLBACK[a] not in opts else []) for a, opts in SCHEMA.items()}
    vals["word_count"] = list(np.arange(WC_MIN, WC_MAX + 50, 50))
    return vals


def aim_input(priv):
    """The rows and columns AIM is fitted on: labelled rows only, word_count binned. -> (DataFrame, n dropped)."""
    ok = priv["label_ok"].astype(bool) if "label_ok" in priv else pd.Series(True, index=priv.index)
    df = priv.loc[ok, list(SCHEMA) + ["word_count"]].copy()
    df["word_count"] = wc_bins(df["word_count"])
    return df.reset_index(drop=True), int((~ok).sum())


def marginal_tv(real, synth, cols):
    return {c: round(0.5 * float((real[c].value_counts(normalize=True)
                                  .sub(synth[c].value_counts(normalize=True), fill_value=0)).abs().sum()), 4)
            for c in cols}


def main():
    assert DATASET == "pmc", "PE_DATASET must be pmc"
    p = argparse.ArgumentParser()
    p.add_argument("--maple_dir", required=True, help="MAPLE clone (aim/ code, pmc/ data folder)")
    p.add_argument("--eps", nargs="+", default=["4.0", "2.0", "1.0"])
    p.add_argument("--private", default=None, help="default <maple_dir>/pmc/pmc_train_metadata.csv")
    p.add_argument("--pgm_iters", type=int, default=1000, help="MAPLE's workplace scripts: 1000")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    maple = Path(args.maple_dir)
    sys.path.insert(0, str(maple / "aim"))
    import domain  # noqa: E402  (MAPLE aim/)
    import generate  # noqa: E402

    priv = pd.read_csv(args.private or maple / "pmc" / "pmc_train_metadata.csv")
    cols = list(SCHEMA) + ["word_count"]
    df, dropped = aim_input(priv)
    vals = domain_values()
    bad = {c: sorted(set(df[c].astype(str)) - set(map(str, vals[c]))) for c in SCHEMA}
    bad = {c: v for c, v in bad.items() if v}
    if bad:
        sys.exit(f"labels outside the schema (run pmc/finalize_labels.py first): {bad}")
    doms = {c: domain.CategoricalAttribute(vals[c]) for c in cols}
    n = len(priv)                                  # delta = 1/n and the number of AIM rows: the whole private set
    for eps in args.eps:
        rho = privacy.aim_rho(float(eps), n)
        out = maple / "pmc" / f"pmc_train_metadata_aim_eps{float(eps):.1f}_(1,9).csv"
        t0 = time.time()
        synth = generate.run(doms, df, epsilon=0.0, delta=0.0, rho=rho, seed=args.seed, num_records=n,
                             pgm_iters=args.pgm_iters)
        secs = time.time() - t0
        synth.to_csv(out, index=False)
        meta = {"eps": float(eps), "delta": 1.0 / n, "n": n, "n_fit": len(df), "n_unlabelled_left_out": dropped,
                "rho_total": privacy.total_rho(float(eps), n),
                "rho_aim": rho, "pgm_iters": args.pgm_iters, "seed": args.seed, "seconds": round(secs, 1),
                "one_way_tv_to_private": marginal_tv(df, synth, cols)}
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
