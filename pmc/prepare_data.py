"""PMC step 1: split PMC-Patients V2 into the private set, the validation set and the test set (no labels yet).

Source: PMC-Patients-V2.json from huggingface.co/datasets/THUMedInfo/PMC-Patients (250,294 patient summaries,
CC BY-NC-SA 4.0; `bash pmc/mac_pmc_gt.sh download` fetches it). MAPLE ships no PMC data; its PMC noise multipliers
(pmc/MAPLE/main_experiment.sh) are those of n = 240,294 private texts (privacy.pe_noise), the size of ACTG-ARL's PMC
train set, so 250,294 = 240,294 private + 5,000 val + 5,000 test. The split is a seeded shuffle (ACTG-ARL's own split
is not released).

Output (one CSV, labelled next by Claude, annotate_claude.py, then pmc/finalize_labels.py; pmc/mac_pmc_gt.sh):
    <out>/pmc_texts.csv   split (train / valid / test), patient_uid, text, age, gender, word_count (measured)
    <out>/pmc_texts.json  sizes, seed, duplicate checks
Run in any env with pandas (on the Mac: bash pmc/mac_pmc_gt.sh split):
    python pmc/prepare_data.py --json ~/pe-local/PE-pmc/raw/PMC-Patients-V2.json --out ~/pe-local/PE-pmc/MAPLE/pmc
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_PRIVATE = 240294          # MAPLE's PMC n (delta = 1/n behind its noise multipliers) = ACTG-ARL's train size
N_VAL = 5000
N_TEST = 5000


def read_patients(path):
    """PMC-Patients JSON: one array of records, or JSON lines."""
    with open(path) as f:
        head = f.read(64).lstrip()
    return pd.read_json(path, lines=not head.startswith("["))


def split(df, seed=0, n_val=N_VAL, n_test=N_TEST):
    """Seeded shuffle; the first n_test rows are the test set, the next n_val the validation set, the rest private."""
    order = np.random.default_rng(seed).permutation(len(df))
    lab = np.empty(len(df), dtype=object)
    lab[order[:n_test]] = "test"
    lab[order[n_test:n_test + n_val]] = "valid"
    lab[order[n_test + n_val:]] = "train"
    out = df.assign(split=lab).iloc[order].reset_index(drop=True)
    # keep test, valid, train in that order (valid's first 50 rows are MAPLE's donated examples)
    rank = {"test": 0, "valid": 1, "train": 2}
    return out.sort_values("split", key=lambda s: s.map(rank), kind="stable").reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True, help="PMC-Patients-V2.json")
    p.add_argument("--out", required=True, help="folder for pmc_texts.csv (MAPLE/pmc in the data root)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_val", type=int, default=N_VAL)
    p.add_argument("--n_test", type=int, default=N_TEST)
    p.add_argument("--allow_other_n", action="store_true",
                   help="go on if the private set is not 240,294 texts (then pe_data's PMC noise multipliers, made "
                        "for n = 240,294, are not exact: recompute with privacy.pe_noise)")
    args = p.parse_args()

    raw = read_patients(args.json)
    need = {"patient_uid", "patient"}
    if not need <= set(raw.columns):
        sys.exit(f"{args.json}: expected columns {sorted(need)}, got {sorted(raw.columns)}")
    df = pd.DataFrame({"patient_uid": raw["patient_uid"].astype(str), "text": raw["patient"],
                       "age": raw["age"].map(json.dumps) if "age" in raw else None,
                       "gender": raw["gender"] if "gender" in raw else None})
    empty = df["text"].isna() | (df["text"].astype(str).str.strip() == "")
    df = df[~empty].reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["word_count"] = df["text"].str.split().str.len()

    out = split(df, args.seed, n_val=args.n_val, n_test=args.n_test)
    n = out["split"].value_counts().to_dict()
    if n.get("train") != N_PRIVATE and not args.allow_other_n:
        sys.exit(f"private set has {n.get('train')} texts, not {N_PRIVATE} (input {len(raw)} rows, {int(empty.sum())} "
                 f"empty): check the file, or pass --allow_other_n and recompute the noise (privacy.pe_noise)")

    dup = out["text"].duplicated(keep=False)
    cross = out[dup].groupby("text")["split"].nunique()
    stats = {"input_rows": int(len(raw)), "empty_texts_dropped": int(empty.sum()), "sizes": n, "seed": args.seed,
             "duplicate_texts": int(dup.sum()), "texts_in_more_than_one_split": int((cross > 1).sum()),
             "words_mean": round(float(out["word_count"].mean()), 1),
             "words_p50_p90_p99": [int(x) for x in out["word_count"].quantile([.5, .9, .99])],
             "share_over_650_words": round(float((out["word_count"] > 650).mean()), 4)}
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    out[["split", "patient_uid", "text", "age", "gender", "word_count"]].to_csv(dest / "pmc_texts.csv", index=False)
    (dest / "pmc_texts.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
