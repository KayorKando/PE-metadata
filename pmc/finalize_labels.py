"""PMC step 3: turn the ground-truth labels of pmc_texts.csv into MAPLE-style metadata CSVs, one per split.

Ground truth = Claude (Kando, 2026-12-14): annotate_claude.py labels every text of pmc_texts.csv (private set, val,
test) with MAPLE's PMC prompt; its output is the input CSV in the same row order plus map_<attribute> columns, empty
where the call failed (e.g. a refusal). Label files with a src_index column (reannotate/annotate_qwen.py shards) are
joined on it instead. Qwen labels only the round-0 pool (ft embedder training), in the prep jobs, as on bioRxiv.

Labels are schema-cleaned as everywhere else (blindness.schema.clean_labels); word_count is the measured count.
label_ok = the annotator returned labels. Rows without labels:
    train  kept (they still vote in PE), flagged label_ok = False; pmc/run_aim.py leaves them out of AIM's input
    valid  dropped (MAPLE's donated in-context examples are the first 50 rows: they must carry real labels)
    test   kept, flagged; left out of every JSD (pmc_test_labels_<annotator>.csv has empty labels for them)
Output, in --out (MAPLE/pmc of the data root):
    pmc_train_metadata.csv, pmc_valid_metadata.csv, pmc_test_metadata.csv   what pe_data reads for PE_DATASET=pmc
    pmc_test_labels_<annotator>.csv   test texts + raw map_<attribute> labels, for annotator_check/claude_full.py
                                      analyze --labels (the survivors' labels from the same annotator join it)
    pmc_labels.json   annotator, failed rows per split, label shares, and patient_age_group vs the real age field
    python pmc/finalize_labels.py --texts pmc_texts.csv --labels claude/pmc_texts_claude.csv --annotator claude --out .
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("PE_DATASET", "pmc")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from blindness.schema import DATASET, SCHEMA, clean_labels  # noqa: E402

ATTRS = list(SCHEMA)
MAP = [f"map_{a}" for a in ATTRS]
DAYS = {"year": 365.25, "month": 30.44, "week": 7.0, "day": 1.0, "hour": 1 / 24}
FILES = {"train": "pmc_train_metadata.csv", "valid": "pmc_valid_metadata.csv", "test": "pmc_test_metadata.csv"}


def age_group(age_json):
    """Real age (PMC-Patients: [[value, unit], ...], first entry) -> the schema's patient_age_group, or None."""
    try:
        v, unit = json.loads(age_json)[0]
        d = float(v) * DAYS[str(unit).rstrip("s")]
    except Exception:
        return None
    if d <= 28:
        return "Neonate (0-28 days)"
    years = d / 365.25
    if years < 13:
        return "Pediatric (29 days-12 years)"
    if years < 18:
        return "Adolescent (13-17 years)"
    if years < 65:
        return "Adult (18-64 years)"
    return "Geriatric (65+ years)"


def read_labels(texts, paths):
    """-> DataFrame of the raw map_<attribute> labels, one row per row of texts (NaN where not labelled)."""
    frames = [pd.read_csv(p) for p in paths]
    if all("src_index" in f for f in frames):
        lab = pd.concat([f[["src_index"] + MAP] for f in frames], ignore_index=True)
        if lab["src_index"].duplicated().any():
            raise SystemExit("a row was labelled in two files: pass each shard once")
        missing = sorted(set(range(len(texts))) - set(lab["src_index"]))
        if missing:
            raise SystemExit(f"{len(missing)} rows of {len(texts)} have no label (first: {missing[:5]}): rerun them")
        return lab.set_index("src_index").sort_index()[MAP].reset_index(drop=True)
    if len(frames) != 1:
        raise SystemExit("several label files without src_index: pass the one annotate_claude.py output")
    f = frames[0]
    if len(f) != len(texts) or not (f["text"].astype(str).to_numpy() == texts["text"].astype(str).to_numpy()).all():
        raise SystemExit("the label file is not pmc_texts.csv in the same row order (annotate_claude.py output of it?)")
    missing = [c for c in MAP if c not in f]
    if missing:
        raise SystemExit(f"no {missing[0]} column: not a PMC label file (PE_DATASET=pmc when annotating?)")
    return f[MAP].reset_index(drop=True)


def unfinished(label_path, n):
    """Rows of an annotate_claude.py output that have no result yet (neither labels nor an error) in its cache
    (<out>.jsonl): rows not sent or in batches not fetched. None if there is no cache (not an annotate_claude output)."""
    cache = Path(str(label_path) + ".jsonl")
    if not cache.exists():
        return None
    done = set()
    with open(cache) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "labels" in r or "error" in r:
                    done.add(r["idx"])
    return n - len(done & set(range(n)))


def main():
    assert DATASET == "pmc", "PE_DATASET must be pmc"
    p = argparse.ArgumentParser()
    p.add_argument("--texts", required=True, help="pmc_texts.csv")
    p.add_argument("--labels", nargs="+", required=True, help="annotate_claude.py output (or annotate_qwen.py shards)")
    p.add_argument("--annotator", default="claude", help="name kept in pmc_labels.json and the test-label file")
    p.add_argument("--out", required=True)
    p.add_argument("--allow_unfinished", action="store_true",
                   help="write the CSVs even if some rows have no result yet (they count as failed): tests only")
    args = p.parse_args()

    texts = pd.read_csv(args.texts)
    if len(args.labels) == 1 and not args.allow_unfinished:
        left = unfinished(args.labels[0], len(texts))
        if left:
            raise SystemExit(f"{left:,} of {len(texts):,} rows have no Claude result yet (not sent, or in batches not "
                             f"fetched): run status / fetch (and submit --retry_errors, fetch) first")
    raw = read_labels(texts, args.labels)
    ok = raw.notna().any(axis=1).to_numpy()
    clean = clean_labels(raw.rename(columns=lambda c: c[len("map_"):]), ATTRS)
    df = texts.reset_index(drop=True).copy()
    for a in ATTRS:
        df[a] = clean[a]
    df["label_ok"] = ok
    out = Path(args.out)
    cols = ["text"] + ATTRS + ["word_count", "label_ok", "patient_uid", "age", "gender"]
    real = df["age"].map(age_group)
    stats = {"annotator": args.annotator, "label_files": [str(x) for x in args.labels], "rows": len(df),
             "failed": int((~ok).sum()), "splits": {}}
    for split, name in FILES.items():
        m = (df["split"] == split).to_numpy()
        keep = m & ok if split == "valid" else m
        df.loc[keep, cols].to_csv(out / name, index=False)
        has = m & ok & real.notna().to_numpy()
        stats["splits"][split] = {
            "file": name, "rows": int(m.sum()), "failed": int((m & ~ok).sum()), "written": int(keep.sum()),
            "age_group_matches_real_age": round(float((df.loc[has, "patient_age_group"] == real[has]).mean()), 4)
            if has.any() else None,
            "rows_with_real_age": int(has.sum()),
            "shares": {a: df.loc[m & ok, a].value_counts(normalize=True).round(4).to_dict() for a in ATTRS}}
    t = (df["split"] == "test").to_numpy()
    pd.concat([texts.loc[t, ["patient_uid", "text"]].reset_index(drop=True), raw[t].reset_index(drop=True)],
              axis=1).to_csv(out / f"pmc_test_labels_{args.annotator}.csv", index=False)
    (out / "pmc_labels.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "splits"} |
                     {s: {k: v for k, v in d.items() if k != "shares"} for s, d in stats["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
