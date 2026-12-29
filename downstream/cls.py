"""Downstream classification on OpenReview (area, recommendation): MAPLE's / Aug-PE's protocol, roberta-base.

MAPLE's protocol (MAPLE repo, openreview/downstream_eval_openreview.sh + utility_eval/run_classification.py and
modify_label.py; the same as Aug-PE's scripts/hf/openreview/downstream.sh, which MAPLE's Fig. 3 follows):
  train set  the survivors of the last PE round: text + the label the text was made for (area: 12 classes,
             recommendation: 5). MAPLE: the row's AIM metadata; Aug-PE (MAPLE's PE.py): the row's PE.LABEL_ID, whose
             candidates it competed with in the class-conditional vote
  cleaning   --clean_dataset --min_token_threshold 100: train texts with <= 100 tokens are dropped, counted with tiktoken
             encoding_for_model("gpt-3.5-turbo") (= cl100k_base); a text tiktoken cannot encode counts 0 (their
             try / except). Validation and test sets are not cleaned
  labels     the sorted distinct labels of the validation set (MAPLE's script would stop on a train label outside
             it; here such rows are dropped and counted)
  model      roberta-base, AutoModelForSequenceClassification, 512 tokens (truncation), batches padded to their
             longest text, seed set before the model is built (the classifier head's init)
  recipe     10 epochs, batch 32, AdamW lr 3e-5, betas (0.9, 0.999), eps 1e-8, weight decay 0, linear decay to 0
             without warmup, gradient clipping at 1.0, fp32 (TrainingArguments defaults), seed 42 (MAPLE; Aug-PE 0 1 2)
  selection  validation accuracy after every epoch; the best epoch's weights are loaded at the end
             (load_best_model_at_end, metric accuracy_all; a later epoch must be strictly better) and score the test
             set -> test_acc, MAPLE's number. Their callback also scores the test set after every epoch -> test_acc_last
             (epoch 10, the file their script checks)
  data       MAPLE openreview/{val,test}_dataset_with_metadata_v4.csv (= Aug-PE's iclr23_reviews_{val,test}.csv),
             2,798 reviews each; true area / recommendation from OpenReview
What differs without changing the numbers: the loop is written out (as downstream/ntp.py; no Trainer, datasets,
accelerate or evaluate: evaluate.load("accuracy") needs the internet, which compute nodes lack), and no checkpoint is
written: the test set is scored after every epoch and the score of the best validation epoch is kept, which is what
scoring the reloaded best checkpoint gives. Disk: ~150 KB per training (per-text predictions).
Added: per-text test predictions (per_text.csv: true, predicted, correct) for any split of the test set (tail
classes) without new training; train sets from a CSV (--csv NAME=PATH, n random rows): real private reviews (upper
bound, not private) and the round-0 pool (before any vote); --summary writes CLS.md + runs.csv + paired.csv, with
paired differences against MAPLE's t5 vote (Aug-PE + ft: against Aug-PE) at the same eps, PE seed, round, task.

Output, one dir per (train set, task, training seed), resumable (a dir with result.json is skipped):
  <out>/<tree>/<run>/round<t>/<task>-ts<seed>/{result.json, per_text.csv}        PE runs
  <out>/<name>/n<n>_s<sample seed>/<task>-ts<seed>/...                          --csv train sets
<tree> = the last two parts of --pe_root (quota_sweep/eps4.0, augpe/eps4.0, augpe-ft/eps4.0).

    python downstream/cls.py --pe_root $PE_DATA/quota_sweep/eps4.0 $PE_DATA/augpe/eps4.0 \
        --label_map_csv $PE_DATA/MAPLE/openreview/train_dataset_with_metadata_v4.csv \
        --val_csv $PE_DATA/MAPLE/openreview/val_dataset_with_metadata_v4.csv \
        --test_csv $PE_DATA/MAPLE/openreview/test_dataset_with_metadata_v4.csv \
        --model /work/$USER/models/roberta-base --out $PE_DATA/cls [--shard 0 --num_shards 4]
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from downstream.ntp import RUN_RE, find_runs, git_commit, pick_rounds, tree_of, write_atomic  # noqa: E402

TASKS = ("area", "recommendation")       # MAPLE's label1, label2
LABEL_ID = "PE.LABEL_ID"
SEQ_LEN, BATCH, EPOCHS, LR, CLIP, SEED, MIN_TOKENS = 512, 32, 10, 3e-5, 1.0, 42, 100
BASELINE_ARM = "maple"                   # MAPLE's t5 vote: the reference of the paired differences


# ---------------- labels and train sets ----------------
def label_map(csv):
    """PE.LABEL_ID -> (area, recommendation), from a CSV that has all three (the private set)."""
    df = pd.read_csv(csv)
    m = df[[LABEL_ID, *TASKS]].dropna().drop_duplicates()
    if m[LABEL_ID].duplicated().any():
        raise ValueError(f"{LABEL_ID} does not fix (area, recommendation) in {csv}")
    return {int(r[0]): (str(r[1]), str(r[2])) for r in m.itertuples(index=False)}


def with_labels(df, lmap):
    """Rows with text and both task labels. The labels a text was made for: the area / recommendation columns
    (MAPLE runs carry the row's metadata), else from PE.LABEL_ID (Aug-PE runs carry only the id).
    -> (frame with text, area, recommendation), label source."""
    df = df[df["text"].notna() & (df["text"].astype(str).str.strip() != "")]
    if all(t in df for t in TASKS):
        out, src = df[["text", *TASKS]].copy(), "columns"
    elif LABEL_ID in df:
        if lmap is None:
            raise ValueError(f"rows carry only {LABEL_ID}: pass --label_map_csv")
        ids = df[LABEL_ID].astype(int)
        unknown = sorted(set(ids) - set(lmap))
        if unknown:
            raise ValueError(f"{LABEL_ID} values not in the label map: {unknown[:5]}")
        out = pd.DataFrame({"text": df["text"].values, "area": [lmap[i][0] for i in ids],
                            "recommendation": [lmap[i][1] for i in ids]})
        src = "label_id"
    else:
        raise ValueError(f"no labels: need {TASKS} or {LABEL_ID} columns (have {list(df.columns)[:8]})")
    out["text"] = out["text"].astype(str)
    return out.reset_index(drop=True), src


def train_sets(args):
    """All train sets of the call: PE rounds (as downstream/ntp.py) and --csv samples."""
    sets = []
    for root in args.pe_root or []:
        tree = tree_of(root)
        runs = find_runs(root, args.runs)
        if not runs:
            print(f"WARNING: no run dirs match {root} / {args.runs}", flush=True)
        for d in runs:
            rounds, last = pick_rounds(d, args.rounds, args.allow_unfinished)
            if "last" in args.rounds and last is None:
                print(f"WARNING: {d} has no DONE file: 'last' skipped (--allow_unfinished to use its latest round)",
                      flush=True)
            rel = d.relative_to(root).as_posix()
            m = RUN_RE.match(d.name)
            arm = d.parent.name if d.parent.resolve() != Path(root).resolve() else tree.split("/")[0]
            for t in rounds:
                sets.append(dict(kind="pe", tree=tree, arm=arm, run=d.name, lam=float(m.group(1)) if m.group(1) else None,
                                 seed=int(m.group(2) or m.group(3) or 0), round=t, is_last=(t == last),
                                 path=str(d / f"round_{t}.csv"), rel=f"{tree}/{rel}/round{t}"))
    for spec in args.csv or []:
        name, _, path = spec.partition("=")
        if not path:
            sys.exit(f"--csv takes NAME=PATH (got '{spec}')")
        for s in args.sample_seeds:
            sets.append(dict(kind="csv", tree=name, arm=name, run=f"n{args.n}_s{s}", lam=None, seed=s, round=None,
                             is_last=False, path=path, n=args.n, rel=f"{name}/n{args.n}_s{s}"))
    return sets


def load_train(ts, lmap):
    df, src = with_labels(pd.read_csv(ts["path"]), lmap)
    if ts["kind"] == "csv" and len(df) > ts["n"]:
        keep = np.sort(np.random.RandomState(ts["seed"]).permutation(len(df))[:ts["n"]])
        df = df.iloc[keep].reset_index(drop=True)
    return df, src


def tiktoken_counter():
    """MAPLE's token count for the cleaning step: tiktoken, gpt-3.5-turbo; an error counts 0 tokens (their except)."""
    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-3.5-turbo")

    def count(text):
        try:
            return len(enc.encode(text))
        except Exception:
            return 0
    return count


def clean(df, count, min_tokens=MIN_TOKENS):
    """--clean_dataset: keep train texts with more than min_tokens tokens."""
    if min_tokens <= 0:
        return df, 0
    keep = np.array([count(t) > min_tokens for t in df["text"]], dtype=bool)
    return df[keep].reset_index(drop=True), int((~keep).sum())


def label_list(val, task):
    """MAPLE: raw_datasets['validation'].unique(label); label_list.sort()."""
    return sorted(val[task].dropna().astype(str).unique().tolist())


def best_epoch(val_acc):
    """load_best_model_at_end with greater_is_better: the first epoch with the highest validation accuracy
    (a later epoch replaces the best only if strictly better). Epochs count from 1."""
    best, at = None, None
    for e, a in enumerate(val_acc, 1):
        if best is None or a > best:
            best, at = a, e
    return at


def class_acc(y, pred, n_labels):
    """Accuracy of every true class (MAPLE's accuracy_class_k, from the confusion matrix diagonal); NaN for a class
    that the set lacks. Balanced accuracy = their mean over the classes present."""
    y, pred = np.asarray(y), np.asarray(pred)
    acc = np.full(n_labels, np.nan)
    for k in range(n_labels):
        sel = y == k
        if sel.any():
            acc[k] = float((pred[sel] == k).mean())
    return acc


# ---------------- model ----------------
def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode(tok, texts, max_len=SEQ_LEN):
    return tok([str(t) for t in texts], truncation=True, max_length=max_len)["input_ids"]


def collate(ids, idx, pad_id, device):
    import torch
    L = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), L), pad_id, dtype=torch.long)
    m = torch.zeros((len(idx), L), dtype=torch.long)
    for r, i in enumerate(idx):
        x[r, :len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
        m[r, :len(ids[i])] = 1
    return x.to(device), m.to(device)


def predict(model, ids, pad_id, device, batch=BATCH):
    import torch
    model.eval()
    order = np.argsort([len(x) for x in ids], kind="stable")
    out = np.zeros(len(ids), np.int64)
    with torch.no_grad():
        for s in range(0, len(ids), batch):
            idx = order[s:s + batch]
            x, m = collate(ids, idx, pad_id, device)
            out[idx] = model(input_ids=x, attention_mask=m).logits.argmax(-1).cpu().numpy()
    return out


def train_classifier(model, ids, y, pad_id, evals, epochs=EPOCHS, batch=BATCH, lr=LR, clip=CLIP, seed=SEED,
                     device="cpu", shuffle=True, log=None):
    """MAPLE's recipe (module docstring). evals: {name: (ids, labels)} scored after every epoch. shuffle=False keeps
    the text order (tests: the Trainer with a sequential sampler).
    -> per-epoch accuracies {name: [acc per epoch]}, the per-epoch predictions {name: [pred array per epoch]},
    training stats."""
    import torch
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.999),
                            eps=1e-8, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(ids) / batch)
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total - s) / total))
    gen = torch.Generator().manual_seed(seed)
    yt = torch.tensor(y, dtype=torch.long)
    acc = {k: [] for k in evals}
    preds = {k: [] for k in evals}
    losses, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(ids), generator=gen).tolist() if shuffle else list(range(len(ids)))
        ep_loss = []
        for s in range(0, len(ids), batch):
            idx = order[s:s + batch]
            x, m = collate(ids, idx, pad_id, device)
            out = model(input_ids=x, attention_mask=m, labels=yt[idx].to(device))
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            ep_loss.append(out.loss.item())
        losses.append(float(np.mean(ep_loss)))
        for k, (eids, ey) in evals.items():
            p = predict(model, eids, pad_id, device)
            preds[k].append(p)
            acc[k].append(float((p == np.asarray(ey)).mean()))
        if log:
            log(f"    epoch {ep}/{epochs}  loss {losses[-1]:.4f}  " +
                "  ".join(f"{k} {v[-1]:.4f}" for k, v in acc.items()) + f"  ({time.time() - t0:.0f}s)")
    return acc, preds, dict(steps=total, epoch_train_loss=losses, train_seconds=round(time.time() - t0, 1))


# ---------------- summary ----------------
def eps_of(tree):
    """The privacy level a PE tree is paired within: 'eps4.0' for quota_sweep/eps4.0, augpe/eps4.0, ...;
    'eps4.0-mapleT' for quota_sweep-mapleT/eps4.0 (MAPLE's own T and noise), so those runs are compared only with each
    other, never with the runs at our T; '' for CSV sets."""
    t = str(tree)
    if "/" not in t:
        return ""
    head, eps = t.split("/")[0], t.split("/")[-1]
    return f"{eps}-mapleT" if head.endswith("-mapleT") else eps


def baseline_of(arm):
    """The arm a paired difference is taken against: Aug-PE + ft vote vs Aug-PE, every MAPLE-tree arm vs MAPLE's t5
    vote ('maple'). None for the baselines themselves and the CSV sets."""
    if arm in (BASELINE_ARM, "augpe"):
        return None
    return "augpe" if arm == "augpe-ft" else BASELINE_ARM


def summarize(out):
    """CLS.md + runs.csv (+ paired.csv) from every result.json under out: mean +- sd over seeds per group, and paired
    differences against the baseline arm (baseline_of) at the same eps, PE seed, round, task and training seed."""
    from scipy import stats
    out = Path(out)
    rows = [json.loads(f.read_text()) for f in sorted(out.rglob("result.json"))]
    if not rows:
        print(f"no results under {out}")
        return None
    df = pd.DataFrame(rows)
    df["eps"] = df["tree"].map(eps_of)
    df["rnd"] = [("csv" if k == "csv" else "last" if last else str(int(r)))
                 for k, last, r in zip(df["kind"], df["is_last"].astype(bool), df["round"])]
    keep = [c for c in ["train_set", "kind", "tree", "eps", "arm", "run", "lam", "seed", "round", "rnd", "task",
                        "train_seed", "n_texts", "n_cleaned", "n_unknown_label", "n_train", "test_acc",
                        "test_bal_acc", "test_acc_last", "best_epoch", "val_acc_best"] if c in df]
    write_atomic(out / "runs.csv", df[keep].to_csv(index=False))
    lines = ["# OpenReview downstream classification (roberta-base, MAPLE's protocol)", "",
             f"{len(df)} trainings. test_acc = test accuracy at the best validation epoch (MAPLE's number); "
             "bal = mean per-class accuracy; last = epoch 10; train = texts left after cleaning. "
             "Mean ± sd over seeds (PE seeds or CSV samples).", ""]
    for task in TASKS:
        lines += [f"## {task}", "", "| tree | arm | round | n | test_acc | bal | last | train |",
                  "|---|---|---|---|---|---|---|---|"]
        for (tree, arm, rnd), d in df[df["task"] == task].groupby(["tree", "arm", "rnd"]):
            f = lambda c: f"{d[c].mean():.4f} ± {(d[c].std(ddof=1) if len(d) > 1 else 0):.4f}"   # noqa: E731
            lines.append(f"| {tree} | {arm} | {rnd} | {len(d)} | {f('test_acc')} | {f('test_bal_acc')} | "
                         f"{f('test_acc_last')} | {d['n_train'].mean():.0f} |")
        lines.append("")
    pe = df[df["kind"] == "pe"]
    key = ["eps", "seed", "rnd", "task", "train_seed"]      # seed: the PE seed (lam0_seed2, seed2 -> 2)
    diffs = []
    for (arm, eps, rnd, task), d in pe.groupby(["arm", "eps", "rnd", "task"]):
        b = baseline_of(arm)
        if b is None:
            continue
        base = pe[pe["arm"] == b].set_index(key)
        d = d.set_index(key)
        common = d.index.intersection(base.index)
        if len(common) < 2:
            continue
        for c in ("test_acc", "test_bal_acc"):
            x = (d.loc[common, c] - base.loc[common, c]).to_numpy(float)
            half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
            diffs.append(dict(task=task, eps=eps, arm=arm, vs=b, round=rnd, metric=c, n=len(x),
                              diff=float(x.mean()), ci95=float(half)))
    if diffs:
        dd = pd.DataFrame(diffs)
        write_atomic(out / "paired.csv", dd.to_csv(index=False))
        lines += ["## Paired differences (arm − baseline, same seed), 95 % t-interval", "",
                  "| task | eps | arm | vs | round | metric | n | diff |", "|---|---|---|---|---|---|---|---|"]
        for r in dd.itertuples(index=False):
            lines.append(f"| {r.task} | {r.eps} | {r.arm} | {r.vs} | {r.round} | {r.metric} | {r.n} | "
                         f"{r.diff:+.4f} ± {r.ci95:.4f} |")
    write_atomic(out / "CLS.md", "\n".join(lines) + "\n")
    print(f"{len(df)} trainings -> {out / 'CLS.md'}, {out / 'runs.csv'}")
    return df


# ---------------- main ----------------
def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pe_root", nargs="*", help="run trees, e.g. $PE_DATA/quota_sweep/eps4.0 $PE_DATA/augpe/eps4.0")
    p.add_argument("--runs", nargs="+", default=["*"], help="globs of run dirs under a --pe_root, e.g. 'maple*/lam0*'")
    p.add_argument("--rounds", nargs="+", default=["last"], help="'last', 'all' or round numbers")
    p.add_argument("--allow_unfinished", action="store_true", help="'last' also for runs without a DONE file")
    p.add_argument("--csv", nargs="*", help="NAME=PATH: train on --n random rows of a CSV with text + labels")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--sample_seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--train_seeds", nargs="+", type=int, default=[SEED])
    p.add_argument("--label_map_csv", help="CSV with PE.LABEL_ID, area, recommendation (the private set)")
    p.add_argument("--val_csv", help="validation set: model selection and the label list")
    p.add_argument("--test_csv", help="test set")
    p.add_argument("--out", required=True, help="output root, e.g. $PE_DATA/cls")
    p.add_argument("--model", default="roberta-base", help="model name or local folder")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--min_tokens", type=int, default=MIN_TOKENS, help="cleaning: keep train texts with more tokens")
    p.add_argument("--max_len", type=int, default=SEQ_LEN)
    p.add_argument("--list", action="store_true", help="only list the train sets and the jobs still to run")
    p.add_argument("--summary", action="store_true", help="only write CLS.md / runs.csv from the results under --out")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args(argv)
    for s in args.rounds:
        if s not in ("last", "all") and not s.isdigit():
            p.error(f"--rounds takes 'last', 'all' or numbers (got '{s}')")
    if not args.summary and not (args.val_csv and args.test_csv):
        p.error("--val_csv and --test_csv are needed (except with --summary)")
    return args


def jobs_of(args, sets):
    out = Path(args.out)
    jobs = [dict(ts, task=task, train_seed=s, tag=f"{task}-ts{s}", out=out / ts["rel"] / f"{task}-ts{s}")
            for task in args.tasks for s in args.train_seeds for ts in sets]
    mine = jobs[args.shard::args.num_shards]
    return jobs, mine, [j for j in mine if not (j["out"] / "result.json").exists()]


def main(argv=None):
    args = parse(argv)
    if args.summary:
        summarize(args.out)
        return
    sets = train_sets(args)
    if not sets:                         # a job that trains nothing must not look like a success
        sys.exit("no train sets found: check --pe_root / --runs / --rounds / --csv")
    jobs, mine, todo = jobs_of(args, sets)
    print(f"{len(sets)} train sets, {len(jobs)} jobs; shard {args.shard}/{args.num_shards}: {len(mine)} jobs, "
          f"{len(todo)} to run", flush=True)
    if args.list:
        for j in todo:
            print(f"  {j['rel']} {j['tag']}")
        return
    if not todo:
        return
    lmap = label_map(args.label_map_csv) if args.label_map_csv else None
    val, test = pd.read_csv(args.val_csv), pd.read_csv(args.test_csv)
    val, test = (d[d["text"].notna()].reset_index(drop=True) for d in (val, test))
    count = tiktoken_counter() if args.min_tokens > 0 else None
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    transformers.logging.set_verbosity_error()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    enc_val, enc_test = encode(tok, val["text"], args.max_len), encode(tok, test["text"], args.max_len)
    test_sha = hashlib.sha1("\n".join(test["text"].astype(str)).encode()).hexdigest()[:16]
    versions = dict(torch=torch.__version__, transformers=transformers.__version__)
    commit = git_commit()
    cache = {}
    for i, j in enumerate(todo):
        t0 = time.time()
        if j["path"] not in cache or cache[j["path"]][0] != j["rel"]:
            cache = {j["path"]: (j["rel"], *load_train(j, lmap))}
        _, df, src = cache[j["path"]]
        labels = label_list(val, j["task"])
        lid = {l: k for k, l in enumerate(labels)}
        n_all = len(df)
        df, n_cleaned = clean(df, count, args.min_tokens) if count else (df, 0)
        known = df[j["task"]].astype(str).isin(lid)
        n_unknown = int((~known).sum())
        df = df[known].reset_index(drop=True)
        if df.empty:
            sys.exit(f"{j['rel']} {j['tag']}: no training text left after cleaning")
        y = [lid[l] for l in df[j["task"]].astype(str)]
        yv = [lid.get(str(l), -1) for l in val[j["task"]]]
        yt = [lid.get(str(l), -1) for l in test[j["task"]]]
        print(f"[{i + 1}/{len(todo)}] {j['rel']} {j['tag']}: {len(df)} texts ({n_cleaned} <= {args.min_tokens} tokens"
              f" dropped, {n_unknown} unknown labels), {len(labels)} classes", flush=True)
        set_seed(j["train_seed"])        # before the model: the classifier head's init (MAPLE: set_seed first)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels)).to(device)
        acc, preds, tr = train_classifier(model, encode(tok, df["text"], args.max_len), y, tok.pad_token_id,
                                          {"val": (enc_val, yv), "test": (enc_test, yt)}, epochs=args.epochs,
                                          batch=args.batch, lr=args.lr, seed=j["train_seed"], device=device,
                                          log=lambda s: print(s, flush=True))
        be = best_epoch(acc["val"])
        pred = preds["test"][be - 1]
        ca = class_acc(yt, pred, len(labels))
        pt = pd.DataFrame({"idx": np.arange(len(test)), "label": yt, "pred": pred,
                           "correct": (pred == np.asarray(yt)).astype(int), "pred_last": preds["test"][-1]})
        res = dict(train_set=j["rel"], kind=j["kind"], tree=j["tree"], arm=j["arm"], run=j["run"], lam=j["lam"],
                   seed=j["seed"], round=j["round"], is_last=j["is_last"], task=j["task"], train_seed=j["train_seed"],
                   source=j["path"], label_source=src, n_texts=n_all, n_cleaned=n_cleaned,
                   n_unknown_label=n_unknown, n_train=len(df),
                   train_class_counts={labels[k]: int(c) for k, c in zip(*np.unique(y, return_counts=True))},
                   labels=labels, best_epoch=be, val_acc_best=acc["val"][be - 1],
                   test_acc=acc["test"][be - 1], test_bal_acc=float(np.nanmean(ca)),
                   test_class_acc={labels[k]: (None if np.isnan(a) else float(a)) for k, a in enumerate(ca)},
                   test_acc_last=acc["test"][-1], val_acc=acc["val"], test_acc_by_epoch=acc["test"], **tr,
                   model=args.model, epochs=args.epochs, batch=args.batch, lr=args.lr, min_tokens=args.min_tokens,
                   max_len=args.max_len, val_csv=str(args.val_csv), test_csv=str(args.test_csv), test_sha=test_sha,
                   device=device, commit=commit, **versions)
        j["out"].mkdir(parents=True, exist_ok=True)
        write_atomic(j["out"] / "per_text.csv", pt.to_csv(index=False))
        write_atomic(j["out"] / "result.json", json.dumps(res, indent=2))        # written last: marks the job done
        print(f"    test_acc {res['test_acc']:.4f} (epoch {be})  bal {res['test_bal_acc']:.4f}  "
              f"last {res['test_acc_last']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
