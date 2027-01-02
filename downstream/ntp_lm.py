"""Downstream NTP with a normal-size decoder (Kando 12/30: "NTP should use a ~1B decoder"), as bonus-doc "NTP upgraded".

Question: does training on the synthetic data teach an LM about real bioRxiv abstracts, beyond what the LM already
knows? Metric = NLL gain over zero-shot on the real test set: gain = loss(base model) - loss(fine-tuned model), loss =
mean cross-entropy per predicted token (downstream/ntp.py's metrics: per-text rows in per_text.csv). Prediction
(bonus doc): the t5 arm's gain shrinks from round 0 to the last round, the ft arm's holds. Pilot first (one PE seed,
t5 and ft at round 0 and the last round, real, zero-shot): if real's gain over zero-shot is itself tiny, drop the task.

Model: EleutherAI/pythia-1b by default (ungated, not the Qwen family of the generator; the Llama-3.2 licence gate is
avoided). Full fine-tune: fp32 weights and AdamW states, bf16 autocast, fixed epochs (default 2), lr 1e-5 with 5 %
linear warmup then linear decay to 0, weight decay 0.01 (not on bias / LayerNorm), grad clip 1.0, batch 16 texts,
seed 42, no model selection (the last weights are evaluated). Texts: BOS + tokens, cut to the variant's length
(len256: 256 tokens, the length control of the bonus doc; full: 512). Test texts: BOS + up to 512 tokens, every arm
the same. Train sets as downstream/ntp.py (--pe_root / --runs / --rounds, --csv NAME=PATH with --n random rows);
the zero-shot row is <out>/zeroshot/base/result.json (no training), written once.

  run      jobs (train set x variant x training seed), sharded, resumable (a dir with result.json is skipped)
  summary  NTPLM.md + runs.csv, gains.csv (gain over zero-shot per run), paired.csv (ft - t5 by PE seed and round)

    python downstream/ntp_lm.py run --pe_root $PE_DATA/quota_sweep/eps4.0 --runs 'maple/lam0' 'maple-ft/lam0' \
        --rounds 0 last --csv real=$PE_DATA/MAPLE/biorxiv/biorxiv_train_metadata.csv --sample_seeds 0 \
        --test_csv $PE_DATA/quota_sweep/test_ref_qwen.csv --out $PE_DATA/ntp_lm --variants len256
    python downstream/ntp_lm.py summary --out $PE_DATA/ntp_lm
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from downstream.ntp import (evaluate, git_commit, load_texts, metrics, no_decay, set_seed,  # noqa: E402
                            train_sets, write_atomic, collate)

MODEL = "EleutherAI/pythia-1b"
TEST_LEN, EPOCHS, BATCH, LR, WD, WARMUP, CLIP, SEED = 512, 2, 16, 1e-5, 0.01, 0.05, 1.0, 42


def load_tokenizer(name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def bos_id(tok):
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id


def encode(tok, texts, max_len):
    """BOS + the text's tokens, at most max_len ids in all (the first token is then predicted too)."""
    body = tok([str(t) for t in texts], add_special_tokens=False, truncation=True, max_length=max_len - 1)["input_ids"]
    b = bos_id(tok)
    return [[b] + x for x in body]


def load_model(name, device):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(device)


def autocast(device):
    import contextlib
    import torch
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()


def train_lm(model, ids, pad_id, epochs=EPOCHS, batch=BATCH, lr=LR, wd=WD, warmup=WARMUP, clip=CLIP, seed=SEED,
             device="cpu", log=None):
    """Fixed epochs over the texts in a seeded random order; loss = mean cross-entropy over the batch's predicted
    (non-pad) tokens; linear warmup then linear decay to 0. Returns training stats."""
    import torch
    import torch.nn.functional as F
    set_seed(seed)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for n, p in named if not no_decay(n)], "weight_decay": wd},
                             {"params": [p for n, p in named if no_decay(n)], "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.999), eps=1e-8)
    n = len(ids)
    per_epoch = math.ceil(n / batch)
    total = per_epoch * epochs
    warm = max(1, int(round(warmup * total)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    gen = torch.Generator().manual_seed(seed)
    model.train()
    losses, t0, step = [], time.time(), 0
    for ep in range(epochs):
        order = torch.randperm(n, generator=gen).tolist()
        for s in range(0, n, batch):
            x, m = collate(ids, order[s:s + batch], pad_id, device)
            with autocast(device):
                logits = model(input_ids=x, attention_mask=m, use_cache=False).logits[:, :-1]
            labels = x.masked_fill(m == 0, -100)[:, 1:]
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())
            if log and (step == 1 or step % 50 == 0 or step == total):
                log(f"    step {step}/{total}  loss {losses[-1]:.4f}  lr {sched.get_last_lr()[0]:.2e}  ({time.time() - t0:.0f}s)")
    opt.zero_grad(set_to_none=True)
    return dict(steps=step, epochs=epochs, first_train_loss=losses[0], final_train_loss=float(np.mean(losses[-per_epoch:])),
                train_seconds=round(time.time() - t0, 1))


def eval_model(model, test_ids, pad_id, device, batch):
    with autocast(device):
        return evaluate(model, test_ids, pad_id, device, batch)


def cmd_run(args):
    sets = train_sets(args)
    import torch
    out = Path(args.out)
    names = list(args.variants)
    jobs = [dict(ts, variant=v, tag=f"{v}-ts{s}", train_seed=s, out=out / ts["rel"] / f"{v}-ts{s}")
            for v in names for s in args.train_seeds for ts in sets]
    zero = dict(kind="zeroshot", rel="zeroshot", tag="base", out=out / "zeroshot" / "base")
    mine = ([zero] if args.shard == 0 else []) + jobs[args.shard::args.num_shards]
    todo = [j for j in mine if not (j["out"] / "result.json").exists()]
    print(f"{len(sets)} train sets, {len(jobs)} trainings + zero-shot; shard {args.shard}/{args.num_shards}: "
          f"{len(mine)} jobs, {len(todo)} to run", flush=True)
    if args.list:
        for j in todo:
            print(f"  {j['rel']} {j['tag']}")
        return
    if not todo:
        return
    if not sets and todo != [zero]:
        sys.exit("no train sets found: check --pe_root / --runs / --rounds / --csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(args.model)
    test_texts = pd.read_csv(args.test_csv)["text"].astype(str).tolist()
    test_ids = encode(tok, test_texts, TEST_LEN)
    test_sha = hashlib.sha1("\n".join(test_texts).encode()).hexdigest()[:16]
    import transformers
    common = dict(model=args.model, test_csv=str(args.test_csv), test_sha=test_sha, test_max_len=TEST_LEN, device=device,
                  commit=git_commit(), torch=torch.__version__, transformers=transformers.__version__)
    for i, j in enumerate(todo):
        t0 = time.time()
        set_seed(j.get("train_seed", SEED))
        model = load_model(args.model, device)
        if j["kind"] == "zeroshot":
            print(f"[{i + 1}/{len(todo)}] zero-shot (no training)", flush=True)
            pt = eval_model(model, test_ids, tok.pad_token_id, device, args.eval_batch)
            res = dict(train_set="zeroshot", kind="zeroshot", **metrics(pt), **common)
        else:
            texts = load_texts(j)
            max_len = int(j["variant"][3:]) if j["variant"].startswith("len") else TEST_LEN
            ids = encode(tok, texts, max_len)
            if not ids:
                sys.exit(f"{j['rel']}: no training text")
            print(f"[{i + 1}/{len(todo)}] {j['rel']} {j['tag']}: {len(ids)} texts, {sum(map(len, ids)):,} tokens",
                  flush=True)
            tr = train_lm(model, ids, tok.pad_token_id, epochs=args.epochs, batch=args.batch, lr=args.lr,
                          seed=j["train_seed"], device=device, log=lambda s: print(s, flush=True))
            pt = eval_model(model, test_ids, tok.pad_token_id, device, args.eval_batch)
            res = dict(train_set=j["rel"], kind=j["kind"], tree=j["tree"], arm=j["arm"], run=j["run"], lam=j["lam"],
                       seed=j["seed"], round=j["round"], is_last=j["is_last"], variant=j["variant"],
                       train_seed=j["train_seed"], source=j["path"], n_train_texts=len(ids),
                       n_train_tokens=int(sum(map(len, ids))), train_max_len=max_len,
                       train_words_mean=round(float(np.mean([len(t.split()) for t in texts])), 1),
                       **tr, **metrics(pt), batch=args.batch, lr=args.lr, **common)
        j["out"].mkdir(parents=True, exist_ok=True)
        write_atomic(j["out"] / "per_text.csv", pt.to_csv(index=False))
        write_atomic(j["out"] / "result.json", json.dumps(res, indent=2))        # written last: marks the job done
        print(f"    loss {res['loss']:.4f}  ntp_acc_pred {res['ntp_acc_pred']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


def t_ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def cmd_summary(args):
    out = Path(args.out)
    rows = [json.loads(f.read_text()) for f in sorted(out.rglob("result.json"))]
    if not rows:
        sys.exit(f"no result.json under {out}")
    df = pd.DataFrame(rows)
    z = df[df.kind == "zeroshot"]
    if z.empty:
        sys.exit("no zero-shot row yet: run the job with shard 0")
    z_loss = float(z.loss.iloc[0])
    R = df[df.kind != "zeroshot"].copy()
    R["gain"] = z_loss - R["loss"]                     # nats per predicted token; > 0: training helped
    R["rel_gain"] = R["gain"] / z_loss
    keep = ["train_set", "kind", "arm", "seed", "round", "is_last", "variant", "train_seed", "n_train_texts",
            "n_train_tokens", "train_words_mean", "loss", "gain", "rel_gain", "ntp_acc_pred", "final_train_loss",
            "train_seconds"]
    R = R[[c for c in keep if c in R]].sort_values(["variant", "kind", "arm", "seed", "round"], na_position="last")
    write_atomic(out / "runs.csv", R.to_csv(index=False))
    G = (R.assign(round=R["round"].astype("object").where(R["round"].notna(), "-"))
         .groupby(["variant", "arm", "round"]).gain.apply(list).reset_index())
    G["n"] = G.gain.apply(len)
    G["mean"], G["ci95"] = zip(*G.gain.apply(t_ci))
    G = G.drop(columns="gain")
    write_atomic(out / "gains.csv", G.to_csv(index=False))
    pe = R[R.kind == "pe"]
    P = pe.pivot_table(index=["variant", "seed", "round"], columns="arm", values="gain").reset_index()
    if {"maple", "maple-ft"} <= set(P.columns):
        P["ft_minus_t5"] = P["maple-ft"] - P["maple"]
    write_atomic(out / "paired.csv", P.to_csv(index=False))
    lines = [f"# NTP with {df.model.iloc[0]}: gain over zero-shot on the real test set", "",
             f"zero-shot loss {z_loss:.4f} nats / predicted token ({int(z.n_test_texts.iloc[0])} test texts). "
             "gain = zero-shot loss - loss after fine-tuning (> 0: the train set taught something); mean ± 95 % "
             "t-interval over PE seeds / real samples.", "",
             "| variant | arm | round | n | gain | rel. gain |", "|---|---|---|---|---|---|"]
    for r in G.itertuples():
        ci = "" if np.isnan(r.ci95) else f" ± {r.ci95:.4f}"
        lines.append(f"| {r.variant} | {r.arm} | {r.round} | {r.n} | {r.mean:.4f}{ci} | {r.mean / z_loss:.2%} |")
    if "ft_minus_t5" in P:
        lines += ["", "ft − t5 (paired by PE seed):", ""]
        for (v, t), g in P.groupby(["variant", "round"]):
            m, h = t_ci(g.ft_minus_t5)
            lines.append(f"- {v}, round {t}: {m:+.4f}" + ("" if np.isnan(h) else f" ± {h:.4f}") + f" (n {g.ft_minus_t5.notna().sum()})")
    lines += ["", "Data: runs.csv, gains.csv, paired.csv (per-text rows in each run's per_text.csv)."]
    write_atomic(out / "NTPLM.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pe_root", nargs="*")
    r.add_argument("--runs", nargs="+", default=["*"])
    r.add_argument("--rounds", nargs="+", default=["0", "last"])
    r.add_argument("--allow_unfinished", action="store_true")
    r.add_argument("--csv", nargs="*", help="NAME=PATH: train on --n random rows of a CSV with a text column")
    r.add_argument("--n", type=int, default=2000)
    r.add_argument("--sample_seeds", nargs="+", type=int, default=[0])
    r.add_argument("--variants", nargs="+", default=["len256"], help="full (512 tokens) or len<L>")
    r.add_argument("--train_seeds", nargs="+", type=int, default=[SEED])
    r.add_argument("--test_csv", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", default=MODEL)
    r.add_argument("--epochs", type=int, default=EPOCHS)
    r.add_argument("--batch", type=int, default=BATCH)
    r.add_argument("--lr", type=float, default=LR)
    r.add_argument("--eval_batch", type=int, default=16)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--num_shards", type=int, default=1)
    r.add_argument("--list", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "run":
        for v in args.variants:
            if not re.fullmatch(r"full|len\d+", v):
                p.error(f"unknown variant '{v}' (full, len<L>)")
    return args


def main(argv=None):
    args = parse(argv)
    {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
