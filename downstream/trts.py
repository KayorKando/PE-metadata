"""Bonus downstream task A (OpenReview): does a synthetic review still say what its label says? Train on real, test
on synthetic (TRTS, Esteban et al. 2017), the reverse of MAPLE's protocol (downstream/cls.py: train on synthetic, test
on real).

Design and the predictions written before any run: project docs claude/downstream-A-trts-openreview-2026-12-30.md and
claude/downstream-bonus-tasks-2026-12-31.md. Every survivor of a class-conditional PE run was made for one label id
(area x recommendation) and won its votes only against texts of that id; a judge trained on real reviews with their
true labels reads it and says which area / recommendation the text expresses. Agreement with the label the text was
made for, round by round, is label-text fidelity; the judge's predicted distribution against the one it gives the
LLM's own unprompted texts (the Aug-PE round-0 prior) shows a pull toward the LLM's default.

  precheck  the premise of the control: is recommendation invisible to the t5 vote while area is visible? Real private
            reviews (true labels), sentence-t5-base with max_seq_length 1024 (the vote's embedding), chance-corrected
            same-label share of the k = 5 nearest neighbours over random half/half splits (blindness/pick_blind.py),
            for area and recommendation: unconditional, and with neighbours searched only inside the other label
            (recommendation inside each area: what a vote that already holds the topic could still see of the tone).
            -> <out>/precheck/PRECHECK.md, precheck.csv (also the Aug-PE prior's share of each label, if given)
  run       one shard = (task, judge seed). Judge: roberta-base, cls.py's recipe (MAPLE / Aug-PE: 10 epochs, batch 32,
            AdamW 3e-5, linear decay, clipping 1.0; train texts <= 100 tiktoken tokens dropped), trained on the full
            real private set; the weights of the best validation epoch are kept (<out>/judge/<task>-js<seed>/, reused
            by later calls). Ceiling: its accuracy on the real test set. Then every set: each round of every PE run
            (the labels the texts were made for, as cls.py reads them) and every Aug-PE run's prior.csv (texts only).
            Resumable: a set with result.json is skipped.
  summary   TRTS.md + runs.csv (one row per set), curves.csv (mean ± sd per arm x round), paired.csv (ft - t5 and
            Aug-PE + ft - Aug-PE, same PE seed, 95 % t-interval), slopes.csv (per-seed least-squares slope over rounds
            and the change from the first to the last round), trts_curves.png (agreement by round; data: curves.csv)

Every text (real and synthetic, judge training and reading) goes through the markdown cleaning of MAUVE's --clean
(quota_sweep/mauve_rescore.clean_markdown) unless --no_clean: synthetic reviews are bold / headed far more often
than real ones (bold 0.56-0.83 vs 0.12), and t5 survivors more than ft ones, so form alone could move the judge.

    python downstream/trts.py precheck --private_csv $M/train_dataset_with_metadata_v4.csv --out $PE_DATA/trts \
        [--prior_root $PE_DATA/augpe/eps4.0]
    python downstream/trts.py run --private_csv $M/train_dataset_with_metadata_v4.csv --val_csv $M/val_...csv \
        --test_csv $M/test_...csv --pe_root $PE_DATA/quota_sweep/eps4.0 $PE_DATA/augpe/eps4.0 \
        --runs 'maple/lam0*' 'maple-ft/lam0*' 'seed*' --prior_root $PE_DATA/augpe/eps4.0 \
        --model /work/$USER/models/roberta-base --out $PE_DATA/trts [--shard 0 --num_shards 2]
    python downstream/trts.py summary --out $PE_DATA/trts

Output:
  <out>/judge/<task>-js<seed>/{model weights + tokenizer, judge.json}
  <out>/read/<task>-js<seed>/<tree>/<run>/round<t>/{result.json, pred.csv}      PE rounds
  <out>/read/<task>-js<seed>/prior/<tree>/<run>/{result.json, pred.csv}          Aug-PE prior samples
pred.csv: row (of the set's CSV), label (made for; empty for the prior), pred, agree.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from downstream.cls import (BATCH, CLIP, EPOCHS, LR, MIN_TOKENS, SEQ_LEN, SEED, TASKS, best_epoch,  # noqa: E402
                            class_acc, clean, collate, encode, eps_of, label_list, label_map, predict, set_seed,
                            tiktoken_counter, train_sets, with_labels)
from downstream.ntp import RUN_RE, git_commit, tree_of, write_atomic  # noqa: E402

PAIRS = [("maple-ft", "maple"), ("augpe-ft", "augpe")]        # (arm, baseline) of the paired differences


# ---------------- texts ----------------
def cleaner(on):
    if not on:
        return lambda texts: [str(t) for t in texts]
    from quota_sweep.mauve_rescore import clean_markdown
    return lambda texts: [clean_markdown(t) for t in texts]


def read_real(csv):
    """Real reviews with text and both true labels."""
    df = pd.read_csv(csv)
    df = df[df["text"].notna() & (df["text"].astype(str).str.strip() != "")]
    missing = [t for t in TASKS if t not in df]
    if missing:
        sys.exit(f"{csv}: no {missing} column(s)")
    df = df.dropna(subset=list(TASKS)).reset_index(drop=True)
    for t in TASKS:
        df[t] = df[t].astype(str)
    df["text"] = df["text"].astype(str)
    return df


def prior_sets(roots):
    """The Aug-PE runs' prior.csv (a random sample of the round-0 pool before any vote; no label in the prompt)."""
    sets = []
    for root in roots or []:
        tree = tree_of(root)
        for f in sorted(Path(root).glob("*/prior.csv")):
            m = RUN_RE.match(f.parent.name)
            if not m:
                continue
            sets.append(dict(kind="prior", tree=tree, arm="prior", run=f.parent.name, lam=None,
                             seed=int(m.group(2) or m.group(3) or 0), round=None, is_last=False, path=str(f),
                             rel=f"prior/{tree}/{f.parent.name}"))
    return sets


def dist(labels, classes):
    """Share of each class (classes in order); labels outside the classes are left out."""
    s = pd.Series(list(labels))
    s = s[s.isin(classes)]
    n = max(len(s), 1)
    return np.array([(s == c).sum() / n for c in classes], float)


def jsd_p(p, q):
    """Jensen-Shannon distance of two distributions (natural log, as vote_correction.jsd)."""
    from scipy.spatial.distance import jensenshannon
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.sum() == 0 or q.sum() == 0:
        return float("nan")
    return float(jensenshannon(p, q))


# ---------------- precheck ----------------
def cmd_precheck(args):
    from blindness.embed import embed
    from blindness.pick_blind import blind_table
    out = Path(args.out) / "precheck"
    out.mkdir(parents=True, exist_ok=True)
    df = read_real(args.private_csv)
    if args.max_texts and len(df) > args.max_texts:
        df = df.iloc[np.sort(np.random.RandomState(0).permutation(len(df))[:args.max_texts])].reset_index(drop=True)
    texts = cleaner(not args.no_clean)(df["text"])
    print(f"embedding {len(texts)} real reviews with {args.emb_model} (max_seq_length {args.emb_max_len})", flush=True)
    X = embed(texts, model_name=args.emb_model, max_seq_length=args.emb_max_len, cache_dir=args.cache_dir)
    y = {t: df[t].to_numpy(object) for t in TASKS}
    rows = []
    for name, labels, groups in [("unconditional", y, None),
                                 ("recommendation inside area", {"recommendation": y["recommendation"]}, y["area"]),
                                 ("area inside recommendation", {"area": y["area"]}, y["recommendation"])]:
        S = blind_table(X, labels, groups=groups, k=args.k, repeats=args.repeats, seed=0)
        for a, r in S.iterrows():
            rows.append(dict(setting=name, attribute=a, knn_kappa=float(r["knn_kappa"]), sd=float(r["sd"]),
                             n=len(X), k=args.k, repeats=args.repeats, n_classes=int(pd.Series(labels[a]).nunique())))
    R = pd.DataFrame(rows)
    write_atomic(out / "precheck.csv", R.to_csv(index=False))
    lines = ["# TRTS precheck: what the t5 vote's embedding sees of the two labels (real OpenReview reviews)", "",
             f"{len(X)} real private reviews, {args.emb_model} (max_seq_length {args.emb_max_len}), k = {args.k}, "
             f"{args.repeats} random half/half splits; kappa = chance-corrected same-label share of the k nearest "
             "neighbours (0 = no better than chance, 1 = all neighbours share the label). Inside: neighbours only "
             "among reviews with the same value of the other label.", "",
             "| setting | label | classes | kappa | sd |", "|---|---|---|---|---|"]
    lines += [f"| {r.setting} | {r.attribute} | {r.n_classes} | {r.knn_kappa:.3f} | {r.sd:.3f} |"
              for r in R.itertuples(index=False)]
    lines += ["", "Premise of the control (design doc): area clearly above 0, recommendation (above all inside area) "
              "near 0. If recommendation inside area is as visible as area, the area-vs-recommendation contrast "
              "does not separate a seen from an unseen label: rethink before the GPU run."]
    write_atomic(out / "PRECHECK.md", "\n".join(lines) + "\n")
    print("\n".join(lines[-len(R) - 3:]))
    print(f"-> {out / 'PRECHECK.md'}")


# ---------------- judge ----------------
def train_judge(model, ids, y, pad_id, val, epochs=EPOCHS, batch=BATCH, lr=LR, clip=CLIP, seed=SEED, device="cpu",
                log=print):
    """cls.train_classifier's loop (MAPLE's recipe), keeping the weights of the best validation epoch (the first epoch
    with the highest accuracy, as load_best_model_at_end) -> state dict, per-epoch validation accuracy, stats."""
    import torch
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.999),
                            eps=1e-8, weight_decay=0.0)
    total = math.ceil(len(ids) / batch) * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total - s) / total))
    gen = torch.Generator().manual_seed(seed)
    yt = torch.tensor(y, dtype=torch.long)
    vids, vy = val
    accs, best, best_state, losses, t0 = [], None, None, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(ids), generator=gen).tolist()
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
        acc = float((predict(model, vids, pad_id, device) == np.asarray(vy)).mean())
        accs.append(acc)
        if best is None or acc > best:
            best = acc
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        log(f"    epoch {ep}/{epochs}  loss {losses[-1]:.4f}  val {acc:.4f}  ({time.time() - t0:.0f}s)")
    return best_state, accs, dict(steps=total, epoch_train_loss=losses, train_seconds=round(time.time() - t0, 1))


def get_judge(args, task, js, val, test, tok, device, clean_fn):
    """Load the judge of (task, judge seed) from <out>/judge, or train and save it. -> model, labels, judge info."""
    import torch
    from transformers import AutoModelForSequenceClassification
    d = Path(args.out) / "judge" / f"{task}-js{js}"
    labels = label_list(val, task)
    lid = {l: k for k, l in enumerate(labels)}
    enc_test = encode(tok, clean_fn(test["text"]), args.max_len)
    yt = [lid.get(l, -1) for l in test[task]]
    if (d / "judge.json").exists():
        info = json.loads((d / "judge.json").read_text())
        if info["labels"] != labels:
            sys.exit(f"{d}: saved judge has labels {info['labels']}, the validation set gives {labels}")
        model = AutoModelForSequenceClassification.from_pretrained(d).to(device)
        print(f"  judge {task}-js{js}: loaded from {d} (test acc {info['test_acc']:.4f})", flush=True)
        return model, labels, info
    real = read_real(args.private_csv)
    n_all = len(real)
    real = real.assign(text=clean_fn(real["text"]))
    count = tiktoken_counter() if args.min_tokens > 0 else None
    real, n_cleaned = clean(real, count, args.min_tokens) if count else (real, 0)
    known = real[task].isin(lid)
    real = real[known].reset_index(drop=True)
    y = [lid[l] for l in real[task]]
    yv = [lid.get(l, -1) for l in val[task]]
    print(f"  judge {task}-js{js}: training on {len(real)} real reviews ({n_cleaned} <= {args.min_tokens} tokens "
          f"dropped, {int((~known).sum())} unknown labels), {len(labels)} classes", flush=True)
    set_seed(js)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels)).to(device)
    state, val_acc, tr = train_judge(model, encode(tok, real["text"], args.max_len), y, tok.pad_token_id,
                                     (encode(tok, clean_fn(val["text"]), args.max_len), yv), epochs=args.epochs,
                                     batch=args.batch, lr=args.lr, seed=js, device=device,
                                     log=lambda s: print(s, flush=True))
    model.load_state_dict(state)
    pred = predict(model, enc_test, tok.pad_token_id, device)
    ca = class_acc(yt, pred, len(labels))
    true_d = dist([labels[k] for k in yt if k >= 0], labels)
    pred_d = dist([labels[k] for k in pred], labels)
    info = dict(task=task, judge_seed=js, labels=labels, n_train=len(real), n_texts=n_all, n_cleaned=n_cleaned,
                best_epoch=best_epoch(val_acc), val_acc=val_acc, val_acc_best=max(val_acc),
                test_acc=float((pred == np.asarray(yt)).mean()), test_bal_acc=float(np.nanmean(ca)),
                test_class_acc={labels[k]: (None if np.isnan(a) else float(a)) for k, a in enumerate(ca)},
                test_true_dist=dict(zip(labels, true_d.round(6).tolist())),
                test_pred_dist=dict(zip(labels, pred_d.round(6).tolist())), test_jsd_pred_true=jsd_p(pred_d, true_d),
                model=args.model, clean=not args.no_clean, min_tokens=args.min_tokens, max_len=args.max_len,
                epochs=args.epochs, batch=args.batch, lr=args.lr, private_csv=str(args.private_csv),
                val_csv=str(args.val_csv), test_csv=str(args.test_csv), commit=git_commit(), **tr)
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d)
    tok.save_pretrained(d)
    pt = pd.DataFrame({"idx": np.arange(len(test)), "label": yt, "pred": pred})
    write_atomic(d / "test_pred.csv", pt.to_csv(index=False))
    write_atomic(d / "judge.json", json.dumps(info, indent=2))                # written last: the judge is complete
    print(f"  judge {task}-js{js}: test acc {info['test_acc']:.4f}, bal {info['test_bal_acc']:.4f} "
          f"(epoch {info['best_epoch']}) -> {d}", flush=True)
    return model, labels, info


# ---------------- reading ----------------
def read_set(ts, lmap, task):
    """-> texts, the labels they were made for (None for the prior), number of rows without a usable label."""
    df = pd.read_csv(ts["path"])
    if ts["kind"] == "prior":
        df = df[df["text"].notna() & (df["text"].astype(str).str.strip() != "")]
        return df["text"].astype(str).tolist(), None, 0
    df, _ = with_labels(df, lmap)
    return df["text"].tolist(), df[task].astype(str).tolist(), 0


def set_metrics(made_for, pred_lab, labels):
    """Agreement of the judge's predictions with the labels the texts were made for, and the two distributions."""
    pred_d = dist(pred_lab, labels)
    res = dict(n=len(pred_lab), pred_dist=dict(zip(labels, pred_d.round(6).tolist())))
    if made_for is None:
        return res
    m = np.array([a in labels for a in made_for])
    a = np.asarray(made_for, object)[m]
    p = np.asarray(pred_lab, object)[m]
    agree = (a == p)
    per = {c: float(agree[a == c].mean()) for c in labels if (a == c).any()}
    made_d = dist(a, labels)
    res.update(n_unknown_label=int((~m).sum()), agree=float(agree.mean()) if len(a) else float("nan"),
               bal_agree=float(np.mean(list(per.values()))) if per else float("nan"), class_agree=per,
               made_for_dist=dict(zip(labels, made_d.round(6).tolist())), jsd_pred_made_for=jsd_p(pred_d, made_d))
    return res


def cmd_run(args):
    shards = [(t, s) for t in args.tasks for s in args.judge_seeds]
    mine = shards[args.shard::args.num_shards]
    ns = argparse.Namespace(pe_root=args.pe_root, runs=args.runs, rounds=args.rounds,
                            allow_unfinished=args.allow_unfinished, csv=None, n=0, sample_seeds=[])
    sets = train_sets(ns) + prior_sets(args.prior_root)
    if not sets:
        sys.exit("no sets found: check --pe_root / --runs / --rounds / --prior_root")
    out = Path(args.out)
    todo = {(t, s): [ts for ts in sets if not (out / "read" / f"{t}-js{s}" / ts["rel"] / "result.json").exists()]
            for t, s in mine}
    print(f"{len(sets)} sets ({sum(ts['kind'] == 'prior' for ts in sets)} prior samples); shard "
          f"{args.shard}/{args.num_shards}: judges {mine}, {sum(map(len, todo.values()))} readings to do", flush=True)
    if args.list:
        for (t, s), lst in todo.items():
            for ts in lst:
                print(f"  {t}-js{s} {ts['rel']}")
        return
    import torch
    import transformers
    from transformers import AutoTokenizer
    transformers.logging.set_verbosity_error()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clean_fn = cleaner(not args.no_clean)
    val, test = read_real(args.val_csv), read_real(args.test_csv)
    lmap = label_map(args.private_csv)
    tok = AutoTokenizer.from_pretrained(args.model)
    for (task, js) in mine:
        if not todo[(task, js)] and (out / "judge" / f"{task}-js{js}" / "judge.json").exists():
            continue                                    # nothing to read with a judge that exists
        model, labels, info = get_judge(args, task, js, val, test, tok, device, clean_fn)
        for i, ts in enumerate(todo[(task, js)]):
            t0 = time.time()
            texts, made_for, _ = read_set(ts, lmap, task)
            if not texts:
                print(f"  [{i + 1}/{len(todo[(task, js)])}] {ts['rel']}: no texts, skipped", flush=True)
                continue
            pred = predict(model, encode(tok, clean_fn(texts), args.max_len), tok.pad_token_id, device)
            pred_lab = [labels[k] for k in pred]
            res = set_metrics(made_for, pred_lab, labels)
            res.update({k: ts[k] for k in ("kind", "tree", "arm", "run", "lam", "seed", "round", "is_last", "rel")},
                       eps=eps_of(ts["tree"]), task=task, judge_seed=js, source=ts["path"], labels=labels,
                       judge_test_acc=info["test_acc"], judge_test_bal_acc=info["test_bal_acc"],
                       clean=not args.no_clean, commit=git_commit())
            d = out / "read" / f"{task}-js{js}" / ts["rel"]
            pt = pd.DataFrame({"row": np.arange(len(texts)), "label": made_for if made_for is not None else "",
                               "pred": pred_lab})
            pt["agree"] = (pt["label"] == pt["pred"]).astype(int) if made_for is not None else ""
            write_atomic(d / "pred.csv", pt.to_csv(index=False))
            write_atomic(d / "result.json", json.dumps(res, indent=2))
            msg = f"agree {res['agree']:.4f}, bal {res['bal_agree']:.4f}" if made_for is not None else "prior"
            print(f"  [{i + 1}/{len(todo[(task, js)])}] {task}-js{js} {ts['rel']}: {len(texts)} texts, {msg} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


# ---------------- summary ----------------
def t_ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan"), len(x)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))), len(x)


def slope(rounds, y):
    r, y = np.asarray(rounds, float), np.asarray(y, float)
    if len(r) < 2 or np.ptp(r) == 0:
        return float("nan")
    return float(np.polyfit(r, y, 1)[0])


def cmd_summary(args):
    out = Path(args.out)
    rows = [json.loads(f.read_text()) for f in sorted((out / "read").rglob("result.json"))]
    judges = [json.loads(f.read_text()) for f in sorted((out / "judge").glob("*/judge.json"))]
    if not rows:
        sys.exit(f"no readings under {out / 'read'}")
    df = pd.DataFrame(rows)
    pe = df[df["kind"] == "pe"].copy()
    pr = df[df["kind"] == "prior"].copy()
    # the prior's predicted distribution per (task, judge seed, eps): mean over the prior samples of that eps
    prior_d = {}
    for (task, js, eps), d in pr.groupby(["task", "judge_seed", "eps"]):
        labels = d["labels"].iloc[0]
        prior_d[(task, js, eps)] = np.mean([[r[c] for c in labels] for r in d["pred_dist"]], axis=0)

    def to_prior(r):
        p = prior_d.get((r["task"], r["judge_seed"], r["eps"]))
        if p is None:
            p = prior_d.get((r["task"], r["judge_seed"], r["eps"].replace("-mapleT", "")))
        return jsd_p([r["pred_dist"][c] for c in r["labels"]], p) if p is not None else float("nan")

    pe["jsd_pred_prior"] = [to_prior(r) for r in pe.to_dict("records")]
    jt = {(j["task"], j["judge_seed"]): j for j in judges}
    pe["agree_rel"] = [r["agree"] / jt[(r["task"], r["judge_seed"])]["test_acc"] if (r["task"], r["judge_seed"]) in jt
                       else float("nan") for r in pe.to_dict("records")]
    pe["round"] = pe["round"].astype(int)
    keep = ["task", "judge_seed", "tree", "eps", "arm", "run", "seed", "round", "is_last", "n", "n_unknown_label",
            "agree", "bal_agree", "agree_rel", "jsd_pred_made_for", "jsd_pred_prior"]
    write_atomic(out / "runs.csv", pe[keep].to_csv(index=False))
    if len(pr):
        pk = pr[["task", "judge_seed", "tree", "eps", "run", "seed", "n"]].copy()
        pk["pred_dist"] = [json.dumps(d) for d in pr["pred_dist"]]
        write_atomic(out / "priors.csv", pk.to_csv(index=False))
    metrics = ["agree", "bal_agree", "agree_rel", "jsd_pred_made_for", "jsd_pred_prior"]
    # curves: mean ± sd over PE seeds (and judge seeds pooled per PE seed first)
    g = pe.groupby(["task", "eps", "tree", "arm", "seed", "round"])[metrics].mean().reset_index()
    C = g.groupby(["task", "eps", "tree", "arm", "round"])[metrics].agg(["mean", "std", "count"])
    C.columns = [f"{a}_{b}" for a, b in C.columns]
    C = C.reset_index()
    write_atomic(out / "curves.csv", C.to_csv(index=False))
    # slopes and first -> last change, per seed, then t-interval over seeds
    srows = []
    for (task, eps, tree, arm, seed), d in g.groupby(["task", "eps", "tree", "arm", "seed"]):
        d = d.sort_values("round")
        for mtr in metrics:
            srows.append(dict(task=task, eps=eps, tree=tree, arm=arm, seed=seed, metric=mtr,
                              slope=slope(d["round"], d[mtr]),
                              change=float(d[mtr].iloc[-1] - d[mtr].iloc[0]) if len(d) > 1 else float("nan"),
                              first=int(d["round"].iloc[0]), last=int(d["round"].iloc[-1])))
    S = pd.DataFrame(srows)
    sl = []
    for (task, eps, tree, arm, mtr), d in S.groupby(["task", "eps", "tree", "arm", "metric"]):
        for what in ("slope", "change"):
            m, h, n = t_ci(d[what])
            sl.append(dict(task=task, eps=eps, tree=tree, arm=arm, metric=mtr, stat=what, mean=m, ci95=h, n=n,
                           rounds=f"{d['first'].min()}-{d['last'].max()}"))
    SL = pd.DataFrame(sl)
    write_atomic(out / "slopes.csv", SL.to_csv(index=False))
    # paired differences per round and of the slopes
    prs = []
    for arm, base in PAIRS:
        for (task, eps), d in g.groupby(["task", "eps"]):
            a = d[d["arm"] == arm].set_index(["seed", "round"])
            b = d[d["arm"] == base].set_index(["seed", "round"])
            common = a.index.intersection(b.index)
            for rnd in sorted({r for _, r in common}):
                idx = [c for c in common if c[1] == rnd]
                for mtr in metrics:
                    m, h, n = t_ci(a.loc[idx, mtr].to_numpy() - b.loc[idx, mtr].to_numpy())
                    prs.append(dict(task=task, eps=eps, arm=arm, vs=base, round=str(rnd), metric=mtr, diff=m, ci95=h,
                                    n=n))
            sa = S[(S["arm"] == arm) & (S["task"] == task) & (S["eps"] == eps)].set_index(["seed", "metric"])
            sb = S[(S["arm"] == base) & (S["task"] == task) & (S["eps"] == eps)].set_index(["seed", "metric"])
            ci = sa.index.intersection(sb.index)
            for mtr in metrics:
                idx = [c for c in ci if c[1] == mtr]
                if len(idx) >= 2:
                    m, h, n = t_ci(sa.loc[idx, "slope"].to_numpy() - sb.loc[idx, "slope"].to_numpy())
                    prs.append(dict(task=task, eps=eps, arm=arm, vs=base, round="slope", metric=mtr, diff=m, ci95=h,
                                    n=n))
    P = pd.DataFrame(prs)
    write_atomic(out / "paired.csv", P.to_csv(index=False))
    write_report(out, judges, C, SL, P, pr)
    plot_curves(out, C)
    print(f"{len(pe)} readings of PE sets, {len(pr)} of prior samples -> {out / 'TRTS.md'}")


def fmt(m, h):
    return "–" if pd.isna(m) else (f"{m:.3f}" if pd.isna(h) else f"{m:.3f} ± {h:.3f}")


def write_report(out, judges, C, SL, P, pr):
    lines = ["# TRTS on OpenReview: do synthetic reviews still say what their label says?", "",
             "Judge = roberta-base trained on the real private reviews (true labels), cls.py's recipe, best validation "
             "epoch. agree = share of a set's texts whose judge prediction equals the label the text was made for; "
             "bal = mean over those labels; rel = agree / the judge's real test accuracy (the ceiling); "
             "JSD made-for / prior = Jensen-Shannon distance of the judge's predicted distribution to the made-for "
             "labels' distribution / to its prediction on the Aug-PE round-0 prior (the LLM's unprompted texts). "
             "Mean ± sd over PE seeds (judge seeds averaged first).", "", "## Judges (ceiling)", "",
             "| task | judge seed | train | test acc | test bal | epoch | JSD pred-true (test) |", "|---|---|---|---|---|---|---|"]
    for j in judges:
        lines.append(f"| {j['task']} | {j['judge_seed']} | {j['n_train']} | {j['test_acc']:.4f} | "
                     f"{j['test_bal_acc']:.4f} | {j['best_epoch']} | {j['test_jsd_pred_true']:.4f} |")
    if len(pr):
        lines += ["", f"Prior samples read: {pr['run'].nunique()} runs, trees {sorted(pr['tree'].unique())}."]
    for task in TASKS:
        lines += ["", f"## {task}: by round", "",
                  "| eps | tree | arm | round | n | agree | bal | rel | JSD made-for | JSD prior |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in C[C["task"] == task].itertuples(index=False):
            lines.append(f"| {r.eps} | {r.tree} | {r.arm} | {r.round} | {int(r.agree_count)} | "
                         f"{fmt(r.agree_mean, r.agree_std)} | {fmt(r.bal_agree_mean, r.bal_agree_std)} | "
                         f"{fmt(r.agree_rel_mean, r.agree_rel_std)} | "
                         f"{fmt(r.jsd_pred_made_for_mean, r.jsd_pred_made_for_std)} | "
                         f"{fmt(r.jsd_pred_prior_mean, r.jsd_pred_prior_std)} |")
        s = SL[(SL["task"] == task) & SL["metric"].isin(["agree", "jsd_pred_prior"])]
        if len(s):
            lines += ["", f"### {task}: trend over rounds (per seed, then 95 % t-interval)", "",
                      "| eps | arm | metric | rounds | slope per round | first → last |", "|---|---|---|---|---|---|"]
            for (eps, arm, mtr), d in s.groupby(["eps", "arm", "metric"]):
                sp = d[d["stat"] == "slope"].iloc[0]
                ch = d[d["stat"] == "change"].iloc[0]
                lines.append(f"| {eps} | {arm} | {mtr} | {sp['rounds']} | {fmt(sp['mean'], sp['ci95'])} | "
                             f"{fmt(ch['mean'], ch['ci95'])} |")
    if len(P):
        lines += ["", "## Paired differences (same PE seed), 95 % t-interval", "",
                  "| task | eps | arm − vs | round | metric | n | diff |", "|---|---|---|---|---|---|---|"]
        q = P[P["metric"].isin(["agree", "bal_agree", "jsd_pred_prior"])]
        for r in q.itertuples(index=False):
            lines.append(f"| {r.task} | {r.eps} | {r.arm} − {r.vs} | {r.round} | {r.metric} | {r.n} | "
                         f"{'–' if pd.isna(r.diff) else f'{r.diff:+.4f}'}"
                         f"{'' if pd.isna(r.ci95) else f' ± {r.ci95:.4f}'} |")
    lines += ["", "Predictions written before the run (claude/downstream-A-trts-openreview-2026-12-30.md): t5 "
              "recommendation agreement falls over rounds and its predicted distribution moves toward the prior's; "
              "area about flat for both arms; ft recommendation flat or rising."]
    write_atomic(out / "TRTS.md", "\n".join(lines) + "\n")


def plot_curves(out, C):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    groups = C.groupby(["eps", "tree"])
    fig, axes = plt.subplots(len(TASKS), max(groups.ngroups, 1), figsize=(4.2 * max(groups.ngroups, 1), 6.5),
                             squeeze=False)
    for j, ((eps, tree), d) in enumerate(groups):
        for i, task in enumerate(TASKS):
            ax = axes[i][j]
            for arm, e in d[d["task"] == task].groupby("arm"):
                e = e.sort_values("round")
                ax.errorbar(e["round"], e["agree_mean"], yerr=e["agree_std"].fillna(0), marker="o", capsize=2,
                            label=arm)
            ax.set_title(f"{task}, {tree}", fontsize=9)
            ax.set_xlabel("PE round")
            ax.set_ylabel("agreement with made-for label")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "trts_curves.png", dpi=150)
    plt.close(fig)


# ---------------- main ----------------
def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("precheck", "run", "summary"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True, help="output root, e.g. $PE_DATA/trts")
        if name == "summary":
            continue
        s.add_argument("--private_csv", required=True, help="real private reviews: text, area, recommendation")
        s.add_argument("--no_clean", action="store_true", help="keep markdown form (default: strip it everywhere)")
        if name == "precheck":
            s.add_argument("--emb_model", default="sentence-t5-base")
            s.add_argument("--emb_max_len", type=int, default=1024)
            s.add_argument("--cache_dir", default="cache", help="embedding cache (blindness.embed)")
            s.add_argument("--k", type=int, default=5)
            s.add_argument("--repeats", type=int, default=5)
            s.add_argument("--max_texts", type=int, default=0, help="only a random subset (0 = all)")
            continue
        s.add_argument("--val_csv", required=True)
        s.add_argument("--test_csv", required=True)
        s.add_argument("--pe_root", nargs="*", default=[], help="run trees, e.g. $PE_DATA/quota_sweep/eps4.0")
        s.add_argument("--runs", nargs="+", default=["maple/lam0*", "maple-ft/lam0*", "seed*"],
                       help="globs of run dirs under a --pe_root")
        s.add_argument("--rounds", nargs="+", default=["all"], help="'all', 'last' or round numbers")
        s.add_argument("--allow_unfinished", action="store_true")
        s.add_argument("--prior_root", nargs="*", default=[], help="Aug-PE trees whose seed*/prior.csv to read")
        s.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
        s.add_argument("--judge_seeds", nargs="+", type=int, default=[SEED])
        s.add_argument("--model", default="roberta-base")
        s.add_argument("--epochs", type=int, default=EPOCHS)
        s.add_argument("--batch", type=int, default=BATCH)
        s.add_argument("--lr", type=float, default=LR)
        s.add_argument("--min_tokens", type=int, default=MIN_TOKENS, help="judge training: keep texts with more tokens")
        s.add_argument("--max_len", type=int, default=SEQ_LEN)
        s.add_argument("--shard", type=int, default=0)
        s.add_argument("--num_shards", type=int, default=1)
        s.add_argument("--list", action="store_true", help="only list what is left to read")
    args = p.parse_args(argv)
    if getattr(args, "rounds", None):
        for r in args.rounds:
            if r not in ("all", "last") and not r.isdigit():
                p.error(f"--rounds takes 'all', 'last' or numbers (got '{r}')")
    return args


def main(argv=None):
    args = parse(argv)
    {"precheck": cmd_precheck, "run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
