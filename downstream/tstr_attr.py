"""Bonus downstream task B (bioRxiv): one classifier per attribute, trained on synthetic and tested on real (TSTR),
to see whether the attributes that drift most also lose the most downstream.

Design and the predictions written before any run: project doc claude/downstream-bonus-tasks-2026-12-31.md.
Labels: the 8 content attributes of the schema (Claude labels on both sides: claude_full relabel) and ACTG-ARL's
research domain (8 classes, not in the schema: the only label the ft vote never trained on; Claude labels with
ACTG-ARL's prompt, downstream/annotate_domain.py). word_count is no label here (length: a different mechanism,
kept out of the main narrative, Kando 12/30).

Train sets: the survivors of the first and the last round of the t5 (maple/lam0*) and ft (maple-ft/lam0*) runs at one
eps, 2,000 texts each; reference: 5 random samples of 2,000 real private texts (as cls.py / ntp.py draw them). Test:
the 2,000 real test texts of quota_sweep/test_ref_qwen.csv (the texts of the Claude relabel).
Classifier: SciBERT (allenai/scibert_scivocab_uncased) with ACTG-ARL's recipe (evaluation/classification/
train_biorxiv_domain_scibert.py: 512 tokens, 2 epochs, batch 16, AdamW lr 5e-5, weight decay 0.01 without bias /
LayerNorm, linear schedule, clipping 1.0, last epoch; no model selection, so no private text chooses anything) with
one change: warmup = 10 % of the steps instead of 500 (2,000 texts x 2 epochs = 250 steps: a 500-step warmup never
reaches the peak learning rate). All train texts are used (ACTG-ARL holds 10 % out for a validation it does not use).
Control (i), variant "rw": every training text is weighted so the class shares of the attribute match its AIM
marginal (the DP metadata MAPLE releases: post-processing, no extra eps); classes with no survivor cannot be weighted
(their AIM mass is reported). Not for research domain (no AIM marginal).
Metrics on the real test set: macro-F1 over the classes present in the test set (main), accuracy, balanced accuracy,
per-class recall and F1; with each result the attribute's drift: JSD(Claude labels of the train set, of the test set).

  export   texts that still need Claude labels -> <data>/claude_bonus/texts_domain.csv (every train and test text)
           and texts_schema.csv (the real samples: the relabel did not cover the private set); tid, kind, text
           (tid = "t" + 16 hex of sha1(text), as annotator_check/claude_full.py). Then, on the Mac:
           bash downstream/mac_bonus_labels.sh domain|schema pull | count | submit | fetch | push
  precheck JSD(AIM marginal, Claude test marginal) per attribute, next to JSD(AIM, Gemini test labels) and
           JSD(Claude, Gemini) on the test set: where the first is large, AIM aims at another label space and the "rw"
           result of that attribute is ambiguous -> <out>/PRECHECK.md, precheck.csv
  run      the trainings (label x train set x variant x training seed), resumable, --shard / --num_shards
  summary  TSTR.md + runs.csv, settings.csv (mean ± sd), paired.csv, drift.csv + drift_vs_downstream.png

    python downstream/tstr_attr.py export --data $PE_DATA [--eps 4.0]
    python downstream/tstr_attr.py precheck --data $PE_DATA --out $PE_DATA/tstr [--eps 4.0]
    python downstream/tstr_attr.py run --data $PE_DATA --out $PE_DATA/tstr --model /work/$USER/models/scibert_scivocab_uncased
    python downstream/tstr_attr.py summary --out $PE_DATA/tstr

Output: <out>/<tree>/<run>/round<t>/<label>-<variant>-ts<seed>/{result.json, per_text.csv}; real samples under
<out>/real/n2000_s<k>/. per_text.csv: idx (row of the test CSV), label, pred.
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
from blindness.schema import FALLBACK, SCHEMA, clean_labels  # noqa: E402
from downstream.cls import train_sets  # noqa: E402
from downstream.ntp import git_commit, write_atomic  # noqa: E402
from vote_correction import MISSING, jsd  # noqa: E402

DOMAIN = "research_domain"
DOMAINS = ["Biochemistry & Molecular Biology", "Cell & Developmental Biology", "Physiology & Immunology",
           "Neuroscience & Cognition", "Microbiology", "Ecology & Evolution", "Applied & Medical Biology",
           "Computational Biology & Bioinformatics"]          # ACTG-ARL's prompt, in its order
CONTENT = list(SCHEMA)
LABELS = CONTENT + [DOMAIN]
MAX_LEN, BATCH, EPOCHS, LR, WD, WARMUP, CLIP, SEED = 512, 16, 2, 5e-5, 0.01, 0.1, 1.0, 42
BASE = "maple"                                           # the t5 vote: reference of the paired differences


def classes_of(label):
    return list(DOMAINS) if label == DOMAIN else sorted(set(SCHEMA[label]) | {FALLBACK[label]})


def tid_of(texts):
    return np.array(["t" + hashlib.sha1(str(t).encode("utf-8")).hexdigest()[:16] for t in texts], dtype=object)


def clean_domain(v):
    """A research-domain answer -> one of the 8 names, else None: exact, then case-insensitive, then the one name the
    answer contains or starts with."""
    if not isinstance(v, str):
        return None
    s = v.strip().strip("*`\"'. \n").strip()
    if s in DOMAINS:
        return s
    low = s.lower()
    hits = [d for d in DOMAINS if d.lower() == low]
    hits = hits or [d for d in DOMAINS if low.startswith(d.lower()) or d.lower() in low]
    return hits[0] if len(hits) == 1 else None


# ---------------- sets and texts ----------------
def sets_of(args):
    """Train sets: PE rounds (cls.train_sets) and the real samples (as cls.py draws them)."""
    roots = [str(Path(args.data) / "quota_sweep" / f"eps{e}") for e in args.eps]
    roots = [r for r in roots if Path(r).is_dir()]
    csv = [f"real={Path(args.data) / args.private_csv}"] if args.real_seeds else None
    ns = argparse.Namespace(pe_root=roots, runs=args.runs, rounds=args.rounds, allow_unfinished=False, csv=csv,
                            n=args.real_n, sample_seeds=args.real_seeds)
    return train_sets(ns)


def load_texts(ts):
    """Texts of a train set; real samples: n random rows of the private set, fixed by the sample seed."""
    df = pd.read_csv(ts["path"], usecols=lambda c: c == "text")
    df = df[df["text"].notna() & (df["text"].astype(str).str.strip() != "")].reset_index(drop=True)
    if ts["kind"] == "csv" and len(df) > ts["n"]:
        keep = np.sort(np.random.RandomState(ts["seed"]).permutation(len(df))[:ts["n"]])
        df = df.iloc[keep].reset_index(drop=True)
    return df["text"].astype(str).tolist()


def test_ref(args):
    return Path(args.test_ref) if args.test_ref else Path(args.data) / "quota_sweep" / "test_ref_qwen.csv"


def cleaner(on):
    if not on:
        return lambda texts: [str(t) for t in texts]
    from quota_sweep.mauve_rescore import clean_markdown
    return lambda texts: [clean_markdown(t) for t in texts]


# ---------------- labels ----------------
def label_files(args):
    data = Path(args.data)
    files = list(args.labels) if args.labels else sorted((data / "claude_full").glob("claude_*.csv"))
    for f in (data / "annotator_pilot" / "eps4.0" / "sample_claude.csv", data / "claude_bonus" / "claude_schema.csv"):
        if not args.labels and f.exists():
            files.append(f)
    return files


class Labels:
    """Claude labels by tid: the 8 content attributes (annotator_check/claude_full.load_labels) and research domain."""
    def __init__(self, files, domain_file=None):
        from annotator_check.claude_full import Store, load_labels
        self.store = Store(load_labels([str(f) for f in files])) if files else None
        self.domain = {}
        if domain_file and Path(domain_file).exists():
            d = pd.read_csv(domain_file, usecols=lambda c: c in ("tid", "text", f"map_{DOMAIN}"), dtype=str,
                            keep_default_na=False, na_values=[""])
            tid = d["tid"].to_numpy(object) if "tid" in d else tid_of(d["text"].fillna("nan"))
            for t, v in zip(tid, d[f"map_{DOMAIN}"]):
                c = clean_domain(v)
                if c is not None or t not in self.domain:
                    self.domain[t] = c if c is not None else MISSING

    def get(self, label, texts):
        tids = tid_of(texts)
        if label == DOMAIN:
            return np.array([self.domain.get(t, MISSING) for t in tids], dtype=object)
        if self.store is None:
            return np.full(len(tids), MISSING, dtype=object)
        lab, _, _ = self.store.get(tids)
        return np.asarray(lab[label], dtype=object)


def aim_marginals(args, eps):
    """AIM metadata at eps (pe_data.load_aim) -> {attribute: share per class}, schema-cleaned."""
    import pe_data
    aim = pe_data.load_aim(Path(args.data) / "MAPLE", eps)
    lab = clean_labels(aim, CONTENT)
    return {a: pd.Series(lab[a]).value_counts(normalize=True).to_dict() for a in CONTENT}


def class_weights(y, classes, target):
    """Per-text weights so the weighted class shares equal target (dict class -> share), normalised to mean 1 over
    the texts. -> weights, target mass on classes without any text (cannot be reached)."""
    y = np.asarray(y, object)
    share = pd.Series(y).value_counts(normalize=True).to_dict()
    present = {c for c in classes if share.get(c, 0) > 0}
    tmass = sum(target.get(c, 0.0) for c in present)
    missing = float(sum(v for c, v in target.items() if c not in present))
    if tmass <= 0:
        return np.ones(len(y)), missing
    w = np.array([target.get(c, 0.0) / tmass / share[c] for c in y], float)
    return w * len(w) / w.sum(), missing


# ---------------- export ----------------
def cmd_export(args):
    data = Path(args.data)
    out = data / "claude_bonus"
    out.mkdir(parents=True, exist_ok=True)
    sets = sets_of(args)
    if not [s for s in sets if s["kind"] == "pe"]:
        sys.exit(f"no PE runs under {data}/quota_sweep/eps{{{','.join(args.eps)}}} matching {args.runs}")
    test = pd.read_csv(test_ref(args), usecols=["text"])["text"].astype(str).tolist()
    frames = [pd.DataFrame({"tid": tid_of(test), "kind": "test", "text": test})]
    real = []
    for ts in sets:
        texts = load_texts(ts)
        kind = "real" if ts["kind"] == "csv" else "survivor"
        frames.append(pd.DataFrame({"tid": tid_of(texts), "kind": kind, "text": texts}))
        if kind == "real":
            real.append(frames[-1])
    dom = pd.concat(frames, ignore_index=True).drop_duplicates("tid")
    write_atomic(out / "texts_domain.csv", dom.to_csv(index=False))
    have = set()                                          # texts the relabel (or the pilot) already sent
    for f in label_files(argparse.Namespace(data=data, labels=None)):
        if Path(f).name == "claude_schema.csv":
            continue                                      # this export's own output: rows in it may have failed
        if "tid" in pd.read_csv(f, nrows=0).columns:
            have |= set(pd.read_csv(f, usecols=["tid"], dtype=str)["tid"])
        else:
            have |= set(tid_of(pd.read_csv(f, usecols=["text"])["text"].fillna("nan")))
    sch = pd.concat(real, ignore_index=True).drop_duplicates("tid") if real else pd.DataFrame(columns=["tid", "kind", "text"])
    sch = sch[~sch["tid"].isin(have)]
    write_atomic(out / "texts_schema.csv", sch.to_csv(index=False))
    print(f"{len(sets)} train sets -> {out / 'texts_domain.csv'}: {len(dom)} texts "
          f"({dict(dom['kind'].value_counts())}); {out / 'texts_schema.csv'}: {len(sch)} real texts without Claude "
          f"schema labels. Next, on the Mac: bash downstream/mac_bonus_labels.sh domain pull (and schema pull)")


# ---------------- precheck ----------------
def cmd_precheck(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    L = Labels(label_files(args))
    test = pd.read_csv(test_ref(args))
    texts = test["text"].astype(str).tolist()
    gem = clean_labels(test, [a for a in CONTENT if a in test.columns])
    rows = []
    for eps in args.eps:
        aim = aim_marginals(args, eps)
        for a in CONTENT:
            cl = L.get(a, texts)
            cls_ = classes_of(a)
            pc = pd.Series([x for x in cl if x != MISSING]).value_counts(normalize=True)
            pa = np.array([aim[a].get(c, 0.0) for c in cls_])
            pcl = np.array([pc.get(c, 0.0) for c in cls_])
            row = dict(eps=eps, attribute=a, n_test_claude=int((cl != MISSING).sum()),
                       jsd_aim_claude=jsd_dist(pa, pcl))
            if a in gem:
                pg = pd.Series(gem[a]).value_counts(normalize=True)
                pgv = np.array([pg.get(c, 0.0) for c in cls_])
                row.update(jsd_aim_gemini=jsd_dist(pa, pgv), jsd_claude_gemini=jsd_dist(pcl, pgv))
            rows.append(row)
    R = pd.DataFrame(rows)
    write_atomic(out / "precheck.csv", R.to_csv(index=False))
    lines = ["# TSTR precheck: is the AIM marginal a fair reweighting target in Claude's label space?", "",
             "JSD = Jensen-Shannon distance (natural log) between class shares. AIM = the DP metadata MAPLE samples "
             "its prompts from (Gemini label space); Claude / Gemini = labels of the 2,000 real test texts. The "
             "'rw' variant weights the synthetic texts toward the AIM shares; where AIM–Claude is large compared "
             "with Claude–Gemini, the reweighting aims at another annotator's view and its result is ambiguous.", "",
             "| eps | attribute | Claude test n | JSD AIM–Claude | JSD AIM–Gemini | JSD Claude–Gemini |",
             "|---|---|---|---|---|---|"]
    for r in R.itertuples(index=False):
        g = lambda c: f"{getattr(r, c):.4f}" if hasattr(r, c) and not pd.isna(getattr(r, c)) else "–"   # noqa: E731
        lines.append(f"| {r.eps} | {r.attribute} | {r.n_test_claude} | {g('jsd_aim_claude')} | {g('jsd_aim_gemini')} "
                     f"| {g('jsd_claude_gemini')} |")
    write_atomic(out / "PRECHECK.md", "\n".join(lines) + "\n")
    print("\n".join(lines[5:]))
    print(f"-> {out / 'PRECHECK.md'}")


def jsd_dist(p, q):
    from scipy.spatial.distance import jensenshannon
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(jensenshannon(p, q)) if p.sum() > 0 and q.sum() > 0 else float("nan")


# ---------------- training ----------------
def set_seed(seed):
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode(tok, texts, max_len=MAX_LEN):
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


def no_decay(name):
    """The Trainer's rule: no weight decay on biases and LayerNorm weights."""
    return name.endswith(".bias") or "LayerNorm" in name or "layer_norm" in name


def schedule(step, total, warmup):
    """Linear warmup over `warmup` steps, then linear decay to 0 at `total` (transformers' linear schedule)."""
    if step < warmup:
        return step / max(1, warmup)
    return max(0.0, (total - step) / max(1, total - warmup))


def train(model, ids, y, pad_id, weights=None, epochs=EPOCHS, batch=BATCH, lr=LR, wd=WD, warmup=WARMUP, clip=CLIP,
          seed=SEED, device="cpu", log=None):
    """ACTG-ARL's recipe with warmup as a share of the steps; per-text weights scale the cross-entropy
    (normalised to mean 1, so batch means stay unbiased). Last epoch's weights. -> training stats."""
    import torch
    import torch.nn.functional as F
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not no_decay(n)],
               "weight_decay": wd},
              {"params": [p for n, p in model.named_parameters() if p.requires_grad and no_decay(n)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    total = math.ceil(len(ids) / batch) * epochs
    wsteps = int(math.ceil(warmup * total)) if warmup < 1 else int(warmup)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: schedule(s, total, wsteps))
    gen = torch.Generator().manual_seed(seed)
    yt = torch.tensor(y, dtype=torch.long)
    wt = torch.tensor(np.ones(len(y)) if weights is None else weights, dtype=torch.float32)
    losses, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(ids), generator=gen).tolist()
        ep_loss = []
        for s in range(0, len(ids), batch):
            idx = order[s:s + batch]
            x, m = collate(ids, idx, pad_id, device)
            logits = model(input_ids=x, attention_mask=m).logits
            loss = (F.cross_entropy(logits, yt[idx].to(device), reduction="none") * wt[idx].to(device)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            ep_loss.append(loss.item())
        losses.append(float(np.mean(ep_loss)))
        if log:
            log(f"    epoch {ep}/{epochs}  loss {losses[-1]:.4f}  ({time.time() - t0:.0f}s)")
    return dict(steps=total, warmup_steps=wsteps, epoch_train_loss=losses, train_seconds=round(time.time() - t0, 1))


def predict(model, ids, pad_id, device, batch=64):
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


def scores(y, pred, classes):
    """Metrics over the classes present in the test set: macro-F1 (main), accuracy, balanced accuracy (mean recall),
    per-class recall and F1 (also for classes the model never saw: F1 0)."""
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    y, pred = np.asarray(y), np.asarray(pred)
    present = sorted(set(y.tolist()))
    _, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=present, zero_division=0)
    return dict(macro_f1=float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
                accuracy=float((y == pred).mean()), bal_acc=float(np.mean(rec)),
                class_recall={classes[c]: float(r) for c, r in zip(present, rec)},
                class_f1={classes[c]: float(f) for c, f in zip(present, f1)},
                class_support={classes[c]: int(n) for c, n in zip(present, sup)})


def jobs_of(args, sets):
    jobs = []
    for label in args.labels_to_train:
        for ts in sets:
            variants = ["plain"]
            if label != DOMAIN and ts["kind"] == "pe" and "rw" in args.variants and \
                    (ts["is_last"] if args.rw_rounds == "last" else True):
                variants.append("rw")
            for v in variants:
                if v not in args.variants:
                    continue
                for s in args.train_seeds:
                    tag = f"{label}-{v}-ts{s}"
                    jobs.append(dict(ts, label=label, variant=v, train_seed=s, tag=tag,
                                     out=Path(args.out) / ts["rel"] / tag))
    mine = jobs[args.shard::args.num_shards]
    return jobs, mine, [j for j in mine if not (j["out"] / "result.json").exists()]


def cmd_run(args):
    sets = sets_of(args)
    if not sets:
        sys.exit("no train sets found: check --data / --eps / --runs / --rounds")
    jobs, mine, todo = jobs_of(args, sets)
    print(f"{len(sets)} train sets, {len(jobs)} trainings; shard {args.shard}/{args.num_shards}: {len(mine)}, "
          f"{len(todo)} to run", flush=True)
    if args.list:
        for j in todo:
            print(f"  {j['rel']} {j['tag']}")
        return
    if not todo:
        return
    L = Labels(label_files(args), Path(args.data) / "claude_bonus" / "claude_domain.csv")
    test = pd.read_csv(test_ref(args), usecols=["text"])["text"].astype(str).tolist()
    clean_fn = cleaner(not args.no_clean)
    aim = {e: aim_marginals(args, e) for e in args.eps} if any(j["variant"] == "rw" for j in todo) else {}
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    transformers.logging.set_verbosity_error()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    enc_test = encode(tok, clean_fn(test), args.max_len)
    test_lab = {lab: L.get(lab, test) for lab in args.labels_to_train}
    commit = git_commit()
    cache = {}
    for i, j in enumerate(todo):
        t0 = time.time()
        if j["path"] not in cache or cache[j["path"]][0] != j["rel"]:
            texts = load_texts(j)
            cache = {j["path"]: (j["rel"], texts, encode(tok, clean_fn(texts), args.max_len))}
        _, texts, enc = cache[j["path"]]
        label, classes = j["label"], classes_of(j["label"])
        cid = {c: k for k, c in enumerate(classes)}
        ylab = L.get(label, texts)
        keep = np.array([v in cid for v in ylab])
        if keep.sum() == 0:
            print(f"[{i + 1}/{len(todo)}] {j['rel']} {j['tag']}: no labelled train text, skipped", flush=True)
            continue
        y = [cid[v] for v in ylab[keep]]
        ids = [e for e, k in zip(enc, keep) if k]
        tl = test_lab[label]
        tkeep = np.array([v in cid for v in tl])
        yt = np.array([cid[v] for v in tl[tkeep]])
        weights, aim_missing = None, None
        if j["variant"] == "rw":
            eps = j["tree"].split("/")[-1].replace("eps", "")
            weights, aim_missing = class_weights(ylab[keep], classes, aim[eps][label])
        set_seed(j["train_seed"])
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(classes)).to(device)
        print(f"[{i + 1}/{len(todo)}] {j['rel']} {j['tag']}: {len(y)} texts ({int((~keep).sum())} without label), "
              f"{len(set(y))} of {len(classes)} classes", flush=True)
        tr = train(model, ids, y, tok.pad_token_id, weights=weights, epochs=args.epochs, batch=args.batch, lr=args.lr,
                   wd=args.wd, warmup=args.warmup, seed=j["train_seed"], device=device,
                   log=lambda s: print(s, flush=True))
        pred = predict(model, [e for e, k in zip(enc_test, tkeep) if k], tok.pad_token_id, device)
        sc = scores(yt, pred, classes)
        train_counts = pd.Series(ylab[keep]).value_counts()
        res = dict({k: j[k] for k in ("kind", "tree", "arm", "run", "lam", "seed", "round", "is_last", "rel")},
                   label=label, variant=j["variant"], train_seed=j["train_seed"], n_texts=len(texts),
                   n_train=len(y), n_no_label=int((~keep).sum()), n_test=int(tkeep.sum()),
                   n_test_no_label=int((~tkeep).sum()), train_class_counts={k: int(v) for k, v in train_counts.items()},
                   test_classes_not_in_train=sorted(set(classes[c] for c in yt) - set(train_counts.index)),
                   jsd_train_test=jsd(list(ylab), list(tl)), aim_mass_missing=aim_missing,
                   weight_min=None if weights is None else float(weights.min()),
                   weight_max=None if weights is None else float(weights.max()),
                   pred_dist={classes[k]: float(c) / len(pred) for k, c in zip(*np.unique(pred, return_counts=True))},
                   **sc, **tr, classes=classes, model=args.model, epochs=args.epochs, batch=args.batch, lr=args.lr,
                   wd=args.wd, warmup=args.warmup, max_len=args.max_len, clean=not args.no_clean,
                   test_csv=str(test_ref(args)), device=device, commit=commit,
                   torch=torch.__version__, transformers=transformers.__version__)
        pt = pd.DataFrame({"idx": np.flatnonzero(tkeep), "label": [classes[c] for c in yt],
                           "pred": [classes[c] for c in pred]})
        j["out"].mkdir(parents=True, exist_ok=True)
        write_atomic(j["out"] / "per_text.csv", pt.to_csv(index=False))
        write_atomic(j["out"] / "result.json", json.dumps(res, indent=2))        # written last: the job is done
        print(f"    macro-F1 {sc['macro_f1']:.4f}  acc {sc['accuracy']:.4f}  bal {sc['bal_acc']:.4f}  "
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


def cmd_summary(args):
    out = Path(args.out)
    rows = [json.loads(f.read_text()) for f in sorted(out.rglob("result.json"))]
    if not rows:
        sys.exit(f"no results under {out}")
    df = pd.DataFrame(rows)
    df["eps"] = [("" if k == "csv" else t.split("/")[-1]) for k, t in zip(df["kind"], df["tree"])]
    df["rnd"] = [("real" if k == "csv" else "last" if last else str(int(r)))
                 for k, last, r in zip(df["kind"], df["is_last"].astype(bool), df["round"])]
    df["arm_v"] = [a if v == "plain" else f"{a}+rw" for a, v in zip(df["arm"], df["variant"])]
    keep = ["label", "eps", "arm", "variant", "arm_v", "run", "seed", "round", "rnd", "train_seed", "n_train",
            "n_test", "macro_f1", "accuracy", "bal_acc", "jsd_train_test", "aim_mass_missing"]
    write_atomic(out / "runs.csv", df[keep].to_csv(index=False))
    met = ["macro_f1", "accuracy", "bal_acc", "jsd_train_test"]
    g = df.groupby(["label", "eps", "arm_v", "seed", "rnd"])[met].mean().reset_index()     # training seeds pooled
    S = g.groupby(["label", "eps", "arm_v", "rnd"])[met].agg(["mean", "std", "count"])
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S = S.reset_index()
    write_atomic(out / "settings.csv", S.to_csv(index=False))
    pe = g[g["rnd"] != "real"]
    # paired differences at the same eps, PE seed and round
    pairs = [("maple-ft", BASE), (f"{BASE}+rw", BASE), ("maple-ft", f"{BASE}+rw"), ("maple-ft+rw", f"{BASE}+rw")]
    prs = []
    for (label, eps), d in pe.groupby(["label", "eps"]):
        for a, b in pairs:
            A = d[d["arm_v"] == a].set_index(["seed", "rnd"])
            B = d[d["arm_v"] == b].set_index(["seed", "rnd"])
            common = A.index.intersection(B.index)
            for rnd in sorted({r for _, r in common}):
                idx = [c for c in common if c[1] == rnd]
                for mtr in ("macro_f1", "accuracy", "bal_acc"):
                    m, h, n = t_ci(A.loc[idx, mtr].to_numpy() - B.loc[idx, mtr].to_numpy())
                    prs.append(dict(label=label, eps=eps, arm=a, vs=b, round=rnd, metric=mtr, diff=m, ci95=h, n=n))
    P = pd.DataFrame(prs)
    write_atomic(out / "paired.csv", P.to_csv(index=False))
    # drift vs downstream: per arm, PE seed and label, change from round 0 to the last round
    drows = []
    for (label, eps, arm), d in pe[pe["arm_v"].isin([BASE, "maple-ft"])].groupby(["label", "eps", "arm_v"]):
        a = d.set_index(["seed", "rnd"])
        seeds = sorted({s for s, r in a.index if r == "0"} & {s for s, r in a.index if r == "last"})
        if len(seeds) < 2:
            continue
        dj = [a.loc[(s, "last"), "jsd_train_test"] - a.loc[(s, "0"), "jsd_train_test"] for s in seeds]
        df1 = [a.loc[(s, "last"), "macro_f1"] - a.loc[(s, "0"), "macro_f1"] for s in seeds]
        mj, hj, n = t_ci(dj)
        mf, hf, _ = t_ci(df1)
        drows.append(dict(label=label, eps=eps, arm=arm, n=n, drift=mj, drift_ci95=hj, d_macro_f1=mf,
                          d_macro_f1_ci95=hf, schema=label != DOMAIN))
    D = pd.DataFrame(drows)
    write_atomic(out / "drift.csv", D.to_csv(index=False))
    corr = {}
    if len(D):
        from scipy import stats
        for (eps, arm), d in D.groupby(["eps", "arm"]):
            if len(d) >= 3:
                corr[(eps, arm)] = (stats.spearmanr(d["drift"], d["d_macro_f1"])[0],
                                    stats.pearsonr(d["drift"], d["d_macro_f1"])[0], len(d))
    write_report(out, df, S, P, D, corr)
    plot_drift(out, D)
    print(f"{len(df)} trainings -> {out / 'TSTR.md'}")


def write_report(out, df, S, P, D, corr):
    f = lambda m, s: "–" if pd.isna(m) else (f"{m:.4f}" if pd.isna(s) else f"{m:.4f} ± {s:.4f}")   # noqa: E731
    lines = ["# TSTR on bioRxiv: one SciBERT classifier per attribute, trained on synthetic, tested on real", "",
             f"{len(df)} trainings. macro-F1 over the classes present in the real test set (Claude labels on both "
             "sides; research domain: ACTG-ARL's prompt). JSD = Jensen-Shannon distance of the train set's labels "
             "to the test set's (the attribute's drift). maple = t5 vote, maple-ft = ft vote, +rw = weighted to "
             "the AIM marginal. Mean ± sd over PE seeds (or real samples).", "", "## Levels", "",
             "| label | eps | arm | round | n | macro-F1 | accuracy | JSD train–test |", "|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples(index=False):
        lines.append(f"| {r.label} | {r.eps or '–'} | {r.arm_v} | {r.rnd} | {int(r.macro_f1_count)} | "
                     f"{f(r.macro_f1_mean, r.macro_f1_std)} | {f(r.accuracy_mean, r.accuracy_std)} | "
                     f"{f(r.jsd_train_test_mean, r.jsd_train_test_std)} |")
    if len(D):
        lines += ["", "## Drift vs downstream (round 0 → last, paired by PE seed, 95 % t-interval)", "",
                  "| label | eps | arm | n | Δ JSD (drift) | Δ macro-F1 |", "|---|---|---|---|---|---|"]
        for r in D.itertuples(index=False):
            lines.append(f"| {r.label} | {r.eps} | {r.arm} | {r.n} | {f(r.drift, r.drift_ci95)} | "
                         f"{f(r.d_macro_f1, r.d_macro_f1_ci95)} |")
        if corr:
            lines += ["", "Across labels: " + "; ".join(f"{arm} eps {eps}: Spearman {s:+.2f}, Pearson {p:+.2f} "
                                                        f"(n = {n})" for (eps, arm), (s, p, n) in corr.items())]
    if len(P):
        q = P[P["metric"] == "macro_f1"]
        lines += ["", "## Paired differences, macro-F1 (same PE seed), 95 % t-interval", "",
                  "| label | eps | arm − vs | round | n | diff |", "|---|---|---|---|---|---|"]
        for r in q.itertuples(index=False):
            lines.append(f"| {r.label} | {r.eps} | {r.arm} − {r.vs} | {r.round} | {r.n} | "
                         f"{'–' if pd.isna(r.diff) else f'{r.diff:+.4f}'}{'' if pd.isna(r.ci95) else f' ± {r.ci95:.4f}'} |")
    lines += ["", "Predictions written before the run (claude/downstream-bonus-tasks-2026-12-31.md): t5 points slope "
              "downward (more drift, more downstream loss); ft near 0 or above; disease_mention ft ≈ t5; reweighting "
              "closes part of t5's gap, with a remaining gap > 0 where drift is large."]
    write_atomic(out / "TSTR.md", "\n".join(lines) + "\n")


def plot_drift(out, D):
    if not len(D):
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for eps, d in D.groupby("eps"):
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        for arm, e in d.groupby("arm"):
            ax.errorbar(e["drift"], e["d_macro_f1"], xerr=e["drift_ci95"].fillna(0), yerr=e["d_macro_f1_ci95"].fillna(0),
                        fmt="o", capsize=2, label={"maple": "t5 vote", "maple-ft": "ft vote"}.get(arm, arm))
            for r in e.itertuples(index=False):
                ax.annotate(r.label, (r.drift, r.d_macro_f1), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_xlabel("drift: Δ JSD(train labels, test labels), round 0 → last")
        ax.set_ylabel("Δ macro-F1 on real test, round 0 → last")
        ax.set_title(f"bioRxiv {eps}: drift vs downstream (data: drift.csv)", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"drift_vs_downstream_{eps}.png", dpi=150)
        plt.close(fig)


# ---------------- main ----------------
def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("export", "precheck", "run", "summary"):
        s = sub.add_parser(name)
        if name != "export":
            s.add_argument("--out", required=True, help="output root, e.g. $PE_DATA/tstr")
        if name == "summary":
            continue
        s.add_argument("--data", required=True, help="$PE_DATA (bioRxiv), e.g. /work/$USER/PE-metadata")
        s.add_argument("--eps", nargs="+", default=["4.0"])
        s.add_argument("--test_ref", default=None, help="default: <data>/quota_sweep/test_ref_qwen.csv")
        s.add_argument("--labels", nargs="*", default=None,
                       help="Claude label files (map_<a>); default: <data>/claude_full/claude_*.csv + the pilot's + "
                            "<data>/claude_bonus/claude_schema.csv")
        if name == "precheck":
            continue
        s.add_argument("--runs", nargs="+", default=["maple/lam0*", "maple-ft/lam0*"])
        s.add_argument("--rounds", nargs="+", default=["0", "last"], help="the rounds of the Claude relabel")
        s.add_argument("--private_csv", default="MAPLE/biorxiv/biorxiv_train_metadata.csv", help="under --data")
        s.add_argument("--real_n", type=int, default=2000)
        s.add_argument("--real_seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
        if name == "export":
            continue
        s.add_argument("--model", default="allenai/scibert_scivocab_uncased")
        s.add_argument("--labels_to_train", nargs="+", default=LABELS, choices=LABELS)
        s.add_argument("--variants", nargs="+", default=["plain", "rw"], choices=["plain", "rw"])
        s.add_argument("--rw_rounds", choices=["last", "all"], default="last")
        s.add_argument("--train_seeds", nargs="+", type=int, default=[SEED])
        s.add_argument("--epochs", type=int, default=EPOCHS)
        s.add_argument("--batch", type=int, default=BATCH)
        s.add_argument("--lr", type=float, default=LR)
        s.add_argument("--wd", type=float, default=WD)
        s.add_argument("--warmup", type=float, default=WARMUP, help="< 1: share of the steps; >= 1: steps")
        s.add_argument("--max_len", type=int, default=MAX_LEN)
        s.add_argument("--no_clean", action="store_true", help="keep markdown form (default: strip it)")
        s.add_argument("--shard", type=int, default=0)
        s.add_argument("--num_shards", type=int, default=1)
        s.add_argument("--list", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    {"export": cmd_export, "precheck": cmd_precheck, "run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
