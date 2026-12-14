"""ICL autocomplete: does an LLM continue a real test text better when the prompt holds synthetic texts near it?

Inference only, no training. A synthetic set helps here only if it holds texts close to each real text, so the gain
reads how well the set covers the real distribution (diversity), which MAUVE, JSD and NTP read only indirectly.
Design: the advisor's sketch of 2026-11-24 (project doc claude/advisor-notes-2026-11-24.md, item 5).

  query        the first P tokens of a real test text (LLM tokens; --prefix_tokens, default 64)
  target       the rest of the same text, at most C tokens (--cont_tokens, default 1024: the full text for almost
               every abstract). Test texts with fewer than --min_cont target tokens (or fewer than --min_text_tokens
               tokens in all) are left out; the kept texts depend only on the test set and the LLM's tokenizer, so
               they are the same for every demo set. --min_text_tokens keeps the same texts across prefix lengths.
  demo set     the texts the demos come from: the survivors of a PE round (--pe_root), or random rows of a CSV
               (--csv NAME=PATH: real private texts = the non-private upper bound; the round-0 pool = before any vote).
  demos        taken in order until --demo_budget text tokens are used (default 2048; the last demo is cut), each
               demo cut to --demo_max_tokens (default 512), at most --k demos. When the texts are long enough
               every set gets the same amount of demo text, so a set of longer texts does not win by length
               (the length confound of NTP). The per-demo cap is high enough that most demos are whole texts:
               with a low cap, long texts lose their endings and short ones do not, which favours sets of short
               texts on the late part of the target. A set of short texts gets more demos (recorded).
  modes        retr      the demos nearest to the query prefix by cosine of an encoder that is in no PE component
                         (--retriever gte = Alibaba-NLP/gte-base-en-v1.5, specter2, or tfidf = no encoder). Only
                         the prefix is embedded, never the target. The nearest demo is placed last, next to the query.
               rand      random demos from the same set, a new draw per query (--rand_seeds): in-domain text
                         without relevance.
               meta      the demos whose metadata are nearest to the query's: Hamming distance over the schema
                         attributes (the test CSV's ref_<a> columns, word_count left out; --meta_attrs), ties broken
                         at random (--rand_seeds); the nearest demo last. Labels (--meta_source):
                           qwen       query ref_<a> (Qwen label of the test text), demo eval_<a> (Qwen label of the
                                      survivor): what the texts are. PE runs have them; CSV sets usually not.
                           inherited  query <a> (MAPLE's Gemini label of the test text), demo <a> (a MAPLE set: the
                                      AIM metadata of its generation prompt, what a MAPLE user receives; the real
                                      CSV: MAPLE's Gemini label). Aug-PE sets have none.
                         A set without the labels gets no meta job (listed at the start). The query's labels describe
                         the whole test text, target included, so meta knows more than retr (prefix only): read it as
                         the metadata-conditioned case (the user knows what the text is about) and compare sets
                         within meta, not meta with retr.
               zeroshot  no demos; run once per output root. The baseline of every gain.
  prompt       <bos> [H d_1 SEP H d_2 SEP ... H d_m SEP] H prefix target       H = "<header>\\n", SEP = "\\n\\n"
               Built from token ids, so the prefix and target ids are the same in every condition.
  score        nll = summed negative log-likelihood of the target tokens (nats); n_correct = target tokens that
               are the LLM's top-1 prediction; both also per position of the target token (buckets TGT_EDGES:
               0-31, 32-63, 64-127, 128-255, 256-511, 512+). ICL gain = zeroshot NLL minus NLL on the same tokens.
               Every condition scores the same tokens of the same texts, so length does not bias a comparison;
               it only sets the weights when tokens are pooled into one number. downstream/summarize_icl.py
               therefore reports the gain per position bucket and, as the main number, the mean over target
               positions 0-255 with each position weighted equally (and each text equally within a position).
  coverage     sim_top1 = cosine of the query to its nearest text of the set (whatever the mode); sim_used = mean
               cosine of the demos shown. Retrieval texts are cleaned of markdown form first (mauve_rescore's
               clean_markdown); the demos are shown as the set has them (--clean_demos: cleaned, a robustness row).
               Encoder embeddings are cached in --cache_dir (default $PE_DATA/cache), float16, keyed by the
               encoder and the texts: a set is embedded once for all modes and prefix lengths.
  LLM          a base model outside the generator (Qwen) and the truth annotators (Gemini, Claude), from a local
               folder (downstream/nano5_icl_setup.sh). No chat template. Default Llama-3.1-8B (base). Its knowledge cutoff
               (December 2023) overlaps the first months of the bioRxiv abstracts (April 2023 - August 2024), so it may
               have seen some test texts. That cannot favour one demo set (the gain is paired: same LLM, same texts),
               but a remembered text leaves the demos less to add, which shrinks the gain and adds noise; the pilot
               checks that real demos still help. Meta-Llama-3-8B (cutoff March 2023, the model the bioRxiv data
               were chosen for) is the clean alternative. Prompts must fit the LLM's context (checked before scoring).

Output, one dir per (demo set, mode), resumable (a dir with result.json is skipped):
  <out>/config.json                                  LLM, P, C, min_cont, header, test set; later calls must match
  <out>/zeroshot/{result.json, per_text.csv}
  <out>/<tree>/<run>/round<t>/<tag>/{...}            PE runs (<tree> = quota_sweep/eps4.0, augpe/eps4.0)
  <out>/<name>/n<n>_s<sample seed>/<tag>/{...}       --csv sets
<tag> = retr-<retriever>-b<B>m<M>k<K>, rand-b<B>m<M>k<K>-s<seed> or meta-<source>-b<B>m<M>k<K>-s<seed>
(+ "-clean" with --clean_demos).
per_text.csv, one row per kept test text: idx (row of the test CSV), n_prefix, n_cont, nll, n_correct, n_demos,
demo_tokens, prompt_tokens, sim_top1, sim_used, demo_ids (rows of the demo set, in prompt order), and per target
position bucket b: k_b<b> (target tokens in it), nll_b<b>, c_b<b> (top-1 hits). Where the set has the labels of
--meta_source (any mode): meta_dist_top1 (Hamming distance to the nearest set text), meta_n_exact (set texts with the
query's exact label profile), meta_dist_used (mean distance of the demos shown).

    python downstream/icl_autocomplete.py --pe_root $PE_DATA/quota_sweep/eps4.0 $PE_DATA/augpe/eps4.0 \\
        --runs 'maple/lam0*' 'maple-ft/lam0*' 'seed*' --csv real=$PE_DATA/MAPLE/biorxiv/biorxiv_train_metadata.csv \\
        --test_csv $PE_DATA/quota_sweep/test_ref_qwen.csv --llm /work/$USER/models/Llama-3.1-8B \\
        --out $PE_DATA/icl_ac/Llama-3.1-8B_p64_c1024 [--shard 0 --num_shards 4]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from downstream.ntp import git_commit, train_sets, write_atomic  # noqa: E402

HEADERS = {"biorxiv": "Abstract:", "pmc": "Patient summary:", "openreview": "Review:"}
RETRIEVERS = {"gte": "Alibaba-NLP/gte-base-en-v1.5", "specter2": "allenai/specter2_base", "tfidf": None}
TGT_EDGES = (32, 64, 128, 256, 512)   # buckets of the target token's position (0 = first token after the prefix)
NEAR_DUP = 0.95
META_PREFIX = {"qwen": ("ref_", "eval_"), "inherited": ("", "")}   # (query column prefix, demo column prefix)          # sim_top1 at or above this: a near copy of the query's text may be in the set (counted)
CONFIG_KEYS = ("llm_tag", "prefix_tokens", "cont_tokens", "min_cont", "min_text_tokens", "header", "test_sha",
               "n_kept")


def bucket_names(edges=TGT_EDGES):
    lo = [0, *edges]
    return [f"{a}-{b - 1}" for a, b in zip(lo[:-1], edges)] + [f"{edges[-1]}+"]


def bucket_of(j, edges=TGT_EDGES):
    """Bucket index of target positions j (0-based)."""
    return np.searchsorted(np.asarray(edges), np.asarray(j), side="right")


# ---------------- test texts ----------------
def split_test(tok, texts, P, C, min_cont, min_total=0):
    """Token ids of every test text (no special tokens) cut into prefix (first P) and target (the next C at most).
    -> (kept row indices, prefixes, targets, n_dropped): a text is kept if it has P prefix tokens, at least
    min_cont target tokens and at least min_total tokens in all."""
    ids = tok([str(t) for t in texts], add_special_tokens=False)["input_ids"]
    keep, pre, cont = [], [], []
    for i, x in enumerate(ids):
        if len(x) >= max(P + min_cont, min_total):
            keep.append(i)
            pre.append(list(x[:P]))
            cont.append(list(x[P:P + C]))
    return keep, pre, cont, len(texts) - len(keep)


# ---------------- demos and prompts ----------------
def fill_budget(order, lengths, budget, k):
    """Demos in the given order (best first) until `budget` tokens are used or k demos are taken; the last one is
    cut to what is left. lengths: tokens of each candidate (already capped per demo). -> [(index, tokens)]."""
    out, left = [], int(budget)
    for i in order:
        if left <= 0 or len(out) >= k:
            break
        n = min(int(lengths[i]), left)
        if n <= 0:
            continue
        out.append((int(i), n))
        left -= n
    return out


def build_prompt(bos, head, sep, demos, prefix, target):
    """Token ids of one prompt: [bos] (head + demo + sep) for each demo, then head + prefix + target. The target is
    always the last len(target) ids."""
    ids = [bos] if bos is not None else []
    for d in demos:
        ids += head + list(d) + sep
    return ids + head + list(prefix) + list(target)


def rand_order(n, seed, query):
    """A random order of the n set texts, fixed by (seed, query row)."""
    return np.random.default_rng([int(seed), int(query)]).permutation(n)


# ---------------- metadata distance ----------------
def meta_attrs(test_cols, set_cols, source, attrs=None):
    """Attributes of the Hamming distance: the schema attributes (the test CSV's ref_<a> columns, word_count left
    out; or attrs) that the test CSV and the set both have under the source's column prefixes."""
    qp, dp = META_PREFIX[source]
    schema = attrs or [c[4:] for c in test_cols if c.startswith("ref_") and c != "ref_word_count"]
    return [a for a in schema if qp + a in test_cols and dp + a in set_cols]


def _labels(col):
    """Labels as stripped strings; missing ('', 'nan', NaN) -> None."""
    out = []
    for x in col:
        v = None if pd.isna(x) else str(x).strip()
        out.append(None if v in ("", "nan", "None") else v)
    return out


def hamming(qdf, ddf, attrs, qp, dp):
    """queries x set texts: number of attributes whose labels differ. A query attribute with no label is left out
    for that query; a set text with no label counts as a mismatch."""
    D = np.zeros((len(qdf), len(ddf)), np.int16)
    for a in attrs:
        ql, dl = _labels(qdf[qp + a]), _labels(ddf[dp + a])
        code = {v: i for i, v in enumerate(sorted({v for v in ql + dl if v is not None}))}
        qc = np.array([code[v] if v is not None else -1 for v in ql])
        dc = np.array([code[v] if v is not None else -2 for v in dl])
        D += ((qc[:, None] != dc[None, :]) & (qc[:, None] >= 0)).astype(np.int16)
    return D


def meta_order(dist_row, seed, query):
    """Set texts by Hamming distance, ties in a random order fixed by (seed, query row)."""
    key = np.empty(len(dist_row), np.int64)
    key[rand_order(len(dist_row), seed, query)] = np.arange(len(dist_row))
    return np.lexsort((key, dist_row))


def load_set(ts):
    """The rows of a demo set, filtered and sampled exactly as ntp.load_texts (so demo_ids index the same texts)."""
    df = pd.read_csv(ts["path"])
    df = df[df["text"].notna()].copy()
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    if ts["kind"] == "csv" and len(df) > ts["n"]:
        keep = np.sort(np.random.RandomState(ts["seed"]).permutation(len(df))[:ts["n"]])
        df = df.iloc[keep].reset_index(drop=True)
    return df


# ---------------- scoring ----------------
def score(model, seqs, n_target, pad_id, device="cpu", batch_tokens=16384, edges=TGT_EDGES):
    """Summed NLL (nats) and top-1 hits of the last n_target[i] tokens of every sequence, in all and per bucket of
    the target position (edges). -> nll (n), hit (n), nll_b (n x buckets), hit_b (n x buckets). Left padding, so
    every target sits at the end of its row and only the last max(n_target) + 1 positions need logits; position
    ids count real tokens only, so padding changes nothing (tests/test_icl_autocomplete.py)."""
    import torch
    n, nb = len(seqs), len(edges) + 1
    nll, hit = np.zeros(n, np.float64), np.zeros(n, np.int64)
    nll_b, hit_b = np.zeros((n, nb), np.float64), np.zeros((n, nb), np.int64)
    order = sorted(range(n), key=lambda i: -len(seqs[i]))
    s = 0
    with torch.no_grad():
        while s < n:
            b = max(1, int(batch_tokens) // len(seqs[order[s]]))
            idx = order[s:s + b]
            s += b
            L = max(len(seqs[i]) for i in idx)
            x = torch.full((len(idx), L), int(pad_id), dtype=torch.long)
            m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, L - len(seqs[i]):] = torch.tensor(seqs[i], dtype=torch.long)
                m[r, L - len(seqs[i]):] = 1
            pos = (m.cumsum(1) - 1).clamp(min=0)
            x, m, pos = x.to(device), m.to(device), pos.to(device)
            K = max(n_target[i] for i in idx) + 1
            try:
                logits = model(input_ids=x, attention_mask=m, position_ids=pos, use_cache=False,
                               logits_to_keep=K).logits
            except TypeError:                  # a model class without logits_to_keep
                logits = model(input_ids=x, attention_mask=m, position_ids=pos, use_cache=False).logits
            logits = logits[:, -K:]            # column q = position L - K + q, predicts the token at L - K + q + 1
            for r, i in enumerate(idx):
                c = n_target[i]
                lg = logits[r, K - 1 - c:K - 1].float()
                tgt = x[r, L - c:]
                lp = -torch.log_softmax(lg, -1).gather(1, tgt[:, None])[:, 0].double().cpu().numpy()
                ok = (lg.argmax(-1) == tgt).cpu().numpy()
                b = bucket_of(np.arange(c), edges)
                nll[i], hit[i] = float(lp.sum()), int(ok.sum())
                nll_b[i] = np.bincount(b, weights=lp, minlength=nb)
                hit_b[i] = np.bincount(b, weights=ok, minlength=nb).astype(np.int64)
    return nll, hit, nll_b, hit_b


# ---------------- retrieval ----------------
_WORD = re.compile(r"[a-z][a-z0-9\-]+")


class Retriever:
    """embed(texts) -> L2-normalised rows. 'tfidf': sublinear tf x smoothed idf, vocabulary and idf fitted on the
    query texts only (the same for every demo set). Others: quota_sweep.mauve_rescore.Featurizer (gte: [CLS] state,
    2,048 tokens; specter2: [CLS], 512)."""

    def __init__(self, name, model=None, fit_texts=None, device=None, batch=32):
        self.name = name
        if name == "tfidf":
            docs = [_WORD.findall(str(t).lower()) for t in fit_texts]
            df = Counter(w for d in docs for w in set(d))
            self.vocab = {w: j for j, w in enumerate(sorted(df))}
            self.idf = np.array([np.log((1 + len(docs)) / (1 + df[w])) + 1 for w in sorted(df)], np.float32)
            self.model = "tfidf"
        else:
            from quota_sweep.mauve_rescore import Featurizer
            self.model = model or RETRIEVERS[name]
            self.feat = Featurizer(self.model, batch=batch, device=device)

    def embed(self, texts, cache_dir=None):
        """Encoder embeddings are rounded to float16 (cached that way), the same on a cache hit and a miss."""
        from quota_sweep.mauve_rescore import clean_markdown
        texts = [clean_markdown(t) for t in texts]
        path = None
        if cache_dir and self.name != "tfidf":
            extra = getattr(self.feat, "key_extra", "")
            key = hashlib.sha1(("\n".join(texts) + "|" + self.model + extra + "|icl").encode()).hexdigest()[:16]
            path = Path(cache_dir) / f"iclretr_{Path(self.model.rstrip('/')).name}_{key}.npy"
            if path.exists():
                return np.load(path).astype(np.float32)
        if self.name == "tfidf":
            X = np.zeros((len(texts), max(len(self.vocab), 1)), np.float32)
            for i, t in enumerate(texts):
                for w, c in Counter(w for w in _WORD.findall(t.lower()) if w in self.vocab).items():
                    X[i, self.vocab[w]] = 1 + np.log(c)
            if len(self.vocab):
                X *= self.idf
        else:
            X = np.asarray(self.feat(texts), np.float32)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        if self.name != "tfidf":
            X = X.astype(np.float16)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + f".tmp{os.getpid()}")
                with open(tmp, "wb") as f:
                    np.save(f, X)
                os.replace(tmp, path)
        return X.astype(np.float32)


# ---------------- jobs ----------------
def tag_of(args, mode, seed=None):
    b = f"b{args.demo_budget}m{args.demo_max_tokens}k{args.k}"
    clean = "-clean" if args.clean_demos else ""
    if mode == "retr":
        return f"retr-{args.retriever}-{b}{clean}", f"retr-{args.retriever}-{b}{clean}"
    if mode == "meta":
        return f"meta-{args.meta_source}-{b}{clean}", f"meta-{args.meta_source}-{b}{clean}-s{seed}"
    return f"rand-{b}{clean}", f"rand-{b}{clean}-s{seed}"           # (variant, dir name): random seeds are averaged


def make_jobs(args, sets, test_cols=()):
    """All jobs of the call. Mode meta only for sets that have the labels of --meta_source (read from the CSV
    headers, so every shard builds the same list)."""
    out = Path(args.out)
    jobs = [dict(kind="zeroshot", tree="zeroshot", arm="zeroshot", run="zeroshot", lam=None, seed=0, round=None,
                 is_last=False, path=None, rel="zeroshot", mode="zeroshot", variant="zeroshot", rand_seed=None,
                 out=out / "zeroshot")]
    for mode in args.modes:
        use = sets
        if mode == "meta":
            use, skipped = [], []
            for ts in sets:
                cols = list(pd.read_csv(ts["path"], nrows=0).columns)
                (use if meta_attrs(test_cols, cols, args.meta_source, args.meta_attrs) else skipped).append(ts["rel"])
            use = [ts for ts in sets if ts["rel"] in use]
            if skipped:
                print(f"meta ({args.meta_source} labels): {len(skipped)} demo sets have none, no meta job: "
                      f"{', '.join(skipped)}", flush=True)
            if not use:
                sys.exit(f"mode meta: no demo set has {args.meta_source} labels matching the test CSV")
        for s in (args.rand_seeds if mode in ("rand", "meta") else [None]):
            variant, name = tag_of(args, mode, s)
            jobs += [dict(ts, mode=mode, variant=variant, rand_seed=s, out=out / ts["rel"] / name) for ts in use]
    return jobs


def check_config(out, cfg):
    """<out>/config.json: written by the first call; a later call with other settings would mix numbers."""
    f = Path(out) / "config.json"
    if f.exists():
        old = json.loads(f.read_text())
        diff = {k: (old.get(k), cfg[k]) for k in CONFIG_KEYS if old.get(k) != cfg[k]}
        if diff:
            sys.exit(f"{f} was written with other settings {diff}: use another --out")
    else:
        write_atomic(f, json.dumps(cfg, indent=2))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pe_root", nargs="*", help="run trees, e.g. $PE_DATA/quota_sweep/eps4.0 $PE_DATA/augpe/eps4.0")
    p.add_argument("--runs", nargs="+", default=["*"], help="globs of run dirs under a --pe_root, e.g. 'maple*/lam0*'")
    p.add_argument("--rounds", nargs="+", default=["last"], help="'last', 'all' or round numbers")
    p.add_argument("--allow_unfinished", action="store_true", help="'last' also for runs without a DONE file")
    p.add_argument("--csv", nargs="*", help="NAME=PATH: demo set of --n random rows of a CSV with a text column")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--sample_seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--test_csv", required=True, help="real test texts, e.g. $PE_DATA/quota_sweep/test_ref_qwen.csv")
    p.add_argument("--max_test", type=int, default=0, help="only the first N test rows (pilot); 0 = all")
    p.add_argument("--out", required=True, help="output root; one root per (LLM, P, C, test set)")
    p.add_argument("--llm", default="meta-llama/Llama-3.1-8B", help="base LM: local folder or hub name")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--dataset", default=os.environ.get("PE_DATASET", "biorxiv"), choices=sorted(HEADERS))
    p.add_argument("--header", default=None, help="text before every demo and the query (default: by --dataset)")
    p.add_argument("--prefix_tokens", type=int, default=64)
    p.add_argument("--cont_tokens", type=int, default=1024, help="target = the rest of the text, at most this")
    p.add_argument("--min_cont", type=int, default=32)
    p.add_argument("--min_text_tokens", type=int, default=0,
                   help="keep test texts with at least this many tokens (the same texts for several prefix lengths)")
    p.add_argument("--modes", nargs="+", default=["retr", "rand"], choices=["retr", "rand", "meta"])
    p.add_argument("--meta_source", default="qwen", choices=sorted(META_PREFIX),
                   help="labels of mode meta (and of the meta_* columns of every mode)")
    p.add_argument("--meta_attrs", nargs="+", default=None,
                   help="attributes of the Hamming distance (default: the test CSV's ref_<a>, without word_count)")
    p.add_argument("--retriever", default="gte", choices=sorted(RETRIEVERS))
    p.add_argument("--retriever_model", default=None, help="local folder or hub name of the retriever's encoder")
    p.add_argument("--demo_budget", type=int, default=2048, help="demo text tokens per prompt")
    p.add_argument("--demo_max_tokens", type=int, default=512, help="tokens per demo")
    p.add_argument("--k", type=int, default=16, help="at most this many demos")
    p.add_argument("--rand_seeds", nargs="+", type=int, default=[0])
    p.add_argument("--clean_demos", action="store_true", help="show demos without markdown form (robustness row)")
    p.add_argument("--batch_tokens", type=int, default=16384, help="padded tokens per forward pass")
    p.add_argument("--cache_dir", default=(str(Path(os.environ["PE_DATA"]) / "cache") if os.environ.get("PE_DATA")
                                           else None), help="encoder embeddings of the demo sets (default $PE_DATA/cache)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args(argv)
    if min(args.prefix_tokens, args.cont_tokens, args.min_cont, args.demo_budget, args.demo_max_tokens, args.k) < 1:
        p.error("token counts and --k must be at least 1")
    if args.min_cont > args.cont_tokens:
        p.error("--min_cont is larger than --cont_tokens")
    return args


# ---------------- main ----------------
def main(argv=None):
    args = parse(argv)
    sets = train_sets(args)
    if not sets:                         # a job that scores nothing must not look like a success
        sys.exit("no demo sets found: check --pe_root / --runs / --rounds / --csv")
    test_cols = list(pd.read_csv(args.test_csv, nrows=0).columns)
    jobs = make_jobs(args, sets, test_cols)
    mine = jobs[args.shard::args.num_shards]
    todo = [j for j in mine if not (j["out"] / "result.json").exists()]
    print(f"{len(sets)} demo sets, {len(jobs)} jobs (zeroshot + modes {args.modes}); shard {args.shard}/"
          f"{args.num_shards}: {len(mine)} jobs, {len(todo)} to run", flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.llm)
    header = args.header if args.header is not None else HEADERS[args.dataset]
    test = pd.read_csv(args.test_csv)
    if args.max_test:
        test = test.iloc[:args.max_test]
    test_texts = test["text"].astype(str).tolist()
    keep, prefixes, targets, dropped = split_test(tok, test_texts, args.prefix_tokens, args.cont_tokens, args.min_cont,
                                                  args.min_text_tokens)
    if not keep:
        sys.exit("no test text has enough tokens for the prefix and the target")
    test_sha = hashlib.sha1("\n".join(test_texts).encode()).hexdigest()[:16]
    llm_tag = Path(args.llm.rstrip("/")).name
    cfg = dict(llm=args.llm, llm_tag=llm_tag, prefix_tokens=args.prefix_tokens, cont_tokens=args.cont_tokens,
               min_cont=args.min_cont, min_text_tokens=args.min_text_tokens, header=header, test_csv=str(args.test_csv),
               test_sha=test_sha, n_test=len(test_texts), n_kept=len(keep), dataset=args.dataset,
               max_test=args.max_test, target_buckets=bucket_names())
    check_config(args.out, cfg)
    print(f"test: {len(keep)} of {len(test_texts)} texts kept ({dropped} with fewer than "
          f"max({args.prefix_tokens} + {args.min_cont}, {args.min_text_tokens}) tokens); target tokens per text: "
          f"median {int(np.median([len(t) for t in targets]))}, max {max(len(t) for t in targets)}", flush=True)
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.llm, torch_dtype=getattr(torch, args.dtype)).to(device).eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    bos = tok.bos_token_id
    head = tok(header + "\n", add_special_tokens=False)["input_ids"]
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    queries = tok.batch_decode(prefixes)            # the retrieval query: the prefix only, never the target
    retr, Q = None, None
    if any(j["mode"] != "zeroshot" for j in todo):
        retr = Retriever(args.retriever, args.retriever_model, fit_texts=queries, device=device)
        Q = retr.embed(queries, args.cache_dir)
    import transformers
    common = dict(llm=args.llm, dtype=args.dtype, header=header, prefix_tokens=args.prefix_tokens,
                  cont_tokens=args.cont_tokens, min_cont=args.min_cont, min_text_tokens=args.min_text_tokens,
                  target_buckets=bucket_names(), test_csv=str(args.test_csv),
                  test_sha=test_sha, n_test=len(test_texts), device=device, commit=git_commit(),
                  torch=torch.__version__, transformers=transformers.__version__)
    n_tgt = [len(t) for t in targets]
    k_b = np.stack([np.bincount(bucket_of(np.arange(c)), minlength=len(TGT_EDGES) + 1) for c in n_tgt])

    for ji, j in enumerate(todo):
        t0 = time.time()
        info = dict(n_set_texts=0)
        nan = np.full(len(keep), np.nan)
        mdist_top1, mdist_used, m_exact, attrs = nan.copy(), nan.copy(), nan.copy(), []
        if j["mode"] == "zeroshot":
            demos = [[] for _ in keep]
            sim_top1 = sim_used = nan
        else:
            sdf = load_set(j)
            texts = sdf["text"].tolist()
            if not texts:
                sys.exit(f"{j['rel']}: the demo set has no text")
            attrs = meta_attrs(test.columns, sdf.columns, args.meta_source, args.meta_attrs)
            M = None
            if attrs:
                qp, dp = META_PREFIX[args.meta_source]
                M = hamming(test.iloc[keep].reset_index(drop=True), sdf, attrs, qp, dp)
                mdist_top1, m_exact = M.min(1).astype(float), (M == 0).sum(1).astype(float)
            from quota_sweep.mauve_rescore import clean_markdown
            shown = [clean_markdown(t) for t in texts] if args.clean_demos else texts
            full = tok(shown, add_special_tokens=False)["input_ids"]
            ids = [x[:args.demo_max_tokens] for x in full]
            lengths = np.array([len(x) for x in ids])
            S = Q @ retr.embed(texts, args.cache_dir).T              # queries x set texts
            sim_top1 = S.max(1)
            demos, sim_used = [], np.full(len(keep), np.nan)
            top = min(len(texts), 4 * args.k)
            for q in range(len(keep)):
                if j["mode"] == "retr":
                    cand = np.argpartition(-S[q], top - 1)[:top] if top < len(texts) else np.arange(len(texts))
                    order = cand[np.argsort(-S[q, cand], kind="stable")]
                elif j["mode"] == "meta":
                    order = meta_order(M[q], j["rand_seed"], keep[q])
                else:
                    order = rand_order(len(texts), j["rand_seed"], keep[q])
                picked = fill_budget(order, lengths, args.demo_budget, args.k)
                if j["mode"] in ("retr", "meta"):
                    picked = picked[::-1]                             # the nearest demo last, next to the query
                demos.append([(i, ids[i][:n]) for i, n in picked])
                sim_used[q] = float(np.mean([S[q, i] for i, _ in picked])) if picked else np.nan
                if M is not None and picked:
                    mdist_used[q] = float(np.mean([M[q, i] for i, _ in picked]))
            info = dict(n_set_texts=len(texts), set_words_mean=round(float(np.mean([len(t.split()) for t in texts])), 1),
                        set_tokens_mean=round(float(np.mean([len(x) for x in full])), 1),
                        set_share_below_demo_max=round(float(np.mean([len(x) < args.demo_max_tokens for x in full])), 4))
        seqs = [build_prompt(bos, head, sep, [d for _, d in demos[q]], prefixes[q], targets[q]) for q in range(len(keep))]
        limit = getattr(model.config, "max_position_embeddings", None) or getattr(
            getattr(model.config, "text_config", None), "max_position_embeddings", None)
        if limit and max(len(x) for x in seqs) > limit:
            sys.exit(f"{j['rel']}: a prompt has {max(len(x) for x in seqs)} tokens, more than the LLM's context of "
                     f"{limit}: lower --demo_budget or --cont_tokens")
        nll, hit, nll_b, hit_b = score(model, seqs, n_tgt, pad_id, device, args.batch_tokens)
        pt = pd.DataFrame({"idx": keep, "n_prefix": [len(x) for x in prefixes], "n_cont": n_tgt, "nll": nll,
                           "n_correct": hit, "n_demos": [len(d) for d in demos],
                           "demo_tokens": [sum(len(x) for _, x in d) for d in demos],
                           "prompt_tokens": [len(s) for s in seqs], "sim_top1": sim_top1, "sim_used": sim_used,
                           "demo_ids": [";".join(str(i) for i, _ in d) for d in demos],
                           "meta_dist_top1": mdist_top1, "meta_n_exact": m_exact, "meta_dist_used": mdist_used})
        for b in range(len(TGT_EDGES) + 1):
            pt[f"k_b{b}"], pt[f"nll_b{b}"], pt[f"c_b{b}"] = k_b[:, b], nll_b[:, b], hit_b[:, b]
        tokens = int(pt.n_cont.sum())
        res = dict(demo_set=j["rel"], kind=j["kind"], tree=j["tree"], arm=j["arm"], run=j["run"], lam=j["lam"],
                   seed=j["seed"], round=j["round"], is_last=j["is_last"], mode=j["mode"], variant=j["variant"],
                   rand_seed=j["rand_seed"], source=j["path"],
                   retriever=None if j["mode"] == "zeroshot" else retr.model,
                   demo_budget=args.demo_budget, demo_max_tokens=args.demo_max_tokens, k=args.k,
                   clean_demos=args.clean_demos, **info,
                   nll_per_token=float(pt.nll.sum() / tokens), acc=float(pt.n_correct.sum() / tokens),
                   n_test_texts=len(pt), n_target_tokens=tokens,
                   demos_mean=float(pt.n_demos.mean()), demo_tokens_mean=float(pt.demo_tokens.mean()),
                   share_full_budget=float((pt.demo_tokens >= args.demo_budget).mean()),
                   prompt_tokens_mean=float(pt.prompt_tokens.mean()),
                   sim_top1_mean=float(np.nanmean(sim_top1)) if j["mode"] != "zeroshot" else None,
                   sim_used_mean=float(np.nanmean(sim_used)) if j["mode"] != "zeroshot" else None,
                   n_near_dup=int((sim_top1 >= NEAR_DUP).sum()) if j["mode"] != "zeroshot" else None,
                   meta_source=args.meta_source if attrs else None, meta_attrs=attrs or None,
                   meta_dist_top1_mean=float(np.nanmean(mdist_top1)) if attrs else None,
                   meta_share_exact=float((m_exact > 0).mean()) if attrs else None,
                   meta_dist_used_mean=float(np.nanmean(mdist_used)) if attrs else None,
                   seconds=round(time.time() - t0, 1), **common)
        j["out"].mkdir(parents=True, exist_ok=True)
        write_atomic(j["out"] / "per_text.csv", pt.to_csv(index=False))
        write_atomic(j["out"] / "result.json", json.dumps(res, indent=2))         # written last: marks the job done
        print(f"[{ji + 1}/{len(todo)}] {j['rel']} {j['out'].name}: nll/token {res['nll_per_token']:.4f}  "
              f"acc {res['acc']:.4f}  demos {res['demos_mean']:.1f} ({res['demo_tokens_mean']:.0f} tokens)  "
              f"({res['seconds']:.0f}s)", flush=True)
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
