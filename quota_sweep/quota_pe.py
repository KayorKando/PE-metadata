"""Quota sweep (Experiment 2): MAPLE PE with the blind-attribute quota, for one lambda.

Round 0 reuses the pre-vote pool from gen_round0.py (same for every lambda, so runs
differ only in selection). Then for t = 0..T:
  vote (MAPLE: every private point votes for its nearest candidate under phi, + N(0, sigma^2))
  -> quota selection on the blind attributes B (quota_sweep/quota.py), lambda_t from the schedule
  -> evaluate the K survivors (JSD per attribute vs the test set, MAUVE vs the test set)
  -> VARIATION_API x L on the survivors (MAPLE's prompt) -> next candidates.
Labels used *inside* the loop come from --loop_annotator; evaluation always uses
--eval_annotator (default qwen = ground truth for now). word_count is always measured.

Vote embedding: --vote_emb t5 (default, MAPLE's sentence-t5), ft (the fine-tuned BiomedBERT
from vote_embedding/train_embedder.py, --vote_emb_path) or st (phi-swap: any sentence-transformers model, off the
shelf, --vote_emb_name / --vote_emb_maxlen, embeddings L2-normalised as sentence-t5's are; a plain HF encoder such
as BiomedBERT gets sentence-transformers' mean pooling). The vote uses it for both the private
points and the candidates. MAUVE always stays on sentence-t5: with ft / st, t5 features are computed
for the K survivors only; with t5 the old code path (Xs = Xc[sel]) is unchanged.

OpenReview (PE_DATASET=openreview): the vote is class-conditional as in MAPLE's openreview/MAPLE/MAPLE.py: private
reviews vote only for candidates of their own PE.LABEL_ID (area x recommendation), and K_g survivors are kept per
label id (pe_data.num_sample_per_id, from the private label counts). The quota runs inside each label id, with the
AIM marginals of that id as its target. Blind attributes come from --blind_json (blindness/pick_blind.py on the
round-0 pool). area and recommendation are reported as jsd_label_mean and left out of jsd_other_mean.

One GPU per run: vLLM (generation + Qwen annotation share one engine) and sentence-t5. A larger generator
(--model_id, generator/README.md) runs its engine on --tp GPUs; then the in-loop eval labels come from that model too,
so its in-loop JSD is not comparable with Qwen2.5-7B runs (word_count and MAUVE are): evaluate with Claude labels.
Resumable: finished rounds are reloaded and the run continues after the last one.

Example:
    CUDA_VISIBLE_DEVICES=1 python quota_sweep/quota_pe.py --maple_dir $PE_DATA/MAPLE \
        --pool_csv $PE_DATA/round0/eps4.0/pool.csv --eps 4.0 --lam 0.5 \
        --test_ref $PE_DATA/quota_sweep/test_ref_qwen.csv --out $PE_DATA/quota_sweep/eps4.0/qwen/lam0.5
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import pe_data  # noqa: E402
from blindness.schema import DATASET, clean_labels  # noqa: E402
from pe_data import CLASS_CONDITIONAL, EPS_SETTINGS, LABEL_ATTRS, LABEL_ID, MAPLE_EPS_SETTINGS, METADATA  # noqa: E402
from quota_sweep.annotators import ATTRS, CONTENT, make_annotator  # noqa: E402
from quota_sweep.quota import (assign_cells, build_cell_space, build_marginals, cell_keys,  # noqa: E402
                               marginal_jsd, select, select_raked)
from vote_correction import jsd  # noqa: E402

# METADATA: the columns of MAPLE's prompts (word_count = requested length); EPS_SETTINGS: eps -> (T, noise
# multiplier) of MAPLE's runs (pe_data, per dataset)


def lam_at(t, T, lam, schedule):
    return lam if schedule == "constant" or T == 0 else lam * t / T


def aim_target_labels(aim_df, blind):
    lab = clean_labels(aim_df, [a for a in blind if a != "word_count"])
    if "word_count" in blind:
        lab["word_count"] = ((aim_df["word_count"].astype(float) / 50).round() * 50).astype(int).astype(str).to_numpy()
    return lab


def load_blind(blind, blind_json, required=True):
    """--blind, else --blind_json ({"blind": [...]}, blindness/pick_blind.py), else the dataset default
    ([] when not required: --prep_only builds the test reference before the blind screen has run)."""
    if blind:
        return list(blind)
    if blind_json:
        return list(json.loads(Path(blind_json).read_text())["blind"])
    if pe_data.DEFAULT_BLIND:
        return list(pe_data.DEFAULT_BLIND)
    if not required:
        return []
    raise SystemExit(f"{DATASET}: no default blind attributes; pass --blind or --blind_json (blindness/pick_blind.py)")


def metric_means(m, blind):
    """jsd_mean / jsd_blind_mean / jsd_other_mean (+ jsd_label_mean for the vote's classes) from m['jsd_<attr>']."""
    m["jsd_mean"] = float(np.mean([m[f"jsd_{a}"] for a in ATTRS]))
    m["jsd_blind_mean"] = float(np.mean([m[f"jsd_{a}"] for a in blind]))
    m["jsd_other_mean"] = float(np.mean([m[f"jsd_{a}"] for a in ATTRS if a not in blind and a not in LABEL_ATTRS]))
    if LABEL_ATTRS:
        m["jsd_label_mean"] = float(np.mean([m[f"jsd_{a}"] for a in LABEL_ATTRS]))
    return m


def load_mauve(maple_dir):
    # MAPLE's MAUVE code lives in biorxiv/utility_eval only; it is dataset-independent (features in, score out)
    path = Path(maple_dir) / "biorxiv" / "utility_eval" / "compute_mauve.py"
    spec = importlib.util.spec_from_file_location("maple_compute_mauve", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_mauve


class Embedder:
    """sentence-t5-base at max_seq_length 1024. Attention memory grows with batch x 1024^2:
    batch 256 needs ~12 GB and OOMs next to vLLM, batch 32 needs ~1.5 GB."""

    def __init__(self, batch=32):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer("sentence-t5-base", device="cuda")
        self.m.max_seq_length = 1024
        self.batch = batch

    def __call__(self, texts):
        import torch
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])          # length-sorted batches: less padding
        out = np.zeros((len(texts), self.m.get_sentence_embedding_dimension()), np.float32)
        for i in range(0, len(order), self.batch):
            idx = order[i:i + self.batch]
            out[idx] = self.m.encode([texts[j] for j in idx], batch_size=self.batch,
                                     convert_to_numpy=True, show_progress_bar=False)
        torch.cuda.empty_cache()
        return out


class STVoteEmbedder:
    """--vote_emb st (phi-swap): an off-the-shelf sentence-transformers model as the vote embedding, L2-normalised
    (sentence-t5's own output is unit length). Length-sorted batches as Embedder; cached() stores the private set's
    embeddings under $PE_DATA/cache (the candidates change every round and are not cached)."""

    def __init__(self, name, max_len=512, batch=32, cache_dir=None):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name, device="cuda")
        self.m.max_seq_length = max_len
        self.batch, self.cache_dir = batch, cache_dir
        self.name = f"st-{str(name).rstrip('/').replace('/', '_')}-{max_len}"

    def __call__(self, texts):
        import torch
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), self.m.get_sentence_embedding_dimension()), np.float32)
        for i in range(0, len(order), self.batch):
            idx = order[i:i + self.batch]
            out[idx] = self.m.encode([texts[j] for j in idx], batch_size=self.batch, convert_to_numpy=True,
                                     normalize_embeddings=True, show_progress_bar=False)
        torch.cuda.empty_cache()
        return out

    def cached(self, texts):
        import hashlib
        from blindness.embed import save_atomic
        texts = list(texts)
        key = hashlib.sha1(("\n".join(texts) + self.name).encode()).hexdigest()[:16]
        path = Path(self.cache_dir or "cache") / f"emb_{self.name}_{key}.npy"
        if path.exists():
            return np.load(path)
        X = self(texts)
        save_atomic(path, X)
        return X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maple_dir", required=True)
    p.add_argument("--pool_csv", required=True, help="round-0 candidates before the vote (gen_round0.py)")
    p.add_argument("--eps", default="4.0", choices=list(EPS_SETTINGS))
    p.add_argument("--lam", type=float, required=True, help="lambda (under --schedule linear: its last-round value)")
    p.add_argument("--schedule", default="constant", choices=["constant", "linear"],
                   help="constant: lambda_t = lam; linear: lambda_t = lam * t / T (0 at round 0)")
    p.add_argument("--blind", nargs="+", default=None,
                   help="blind attributes B (bioRxiv default: word_count sample_size dominant_data_type)")
    p.add_argument("--blind_json", default=None, help="blind.json from blindness/pick_blind.py (if no --blind)")
    p.add_argument("--cell_mode", default="raking", choices=["raking", "joint"],
                   help="raking (default): quotas from one-way marginals of B via iterative proportional fitting, "
                        "no merged cells; joint: top max_cells joint cells + __other__ (first version)")
    p.add_argument("--max_cells", type=int, default=30, help="joint mode only")
    p.add_argument("--loop_annotator", default="qwen", choices=["qwen", "inherited", "classifier"])
    p.add_argument("--eval_annotator", default="qwen", choices=["qwen"])
    p.add_argument("--classifier_spec", default=None, help="best_annotator.json, for --loop_annotator classifier")
    p.add_argument("--test_ref", required=True, help="test set with eval-annotator labels (created if missing)")
    p.add_argument("--K", type=int, default=pe_data.NUM_SYN, help="survivors per round (MAPLE PE_num_syn; PMC 5000)")
    p.add_argument("--L", type=int, default=6, help="variations per survivor (MAPLE PE_L_random)")
    p.add_argument("--maple_T", action="store_true",
                   help="MAPLE's own (T, noise) for this eps (pe_data.MAPLE_EPS_SETTINGS; OpenReview eps 4 / 2: T = 2) "
                        "instead of ours; for runs that must match MAPLE's reported baseline")
    p.add_argument("--T", type=int, default=None, help="override MAPLE's number of PE rounds for this eps")
    p.add_argument("--noise", type=float, default=None, help="override MAPLE's noise multiplier for this eps")
    p.add_argument("--model_id", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--tp", type=int, default=1, help="GPUs for the vLLM engine (tensor parallel); embedders use the first")
    p.add_argument("--gpu_mem", type=float, default=0.5,
                   help="vLLM gpu_memory_utilization; the rest is for sentence-t5 + the classifier annotator")
    p.add_argument("--emb_batch", type=int, default=32, help="sentence-t5 (and ft vote embedding) batch size")
    p.add_argument("--vote_emb", default="t5", choices=["t5", "ft", "st"],
                   help="t5: sentence-t5 (MAPLE); ft: fine-tuned BiomedBERT / SciBERT (OpenReview) or sentence-t5 "
                        "(vote_embedding/); st: an off-the-shelf sentence-transformers model (--vote_emb_name). "
                        "MAUVE stays on t5")
    p.add_argument("--vote_emb_name", default=None,
                   help="--vote_emb st: sentence-transformers model id or folder (e.g. BAAI/bge-base-en-v1.5)")
    p.add_argument("--vote_emb_maxlen", type=int, default=512, help="--vote_emb st: max_seq_length (tokens)")
    p.add_argument("--vote_emb_path", default=None,
                   help="trained ft embedder (default $PE_DATA/vote_embedding/eps<eps>/normsoftmax)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--prep_only", action="store_true", help="only build --test_ref (labels of the test set), then exit")
    args = p.parse_args()
    args.blind = load_blind(args.blind, args.blind_json, required=not args.prep_only)
    if CLASS_CONDITIONAL and args.cell_mode != "raking":
        p.error("class-conditional datasets support --cell_mode raking only")
    if args.vote_emb == "st" and not args.vote_emb_name:
        p.error("--vote_emb st needs --vote_emb_name")
    pe_data.check_data_root()

    T, sigma = (MAPLE_EPS_SETTINGS if args.maple_T else EPS_SETTINGS)[args.eps]
    T = args.T if args.T is not None else T
    sigma = args.noise if args.noise is not None else sigma
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_root = Path(os.environ.get("PE_DATA", "."))
    if args.vote_emb == "ft" and args.vote_emb_path is None:
        args.vote_emb_path = str(data_root / "vote_embedding" / f"eps{args.eps}" / "normsoftmax")
    (out / "config.json").write_text(json.dumps({**vars(args), "dataset": DATASET, "T": T, "sigma": sigma}, indent=2))

    # --- MAPLE pieces ---
    create_review_variation_prompt = pe_data.import_maple(args.maple_dir).create_review_variation_prompt
    from util import SuppressChineseLogitsProcessor, set_seed  # noqa: E402
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    set_seed(42 + args.seed)
    rng = np.random.default_rng(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    llm = LLM(model=args.model_id, max_model_len=32768, gpu_memory_utilization=args.gpu_mem,
              logits_processors=[SuppressChineseLogitsProcessor], seed=args.seed, tensor_parallel_size=args.tp)
    var_sp = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1024)

    loop_ann = make_annotator(args.loop_annotator, args.maple_dir, llm=llm, model=args.model_id,
                              classifier_spec=args.classifier_spec)
    eval_ann = loop_ann if args.eval_annotator == args.loop_annotator else \
        make_annotator(args.eval_annotator, args.maple_dir, llm=llm, model=args.model_id)
    emb = Embedder(args.emb_batch)  # sentence-t5: MAUVE always; also the vote with --vote_emb t5
    vemb = emb
    if args.vote_emb == "ft":
        from vote_embedding.embedder import FTEmbedder
        vemb = FTEmbedder(args.vote_emb_path, batch=args.emb_batch, cache_dir=str(data_root / "cache"))
        print(f"vote embedding: {vemb.name} from {args.vote_emb_path}", flush=True)
    elif args.vote_emb == "st":
        vemb = STVoteEmbedder(args.vote_emb_name, args.vote_emb_maxlen, batch=args.emb_batch,
                              cache_dir=str(data_root / "cache"))
        print(f"vote embedding: {vemb.name} (off the shelf, L2-normalised)", flush=True)
    compute_mauve = load_mauve(args.maple_dir)

    # --- private voters, AIM target over cells of B, test reference ---
    from blindness.embed import embed
    priv = pe_data.load_private(args.maple_dir)
    priv_groups = priv[LABEL_ID].to_numpy() if CLASS_CONDITIONAL else None
    k_per_class = pe_data.num_sample_per_id(priv_groups, args.K) if CLASS_CONDITIONAL else None
    if args.vote_emb == "t5":
        X_priv = embed(priv["text"].astype(str).tolist(), "sentence-t5-base", 1024, batch_size=args.emb_batch,  # 256 OOMs next to vLLM on H100 80GB
                       cache_dir=str(data_root / "cache"))
    elif args.vote_emb == "st":
        X_priv = vemb.cached(priv["text"].astype(str).tolist())  # cached under $PE_DATA/cache
    else:
        X_priv = vemb(priv["text"].astype(str).tolist())  # cached under $PE_DATA/cache
    aim = pe_data.load_aim(args.maple_dir, args.eps)
    aim_lab = aim_target_labels(aim, args.blind)
    p_marg = build_marginals(aim_lab, args.blind)
    kept, p_hat = build_cell_space(aim_lab, args.blind, args.max_cells) if args.cell_mode == "joint" else (None, None)
    p_marg_class = None          # class-conditional: the quota target of label id g = AIM marginals within g
    if CLASS_CONDITIONAL:
        aim_ids = aim[LABEL_ID].to_numpy()
        p_marg_class = {g: build_marginals({a: v[aim_ids == g] for a, v in aim_lab.items()}, args.blind)
                        for g in k_per_class if (aim_ids == g).any()}
    (out / "cells.json").write_text(json.dumps({"blind": args.blind, "cell_mode": args.cell_mode,
                                                "p_marg": p_marg, "p_hat": p_hat, "k_per_class": k_per_class,
                                                "p_marg_class": p_marg_class}, indent=2, default=str))

    test_path = Path(args.test_ref)
    if test_path.exists():
        test = pd.read_csv(test_path)
    else:
        test = pe_data.load_test(args.maple_dir)
        tl = eval_ann.label(test)
        for a in ATTRS:
            test[f"ref_{a}"] = tl[a]
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test.to_csv(test_path, index=False)
    if args.prep_only:
        print(f"test reference ready: {test_path} ({len(test)} rows)"); return
    ref = {a: test[f"ref_{a}"].astype(str).to_numpy() for a in ATTRS}
    gem = clean_labels(test, CONTENT)  # MAPLE's Gemini labels of the test set, secondary reference
    X_test = emb(test["text"].astype(str).tolist())

    # --- resume ---
    mpath = out / "metrics.jsonl"
    done = [json.loads(l) for l in mpath.read_text().splitlines()] if mpath.exists() else []
    start = len(done)
    if start > T:
        print("already finished"); return
    if start == 0:
        cand = pd.read_csv(args.pool_csv)
        cand = cand[cand["text"].notna()].reset_index(drop=True)
    else:
        cand = None  # rebuilt below from the last survivors
        sel_df = pd.read_csv(out / f"round_{start - 1}.csv")
        print(f"resuming after round {start - 1}", flush=True)

    keep = METADATA + ([LABEL_ID] if CLASS_CONDITIONAL else []) + ["text"]   # what a variation inherits

    def variations(sel_df):
        var = pd.concat([sel_df[keep]] * args.L, ignore_index=True)
        prompts = [tok.apply_chat_template(create_review_variation_prompt(r[METADATA].to_dict(), r["text"], []),
                                           tokenize=False, add_generation_prompt=True) for _, r in var.iterrows()]
        outs = llm.generate(prompts, var_sp, use_tqdm=False)
        var["text"] = [o.outputs[0].text for o in outs]
        return pd.concat([sel_df[keep], var], ignore_index=True)

    for t in range(start, T + 1):
        t0 = time.time()
        if cand is None:
            cand = variations(sel_df)
        cand = cand[cand["text"].astype(str).str.strip() != ""].reset_index(drop=True)
        # vote (candidates' ft embeddings are not written to the disk cache: a new set every round)
        ctexts = cand["text"].astype(str).tolist()
        Xc = vemb.encode(ctexts)[0] if hasattr(vemb, "encode") else vemb(ctexts)
        cand_groups = cand[LABEL_ID].to_numpy() if CLASS_CONDITIONAL else None
        hist = pe_data.class_vote(X_priv, priv_groups, Xc, cand_groups)
        if sigma:
            hist = hist + rng.normal(scale=sigma, size=len(hist))
        # quota selection on loop labels
        lab = loop_ann.label(cand)
        lam_t = lam_at(t, T, args.lam, args.schedule)
        if args.cell_mode == "joint":
            cells = assign_cells(lab, args.blind, kept)
            sel, info = select(hist, cells, p_hat, lam_t, args.K)
        elif CLASS_CONDITIONAL:          # quota inside each label id, K_g survivors each (MAPLE's per-id top-K)
            cells = cell_keys(lab, args.blind)
            sel, info = pe_data.select_per_class(hist, cand_groups, k_per_class, lambda s, ci, k: select_raked(
                s, {a: lab[a][ci] for a in args.blind}, args.blind,
                p_marg_class.get(cand_groups[ci[0]], p_marg), lam_t, k))
        else:
            cells = cell_keys(lab, args.blind)
            sel, info = select_raked(hist, lab, args.blind, p_marg, lam_t, args.K)
        sel_df = cand.iloc[sel].reset_index(drop=True)
        sel_df["vote"] = hist[sel]
        sel_df["cell"] = cells[sel]
        for a in ATTRS:
            sel_df[f"loop_{a}"] = lab[a][sel]
        # evaluate survivors
        ev = eval_ann.label(sel_df)
        for a in ATTRS:
            sel_df[f"eval_{a}"] = ev[a]
        Xs = Xc[sel] if args.vote_emb == "t5" else emb(sel_df["text"].astype(str).tolist())  # MAUVE on t5
        m = dict(round=t, lam_t=lam_t, n_candidates=len(cand), shortfall=info["shortfall"], moved=info["moved"],
                 mauve=float(compute_mauve(p_features=X_test, q_features=Xs).mauve))
        for a in ATTRS:
            m[f"jsd_{a}"] = jsd(ev[a], ref[a])
        for a in CONTENT:
            m[f"jsd_gemini_{a}"] = jsd(ev[a], gem[a])
        metric_means(m, args.blind)
        for src, labs in [("loop", lab), ("eval", ev)]:
            sl = {a: (labs[a][sel] if src == "loop" else labs[a]) for a in args.blind}
            mj = marginal_jsd(sl, args.blind, p_marg)
            m[f"marg_jsd_vs_phat_{src}_labels"] = float(np.mean(list(mj.values())))
            if args.cell_mode == "joint":
                cats = sorted(p_hat)
                lc = assign_cells(sl, args.blind, kept)
                m[f"cell_jsd_vs_phat_{src}_labels"] = float(jensenshannon(
                    np.array([np.mean(lc == c) for c in cats]), np.array([p_hat[c] for c in cats])))
        m["seconds"] = round(time.time() - t0, 1)
        sel_df.to_csv(out / f"round_{t}.csv", index=False)
        with open(mpath, "a") as f:
            f.write(json.dumps(m) + "\n")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()
                          if k in ("round", "lam_t", "mauve", "jsd_mean", "jsd_blind_mean", "jsd_other_mean",
                                   "moved", "shortfall", "seconds")}), flush=True)
        cand = None
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    # vLLM keeps an engine subprocess alive; after an exception the parent would wait on it
    # forever (seen: OOM at 12:17, process still there 4 h later). Exit hard either way.
    import traceback
    code = 0
    try:
        main()
    except SystemExit as e:
        code = int(e.code or 0)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
