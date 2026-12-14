"""downstream/icl_autocomplete.py and downstream/summarize_icl.py on a tiny random Llama (no download).

What is checked:
  - scoring: left padding and batching change nothing; the NLL and top-1 hits, in all and per target-position
    bucket, equal a direct computation from the logits of each sequence alone;
  - the prompt layout; the target is always the last tokens, and prefix / target ids do not depend on the demos;
  - demos: token budget, per-demo cap, at most k, the nearest demo last; random draws fixed by the seed;
  - the test split; the tf-idf retriever; the embedding cache (same numbers on a hit and a miss);
  - mode meta: the Hamming distance (missing labels), its attributes, nearest-by-metadata order with random ties,
    which sets get meta jobs for each label source, the meta_* columns;
  - the command line on a fake tree: jobs, shards, resuming, the config guard;
  - the summary: the position-balanced gain, the pooled and per-text gains, retr minus rand, paired differences,
    groups and position groups;
  - the job script (stubs for python / module / conda) and the setup script (stub curl).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from downstream import icl_autocomplete as icl, summarize_icl  # noqa: E402
from tests.test_ntp import fake_tree  # noqa: E402
from tests.tiny_bert import WORDS, make_tiny_bert, random_texts  # noqa: E402


def tiny_llama(path, seed=0, max_pos=1024):
    """A random LlamaForCausalLM + lower-casing word-level tokenizer in a local dir."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    vocab = ["<pad>", "<unk>", "<s>", "</s>", "abstract", ":"] + WORDS
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
    tk.normalizer = normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
                                  unk_token="<unk>")
    tok.save_pretrained(path)
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=max_pos,
                      bos_token_id=2, eos_token_id=3, pad_token_id=0)
    LlamaForCausalLM(cfg).save_pretrained(path)
    return str(path)


def load(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoTokenizer.from_pretrained(path), AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()


# ---------------- scoring, prompts, demos ----------------
def test_score_is_padding_and_batch_neutral(tmp_path):
    tok, model = load(tiny_llama(tmp_path / "m"))
    rng = np.random.default_rng(0)
    seqs = [[2] + rng.integers(4, 40, int(n)).tolist() for n in (5, 30, 12, 21, 8, 40)]
    n_tgt = [3, 10, 1, 7, 4, 12]
    edges = (2, 4, 8)
    nll, hit, nb, hb = icl.score(model, seqs, n_tgt, pad_id=0, batch_tokens=10_000, edges=edges)   # one padded batch
    nll1, hit1, nb1, hb1 = icl.score(model, seqs, n_tgt, pad_id=0, batch_tokens=1, edges=edges)    # one at a time
    assert np.allclose(nll, nll1, atol=1e-4) and (hit == hit1).all() and np.allclose(nb, nb1, atol=1e-4)
    assert np.allclose(nb.sum(1), nll) and (hb.sum(1) == hit).all()
    for s, c, v, h, vb, h_b in zip(seqs, n_tgt, nll, hit, nb, hb):                 # direct: logits of s alone
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([s])).logits[0].float()
        lp = torch.log_softmax(lg[:-1], -1)
        tgt = torch.tensor(s[1:])
        tok = -lp[-c:].gather(1, tgt[-c:, None])[:, 0].numpy()                     # target token j = position j
        ok = (lg[:-1][-c:].argmax(-1) == tgt[-c:]).numpy()
        assert v == pytest.approx(tok.sum(), abs=1e-4) and h == int(ok.sum())
        for b, (lo, hi) in enumerate(zip([0, *edges], [*edges, 10 ** 6])):
            assert vb[b] == pytest.approx(tok[lo:hi].sum(), abs=1e-4) and h_b[b] == int(ok[lo:hi].sum())


def test_bucket_names_and_positions():
    assert icl.bucket_names() == ["0-31", "32-63", "64-127", "128-255", "256-511", "512+"]
    assert list(icl.bucket_of([0, 31, 32, 63, 64, 255, 256, 511, 512, 4000])) == [0, 0, 1, 1, 2, 3, 4, 4, 5, 5]
    assert list(summarize_icl.bucket_widths()) == [32, 32, 64, 128, 0, 0]


def test_build_prompt_layout():
    ids = icl.build_prompt(2, [4, 5], [9], [[10, 11], [12]], [20, 21], [30, 31, 32])
    assert ids == [2, 4, 5, 10, 11, 9, 4, 5, 12, 9, 4, 5, 20, 21, 30, 31, 32]
    assert icl.build_prompt(None, [4], [], [], [20], [30]) == [4, 20, 30]


def test_fill_budget():
    lengths = [5, 3, 10, 0, 4]
    assert icl.fill_budget([2, 0, 1, 3, 4], lengths, 12, 16) == [(2, 10), (0, 2)]           # the last one cut
    assert icl.fill_budget([2, 0, 1, 3, 4], lengths, 12, 1) == [(2, 10)]                    # at most k
    assert icl.fill_budget([2, 0, 1, 3, 4], lengths, 100, 16) == [(2, 10), (0, 5), (1, 3), (4, 4)]   # empty skipped


def test_split_test_and_random_order(tmp_path):
    tok, _ = load(tiny_llama(tmp_path / "m"))
    texts = ["cell gene protein", " ".join(WORDS[:10]), " ".join(WORDS[10:17])]
    keep, pre, cont, dropped = icl.split_test(tok, texts, 4, 4, 2)
    assert keep == [1, 2] and dropped == 1
    assert icl.split_test(tok, texts, 4, 4, 2, min_total=8)[0] == [1]           # the same texts for any prefix
    assert [len(p) for p in pre] == [4, 4] and [len(c) for c in cont] == [4, 3]
    full = tok(texts[1], add_special_tokens=False)["input_ids"]
    assert pre[0] + cont[0] == full[:8]
    a, b = icl.rand_order(50, 0, 7), icl.rand_order(50, 0, 7)
    assert (a == b).all() and sorted(a) == list(range(50))
    assert not (icl.rand_order(50, 1, 7) == a).all() and not (icl.rand_order(50, 0, 8) == a).all()


def test_tfidf_retriever_finds_the_source_text():
    corpus = random_texts(30, seed=5, lo=10, hi=30)
    queries = [" ".join(t.split()[:6]) for t in corpus[:5]]
    r = icl.Retriever("tfidf", fit_texts=queries)
    S = r.embed(queries) @ r.embed(corpus).T
    assert np.allclose(np.linalg.norm(r.embed(corpus), axis=1), 1, atol=1e-5)
    assert (S.argmax(1) == np.arange(5)).mean() >= 0.8                       # mostly the text the prefix came from


def test_embedding_cache(tmp_path):
    enc = make_tiny_bert(tmp_path / "enc", hidden=32)
    texts = random_texts(12, seed=2, lo=5, hi=30)
    r = icl.Retriever("gte", model=enc, device="cpu")
    fresh = r.embed(texts)                                           # no cache
    X = r.embed(texts, tmp_path / "cache")
    (f,) = (tmp_path / "cache").glob("iclretr_enc_*.npy")
    assert np.array_equal(X, fresh) and np.allclose(np.linalg.norm(X, axis=1), 1, atol=2e-3)
    r.feat = None                                                    # a hit must not call the encoder
    assert np.array_equal(r.embed(texts, tmp_path / "cache"), X)
    r2 = icl.Retriever("gte", model=enc, device="cpu")
    r2.embed(texts[:-1], tmp_path / "cache")                         # other texts: another file
    assert len(list((tmp_path / "cache").glob("iclretr_enc_*.npy"))) == 2


# ---------------- metadata distance ----------------
def test_hamming_meta_attrs_and_order():
    q = pd.DataFrame({"ref_a": ["x", "y", None], "ref_b": ["u", "u", "v"]})
    d = pd.DataFrame({"eval_a": ["x", "x", "y", None], "eval_b": ["u", "v", "u", "u"]})
    D = icl.hamming(q, d, ["a", "b"], "ref_", "eval_")
    # a missing query label is left out; a missing set label counts as a mismatch
    assert D.tolist() == [[0, 1, 1, 1], [1, 2, 0, 1], [1, 0, 1, 1]]
    test_cols = ["text", "ref_a", "ref_b", "ref_word_count", "a", "word_count"]
    assert icl.meta_attrs(test_cols, ["text", "eval_a", "a", "b", "eval_word_count"], "qwen") == ["a"]
    assert icl.meta_attrs(test_cols, ["text", "eval_a", "a", "b", "word_count"], "inherited") == ["a"]
    assert icl.meta_attrs(test_cols, ["text", "eval_a", "eval_b"], "qwen", attrs=["b"]) == ["b"]
    row = np.array([2, 0, 1, 0, 1, 0] + [0] * 20)
    o = icl.meta_order(row, 0, 3)
    assert sorted(o[:23]) == sorted(np.flatnonzero(row == 0)) and sorted(o[23:25]) == [2, 4] and o[25] == 0
    assert (icl.meta_order(row, 0, 3) == o).all() and not (icl.meta_order(row, 1, 3) == o).all()


def test_load_set_matches_ntp_load_texts(tmp_path):
    from downstream.ntp import load_texts
    f = tmp_path / "s.csv"
    pd.DataFrame({"text": ["a b", None, " ", "c", "d e", "f"], "eval_a": list("xyzxyz")}).to_csv(f, index=False)
    for ts in [dict(kind="pe", path=str(f)), dict(kind="csv", path=str(f), n=2, seed=3)]:
        assert icl.load_set(ts).text.tolist() == load_texts(ts)


# ---------------- the command line ----------------
def cli(data, model, *extra, out="icl"):
    return ["--pe_root", str(data / "quota_sweep" / "eps4.0"), str(data / "augpe" / "eps4.0"),
            "--csv", f"real={data / 'real.csv'}", "--n", "40", "--sample_seeds", "0",
            "--test_csv", str(data / "test_ref_qwen.csv"), "--out", str(data / out), "--llm", model,
            "--dtype", "float32", "--retriever", "tfidf", "--prefix_tokens", "8", "--cont_tokens", "40",
            "--min_cont", "4", "--demo_budget", "30", "--demo_max_tokens", "10", "--k", "5", "--rand_seeds", "0", "1",
            *extra]


def results(root):
    return {f.parent.relative_to(root).as_posix(): json.loads(f.read_text()) for f in Path(root).rglob("result.json")}


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("icl")
    data, model = fake_tree(tmp), tiny_llama(tmp / "m")
    for shard in range(2):
        icl.main(cli(data, model, "--shard", str(shard), "--num_shards", "2"))
    return data, model


def test_cli_jobs_and_outputs(tree):
    data, model = tree
    res = results(data / "icl")
    # last round of 6 finished PE runs + 2 Aug-PE seeds + 1 real sample = 9 demo sets; zeroshot + retr + rand x 2 seeds
    assert len(res) == 1 + 9 + 9 * 2
    assert "zeroshot" in res and not any("lam0_seed2" in k for k in res)
    assert "quota_sweep/eps4.0/maple/lam0/round2/retr-tfidf-b30m10k5" in res
    assert "augpe/eps4.0/seed1/round3/rand-b30m10k5-s1" in res and "real/n40_s0/rand-b30m10k5-s0" in res
    cfg = json.loads((data / "icl" / "config.json").read_text())
    z = pd.read_csv(data / "icl" / "zeroshot" / "per_text.csv")
    assert len(z) == cfg["n_kept"] == res["zeroshot"]["n_test_texts"] and (z.n_demos == 0).all()
    assert (z.n_prefix == 8).all() and z.n_cont.between(4, 40).all() and (z.n_cont > 32).any()
    assert cfg["target_buckets"][:2] == ["0-31", "32-63"]
    for k, r in res.items():
        pt = pd.read_csv(data / "icl" / k / "per_text.csv")
        assert list(pt.idx) == list(z.idx) and list(pt.n_cont) == list(z.n_cont)          # same targets everywhere
        assert r["nll_per_token"] == pytest.approx(pt.nll.sum() / pt.n_cont.sum())
        assert (pt.k_b0 == pt.n_cont.clip(upper=32)).all() and (pt.k_b1 == (pt.n_cont - 32).clip(lower=0)).all()
        assert np.allclose(pt[[f"nll_b{b}" for b in range(6)]].sum(axis=1), pt.nll)
        assert (pt[[f"c_b{b}" for b in range(6)]].sum(axis=1) == pt.n_correct).all()
        if k == "zeroshot":
            continue
        assert (pt.demo_tokens <= 30).all() and (pt.n_demos <= 5).all()
        assert (pt.prompt_tokens == 1 + pt.demo_tokens + 2 * (pt.n_demos + 1) + pt.n_prefix + pt.n_cont).all()
        assert (pt.sim_used <= pt.sim_top1 + 1e-6).all()


def test_retr_puts_the_nearest_demo_last(tree):
    data, model = tree
    tok, _ = load(model)
    test = pd.read_csv(data / "test_ref_qwen.csv")
    keep, pre, _, _ = icl.split_test(tok, test.text.tolist(), 8, 40, 4)
    queries = tok.batch_decode(pre)
    r = icl.Retriever("tfidf", fit_texts=queries)
    d = data / "icl" / "quota_sweep/eps4.0/maple-ft/lam0/round2/retr-tfidf-b30m10k5"
    texts = pd.read_csv(data / "quota_sweep/eps4.0/maple-ft/lam0/round_2.csv").text.tolist()
    S = r.embed(queries) @ r.embed(texts).T
    pt = pd.read_csv(d / "per_text.csv")
    for q, ids in enumerate(pt.demo_ids.astype(str)):
        ids = [int(i) for i in ids.split(";")]
        assert S[q, ids[-1]] == pytest.approx(S[q].max(), abs=1e-6)                     # nearest, last
        assert all(S[q, a] <= S[q, b] + 1e-6 for a, b in zip(ids, ids[1:]))            # rising towards the query
    rs = [pd.read_csv(data / "icl" / f"quota_sweep/eps4.0/maple-ft/lam0/round2/rand-b30m10k5-s{s}/per_text.csv")
          for s in (0, 1)]
    assert (rs[0].demo_ids != rs[1].demo_ids).mean() > 0.5


def test_cli_resumes_and_guards_the_config(tree):
    data, model = tree
    files = {f: f.stat().st_mtime_ns for f in (data / "icl").rglob("result.json")}
    icl.main(cli(data, model))                                       # everything done: nothing is rewritten
    assert {f: f.stat().st_mtime_ns for f in files} == files
    with pytest.raises(SystemExit, match="other settings"):
        icl.main(cli(data, model, "--cont_tokens", "10"))
    with pytest.raises(SystemExit, match="no demo sets"):
        icl.main(cli(data, model, "--runs", "nothing*", "--csv", out="icl2"))


def test_prompt_longer_than_the_context_is_refused(tmp_path):
    data, model = fake_tree(tmp_path), tiny_llama(tmp_path / "m", max_pos=48)
    with pytest.raises(SystemExit, match="context of 48"):
        icl.main(cli(data, model, "--modes", "retr", out="icl_short"))


def add_labels(data, seed=5):
    """Labels on the fake tree: MAPLE runs have Qwen (eval_) and inherited (unprefixed) labels, Aug-PE runs Qwen only,
    the real CSV and the test CSV unprefixed (Gemini-like) labels; the test CSV already has ref_ labels."""
    rng = np.random.default_rng(seed)

    def lab(df, prefix):
        df[f"{prefix}research_goal"] = rng.choice(list("abc"), len(df))
        df[f"{prefix}sample_size"] = rng.choice(list("xy"), len(df))

    for f in sorted((data / "quota_sweep").rglob("round_*.csv")):
        df = pd.read_csv(f)
        lab(df, "eval_"), lab(df, "")
        df.to_csv(f, index=False)
    for f in sorted((data / "augpe").rglob("round_*.csv")):
        df = pd.read_csv(f)
        lab(df, "eval_")
        df.to_csv(f, index=False)
    for name in ("real.csv", "test_ref_qwen.csv"):
        df = pd.read_csv(data / name)
        lab(df, "")
        df.to_csv(data / name, index=False)


@pytest.fixture(scope="module")
def meta_tree(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("icl_meta")
    data, model = fake_tree(tmp), tiny_llama(tmp / "m")
    add_labels(data)
    icl.main(cli(data, model, "--modes", "meta", "rand", "--meta_source", "qwen"))
    icl.main(cli(data, model, "--modes", "meta", "--meta_source", "inherited"))
    return data, model


def test_meta_jobs_per_label_source(meta_tree):
    data, model = meta_tree
    res = results(data / "icl")
    q = {k for k in res if "/meta-qwen-" in k}
    i = {k for k in res if "/meta-inherited-" in k}
    # qwen: 6 MAPLE runs + 2 Aug-PE runs, no real (no eval_ labels); inherited: 6 MAPLE runs + real, no Aug-PE
    assert len(q) == 8 * 2 and not any(k.startswith("real/") for k in q) and sum(k.startswith("augpe/") for k in q) == 4
    assert len(i) == 7 * 2 and not any(k.startswith("augpe/") for k in i) and sum(k.startswith("real/") for k in i) == 2
    assert all(res[k]["meta_attrs"] == ["research_goal", "sample_size"] for k in q | i)
    r = res["real/n40_s0/rand-b30m10k5-s0"]                  # rand of real under qwen labels: no labels, no meta columns
    assert r["meta_source"] is None and pd.read_csv(data / "icl" / "real/n40_s0/rand-b30m10k5-s0/per_text.csv"
                                                    ).meta_dist_top1.isna().all()


def test_meta_picks_nearest_by_metadata(meta_tree):
    data, model = meta_tree
    tok, _ = load(model)
    test = pd.read_csv(data / "test_ref_qwen.csv")
    keep, _, _, _ = icl.split_test(tok, test.text.tolist(), 8, 40, 4)
    sdf = icl.load_set(dict(kind="pe", path=str(data / "quota_sweep/eps4.0/maple-ft/lam0/round_2.csv")))
    for src, qp, dp in [("qwen", "ref_", "eval_"), ("inherited", "", "")]:
        M = icl.hamming(test.iloc[keep].reset_index(drop=True), sdf, ["research_goal", "sample_size"], qp, dp)
        runs = [pd.read_csv(data / "icl" / f"quota_sweep/eps4.0/maple-ft/lam0/round2/meta-{src}-b30m10k5-s{s}/per_text.csv")
                for s in (0, 1)]
        for pt in runs:
            assert np.allclose(pt.meta_dist_top1, M.min(1)) and np.allclose(pt.meta_n_exact, (M == 0).sum(1))
            for qi, ids in enumerate(pt.demo_ids.astype(str)):
                ids = [int(x) for x in ids.split(";")]
                d = [M[qi, x] for x in ids]
                assert d[-1] == M[qi].min() and all(a >= b for a, b in zip(d, d[1:]))   # nearest last
        assert (runs[0].demo_ids != runs[1].demo_ids).mean() > 0.5                       # ties broken at random


# ---------------- the summary ----------------
def test_summary(tree):
    data, model = tree
    root = data / "icl"
    summarize_icl.main(["--root", str(root), "--test_ref", str(data / "test_ref_qwen.csv"), "--min_group", "3"])
    R = pd.read_csv(root / "icl_runs.csv")
    z = pd.read_csv(root / "zeroshot" / "per_text.csv")
    d = "quota_sweep/eps4.0/maple/lam0_seed1/round2/retr-tfidf-b30m10k5"
    pt = pd.read_csv(root / d / "per_text.csv")
    row = R[R.demo_set == "quota_sweep/eps4.0/maple/lam0_seed1/round2"]
    row = row[row.variant == "retr-tfidf-b30m10k5"].iloc[0]
    def gain(rel, tag):
        """The main gain by hand: buckets 0-31 and 32-63 hold all target tokens here (equal widths: plain mean)."""
        p = pd.read_csv(root / rel / tag / "per_text.csv")
        g = [(z[f"nll_b{b}"].sum() - p[f"nll_b{b}"].sum()) / p[f"k_b{b}"].sum() for b in (0, 1)]
        return np.mean(g)

    assert row.gain == pytest.approx(gain("quota_sweep/eps4.0/maple/lam0_seed1/round2", "retr-tfidf-b30m10k5"))
    assert row.gain_tok == pytest.approx((z.nll.sum() - pt.nll.sum()) / pt.n_cont.sum())
    assert row.gain_text == pytest.approx(((z.nll - pt.nll) / pt.n_cont).mean())
    assert row.d_acc == pytest.approx((pt.n_correct.sum() - z.n_correct.sum()) / pt.n_cont.sum())

    ST = pd.read_csv(root / "icl_settings.csv")
    rel = [f"quota_sweep/eps4.0/maple-ft/{r}/round2" for r in ("lam0", "lam0_seed1")]
    rand = [np.mean([gain(r, f"rand-b30m10k5-s{s}") for s in (0, 1)]) for r in rel]        # rand seeds averaged
    s = ST[(ST.arm == "maple-ft") & (ST.variant == "rand-b30m10k5")].iloc[0]
    assert s.n == 2 and s.gain == pytest.approx(np.mean(rand))
    s = ST[(ST.arm == "maple-ft") & (ST.variant == "retr-tfidf-minus-rand-b30m10k5")].iloc[0]
    assert s.gain == pytest.approx(np.mean([gain(r, "retr-tfidf-b30m10k5") for r in rel]) - np.mean(rand))

    P = pd.read_csv(root / "icl_paired.csv")
    p = P[(P.arm == "maple-ft") & (P.variant == "retr-tfidf-b30m10k5") & (P.metric == "gain")
          & (P.comparison == "round 2")].iloc[0]
    base = [f"quota_sweep/eps4.0/maple/{r}/round2" for r in ("lam0", "lam0_seed1")]
    want = np.mean([gain(a, "retr-tfidf-b30m10k5") - gain(b, "retr-tfidf-b30m10k5") for a, b in zip(rel, base)])
    assert p.n == 2 and p["diff"] == pytest.approx(want)
    assert (P[(P.tree == "augpe/eps4.0")].comparison == "last vs last").any()

    G = pd.read_csv(root / "icl_groups.csv")
    g = G[(G.arm == "maple-ft") & (G.variant == "retr-tfidf-b30m10k5") & (G.grouping == "category")]
    assert g.n_test_texts.sum() == len(z) and set(g.group) <= {"tail", "head", "rare"}
    pos = G[(G.arm == "maple-ft") & (G.variant == "retr-tfidf-b30m10k5") & (G.grouping == "position")].set_index("group")
    assert set(pos.index) == {"0-31", "32-63"} and pos.n_test_texts["0-31"] == len(z)
    assert pos.n_test_texts["32-63"] == int((z.n_cont > 32).sum())
    want = [np.mean([(z[f"nll_b{b}"].sum() - pd.read_csv(root / r / "retr-tfidf-b30m10k5" / "per_text.csv")[f"nll_b{b}"].sum())
                     / z[f"k_b{b}"].sum() for r in rel]) for b in (0, 1)]
    assert pos.gain["0-31"] == pytest.approx(want[0]) and pos.gain["32-63"] == pytest.approx(want[1])
    assert "tail" in set(G[G.grouping.isin(["category", "ref_research_goal"])].group)
    md = (root / "ICL.md").read_text()
    assert "## Last round, eps4.0, `retr-tfidf-b30m10k5`" in md and "Reference demo sets" in md
    assert "## By target position: last round, eps4.0, `rand-b30m10k5`" in md


def test_summary_meta(meta_tree):
    data, model = meta_tree
    root = data / "icl"
    summarize_icl.main(["--root", str(root), "--test_ref", str(data / "test_ref_qwen.csv"), "--min_group", "3"])
    ST = pd.read_csv(root / "icl_settings.csv")
    assert {"meta-qwen-b30m10k5", "meta-inherited-b30m10k5", "meta-qwen-minus-rand-b30m10k5"} <= set(ST.variant)
    one = lambda v: ST[(ST.arm == "maple-ft") & (ST.variant == v)].iloc[0]
    # rand does not depend on the label source: meta-inherited minus the same sets' rand
    assert one("meta-inherited-minus-rand-b30m10k5").gain == pytest.approx(
        one("meta-inherited-b30m10k5").gain - one("rand-b30m10k5").gain)
    s = one("meta-qwen-b30m10k5")
    pts = [pd.read_csv(root / f"quota_sweep/eps4.0/maple-ft/{r}/round2/meta-qwen-b30m10k5-s{k}/per_text.csv")
           for r in ("lam0", "lam0_seed1") for k in (0, 1)]
    assert s.share_exact == pytest.approx(np.mean([(p.meta_n_exact > 0).mean() for p in pts]))
    md = (root / "ICL.md").read_text()
    assert "## Metadata coverage (mode meta, last round)" in md and "compare sets within meta" in md


# ---------------- job scripts ----------------
def stub_bin(tmp_path, log):
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    stub = "#!/usr/bin/env bash\n"
    # python stub: one os.write per call. The shards run in parallel, and a bash echo of a long line can take several
    # writes (1,024 bytes each on macOS), so two shards' lines came out mixed in one log.
    py = (f"#!{sys.executable}\nimport os, sys\n"
          "line = 'PY CUDA=%s OFFLINE=%s %s\\n' % (os.environ.get('CUDA_VISIBLE_DEVICES', ''), "
          "os.environ.get('HF_HUB_OFFLINE', ''), ' '.join(sys.argv[1:]))\n"
          f"fd = os.open({str(log)!r}, os.O_WRONLY | os.O_APPEND | os.O_CREAT)\n"
          "os.write(fd, line.encode())\n")
    for name, body in {"python": py,
                       "module": stub, "nvidia-smi": stub, "git": stub + "echo abc123\n", "conda": stub,
                       "hfsquota": stub}.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    return b


def test_nano5_icl_sbatch(tmp_path):
    log = tmp_path / "calls.log"
    b = stub_bin(tmp_path, log)
    work, llm = tmp_path / "work", tmp_path / "models" / "Llama-3.1-8B"
    (work / "augpe" / "eps4.0").mkdir(parents=True)
    llm.mkdir(parents=True)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "NANO5_DATA": str(work), "USER": "tester",
           "CUDA_VISIBLE_DEVICES": "2,5", "SLURM_JOB_ID": "7", "SLURM_CPUS_PER_TASK": "16", "SLURM_SUBMIT_DIR": str(REPO),
           "ICL_LOGDIR": str(tmp_path / "logs"), "LLM": str(llm)}
    env.pop("PE_DATASET", None)
    run = lambda: subprocess.run(["bash", "downstream/nano5_icl.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    r = run()
    assert r.returncode != 0 and "no LLM" in r.stdout and not log.exists()             # LLM not downloaded yet
    (llm / "config.json").write_text("{}")
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    calls = [l.split() for l in log.read_text().splitlines()]
    shards, summary = [c for c in calls if "--shard" in c], calls[-1]
    assert len(shards) == 2 and "downstream/summarize_icl.py" in summary
    assert sorted(c[1] for c in shards) == ["CUDA=2", "CUDA=5"] and all(c[2] == "OFFLINE=1" for c in calls)
    out = f"{work}/icl_ac/Llama-3.1-8B_p64_c1024"
    for i, c in enumerate(sorted(shards, key=lambda c: c[c.index("--shard") + 1])):
        assert c[c.index("--shard") + 1] == str(i) and c[c.index("--num_shards") + 1] == "2"
        assert c[c.index("--pe_root") + 1:c.index("--pe_root") + 3] == [f"{work}/quota_sweep/eps4.0", f"{work}/augpe/eps4.0"]
        assert c[c.index("--csv") + 1:c.index("--csv") + 3] == [
            f"real={work}/MAPLE/biorxiv/biorxiv_train_metadata.csv", f"pool_eps4.0={work}/round0/eps4.0/pool.csv"]
        assert c[c.index("--runs") + 1:c.index("--runs") + 4] == ["maple/lam0*", "maple-ft/lam0*", "seed*"]
        assert c[c.index("--modes") + 1:c.index("--modes") + 3] == ["retr", "rand"]
        assert c[c.index("--out") + 1] == out and c[c.index("--llm") + 1] == str(llm)
        assert c[c.index("--dataset") + 1] == "biorxiv" and "--n" not in c
        assert c[c.index("--cache_dir") + 1] == f"{work}/cache" and c[c.index("--demo_budget") + 1] == "2048"
        assert c[c.index("--meta_source") + 1] == "qwen"
    assert summary[summary.index("--root") + 1] == out
    # the pilot: its own root per prefix length, one source, one GPU
    log.write_text("")
    env.update(MAX_TEST="200", SOURCES="maple real", RUNS_GLOB="maple/lam0 maple-ft/lam0", SAMPLE_SEEDS="0",
               CUDA_VISIBLE_DEVICES="0", PREFIX="128", MIN_TEXT="160")
    assert run().returncode == 0
    (c,) = [l.split() for l in log.read_text().splitlines() if "--shard" in l]
    assert c[c.index("--out") + 1] == f"{work}/icl_ac/Llama-3.1-8B_p128_c1024_min160_test200"
    assert c[c.index("--max_test") + 1] == "200" and c[c.index("--min_text_tokens") + 1] == "160"
    assert c[c.index("--prefix_tokens") + 1] == "128"
    assert c[c.index("--pe_root") + 1:c.index("--pe_root") + 2] == [f"{work}/quota_sweep/eps4.0"]
    # PMC: 5,000-text reference sets, its header, its private set; a root of another dataset is refused
    log.write_text("")
    (work / "DATASET").write_text("pmc\n")
    env.update(PE_DATASET="pmc")
    assert run().returncode == 0
    (c,) = [l.split() for l in log.read_text().splitlines() if "--shard" in l]
    assert c[c.index("--n") + 1] == "5000" and c[c.index("--dataset") + 1] == "pmc"
    assert f"real={work}/MAPLE/pmc/pmc_train_metadata.csv" in c
    env.update(PE_DATASET="biorxiv")
    log.write_text("")
    r = run()
    assert r.returncode != 0 and "holds pmc data" in r.stdout and log.read_text() == ""


CURL = r'''#!/usr/bin/env python3
"""Stub curl for nano5_icl_setup.sh: a fake hub repo. MISSING = files the repo does not have (404)."""
import json, os, sys
a = sys.argv[1:]
url = a[-1]
name = url.rsplit("/", 1)[-1]
with open(os.environ["CURL_LOG"], "a") as f:
    f.write(" ".join(a) + "\n")
missing = os.environ.get("MISSING", "").split()
if "Authorization: Bearer secret" not in a:
    code = 401
else:
    code = 404 if name in missing else 200
body = (json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors",
                                   "c": "model-00001-of-00002.safetensors"}}) if name == "model.safetensors.index.json"
        else "x" * 7)
head = any(x.startswith("-") and "I" in x and not x.startswith("--") for x in a)
if head and "-w" in a:
    print(code, end="")
elif head:
    print(f"HTTP/1.1 {code}\r\ncontent-length: {len(body)}\r\n\r")
else:
    if code != 200:
        sys.exit(22)
    open(a[a.index("-o") + 1], "w").write(body)
'''


def test_nano5_icl_setup(tmp_path):
    log = tmp_path / "calls.log"
    b = stub_bin(tmp_path, log)
    (b / "curl").write_text(CURL)
    (b / "curl").chmod(0o755)
    dest = tmp_path / "models" / "Llama-3.1-8B"
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "WORK": str(tmp_path / "work"), "USER": "tester",
           "DEST": str(dest), "CURL_LOG": str(log), "MISSING": "special_tokens_map.json model.safetensors",
           "NANO5_DATA": str(tmp_path / "work" / "PE-metadata")}
    run = lambda **e: subprocess.run(["bash", "downstream/nano5_icl_setup.sh"], cwd=REPO, env={**env, **e},
                                     capture_output=True, text=True)
    r = run()                                                        # no token: refused with a clear message
    assert r.returncode != 0 and "no access yet" in r.stdout
    r = run(HF_TOKEN="secret")
    assert r.returncode == 0, r.stdout + r.stderr
    got = sorted(p.name for p in dest.iterdir())
    assert got == ["config.json", "generation_config.json", "model-00001-of-00002.safetensors",
                   "model-00002-of-00002.safetensors", "model.safetensors.index.json", "tokenizer.json",
                   "tokenizer_config.json"]                          # optional missing file skipped, shards from the index
    assert "MISSING  quota_sweep/test_ref_qwen.csv" in r.stdout
    log.write_text("")
    r = run(HF_TOKEN="secret")                                       # second call: nothing downloaded again
    assert r.returncode == 0 and r.stdout.count("  have ") == 7
    assert not any(" -o " + str(dest) in l for l in log.read_text().splitlines())
