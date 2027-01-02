"""downstream/ntp_lm.py (NTP with a ~1B decoder, gain over zero-shot): a tiny random GPT-2 with a word-level
tokenizer, on CPU. Checks BOS handling and truncation, the warmup/decay schedule, a full run (zero-shot + PE rounds +
a real sample, resumable) and the summary (gain = zero-shot loss - loss, ft - t5 paired by seed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from downstream import ntp_lm  # noqa: E402
from tests.tiny_bert import WORDS, random_texts  # noqa: E402


def make_tiny_gpt(path, seed=0):
    import torch
    from transformers import BertTokenizerFast, GPT2Config, GPT2LMHeadModel
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(WORDS)
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tok = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True, model_max_length=1024,
                            bos_token="[CLS]", eos_token="[SEP]")
    torch.manual_seed(seed)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=1024, n_embd=32, n_layer=2, n_head=2)).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def test_encode_puts_bos_first_and_cuts(tmp_path):
    tok = ntp_lm.load_tokenizer(make_tiny_gpt(tmp_path / "m"))
    ids = ntp_lm.encode(tok, ["cell gene protein mouse human", "the"], max_len=4)
    b = tok.convert_tokens_to_ids("[CLS]")
    assert [x[0] for x in ids] == [b, b] and len(ids[0]) == 4 and len(ids[1]) == 2
    assert ids[0][1:] == tok("cell gene protein mouse human", add_special_tokens=False)["input_ids"][:3]


def test_schedule_warmup_then_decay(tmp_path):
    import torch
    model = torch.nn.Linear(2, 2)
    lrs = []

    class M(torch.nn.Module):                       # a causal "LM" stub: logits from an embedding
        def __init__(self):
            super().__init__()
            self.e = torch.nn.Embedding(10, 10)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            lrs.append(opt_lr[0]())
            return type("O", (), {"logits": self.e(input_ids)})()
    m = M()
    opt_lr = [lambda: None]
    orig = torch.optim.lr_scheduler.LambdaLR

    class Spy(orig):
        def __init__(self, opt, fn):
            super().__init__(opt, fn)
            opt_lr[0] = lambda: opt.param_groups[0]["lr"]
    torch.optim.lr_scheduler.LambdaLR = Spy
    try:
        ids = [[1, 2, 3, 4]] * 40
        tr = ntp_lm.train_lm(m, ids, 0, epochs=2, batch=4, lr=1e-3, warmup=0.1, device="cpu")
    finally:
        torch.optim.lr_scheduler.LambdaLR = orig
    assert tr["steps"] == 20 and tr["epochs"] == 2
    assert lrs[0] == pytest.approx(5e-4) and lrs[1] == pytest.approx(1e-3)      # 2 warmup steps
    assert lrs[-1] == pytest.approx(1e-3 * 1 / 18) and all(a >= b for a, b in zip(lrs[1:], lrs[2:]))


def pe_tree(root):
    for arm in ("maple", "maple-ft"):
        for s, run in ((0, "lam0"), (1, "lam0_seed1")):
            d = root / "quota_sweep" / "eps4.0" / arm / run
            d.mkdir(parents=True)
            for t in range(3):
                pd.DataFrame({"text": random_texts(12, seed=100 * s + 10 * t + (arm == "maple"))}).to_csv(
                    d / f"round_{t}.csv", index=False)
            (d / "metrics.jsonl").write_text("{}\n{}\n{}\n")
            (d / "DONE").write_text("x")


def test_run_and_summary(tmp_path, capsys):
    model = make_tiny_gpt(tmp_path / "m")
    data = tmp_path / "data"
    pe_tree(data)
    pd.DataFrame({"text": random_texts(50, 7)}).to_csv(data / "priv.csv", index=False)
    pd.DataFrame({"text": random_texts(10, 9)}).to_csv(data / "test.csv", index=False)
    args = ["run", "--pe_root", str(data / "quota_sweep" / "eps4.0"), "--runs", "maple/*", "maple-ft/*",
            "--rounds", "0", "last", "--csv", f"real={data / 'priv.csv'}", "--n", "20", "--sample_seeds", "0",
            "--test_csv", str(data / "test.csv"), "--out", str(tmp_path / "out"), "--model", model,
            "--variants", "len16", "--epochs", "1", "--batch", "4", "--lr", "1e-3"]
    ntp_lm.main(args)
    out = tmp_path / "out"
    z = json.loads((out / "zeroshot" / "base" / "result.json").read_text())
    r = json.loads((out / "quota_sweep/eps4.0/maple/lam0/round2/len16-ts42/result.json").read_text())
    assert z["kind"] == "zeroshot" and r["round"] == 2 and r["is_last"] and r["train_max_len"] == 16
    assert r["n_train_texts"] == 12 and r["steps"] == 3 and (out / "real/n20_s0/len16-ts42/per_text.csv").exists()
    assert len(list(out.rglob("result.json"))) == 1 + 2 * 2 * 2 + 1            # zero-shot, 2 arms x 2 seeds x 2 rounds, real
    capsys.readouterr()
    ntp_lm.main(args)                                                           # resumable: nothing left
    assert "0 to run" in capsys.readouterr().out
    ntp_lm.main(["summary", "--out", str(out)])
    R = pd.read_csv(out / "runs.csv")
    assert np.allclose(R["gain"], z["loss"] - R["loss"])
    P = pd.read_csv(out / "paired.csv")
    assert len(P) == 4 and np.allclose(P["ft_minus_t5"], P["maple-ft"] - P["maple"])
    assert "zero-shot loss" in (out / "NTPLM.md").read_text()


def test_bad_variant():
    with pytest.raises(SystemExit):
        ntp_lm.parse(["run", "--test_csv", "x", "--out", "y", "--variants", "tok"])
