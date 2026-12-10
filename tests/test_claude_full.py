"""annotator_check/claude_full.py on a fake bioRxiv data tree (quota_sweep maple / maple-ft / maple-ftwc and Aug-PE
runs), with annotate_claude.py's batch path on a fake client in between: export -> submit in waves -> fetch ->
analyze. The fake Claude returns the stored Qwen label, so Claude and Qwen must agree exactly where no call failed."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from blindness.schema import BIORXIV_SCHEMA, DATASET, word_count_bin

pytestmark = pytest.mark.skipif(DATASET != "biorxiv", reason="fake tree uses the bioRxiv schema")
ATTRS = list(BIORXIV_SCHEMA)
BLIND = ["word_count", "sample_size", "dominant_data_type"]


def text(i, tag):
    return f"{tag} abstract {i} " + "gene " * (i % 120)


def labels(rng, n, shift):
    """Labels drawn from options shift .. shift + 2 (shift 1 = the test distribution)."""
    return {a: rng.choice(c[shift:shift + 3], n) for a, c in BIORXIV_SCHEMA.items()}


def write_run(d, rounds, rng, shift, shared, test, tag, blind=True):
    from vote_correction import jsd
    d.mkdir(parents=True)
    lines = []
    for t in rounds:
        n = 40
        if t == 0:                                  # shared pool texts: one label per text, as for one annotator
            df = shared.copy()
        else:
            df = pd.DataFrame({"text": [text(i, f"{tag}-r{t}") for i in range(n)]})
            for a, v in labels(rng, n, shift).items():
                df[f"eval_{a}"] = v
        df.to_csv(d / f"round_{t}.csv", index=False)
        m = {"round": t}
        for a in ATTRS:
            m[f"jsd_{a}"] = jsd(df[f"eval_{a}"].to_numpy(object), test[f"ref_{a}"].to_numpy(object))
        m["jsd_word_count"] = jsd(word_count_bin(df["text"]), word_count_bin(test["text"]))
        allk = ATTRS + ["word_count"]
        m["jsd_mean"] = float(np.mean([m[f"jsd_{a}"] for a in allk]))
        m["jsd_blind_mean"] = float(np.mean([m[f"jsd_{a}"] for a in BLIND]))
        m["jsd_other_mean"] = float(np.mean([m[f"jsd_{a}"] for a in allk if a not in BLIND]))
        lines.append(json.dumps(m))
    (d / "metrics.jsonl").write_text("\n".join(lines))
    (d / "DONE").write_text("x")
    if blind:
        (d / "cells.json").write_text(json.dumps({"blind": BLIND}))


def pool(rng, tag):
    df = pd.DataFrame({"text": [text(i, tag) for i in range(40)]})
    for a, v in labels(rng, 40, 1).items():
        df[f"eval_{a}"] = v
    return df


def make_data(tmp):
    rng = np.random.default_rng(0)
    data = tmp / "PE-metadata"
    test = pd.DataFrame({"text": [text(i, "real") for i in range(120)]})
    for a, v in labels(rng, 120, 1).items():
        test[f"ref_{a}"] = v
        test[a] = v                                              # "MAPLE's Gemini labels" = Qwen's here
    test["ref_word_count"] = word_count_bin(test["text"])
    (data / "quota_sweep").mkdir(parents=True)
    test.to_csv(data / "quota_sweep" / "test_ref_qwen.csv", index=False)
    shared = pool(rng, "pool")                                   # round 0 shared by the arms of one seed
    for fam, shift in [("maple", 4), ("maple-ft", 1), ("maple-ftwc", 2)]:
        for s in range(3):
            name = "lam0" if s == 0 else f"lam0_seed{s}"
            write_run(data / "quota_sweep" / "eps4.0" / fam / name, range(3), rng, shift, shared, test,
                      f"{fam}-{s}")
    for fam, shift in [("augpe", 4), ("augpe-ft", 1)]:
        for s in range(3):
            write_run(data / fam / "eps4.0" / f"seed{s}", range(4), rng, shift, pool(rng, f"{fam}{s}p"), test,
                      f"{fam}-{s}", blind=False)
    (data / "quota_sweep" / "eps4.0" / "maple" / "lam0_seed3").mkdir()           # unfinished: skipped
    return data, test


class QueueClient:
    """Fake client whose batches stay 'in_progress' until ended() is called."""
    def __init__(self, answer):
        from tests.test_annotate_claude import FakeClient
        self.inner = FakeClient(answer)
        self.messages = self
        self.batches = self
        self.open = set()

    def create(self, **params):
        return self.inner.create(**params)

    def ended(self):
        self.open.clear()

    def __getattr__(self, k):
        return getattr(self.inner.batches, k)

    def create_batch(self, requests):
        b = self.inner.batches.create(requests)
        self.open.add(b.id)
        return b

    def retrieve(self, bid):
        n = len(self.inner.batches.store[bid])
        if bid in self.open:
            return NS(processing_status="in_progress",
                      request_counts=NS(processing=n, succeeded=0, errored=0, canceled=0, expired=0))
        return self.inner.batches.retrieve(bid)


def test_export_annotate_analyze(tmp_path, monkeypatch, capsys):
    import annotate_claude as C
    from annotator_check import claude_full as F
    from tests.test_annotate_claude import fake_maple
    data, test = make_data(tmp_path)
    out = tmp_path / "claude_full"

    # export: first and last round of every finished run + the test set, deduplicated
    F.main(["export", "--data", str(data), "--out", str(out), "--rounds", "first_last"])
    T = pd.read_csv(out / "texts_first_last.csv")
    info = json.loads((out / "export_first_last.json").read_text())
    assert info["runs"] == 15 and info["run_rounds"] == 30 and "lam0_seed3" in capsys.readouterr().out
    # round 0: 40 shared texts (9 maple runs) + 6 Aug-PE pools of 40; last rounds 15 x 40; test 120
    assert len(T) == 40 + 6 * 40 + 15 * 40 + 120 and T.tid.is_unique and (T.kind == "test").sum() == 120
    assert T.tid.str.startswith("t").all()

    # a "pilot" file labelled by text (no tid): its texts are not exported again
    truth = {}
    for f in sorted(data.rglob("round_*.csv")):
        df = pd.read_csv(f)
        for r in df.itertuples():
            truth[r.text] = {a: getattr(r, f"eval_{a}") for a in ATTRS}
    for r in test.itertuples():
        truth[r.text] = {a: getattr(r, f"ref_{a}") for a in ATTRS}
    mid = sorted(data.rglob("eps4.0/augpe/eps4.0/seed0/round_1.csv")) or [data / "augpe/eps4.0/seed0/round_1.csv"]
    pilot = pd.read_csv(mid[0]).head(10)
    for a in ATTRS:
        pilot[f"map_{a}"] = pilot[f"eval_{a}"]
    pilot[["text"] + [f"map_{a}" for a in ATTRS]].to_csv(tmp_path / "pilot_claude.csv", index=False)
    F.main(["export", "--data", str(data), "--out", str(out), "--rounds", "middle", "--eps", "4.0",
            "--families", "maple", "maple-ft", "augpe*", "--skip_labelled", str(tmp_path / "pilot_claude.csv")])
    M = pd.read_csv(out / "texts_middle.csv")
    assert len(M) == 6 * 40 + 6 * 2 * 40 - 10 and not set(M.tid) & set(T.tid)    # no test, no earlier texts

    # annotate texts_first_last.csv in waves; refusals for the "Infectious Disease" texts of one last round
    hit = pd.read_csv(data / "quota_sweep/eps4.0/maple-ft/lam0_seed1/round_2.csv")
    refuse = set(hit.text[hit.eval_disease_mention == "Infectious Disease"])
    assert len(refuse) >= 3

    def answer(prompt):
        t = prompt.split("Text: ", 1)[1].rsplit("\nJSON:", 1)[0]
        return ("", "refusal") if t in refuse else (json.dumps(truth[t]), "end_turn")
    fake = QueueClient(answer)
    monkeypatch.setattr(C, "MAX_BATCH_REQUESTS", 200)
    maple = fake_maple(tmp_path)
    common = ["--csv", str(out / "texts_first_last.csv"), "--out", str(out / "claude_first_last.csv"),
              "--maple_dir", str(maple)]
    batches_api = NS(create=fake.create_batch, retrieve=fake.retrieve, results=fake.inner.batches.results)
    fake.messages = NS(create=fake.create, batches=batches_api)
    C.main(["submit", *common, "--max_queue", "500"], client=fake)
    printed = capsys.readouterr().out
    assert "sending 500 of" in printed and "rows not sent yet" in printed
    assert sum(len(fake.inner.batches.store[b]) for b in fake.inner.batches.created) == 500
    C.main(["submit", *common, "--max_queue", "500"], client=fake)                 # queue still full
    assert sum(len(fake.inner.batches.store[b]) for b in fake.inner.batches.created) == 500
    fake.ended()
    C.main(["status", "--out", str(out / "claude_first_last.csv")], client=fake)    # no --csv needed
    assert "unfetched: 3 batches, 3 ended" in capsys.readouterr().out
    C.main(["submit", *common, "--max_queue", "500"], client=fake)
    fake.ended()
    C.main(["fetch", *common], client=fake)
    printed = capsys.readouterr().out
    n = len(T)
    assert f"{n - len(refuse & set(T.text))} ok, {len(refuse & set(T.text))} failed" in printed

    # analyze: Claude labels from the batch output and the "pilot" (joined by text)
    F.main(["analyze", "--data", str(data), "--out", str(out), "--labels", str(tmp_path / "pilot_claude.csv"),
            str(out / "claude_first_last.csv"), "--floor_splits", "3"])
    a = out / "analysis"
    K = pd.read_csv(a / "metrics_check.csv")
    assert len(K) > 0 and K.absdiff.max() < 1e-9                    # Qwen JSD here == the loop's metrics.jsonl
    Cv = pd.read_csv(a / "coverage.csv")
    assert Cv[Cv["round"].isin([0]) | Cv.is_last].claude_jsd.all()
    assert not Cv[(Cv.family == "maple") & (Cv["round"] == 1)].claude_jsd.any()   # middle rounds: not labelled yet
    J = pd.read_csv(a / "jsd_rounds.csv")
    W = J.pivot_table(index=["family", "seed", "round", "attribute"], columns="annotator", values="jsd").dropna()
    FR = pd.read_csv(a / "failures.csv")
    assert FR[["family", "seed", "round", "failed"]].values.tolist() == [["maple-ft", 1, 2, len(refuse)]]
    W = W.reset_index()
    hit_run = (W.family == "maple-ft") & (W.seed == 1) & (W["round"] == 2)
    assert np.allclose(W[~hit_run].claude, W[~hit_run].qwen)       # same labels -> same JSD
    assert not np.allclose(W[hit_run & (W.attribute == "disease_mention")].claude,
                           W[hit_run & (W.attribute == "disease_mention")].qwen)
    P = pd.read_csv(a / "paired.csv")
    assert {"ft - t5", "ftwc - t5", "ftwc - ft", "augpe-ft - augpe"} <= set(P.pair)
    ft = P[(P.pair == "ft - t5") & (P.attribute == "blind_mean")].iloc[0]
    assert ft.qwen_mean < 0 and ft.claude_mean < 0 and ft.verdict == "both better"
    assert not P.verdict.isin(["opposite"]).any()
    A = pd.read_csv(a / "agreement.csv")
    assert np.allclose(A[A.pair == "claude vs qwen"].kappa.dropna(), 1.0)
    assert np.allclose(A[A.pair == "qwen vs test csv"].kappa.dropna(), 1.0)
    FL = pd.read_csv(a / "failed_labels.csv")
    top = FL[FL.attribute == "disease_mention"].iloc[0]
    assert top.qwen_label == "Infectious Disease" and top.share_failed == 1.0
    md = (a / "REPORT.md").read_text()
    assert md.startswith("# Claude relabel, biorxiv") and "reproduces the loop's numbers" in md
    assert "eps 4.0: ft - t5" in md and "**opposite**" not in md and "| disease_mention | Infectious Disease |" in md
    CU = pd.read_csv(a / "curves.csv")
    assert set(CU[CU.annotator == "claude"]["round"]) == {0, 2, 3}               # first / last rounds only
