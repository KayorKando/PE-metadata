"""annotator_check/gemini_pilot.py and the token accounting of annotate_gemini.py, on a fake bioRxiv run tree with a
fake Gemini: sample -> annotate -> analyze. When the fake Gemini returns the stored Qwen label, both annotators must
give identical JSD, kappa 1 and the same sign; the paired difference is checked by hand for one attribute."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from blindness.schema import BIORXIV_SCHEMA, DATASET

pytestmark = pytest.mark.skipif(DATASET != "biorxiv", reason="fake tree uses the bioRxiv schema")
ATTRS = list(BIORXIV_SCHEMA)


def make_tree(tmp, n_rows=60, seeds=(0, 1, 2)):
    rng = np.random.default_rng(0)
    root = tmp / "sweep"
    k = 0
    for arm_dir, shift in [("maple", 0), ("maple-ft", 1)]:
        for s in seeds:
            d = root / arm_dir / ("lam0" if s == 0 else f"lam0_seed{s}")
            d.mkdir(parents=True)
            (d / "DONE").write_text("x")
            (d / "metrics.jsonl").write_text("\n".join(json.dumps({"round": t}) for t in range(5)))
            (d / "cells.json").write_text(json.dumps({"blind": ["word_count", "sample_size", "dominant_data_type"]}))
            df = pd.DataFrame({"text": [f"doc {k + i} cell gene" for i in range(n_rows)]})
            k += n_rows
            for a, c in BIORXIV_SCHEMA.items():       # ft arm: labels shifted toward the test distribution
                df[f"eval_{a}"] = rng.choice(c[shift:shift + 3], n_rows)
            df.to_csv(d / "round_4.csv", index=False)
            pd.DataFrame({"text": ["stale"]}).to_csv(d / "round_3.csv", index=False)
    unfinished = root / "maple" / "lam0_seed3"
    unfinished.mkdir()
    (unfinished / "metrics.jsonl").write_text("{}")
    test = pd.DataFrame({"text": [f"real {i} protein" for i in range(80)]})
    for a, c in BIORXIV_SCHEMA.items():
        test[f"ref_{a}"] = rng.choice(c[1:4], 80)
        test[a] = test[f"ref_{a}"]                     # "MAPLE's Gemini labels" = Qwen's here
    test.to_csv(tmp / "test_ref.csv", index=False)
    ue = tmp / "MAPLE" / "biorxiv" / "utility_eval"
    ue.mkdir(parents=True)
    (ue / "extract_metadata.py").write_text("def annotate_features_prompt(text):\n    return 'PROMPT::' + text\n")
    return root


def test_pilot_end_to_end(tmp_path, monkeypatch, capsys):
    import annotate_gemini
    from annotator_check import gemini_pilot as G
    root = make_tree(tmp_path)
    out = tmp_path / "pilot"
    G.main(["sample", "--root", str(root), "--test_ref", str(tmp_path / "test_ref.csv"), "--out", str(out),
            "--seeds", "0", "1", "2", "3", "--n", "40", "--n_test", "50"])
    s = pd.read_csv(out / "sample.csv")
    assert (s.kind == "survivor").sum() == 2 * 3 * 40 and (s.kind == "test").sum() == 50     # seed 3 unfinished
    assert set(s[s.kind == "survivor"]["round"]) == {4} and s.text.is_unique
    meta = json.loads((out / "sample.json").read_text())
    assert meta["blind"] == ["sample_size", "dominant_data_type"] and len(meta["runs"]) == 6

    # fake Gemini: returns the stored Qwen label of the text; one text fails once (bad JSON), then works
    qwen = {r.text: {a: getattr(r, f"qwen_{a}") for a in ATTRS} for r in s.itertuples()}
    flaky = {s.text.iloc[3]: 1}

    def call(prompt):
        text = prompt.split("PROMPT::", 1)[1]
        if flaky.get(text):
            flaky[text] -= 1
            return "not json", {"prompt": 10, "output": 1}
        return json.dumps(qwen[text]), {"prompt": 100, "output": 20, "thoughts": None}
    monkeypatch.setattr(annotate_gemini.time, "sleep", lambda x: None)
    monkeypatch.setattr(sys, "argv", ["x", "--csv", str(out / "sample.csv"), "--maple_dir", str(tmp_path / "MAPLE"),
                                      "--out", str(out / "sample_gemini.csv"), "--workers", "4"])
    annotate_gemini.main(call=call)
    printed = capsys.readouterr().out
    n = len(s)
    assert f"input {100 * n + 10:,}" in printed and f"output {20 * n + 1:,}" in printed
    cache = [json.loads(l) for l in (out / "sample_gemini.csv.jsonl").read_text().splitlines()]
    assert sum(r["usage"]["prompt"] for r in cache) == 100 * n + 10

    G.main(["analyze", "--out", str(out), "--floor_splits", "5"])
    J = pd.read_csv(out / "jsd.csv")
    w = J.pivot_table(index=["arm", "seed", "attribute"], columns="annotator", values="jsd")
    assert np.allclose(w["gemini"], w["qwen"])                       # same labels -> same JSD
    P = pd.read_csv(out / "paired.csv")
    assert set(P.attribute) == set(ATTRS) | {"blind_mean", "other_mean", "all_mean"}
    assert (P.n_seeds == 3).all() and (P.comparison == "ft - t5").all()
    # by hand: research_goal, Qwen labels
    from vote_correction import jsd
    test = s[s.kind == "test"]
    d = []
    for seed in (0, 1, 2):
        v = {arm: jsd(s[(s.arm == arm) & (s.seed == seed)]["qwen_research_goal"].to_numpy(),
                      test["qwen_research_goal"].to_numpy()) for arm in ("t5", "ft")}
        d.append(v["ft"] - v["t5"])
    row = P[(P.annotator == "qwen") & (P.attribute == "research_goal")].iloc[0]
    assert np.isclose(row["mean"], np.mean(d))
    bm = J[(J.attribute == "blind_mean") & (J.annotator == "qwen") & (J.arm == "ft") & (J.seed == 1)].jsd.iloc[0]
    parts = J[J.attribute.isin(["sample_size", "dominant_data_type"]) & (J.annotator == "qwen") & (J.arm == "ft")
              & (J.seed == 1)].jsd
    assert np.isclose(bm, parts.mean())
    A = pd.read_csv(out / "agreement.csv")
    assert np.allclose(A[A.pair == "gemini vs qwen"].kappa.dropna(), 1.0)
    assert set(A.set) == {"test", "survivors t5", "survivors ft"}
    md = (out / "PILOT.md").read_text()
    assert "| sample_size * |" in md and "**no**" not in md and "## 3. Tokens" in md
    assert "Failed Gemini calls: 0 survivors, 0 test" in md


def test_annotate_one_failure_keeps_usage(monkeypatch):
    import annotate_gemini
    monkeypatch.setattr(annotate_gemini.time, "sleep", lambda x: None)
    r = annotate_gemini.annotate_one(7, "t", lambda text: text, lambda p: ("{bad", {"prompt": 5, "output": 2}),
                                     retries=3)
    assert r["error"].startswith("JSONDecodeError") and r["usage"] == {"prompt": 15, "output": 6}
    r = annotate_gemini.annotate_one(8, "t", lambda text: text, lambda p: json.dumps({"sample_size": "x"}))
    assert r["labels"]["sample_size"] == "x" and "usage" not in r          # plain-text callers still work
