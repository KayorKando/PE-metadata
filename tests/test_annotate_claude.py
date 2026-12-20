"""annotate_claude.py with a fake Anthropic client (no network, no key): request parameters, token prices, the sync
path through gemini_pilot analyze, and the batch path (submit -> status -> fetch -> retry of failed rows)."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from blindness.schema import BIORXIV_SCHEMA, DATASET

pytestmark = pytest.mark.skipif(DATASET != "biorxiv", reason="fake data use the bioRxiv schema")
ATTRS = list(BIORXIV_SCHEMA)


def prompt_of(params):
    c = params["messages"][0]["content"]
    return c if isinstance(c, str) else "".join(b["text"] for b in c)


def message(text, stop="end_turn", read=100, write=0, inp=50, out=20):
    usage = NS(input_tokens=inp, cache_creation_input_tokens=write, cache_read_input_tokens=read, output_tokens=out,
               cache_creation=NS(ephemeral_1h_input_tokens=write, ephemeral_5m_input_tokens=0))
    return NS(content=[NS(type="text", text=text)], stop_reason=stop, usage=usage)


class APIConnectionError(Exception):          # same class name as the SDK's: annotate_claude matches on the name
    pass


class FakeBatches:
    """fail: one entry per create call, None (ok), "lost" (batch created, response lost) or "down" (not created)."""
    def __init__(self, owner):
        self.owner, self.store, self.created, self.when, self.fail = owner, {}, [], {}, []

    def create(self, requests):
        mode = self.fail.pop(0) if self.fail else None
        if mode == "down":
            raise APIConnectionError("Server disconnected without sending a response.")
        bid = f"msgbatch_{len(self.created) + 1}"
        self.store[bid] = list(requests)
        self.created.append(bid)
        self.when[bid] = datetime.now(timezone.utc)
        if mode == "lost":
            raise APIConnectionError("Server disconnected without sending a response.")
        return NS(id=bid)

    def retrieve(self, bid):
        n = len(self.store[bid])
        return NS(id=bid, created_at=self.when[bid], processing_status="ended",
                  request_counts=NS(processing=0, succeeded=n, errored=0, canceled=0, expired=0))

    def list(self, limit=20):
        return [self.retrieve(b) for b in reversed(self.created)]

    def results(self, bid):
        for r in self.store[bid]:
            yield NS(custom_id=r["custom_id"], result=self.owner.batch_result(r))


class FakeClient:
    """answer(prompt) -> (text, stop_reason). batch_fail: custom_id -> 'errored' / 'expired' / 'badjson' (once)."""
    def __init__(self, answer, batch_fail=None):
        self.answer, self.batch_fail = answer, dict(batch_fail or {})
        self.calls = []
        self.messages = self
        self.batches = FakeBatches(self)

    def create(self, **params):
        self.calls.append(params)
        return message(*self.answer(prompt_of(params)))

    def count_tokens(self, **params):
        return NS(input_tokens=len(prompt_of(params)) // 4)

    def batch_result(self, req):
        kind = self.batch_fail.pop(req["custom_id"], None)
        if kind in ("errored", "expired"):
            return NS(type=kind, error="server error" if kind == "errored" else "")
        if kind == "badjson":
            return NS(type="succeeded", message=message('{"primary_research_area": "Gen', stop="max_tokens"))
        return NS(type="succeeded", message=message(*self.answer(prompt_of(req["params"]))))


def labels_for(text):
    return {a: c[len(text) % len(c)] for a, c in BIORXIV_SCHEMA.items()}


def fake_maple(tmp):
    ue = tmp / "MAPLE" / "biorxiv" / "utility_eval"
    ue.mkdir(parents=True)
    (ue / "extract_metadata.py").write_text(
        "def annotate_features_prompt(text):\n    return 'INSTRUCTIONS long enough\\nText: ' + text + '\\nJSON:'\n")
    return tmp / "MAPLE"


def args_ns(**kw):
    base = dict(model="claude-haiku-5-5", max_tokens=1024, thinking="disabled", effort=None, json_schema=True,
                cache_ttl="1h", price_in=0.10, price_out=0.50)
    return NS(**{**base, **kw})


def test_build_params():
    import annotate_claude as C
    fn = lambda text: "INSTR\n" + text + "\nEND"           # noqa: E731
    prefix = C.text_prefix(fn)
    assert prefix == "INSTR\n"
    prompt = fn("an abstract")
    p = C.build_params(prompt, args_ns(), prefix)
    blocks = p["messages"][0]["content"]
    assert prompt_of(p) == prompt and blocks[0]["text"] == prefix
    assert blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"} and "cache_control" not in blocks[1]
    assert p["thinking"] == {"type": "disabled"} and "temperature" not in p and "top_p" not in p
    sch = p["output_config"]["format"]["schema"]
    assert p["output_config"]["format"]["type"] == "json_schema" and "effort" not in p["output_config"]
    assert sch["required"] == ATTRS and sch["additionalProperties"] is False
    assert all(v == {"type": "string"} for v in sch["properties"].values())
    assert C.build_params(prompt, args_ns(cache_ttl="5m"), prefix)["messages"][0]["content"][0]["cache_control"] == \
        {"type": "ephemeral"}
    assert C.build_params(prompt, args_ns(cache_ttl="off"), prefix)["messages"][0]["content"] == prompt
    p2 = C.build_params(prompt, args_ns(thinking="adaptive", json_schema=False, effort="low"), prefix)
    assert "thinking" not in p2 and p2["output_config"] == {"effort": "low"}
    # a prompt whose start differs from the sentinel prompt (e.g. dedent changed it): one plain block
    assert C.build_params("other " + prompt, args_ns(), prefix)["messages"][0]["content"] == "other " + prompt
    assert C.text_prefix(lambda text: text + text) is None


def test_usage_and_price():
    import annotate_claude as C
    u = C.usage_of(message("{}", read=0, write=1000, inp=100, out=50), "1h")
    assert u == {"input": 100, "cache_write_5m": 0, "cache_write_1h": 1000, "cache_read": 0, "output": 50,
                 "prompt": 1100}
    assert np.isclose(C.row_usd(u, 0.10, 0.50, batch=True), 0.5 * ((100 + 2 * 1000) * 0.10 + 50 * 0.50) / 1e6)
    u = C.usage_of(message("{}", read=900, write=0, inp=100, out=50), "1h")
    assert np.isclose(C.row_usd(u, 0.10, 0.50, batch=False), ((100 + 0.1 * 900) * 0.10 + 50 * 0.50) / 1e6)
    no_breakdown = NS(content=[], stop_reason="end_turn",
                      usage=NS(input_tokens=1, cache_creation_input_tokens=7, cache_read_input_tokens=0, output_tokens=1))
    assert C.usage_of(no_breakdown, "5m")["cache_write_5m"] == 7
    assert C.parse_labels('Here it is:\n{"sample_size": "x"} thanks')["sample_size"] == "x"


def test_sync_through_pilot_analyze(tmp_path, capsys):
    import annotate_claude as C
    from annotator_check import gemini_pilot as G
    from tests.test_gemini_pilot import make_tree
    root = make_tree(tmp_path)
    out = tmp_path / "pilot"
    G.main(["sample", "--root", str(root), "--test_ref", str(tmp_path / "test_ref.csv"), "--out", str(out),
            "--seeds", "0", "1", "2", "--n", "30", "--n_test", "40"])
    s = pd.read_csv(out / "sample.csv")
    qwen = {r.text: {a: getattr(r, f"qwen_{a}") for a in ATTRS} for r in s.itertuples()}
    flaky = {s.text.iloc[2]: 1}

    def answer(prompt):                                    # make_tree's MAPLE prompt is 'PROMPT::' + text
        text = prompt.split("PROMPT::", 1)[1]
        if flaky.get(text):
            flaky[text] -= 1
            return "I cannot label this.", "end_turn"
        return json.dumps(qwen[text]), "end_turn"
    fake = FakeClient(answer)
    common = ["--csv", str(out / "sample.csv"), "--out", str(out / "sample_claude.csv"),
              "--maple_dir", str(tmp_path / "MAPLE")]
    C.main(["sync", *common, "--limit", "5"], client=fake)
    assert len(fake.calls) == 6                            # 5 rows, one retried
    C.main(["sync", *common, "--workers", "3"], client=fake)
    assert len(fake.calls) == len(s) + 1                   # resumed: the first 5 rows were not sent again
    printed = capsys.readouterr().out
    assert f"{len(s)} ok, 0 failed" in printed
    cache = [json.loads(l) for l in (out / "sample_claude.csv.jsonl").read_text().splitlines()]
    retried = next(r for r in cache if r["idx"] == 2)
    assert retried["usage"]["output"] == 40 and np.isclose(retried["usage"]["usd"], 2 * C.row_usd(
        {"input": 50, "cache_read": 100, "output": 20}, 0.10, 0.50, batch=False))
    G.main(["analyze", "--out", str(out), "--annotated", "sample_claude.csv", "--name", "claude",
            "--floor_splits", "3"])
    J = pd.read_csv(out / "jsd.csv")
    w = J.pivot_table(index=["arm", "seed", "attribute"], columns="annotator", values="jsd")
    assert set(J.annotator) == {"qwen", "claude"} and np.allclose(w["claude"], w["qwen"])
    A = pd.read_csv(out / "agreement.csv")
    assert np.allclose(A[A.pair == "claude vs qwen"].kappa.dropna(), 1.0)
    md = (out / "PILOT.md").read_text()
    assert md.startswith("# Claude check") and "Failed Claude calls: 0 survivors, 0 test" in md
    assert "Price as billed" in md and "| Claude vs test CSV labels |" in md and "**no**" not in md


def test_batch_submit_status_fetch_retry(tmp_path, monkeypatch, capsys):
    import annotate_claude as C
    maple = fake_maple(tmp_path)
    df = pd.DataFrame({"text": [f"abstract number {i} " + "x" * i for i in range(30)], "other": range(30)})
    df.to_csv(tmp_path / "in.csv", index=False)
    fake = FakeClient(lambda p: (json.dumps(labels_for(p.split("Text: ", 1)[1].rsplit("\nJSON:", 1)[0])), "end_turn"),
                      batch_fail={"r5": "errored", "r7": "badjson", "r9": "expired"})
    monkeypatch.setattr(C, "MAX_BATCH_REQUESTS", 10)
    common = ["--csv", str(tmp_path / "in.csv"), "--out", str(tmp_path / "out.csv"), "--maple_dir", str(maple)]

    C.main(["submit", *common], client=fake)
    assert len(fake.calls) == 1                            # preflight: row 0 as an ordinary request
    assert len(fake.batches.created) == 3                  # rows 1-29 in chunks of <= 10
    req = fake.batches.store["msgbatch_1"][0]
    assert req["custom_id"] == "r1" and req["params"]["thinking"] == {"type": "disabled"}
    assert req["params"]["messages"][0]["content"][0]["cache_control"]["ttl"] == "1h"
    C.main(["submit", *common], client=fake)               # rows still in unfetched batches are not resent
    assert len(fake.batches.created) == 3
    C.main(["status", *common], client=fake)
    assert "msgbatch_2  ended" in capsys.readouterr().out

    C.main(["fetch", *common], client=fake)
    printed = capsys.readouterr().out
    assert "27 ok, 3 failed, 0 in unfetched batches" in printed
    done = C.read_cache(tmp_path / "out.csv.jsonl")
    assert done[5]["error"].startswith("errored") and done[9]["error"].startswith("expired")
    assert "stop_reason=max_tokens" in done[7]["error"] and "usage" in done[7]
    assert np.isclose(done[3]["usage"]["usd"], C.row_usd(done[3]["usage"], 0.10, 0.50, batch=True))
    assert np.isclose(done[0]["usage"]["usd"], C.row_usd(done[0]["usage"], 0.10, 0.50, batch=False))

    C.main(["submit", *common, "--retry_errors"], client=fake)
    assert len(fake.calls) == 2 and len(fake.batches.created) == 4      # row 5 as preflight, rows 7 and 9 batched
    assert [r["custom_id"] for r in fake.batches.store["msgbatch_4"]] == ["r7", "r9"]
    C.main(["fetch", *common], client=fake)
    assert "30 ok, 0 failed" in capsys.readouterr().out
    res = pd.read_csv(tmp_path / "out.csv")
    assert len(res) == 30 and list(res["other"]) == list(range(30))
    for i in (0, 7, 29):
        assert {a: res.loc[i, f"map_{a}"] for a in ATTRS} == labels_for(df.text[i])
    st = json.loads((tmp_path / "out.csv.batches.json").read_text())
    assert all(b["fetched"] for b in st["batches"]) and st["batches"][0]["settings"]["model"] == "claude-haiku-5-5"


def test_count_dry_run_and_fatal(tmp_path, capsys):
    import annotate_claude as C
    maple = fake_maple(tmp_path)
    pd.DataFrame({"text": [f"text {i} " * 50 for i in range(40)]}).to_csv(tmp_path / "in.csv", index=False)
    common = ["--csv", str(tmp_path / "in.csv"), "--out", str(tmp_path / "o.csv"), "--maple_dir", str(maple)]
    fake = FakeClient(lambda p: ("{}", "end_turn"))
    C.main(["count", *common, "--limit", "5"], client=fake)
    out = capsys.readouterr().out
    assert "5 rows counted" in out and "whole CSV (40 rows)" in out and "below the 512-token cache minimum" in out
    assert not fake.calls                                  # counting sends no paid request
    C.main(["submit", *common, "--dry_run"])               # no client, no key needed
    ex = json.loads((tmp_path / "o.csv.request_example.json").read_text())
    assert ex["custom_id"] == "r0" and ex["params"]["model"] == "claude-haiku-5-5"

    class BadRequestError(Exception):
        pass

    def bad(**params):
        raise BadRequestError("thinking.type: invalid")
    fake.create = bad
    with pytest.raises(SystemExit, match="BadRequestError: thinking.type"):
        C.main(["sync", *common], client=fake)
    assert not (tmp_path / "o.csv.jsonl").exists() or not (tmp_path / "o.csv.jsonl").read_text().strip()


def batch_setup(tmp_path, monkeypatch):
    import annotate_claude as C
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    monkeypatch.setattr(C, "MAX_BATCH_REQUESTS", 10)
    maple = fake_maple(tmp_path)
    pd.DataFrame({"text": [f"abstract number {i} " + "x" * i for i in range(30)]}).to_csv(tmp_path / "in.csv", index=False)
    fake = FakeClient(lambda p: (json.dumps(labels_for(p.split("Text: ", 1)[1].rsplit("\nJSON:", 1)[0])), "end_turn"))
    common = ["--csv", str(tmp_path / "in.csv"), "--out", str(tmp_path / "out.csv"), "--maple_dir", str(maple)]
    return C, fake, common


def test_lost_batch_create_is_adopted_not_resent(tmp_path, monkeypatch, capsys):
    C, fake, common = batch_setup(tmp_path, monkeypatch)
    fake.batches.fail = [None, "lost", "down"]       # batch 2: created but its response lost; batch 3: first try down
    C.main(["submit", *common], client=fake)
    assert fake.batches.created == ["msgbatch_1", "msgbatch_2", "msgbatch_3"]        # no second copy of batch 2
    st = json.loads((tmp_path / "out.csv.batches.json").read_text())
    assert [b["id"] for b in st["batches"]] == fake.batches.created
    assert sorted(i for b in st["batches"] for i in b["rows"]) == list(range(1, 30))  # row 0 was the preflight
    printed = capsys.readouterr().out
    assert "msgbatch_2 has 10 requests and was created after the call: adopting it" in printed
    assert "not created; retry 1/3" in printed
    C.main(["fetch", *common], client=fake)
    assert "30 ok" in capsys.readouterr().out


def test_create_gives_up_after_retries(tmp_path, monkeypatch):
    C, fake, common = batch_setup(tmp_path, monkeypatch)
    fake.batches.fail = [None, "down", "down"]
    with pytest.raises(APIConnectionError):
        C.main(["submit", *common, "--retries", "1"], client=fake)
    st = json.loads((tmp_path / "out.csv.batches.json").read_text())
    assert [b["id"] for b in st["batches"]] == ["msgbatch_1"]                        # saved before the failure


def test_max_batch_mb_cuts_batches():
    import annotate_claude as C
    reqs = [{"custom_id": f"r{i}", "params": {"t": "x" * 1000}} for i in range(10)]
    assert [len(c) for c in C.chunks(iter(reqs), 3500)] == [3, 3, 3, 1]
    assert [len(c) for c in C.chunks(iter(reqs))] == [10]


def test_orphans_and_adopt(tmp_path, monkeypatch, capsys):
    C, fake, common = batch_setup(tmp_path, monkeypatch)
    out = ["--out", str(tmp_path / "out.csv")]
    C.main(["submit", *common], client=fake)
    lost = fake.batches.create(requests=fake.batches.store["msgbatch_2"][:4]).id     # a create whose response was lost
    capsys.readouterr()
    C.main(["orphans", *out], client=fake)
    printed = capsys.readouterr().out
    assert lost in printed and "1 batch(es)" in printed and "msgbatch_1 " not in printed
    C.main(["adopt", *out, "--batch", lost], client=fake)
    st = json.loads((tmp_path / "out.csv.batches.json").read_text())
    assert st["batches"][-1]["id"] == lost and st["batches"][-1]["rows"] == [11, 12, 13, 14]
    assert st["batches"][-1]["adopted"] and not st["batches"][-1]["fetched"]
    with pytest.raises(SystemExit):
        C.main(["adopt", *out, "--batch", lost], client=fake)                       # already there
    C.main(["fetch", *common], client=fake)
    assert "30 ok" in capsys.readouterr().out
