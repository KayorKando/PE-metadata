"""gen_round0.load_api: MAPLE's API builds its own vllm.LLM; with --tp > 1 that call gets tensor_parallel_size, without
editing MAPLE's code. A fake MAPLE module stands in (pe_data.import_maple returns a registered MAPLE module as is)."""
import sys
import types

import gen_round0


def fake_maple():
    calls = []

    def LLM(**kw):
        calls.append(kw)
        return "engine"

    mod = types.ModuleType("MAPLE")
    mod.LLM = LLM

    class API:                      # as MAPLE's: looks LLM up in its module's globals at construction
        def __init__(self, model_id, *a, **k):
            self.llm = sys.modules["MAPLE"].LLM(model=model_id, max_model_len=32768)

    mod.API = API
    return mod, calls


def test_load_api_tp(monkeypatch, tmp_path):
    mod, calls = fake_maple()
    monkeypatch.setitem(sys.modules, "MAPLE", mod)
    gen_round0.load_api(str(tmp_path), tp=1)("Qwen/Qwen2.5-7B-Instruct")
    assert calls[-1] == {"model": "Qwen/Qwen2.5-7B-Instruct", "max_model_len": 32768}
    gen_round0.load_api(str(tmp_path), tp=2)("/m/Qwen2.5-32B-Instruct")
    assert calls[-1] == {"model": "/m/Qwen2.5-32B-Instruct", "max_model_len": 32768, "tensor_parallel_size": 2}
