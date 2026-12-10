"""Can this machine reach the Claude Messages API? (2026-12-10 on the Mac: `annotate_claude.py count` worked, every
`sync` request failed with APIConnectionError.)

Prints versions and whether proxy variables are set (not their values, not the key), then sends requests one by one,
without retries, each with its full error chain. The requests add one parameter at a time, so the first failing line
names the cause: network / proxy (all creates fail), or one parameter (thinking, JSON schema, cache, the real prompt).
Cost: five small requests, well under USD 0.01.

    python annotator_check/claude_ping.py                                   # steps 1-5
    python annotator_check/claude_ping.py --csv $P/sample.csv --maple_dir ~/pe-local/PE-metadata/MAPLE   # + step 6
"""
import argparse
import os
import platform
import ssl
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def chain(e, depth=5):
    parts = []
    while e is not None and len(parts) < depth:
        parts.append(f"{type(e).__name__}: {str(e)[:300]}")
        e = e.__cause__ or e.__context__
    return "\n         <- ".join(parts)


def step(name, fn):
    t = time.time()
    try:
        r = fn()
        print(f"[ok]   {name} ({time.time() - t:.1f} s): {r}", flush=True)
        return True
    except Exception as e:
        print(f"[FAIL] {name} ({time.time() - t:.1f} s):\n         {chain(e)}", flush=True)
        return False


def reply(m):
    text = "".join(getattr(b, "text", "") for b in m.content if getattr(b, "type", None) == "text")
    u = m.usage
    return (f"stop={m.stop_reason}, text={text[:60]!r}, in={u.input_tokens}, out={u.output_tokens}, "
            f"cache write={getattr(u, 'cache_creation_input_tokens', 0)}, read={getattr(u, 'cache_read_input_tokens', 0)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--csv", help="optional: also send row 0 with annotate_claude.py's exact parameters")
    p.add_argument("--maple_dir", default=None)
    p.add_argument("--timeout", type=float, default=60)
    args = p.parse_args()

    import importlib
    import anthropic
    http = []
    for mod in ("httpx", "httpx2"):                 # the SDK's HTTP library (name differs between SDK versions)
        try:
            http.append(f"{mod} {importlib.import_module(mod).__version__}")
        except Exception:
            pass
    print(f"python {platform.python_version()} ({sys.executable}), {platform.platform()}")
    print(f"anthropic {anthropic.__version__}, {', '.join(http) or 'no httpx'}, {ssl.OPENSSL_VERSION}")
    proxy = [k for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
             if os.environ.get(k)]
    print(f"proxy variables set: {proxy or 'none'}; NO_PROXY set: {bool(os.environ.get('NO_PROXY') or os.environ.get('no_proxy'))}")
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    print(f"ANTHROPIC_API_KEY: {'set, ' + str(len(key)) + ' characters, starts with sk-ant-: ' + str(key.startswith('sk-ant-')) if key else 'NOT SET'}")
    print(f"ANTHROPIC_BASE_URL: {os.environ.get('ANTHROPIC_BASE_URL') or 'not set (default https://api.anthropic.com)'}\n")
    if not key:
        sys.exit("set ANTHROPIC_API_KEY first")

    c = anthropic.Anthropic(max_retries=0, timeout=args.timeout)
    msg = [{"role": "user", "content": "Reply with the single word ok."}]
    step("1 count_tokens (free)", lambda: f"{c.messages.count_tokens(model=args.model, messages=msg).input_tokens} tokens")
    step("2 create, minimal", lambda: reply(c.messages.create(model=args.model, max_tokens=16, messages=msg)))
    step("3 create + thinking disabled", lambda: reply(c.messages.create(
        model=args.model, max_tokens=16, messages=msg, thinking={"type": "disabled"})))
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
              "additionalProperties": False}
    step("4 create + thinking disabled + JSON schema", lambda: reply(c.messages.create(
        model=args.model, max_tokens=64, messages=msg, thinking={"type": "disabled"},
        output_config={"format": {"type": "json_schema", "schema": schema}})))
    long_prefix = "Background notes for a labelling task. " * 120        # > 512 tokens, so it is cacheable
    blocks = [{"type": "text", "text": long_prefix, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
              {"type": "text", "text": "Reply with the single word ok."}]
    step("5 create + thinking disabled + 1 h cache block", lambda: reply(c.messages.create(
        model=args.model, max_tokens=16, messages=[{"role": "user", "content": blocks}],
        thinking={"type": "disabled"})))
    if args.csv:
        import pandas as pd
        import annotate_claude as C
        fn = C.get_prompt_fn(NS(maple_dir=args.maple_dir))
        text = str(pd.read_csv(args.csv, nrows=1)["text"].iloc[0])
        a = NS(model=args.model, max_tokens=1024, thinking="disabled", effort=None, json_schema=True, cache_ttl="1h")
        params = C.build_params(fn(text=text), a, C.text_prefix(fn))
        step("6 create, annotate_claude.py parameters, row 0", lambda: reply(c.messages.create(**params)))


if __name__ == "__main__":
    main()
