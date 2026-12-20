"""Annotate a CSV of texts with Claude (default claude-haiku-5-5): the second annotator of the pilot and the full relabel.

Same prompt as annotate_gemini.py (bioRxiv: MAPLE's annotate_features_prompt; OpenReview: pe_data.openreview_prompt),
same output (input CSV + map_<attribute> columns) and the same resumable JSONL cache (<out>.jsonl, one line per row,
later lines win), so `annotator_check/gemini_pilot.py analyze --annotated <out name> --name claude` reads it.

Request settings (checked against the Claude API docs on 2026-12-06):
- Thinking off (`thinking: {"type": "disabled"}`). Haiku 5.5 thinks by default; "disabled" is accepted at effort high
  or below, and the default effort (medium) is kept unless --effort is given.
- No temperature: Haiku 5.5 rejects non-default sampling parameters, so labels come at the model default (the Gemini
  labels used temperature 1.0).
- JSON via output_config.format: a JSON schema with one string per content attribute, all required. It fixes the keys
  and guarantees valid JSON, not the values; off-schema values are cleaned later exactly as for Qwen / Gemini
  (blindness.schema.clean_labels). --no_json_schema: prompt only.
- Prompt caching: the prompt is sent as two text blocks, [part before the text | the rest]; the first block (the
  instructions, identical for every row) carries cache_control, 1 h TTL by default because batches run longer than
  5 min. The model sees exactly prompt_fn(text). Haiku 5.5 caches from 512 tokens; shorter prefixes are not cached
  (no error). --cache_ttl off: one plain block.

Subcommands (all take --out; all but status also --csv; bioRxiv count / sync / submit also --maple_dir):
  count   free token count of the first --limit rows (token-counting endpoint, no paid call) and a cost estimate
          for the whole CSV
  sync    one request per row, parallel, resumable: the 20-row check (--limit 20) and small CSVs
  submit  Message Batches API (half price; most batches end within 1 h, at most 24 h). First one ordinary request
          (row check; --no_preflight skips it), then the rest in batches of <= 100,000 requests / ~200 MB.
          Batch ids go to <out>.batches.json. Rows already in a batch that was not fetched yet are not resubmitted.
          Waves: the API counts a batch request toward a per-account queue limit until it is processed (200,000 at the
          lowest tier, 2026-12-10). --max_queue (default 190,000) caps the requests of this <out>'s batches that are
          still processing; rows over the cap stay unsent: run submit again after the running batches ended, or
          use --loop MIN to resubmit every MIN minutes until every row is sent (the process only sleeps meanwhile).
          Batches are cut at --max_batch_mb (default 50 MB: a slow uplink sends each in under a minute). A batch
          create that fails on the connection may still have created the batch, so it is not retried blindly:
          before each retry the account's recent batches are checked, and one of the same size created since the
          call is adopted instead of sending the rows again.
  status  state of the submitted batches (reads only <out>.batches.json; --csv not needed)
  orphans batches of the API account from the last --days days that <out>.batches.json does not hold (e.g. a
          create whose response was lost before this check existed; other outputs such as the pilot show too)
  adopt   --batch ID: add such a batch, once it has ended, to <out>.batches.json (rows from its results'
          custom_ids), so that fetch reads its results instead of paying for the rows again
  fetch   results of ended batches -> cache -> <out>; rerun `submit --retry_errors` for failed or expired rows
The API key is read from ANTHROPIC_API_KEY (not a flag, so it stays out of the shell history).

Cost: every cache line keeps the token counts the API reported ("usage": input, cache_write_5m / _1h, cache_read,
output; "prompt" = all input tokens) and their price in USD ("usd": --price_in / --price_out per 1M tokens, cache
writes x1.25 (5 min) or x2 (1 h), cache reads x0.1, batch x0.5).
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_gemini import ATTRS, load_maple_prompt  # noqa: E402
from blindness.schema import DATASET  # noqa: E402

SENTINEL = "<<<PE_METADATA_TEXT_SLOT>>>"
MAX_BATCH_REQUESTS = 100_000           # API limit per batch
MAX_BATCH_BYTES = 200 * 2 ** 20        # API limit 256 MB; margin for the JSON envelope
# errors after which a batches.create may still have gone through (the batch exists, the response was lost)
TRANSIENT = {"APIConnectionError", "APITimeoutError", "InternalServerError", "OverloadedError", "RateLimitError"}
FATAL = {"AuthenticationError", "PermissionDeniedError", "BadRequestError", "NotFoundError"}


# ---------------- requests ----------------
def text_prefix(prompt_fn):
    """The part of the prompt before the text, if the text appears once; else None (no caching)."""
    p = prompt_fn(text=SENTINEL)
    return p.split(SENTINEL)[0] if p.count(SENTINEL) == 1 else None


def json_schema(attrs=ATTRS):
    return {"type": "object", "properties": {a: {"type": "string"} for a in attrs},
            "required": list(attrs), "additionalProperties": False}


def build_params(prompt, args, prefix):
    """Messages API parameters for one row. Content blocks concatenate to exactly `prompt`."""
    if prefix and args.cache_ttl != "off" and prompt.startswith(prefix) and len(prompt) > len(prefix):
        cc = {"type": "ephemeral", "ttl": "1h"} if args.cache_ttl == "1h" else {"type": "ephemeral"}
        content = [{"type": "text", "text": prefix, "cache_control": cc},
                   {"type": "text", "text": prompt[len(prefix):]}]
    else:
        content = prompt
    params = {"model": args.model, "max_tokens": args.max_tokens, "messages": [{"role": "user", "content": content}]}
    if args.thinking == "disabled":
        params["thinking"] = {"type": "disabled"}
    oc = {}
    if args.json_schema:
        oc["format"] = {"type": "json_schema", "schema": json_schema()}
    if args.effort:
        oc["effort"] = args.effort
    if oc:
        params["output_config"] = oc
    return params


# ---------------- responses ----------------
def _g(obj, key):
    return (getattr(obj, key, 0) or 0) if obj is not None else 0


def usage_of(msg, ttl):
    u = getattr(msg, "usage", None)
    write = _g(u, "cache_creation_input_tokens")
    cc = getattr(u, "cache_creation", None)
    w1h, w5m = _g(cc, "ephemeral_1h_input_tokens"), _g(cc, "ephemeral_5m_input_tokens")
    if w1h + w5m != write:                       # no breakdown reported: attribute writes to the TTL we asked for
        w1h, w5m = (write, 0) if ttl == "1h" else (0, write)
    d = {"input": _g(u, "input_tokens"), "cache_write_5m": w5m, "cache_write_1h": w1h,
         "cache_read": _g(u, "cache_read_input_tokens"), "output": _g(u, "output_tokens")}
    d["prompt"] = d["input"] + w5m + w1h + d["cache_read"]
    return d


def row_usd(u, price_in, price_out, batch):
    tok_in = (u.get("input", 0) + 1.25 * u.get("cache_write_5m", 0) + 2.0 * u.get("cache_write_1h", 0)
              + 0.1 * u.get("cache_read", 0))
    return (0.5 if batch else 1.0) * (tok_in * price_in + u.get("output", 0) * price_out) / 1e6


def message_text(msg):
    return "".join(getattr(b, "text", "") for b in (getattr(msg, "content", None) or [])
                   if getattr(b, "type", None) == "text")


def extract_json(text):
    t = (text or "").strip().replace("```json", "").replace("```", "").strip()
    if not t.startswith("{"):
        i, j = t.find("{"), t.rfind("}")
        if 0 <= i < j:
            t = t[i:j + 1]
    return t


def parse_labels(text):
    labels = json.loads(extract_json(text))
    if not isinstance(labels, dict):
        raise ValueError("not a JSON object")
    return {a: labels.get(a) for a in ATTRS}


def record_from_message(idx, msg, args, batch):
    """Cache record of one response: labels or an error, plus usage (with its price)."""
    text, u = message_text(msg), usage_of(msg, args.cache_ttl)
    u["usd"] = row_usd(u, args.price_in, args.price_out, batch)
    rec = {"idx": idx, "usage": u}
    try:
        rec["labels"] = parse_labels(text)
    except Exception as e:
        rec["error"] = (f"stop_reason={getattr(msg, 'stop_reason', None)}; {type(e).__name__}: {str(e)[:120]}; "
                        f"text={text[:80]!r}")
    return rec


def err_text(e, depth=3):
    """Exception with its causes (the SDK wraps network errors: APIConnectionError <- httpx.ConnectError <- ...)."""
    parts = []
    while e is not None and len(parts) < depth:
        parts.append(f"{type(e).__name__}: {str(e)[:150]}")
        e = e.__cause__ or e.__context__
    return " <- ".join(parts)


def _add(tot, u):
    for k, v in (u or {}).items():
        tot[k] = tot.get(k, 0) + (v or 0)


def sync_row(idx, text, prompt_fn, prefix, client, args):
    """One row with ordinary requests; retries API errors and unparsable answers; usage summed over attempts.
    Errors that every row would hit (auth, invalid request) are raised, not retried."""
    usage, out, last = {}, None, None
    for attempt in range(args.retries):
        try:
            msg = client.messages.create(**build_params(prompt_fn(text=text), args, prefix))
        except Exception as e:      # the SDK already retried rate limits and server errors (max_retries)
            if type(e).__name__ in FATAL:
                raise
            last = err_text(e)[:400]
            time.sleep(min(60, 2 ** attempt) + random.random())
            continue
        rec = record_from_message(idx, msg, args, batch=False)
        _add(usage, rec.pop("usage"))
        if "labels" in rec:
            out = rec
            break
        last = rec["error"]
    out = out or {"idx": idx, "error": last}
    if usage:
        out["usage"] = usage
    return out


# ---------------- files ----------------
def paths(out):
    out = Path(out)
    return out, out.with_suffix(out.suffix + ".jsonl"), out.with_suffix(out.suffix + ".batches.json")


def read_cache(cache):
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["idx"]] = r
    return done


def read_state(state):
    return json.loads(state.read_text()) if state.exists() else {"batches": []}


def write_state(state, st):
    tmp = state.with_suffix(state.suffix + ".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(state)


def write_output(df, done, out):
    labels = [done.get(i, {}).get("labels") or {} for i in range(len(df))]
    res = pd.concat([df.reset_index(drop=True), pd.DataFrame(labels, columns=ATTRS).add_prefix("map_")], axis=1)
    res.to_csv(out, index=False)


def summary(df, done, pending=()):
    recs = [done[i] for i in range(len(df)) if i in done]
    ok = sum("labels" in r for r in recs)
    failed = sum("error" in r for r in recs)
    tot = {}
    for r in recs:
        _add(tot, r.get("usage"))
    lines = [f"{ok} ok, {failed} failed, {len(pending)} in unfetched batches, "
             f"{len(df) - ok - failed - len(pending)} not sent (of {len(df)} rows)"]
    n = sum(1 for r in recs if r.get("usage"))
    if n:
        p = tot.get("prompt", 0)
        lines.append(f"tokens over {n} rows: input {p:,} ({p / n:.0f}/row; cache read {tot.get('cache_read', 0):,} = "
                     f"{tot.get('cache_read', 0) / max(p, 1):.0%}, cache write "
                     f"{tot.get('cache_write_5m', 0) + tot.get('cache_write_1h', 0):,}), output "
                     f"{tot.get('output', 0):,} ({tot.get('output', 0) / n:.0f}/row); USD {tot.get('usd', 0):.4f} "
                     f"(≈ NT${tot.get('usd', 0) * 33:.1f})")
    if failed:
        errs = pd.Series([r["error"].split("; text=")[0][:220] for r in recs if "error" in r]).value_counts().head(3)
        lines.append("errors: " + "; ".join(f"{k} ({v})" for k, v in errs.items()))
    return "\n".join(lines)


def load(args):
    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.iloc[: args.limit]
    out, cache, state = paths(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return df, out, cache, state, read_cache(cache)


def get_prompt_fn(args):
    if DATASET != "openreview" and not args.maple_dir:
        sys.exit(f"{DATASET} needs --maple_dir (the folder that holds {DATASET}/utility_eval/extract_metadata.py)")
    return load_maple_prompt(args.maple_dir)


def new_client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("set ANTHROPIC_API_KEY first (e.g. read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY)")
    import anthropic
    return anthropic.Anthropic(max_retries=4)


def settings(args):
    return {k: getattr(args, k) for k in ("model", "max_tokens", "thinking", "effort", "json_schema", "cache_ttl",
                                          "price_in", "price_out")}


# ---------------- subcommands ----------------
def cmd_count(args, client):
    df, *_ = load(argparse.Namespace(**{**vars(args), "limit": 0}))
    prompt_fn = get_prompt_fn(args)
    prefix = text_prefix(prompt_fn)
    n = min(args.limit or 20, len(df))
    keys = ("model", "messages", "thinking", "output_config")
    toks, chars = [], []
    for i in range(n):
        prompt = prompt_fn(text=str(df["text"].iloc[i]))
        p = {k: v for k, v in build_params(prompt, args, prefix).items() if k in keys}
        try:
            toks.append(client.messages.count_tokens(**p).input_tokens)
        except Exception as e:
            if type(e).__name__ != "BadRequestError" or "output_config" not in p:
                raise
            p.pop("output_config")                # count without the format part if the endpoint refuses it
            toks.append(client.messages.count_tokens(**p).input_tokens)
        chars.append(len(prompt))
    pre_tok = (client.messages.count_tokens(model=args.model, messages=[{"role": "user", "content": prefix}])
               .input_tokens if prefix else 0)
    all_chars = sum(len(prompt_fn(text=str(t))) for t in df["text"])
    est_in = sum(toks) / sum(chars) * all_chars
    N, out_tok = len(df), args.est_output_tokens
    full = (est_in * args.price_in + N * out_tok * args.price_out) / 1e6
    cached_in = est_in - N * pre_tok * 0.9 if pre_tok >= 512 else est_in
    best = 0.5 * (cached_in * args.price_in + N * out_tok * args.price_out) / 1e6
    print(f"{args.model}: {n} rows counted, {sum(toks) / n:.0f} input tokens per row (free count, no paid call)\n"
          f"instruction prefix: {pre_tok} tokens per row "
          f"({'cacheable' if pre_tok >= 512 else 'below the 512-token cache minimum: not cached'})\n"
          f"whole CSV ({N} rows): ≈ {est_in:,.0f} input tokens, ≈ {N * out_tok:,} output tokens "
          f"(assumed {out_tok}/row; the sync check gives the real number)\n"
          f"cost: ordinary ≈ USD {full:.2f}; batch ≈ USD {full / 2:.2f}; batch + cache (best case) ≈ USD {best:.2f}")


def cmd_sync(args, client):
    df, out, cache, state, done = load(args)
    prompt_fn = get_prompt_fn(args)
    prefix = text_prefix(prompt_fn)
    pending = pending_rows(read_state(state))
    todo = [i for i in range(len(df)) if i not in pending and
            (i not in done or (args.retry_errors and "error" in done[i]))]
    print(f"{len(df)} rows, {len(done)} cached, {len(pending)} in unfetched batches, {len(todo)} to annotate "
          f"with {args.model} (thinking {args.thinking}, cache {args.cache_ttl})", flush=True)
    t0 = time.time()
    with open(cache, "a") as f:
        if todo:                                   # first row alone: stops at once on a key or parameter error
            i = todo.pop(0)
            r = sync_row(i, str(df["text"].iloc[i]), prompt_fn, prefix, client, args)
            done[i] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(sync_row, i, str(df["text"].iloc[i]), prompt_fn, prefix, client, args) for i in todo]
            for k, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                done[r["idx"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
                if k % 200 == 0 or k == len(futs):
                    rate = k / max(time.time() - t0, 1e-9)
                    print(f"{k}/{len(futs)}  {rate:.1f}/s  eta {(len(futs) - k) / max(rate, 1e-9) / 60:.1f} min",
                          flush=True)
    write_output(df, done, out)
    print(f"saved {out}\n" + summary(df, done, pending))


def pending_rows(st):
    return {i for b in st["batches"] if not b.get("fetched") for i in b["rows"]}


def chunks(requests, max_bytes=None):
    max_bytes = min(max_bytes or MAX_BATCH_BYTES, MAX_BATCH_BYTES)
    cur, size = [], 0
    for r in requests:
        s = len(json.dumps(r))
        if cur and (len(cur) >= MAX_BATCH_REQUESTS or size + s > max_bytes):
            yield cur
            cur, size = [], 0
        cur.append(r)
        size += s
    if cur:
        yield cur


def batch_total(c):
    return c.processing + c.succeeded + c.errored + c.canceled + c.expired


def recent_batches(client, since):
    """Batches of the API account created at or after `since`, newest first (the list endpoint's order)."""
    out = []
    for b in client.messages.batches.list(limit=100):
        if b.created_at < since:
            break
        out.append(b)
    return out


def find_orphan(client, n, since, known):
    """A batch of n requests created at or after `since` that is not in `known`: a create whose response was lost."""
    for b in recent_batches(client, since):
        if b.id not in known and batch_total(b.request_counts) == n:
            return b.id
    return None


def create_batch(client, part, known, tries, wait=30):
    """batches.create without the SDK's blind retries: a dropped connection can still have created the batch, so
    before every retry look for it (same size, created since the first attempt, not in `known`) and adopt it."""
    creator = client.with_options(max_retries=0) if hasattr(client, "with_options") else client
    since = datetime.now(timezone.utc) - timedelta(minutes=2)          # margin for clock skew
    for attempt in range(1, tries + 1):
        try:
            return creator.messages.batches.create(requests=part).id
        except Exception as e:
            if type(e).__name__ not in TRANSIENT:
                raise
            print(f"batch create failed ({type(e).__name__}: {str(e)[:120]}); checking whether it was created anyway",
                  flush=True)
            time.sleep(wait)
            bid = find_orphan(client, len(part), since, known)
            if bid:
                print(f"  {bid} has {len(part)} requests and was created after the call: adopting it", flush=True)
                return bid
            if attempt == tries:
                raise
            print(f"  not created; retry {attempt}/{tries - 1}", flush=True)


def processing_requests(st, client):
    """Requests of this output's unfetched batches that the API is still processing (they count toward the account's
    batch queue limit until processed, whether fetched or not)."""
    n = 0
    for b in st["batches"]:
        if not b.get("fetched"):
            r = client.messages.batches.retrieve(b["id"])
            if r.processing_status != "ended":
                n += r.request_counts.processing
    return n


def cmd_submit(args, client):
    df, out, cache, state, done = load(args)
    prompt_fn = get_prompt_fn(args)
    prefix = text_prefix(prompt_fn)
    first = True
    while True:
        left = submit_wave(args, client, df, out, cache, state, done, prompt_fn, prefix, first)
        first = False
        if not left:
            return
        if not args.loop:
            print(f"{left:,} rows not sent yet (queue cap). Run submit again once `status` shows the running batches "
                  f"ended, or use --loop MIN")
            return
        print(f"{left:,} rows not sent yet; next try in {args.loop:g} min", flush=True)
        time.sleep(args.loop * 60)


def submit_wave(args, client, df, out, cache, state, done, prompt_fn, prefix, first):
    """Sends what fits under --max_queue; returns the number of rows still to send (0 when done or nothing to do)."""
    st = read_state(state)
    pending = pending_rows(st)
    todo = [i for i in range(len(df)) if i not in pending and
            (i not in done or (args.retry_errors and "error" in done[i]))]
    print(f"{len(df)} rows, {len(done)} cached, {len(pending)} already in unfetched batches, {len(todo)} to submit")
    if not todo:
        return 0
    if args.dry_run:
        ex = build_params(prompt_fn(text=str(df["text"].iloc[todo[0]])), args, prefix)
        p = out.with_suffix(out.suffix + ".request_example.json")
        p.write_text(json.dumps({"custom_id": f"r{todo[0]}", "params": ex}, indent=1))
        print(f"dry run: nothing sent; one request written to {p}")
        return 0
    if first and args.preflight:                # one ordinary request validates key, model and parameters
        i = todo.pop(0)
        r = sync_row(i, str(df["text"].iloc[i]), prompt_fn, prefix, client, args)
        with open(cache, "a") as f:
            f.write(json.dumps(r) + "\n")
        done[i] = r
        if "error" in r:
            sys.exit(f"preflight row {i} failed: {r['error']}\nnothing submitted")
        print(f"preflight row {i} ok: {json.dumps(r['labels'])[:150]}")
    send = todo
    if args.max_queue:
        busy = processing_requests(st, client)
        send = todo[:max(0, args.max_queue - busy)]
        if len(send) < len(todo):
            print(f"queue: {busy:,} requests of this output still processing; sending {len(send):,} of {len(todo):,} "
                  f"(--max_queue {args.max_queue:,})", flush=True)
    reqs = ({"custom_id": f"r{i}", "params": build_params(prompt_fn(text=str(df["text"].iloc[i])), args, prefix)}
            for i in send)
    for part in chunks(reqs, int(args.max_batch_mb * 2 ** 20)):
        bid = create_batch(client, part, {b["id"] for b in st["batches"]}, args.retries + 1)
        rows = [int(r["custom_id"][1:]) for r in part]
        st["batches"].append({"id": bid, "rows": rows, "n": len(rows), "fetched": False, "settings": settings(args),
                              "submitted": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        write_state(state, st)                  # saved after every batch: an interruption loses no batch id
        print(f"submitted {bid}: {len(rows)} requests", flush=True)
    if send:
        print(f"batch ids in {state}. Next: status, then fetch when ended (most end within 1 h, at most 24 h)")
    return len(todo) - len(send)


def cmd_status(args, client):
    st = read_state(paths(args.out)[2])
    if not st["batches"]:
        print(f"no batches in {paths(args.out)[2]}")
    tot = {"batches": 0, "ended": 0, "processing": 0, "succeeded": 0, "errored": 0, "expired": 0}
    for b in st["batches"]:
        if b.get("fetched"):
            print(f"{b['id']}  fetched  ({b['n']} requests)")
            continue
        r = client.messages.batches.retrieve(b["id"])
        c = r.request_counts
        print(f"{b['id']}  {r.processing_status}  processing {c.processing}, succeeded {c.succeeded}, "
              f"errored {c.errored}, canceled {c.canceled}, expired {c.expired}  (submitted {b['submitted']})")
        tot["batches"] += 1
        tot["ended"] += r.processing_status == "ended"
        for k in ("processing", "succeeded", "errored", "expired"):
            tot[k] += getattr(c, k)
    if tot["batches"] > 1:
        print(f"unfetched: {tot['batches']} batches, {tot['ended']} ended; requests processing {tot['processing']:,}, "
              f"succeeded {tot['succeeded']:,}, errored {tot['errored']:,}, expired {tot['expired']:,}")


def cmd_orphans(args, client):
    st = read_state(paths(args.out)[2])
    known = {b["id"] for b in st["batches"]}
    n = 0
    for b in recent_batches(client, datetime.now(timezone.utc) - timedelta(days=args.days)):
        if b.id in known:
            continue
        n += 1
        print(f"{b.id}  {b.processing_status}  {batch_total(b.request_counts)} requests  "
              f"created {b.created_at:%Y-%m-%d %H:%M} UTC")
    print(f"{n} batch(es) of the last {args.days:g} day(s) not in {paths(args.out)[2]}" + (
        ". Other outputs (e.g. the pilot) show here too. A lost create of this output was made at the time submit "
        "failed; once it has ended, `adopt --batch <id>` adds it (fetch then reads it)" if n else ""))


def cmd_adopt(args, client):
    state = paths(args.out)[2]
    st = read_state(state)
    if any(b["id"] == args.batch for b in st["batches"]):
        sys.exit(f"{args.batch} is already in {state}")
    r = client.messages.batches.retrieve(args.batch)
    if r.processing_status != "ended":
        sys.exit(f"{args.batch} is {r.processing_status}: adopt it once it has ended (its rows are known only from its "
                 f"results). Do not run submit before that, or its rows are sent and paid again")
    rows = sorted(int(item.custom_id[1:]) for item in client.messages.batches.results(args.batch))
    st["batches"].append({"id": args.batch, "rows": rows, "n": len(rows), "fetched": False, "settings": settings(args),
                          "submitted": r.created_at.isoformat(timespec="seconds"), "adopted": True})
    write_state(state, st)
    print(f"adopted {args.batch}: {len(rows)} rows (r{rows[0]} .. r{rows[-1]}). Next: fetch")


def cmd_fetch(args, client):
    df, out, cache, state, done = load(args)
    st = read_state(state)
    with open(cache, "a") as f:
        for b in st["batches"]:
            if b.get("fetched"):
                continue
            r = client.messages.batches.retrieve(b["id"])
            if r.processing_status != "ended":
                print(f"{b['id']}: {r.processing_status}, not fetched yet")
                continue
            a = argparse.Namespace(**{**vars(args), **b["settings"]})     # price and TTL used at submit time
            seen = set()
            for item in client.messages.batches.results(b["id"]):
                idx, res = int(item.custom_id[1:]), item.result
                if res.type == "succeeded":
                    rec = record_from_message(idx, res.message, a, batch=True)
                else:
                    rec = {"idx": idx, "error": f"{res.type}: {str(getattr(res, 'error', ''))[:160]}"}
                done[idx] = rec
                seen.add(idx)
                f.write(json.dumps(rec) + "\n")
            for idx in set(b["rows"]) - seen:                          # should not happen; keep the row retryable
                done[idx] = {"idx": idx, "error": "missing from batch results"}
                f.write(json.dumps(done[idx]) + "\n")
            f.flush()
            b["fetched"] = True
            write_state(state, st)
            print(f"{b['id']}: fetched {len(seen)} results")
    pending = pending_rows(st)
    write_output(df, done, out)
    print(f"saved {out}" + (f" ({len(pending)} rows still in running batches: empty for now)" if pending else ""))
    print(summary(df, done, pending))


def main(argv=None, client=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("count", "sync", "submit", "status", "fetch", "orphans", "adopt"):
        s = sub.add_parser(name)
        s.add_argument("--csv", required=name not in ("status", "orphans", "adopt"))
        s.add_argument("--out", required=True, help="output CSV; cache <out>.jsonl, batch ids <out>.batches.json")
        s.add_argument("--maple_dir", default=None, help="bioRxiv: MAPLE repo (for its annotation prompt)")
        s.add_argument("--limit", type=int, default=0, help="only the first N rows (count: rows to count, default 20)")
        s.add_argument("--model", default="claude-haiku-5-5")
        s.add_argument("--max_tokens", type=int, default=1024)
        s.add_argument("--thinking", choices=["disabled", "adaptive"], default="disabled",
                       help="adaptive = the model default (Haiku 5.5 thinks by default)")
        s.add_argument("--effort", choices=["low", "medium", "high"], default=None, help="unset: model default")
        s.add_argument("--no_json_schema", dest="json_schema", action="store_false")
        s.add_argument("--cache_ttl", choices=["1h", "5m", "off"], default="1h")
        s.add_argument("--price_in", type=float, default=0.10, help="USD per 1M input tokens (Haiku 5.5)")
        s.add_argument("--price_out", type=float, default=0.50, help="USD per 1M output tokens (Haiku 5.5)")
        s.add_argument("--retry_errors", action="store_true", help="resend rows that failed earlier")
        if name == "count":
            s.add_argument("--est_output_tokens", type=int, default=250, help="assumed output tokens per row")
        if name == "sync":
            s.add_argument("--workers", type=int, default=8)
        if name in ("sync", "submit"):
            s.add_argument("--retries", type=int, default=3)
        if name == "submit":
            s.add_argument("--dry_run", action="store_true", help="write one request to a file, send nothing")
            s.add_argument("--no_preflight", dest="preflight", action="store_false")
            s.add_argument("--max_queue", type=int, default=190_000,
                           help="cap on this output's requests still processing (API queue limit; 0: no cap)")
            s.add_argument("--loop", type=float, default=0,
                           help="minutes between waves: keep submitting until every row is sent (0: one wave)")
            s.add_argument("--max_batch_mb", type=float, default=50,
                           help="size cap per batch in MB (API limit 256; smaller uploads survive a slow uplink)")
        if name == "orphans":
            s.add_argument("--days", type=float, default=2, help="look this far back")
        if name == "adopt":
            s.add_argument("--batch", required=True, help="batch id, as listed by orphans")
    args = p.parse_args(argv)
    if client is None and not (args.cmd == "submit" and args.dry_run):
        client = new_client()
    try:
        {"count": cmd_count, "sync": cmd_sync, "submit": cmd_submit, "status": cmd_status, "fetch": cmd_fetch,
         "orphans": cmd_orphans, "adopt": cmd_adopt}[
            args.cmd](args, client)
    except Exception as e:
        if type(e).__name__ in FATAL:      # key, model name or a request parameter: every row would fail
            sys.exit(f"{type(e).__name__}: {str(e)[:500]}")
        raise


if __name__ == "__main__":
    main()
