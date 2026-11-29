"""Claude API cost for the annotation jobs of api_cost.py (2026-11-25).

Advisor (2026-11-25): the lab has USD 500 of Claude API credit.
Same jobs and token estimates as api_cost.py, with two changes:
  - Claude tokenizer: Claude 4.7 and later models produce about 30 % more tokens for the same text
    (pricing page, read 2026-11-25), so every token count is multiplied by 1.3.
  - Prices (USD per 1M tokens, prompts <= 100k tokens), pricing page read 2026-11-25:
      Haiku 5.5   0.10 in / 0.50 out, cache hit 0.01, batch = half (stacks with caching)
      Sonnet 5.5  2.00 in / 10.0 out, cache hit 0.10, batch = half
"cached" = the fixed instruction prompt of every call is a cache hit (best case; batch caching is best-effort).
MARGIN 1.3 for retries and pilots, as in api_cost.py.
"""
import csv

CLAUDE_TOK = 1.3
MARGIN = 1.3
TOK_PER_WORD = 1.5
PRICE = {"claude-haiku-5.5": (0.10, 0.50, 0.01), "claude-sonnet-5.5": (2.00, 10.0, 0.10)}
PROMPT = {"openreview": 4622 / 4, "biorxiv": 3750 / 4, "pmc": 3750 / 4, "icl_label": 300}
OUT = {"openreview": 665 / 3, "biorxiv": 371 / 3, "pmc": 371 / 3, "icl_label": 20}
JOBS = [  # copied from api_cost.py; R is new
    ("A1 second annotator, core", "openreview", 107818, 473.3),
    ("A1 second annotator, core", "openreview", 37549, 289.9),
    ("A1 second annotator, core", "openreview", 2798, 394.6),
    ("A1 second annotator, core", "biorxiv", 110000, 300),
    ("A1 second annotator, core", "biorxiv", 40000, 190),
    ("A1 second annotator, core", "biorxiv", 2000, 218.9),
    ("A2 extra: all middle rounds", "openreview", 440000, 430.5),
    ("A2 extra: all middle rounds", "biorxiv", 440000, 270),
    ("B quota with API labels in the loop", "openreview", 254000, 414.2),
    ("B quota with API labels in the loop", "biorxiv", 254000, 260),
    ("C1 PMC-Patients step 0", "pmc", 7000, 300),
    ("C2 PMC-Patients private set", "pmc", 240294, 300),
    ("D ICL label outside the schema", "icl_label", 47000, 260),
    ("R reference annotator on both test sets", "openreview", 2798, 394.6),
    ("R reference annotator on both test sets", "biorxiv", 2000, 218.9),
]
agg = {}
for item, kind, calls, words in JOBS:
    p = calls * PROMPT[kind] * CLAUDE_TOK
    t = calls * words * TOK_PER_WORD * CLAUDE_TOK
    o = calls * OUT[kind] * CLAUDE_TOK
    a = agg.setdefault(item, [0, 0, 0, 0])
    a[0] += calls; a[1] += p; a[2] += t; a[3] += o
rows = []
for item, (calls, p, t, o) in agg.items():
    for m in (["claude-sonnet-5.5", "claude-haiku-5.5"] if item.startswith("R") else ["claude-haiku-5.5"]):
        pi, po, ph = PRICE[m]
        std = ((p + t) * pi + o * po) / 1e6
        cached = (p * ph + t * pi + o * po) / 1e6
        rows.append(dict(item=item, model=m, calls=calls, input_tokens_M=round((p + t) / 1e6, 1),
                         prompt_share=round(p / (p + t), 2), output_tokens_M=round(o / 1e6, 1),
                         usd_standard=round(std, 1), usd_batch=round(std / 2, 1),
                         usd_batch_cached=round(cached / 2, 1), usd_batch_with_30pct_margin=round(std / 2 * MARGIN, 1)))
with open("api_cost_claude_2026-11-25.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
