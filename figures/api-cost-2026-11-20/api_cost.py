"""API cost estimate for the second annotator and related jobs (2026-11-20).

Token counts are estimates, not tokenizer counts:
  text tokens   = words x 1.5   (bioRxiv CSV token_counts column: 1.38 tokens per word on the test set)
  prompt tokens = characters / 4 (OpenReview prompt: 4,622 characters measured with pe_data.openreview_prompt("");
                  bioRxiv: MAPLE's prompt is not in the local repo, about 3,750 characters assumed)
  output tokens = characters / 3 of the JSON answer (measured on the Qwen labels: 665 / 371 characters)
OpenReview text counts and lengths: openreview_text_stats.csv (measured on the round CSVs).
bioRxiv survivor lengths: assumed from the surface-attribute pilot (t5 186 -> 365 words, ft about 195).
Prices: USD per 1M tokens, provider pricing pages read on 2026-11-20. 1 USD = 33 TWD.
"""
import csv
from pathlib import Path

TWD = 33.0
TOK_PER_WORD = 1.5
MARGIN = 1.3  # retries, pilot runs, tokenizer error
PRICE = {  # standard input, standard output; batch = half for these models
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "other vendor, small model (Claude Haiku 5.5 / GPT-6 Luna)": (0.10, 0.50),
}
PROMPT = {"openreview": 4622 / 4, "biorxiv": 3750 / 4, "pmc": 3750 / 4, "icl_label": 300}
OUT = {"openreview": 665 / 3, "biorxiv": 371 / 3, "pmc": 371 / 3, "icl_label": 20}

# (item, part, prompt kind, calls, words per text, how the count was obtained)
JOBS = [
    ("A1 second annotator, core", "OpenReview last round (unique)", "openreview", 107818, 473.3, "measured"),
    ("A1 second annotator, core", "OpenReview round 0 (unique)", "openreview", 37549, 289.9, "measured"),
    ("A1 second annotator, core", "OpenReview test set", "openreview", 2798, 394.6, "measured"),
    ("A1 second annotator, core", "bioRxiv last round", "biorxiv", 110000, 300, "55 runs x 2,000; length assumed"),
    ("A1 second annotator, core", "bioRxiv round 0 (unique)", "biorxiv", 40000, 190, "assumed like OpenReview"),
    ("A1 second annotator, core", "bioRxiv test set", "biorxiv", 2000, 218.9, "measured"),
    ("A2 extra: all middle rounds", "OpenReview", "openreview", 440000, 430.5, "measured, no dedup"),
    ("A2 extra: all middle rounds", "bioRxiv", "biorxiv", 440000, 270, "220 run-rounds x 2,000; length assumed"),
    ("B quota with Gemini labels in the loop", "OpenReview eps 4, 5 seeds", "openreview", 254000, 414.2,
     "14,000 pool + 5 x 4 rounds x 12,000 new candidates"),
    ("B quota with Gemini labels in the loop", "bioRxiv eps 4, 5 seeds", "biorxiv", 254000, 260, "same"),
    ("C1 PMC-Patients step 0", "5k demos + 2k test, real texts", "pmc", 7000, 300, "about 450 tokens per text"),
    ("C2 PMC-Patients private set", "only if PMC becomes a full dataset", "pmc", 240294, 300, "ACTG-ARL train size"),
    ("D ICL label outside the schema", "bioRxiv survivors + demos + test", "icl_label", 47000, 260,
     "4 arms x 5 seeds x 2,000 + 5,000 + 2,000"),
    ("E other-vendor check", "OpenReview eps 4 last round + test", "openreview", 49050 + 2798, 462.9, "measured"),
    ("E other-vendor check", "bioRxiv eps 4 last round + test", "biorxiv", 50000 + 2000, 300, "assumed"),
]


def cost(model, kind, calls, words):
    tin = calls * (PROMPT[kind] + words * TOK_PER_WORD)
    tout = calls * OUT[kind]
    pi, po = PRICE[model]
    return tin, tout, (tin * pi + tout * po) / 1e6


rows = []
for item, part, kind, calls, words, how in JOBS:
    models = ["other vendor, small model (Claude Haiku 5.5 / GPT-6 Luna)"] if item.startswith("E") else \
        ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
    for m in models:
        tin, tout, usd = cost(m, kind, calls, words)
        rows.append(dict(item=item, part=part, model=m, calls=calls, words_per_text=words,
                         input_tokens_M=round(tin / 1e6, 1), output_tokens_M=round(tout / 1e6, 1),
                         usd_standard=round(usd, 2), twd_standard=round(usd * TWD),
                         twd_batch=round(usd * TWD / 2), count_source=how))

out = Path(__file__).with_name("api_cost.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

tot = {}
for r in rows:
    k = (r["item"], r["model"])
    t = tot.setdefault(k, dict(calls=0, tin=0.0, tout=0.0, usd=0.0))
    t["calls"] += r["calls"]; t["tin"] += r["input_tokens_M"]; t["tout"] += r["output_tokens_M"]; t["usd"] += r["usd_standard"]
with open(Path(__file__).with_name("api_cost_by_item.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "model", "calls", "input_tokens_M", "output_tokens_M", "usd_standard", "twd_standard",
                "twd_standard_with_30pct_margin", "twd_batch_with_30pct_margin"])
    for (item, m), t in tot.items():
        w.writerow([item, m, t["calls"], round(t["tin"], 1), round(t["tout"], 1), round(t["usd"], 1),
                    round(t["usd"] * TWD), round(t["usd"] * TWD * MARGIN), round(t["usd"] * TWD * MARGIN / 2)])
        print(f"{item:42s} {m[:24]:24s} calls {t['calls']:>8,}  in {t['tin']:8.1f}M  out {t['tout']:6.1f}M  "
              f"${t['usd']:7.1f}  NT${t['usd'] * TWD:8,.0f}  +30% NT${t['usd'] * TWD * MARGIN:8,.0f}")

g = lambda items, m="gemini-2.5-flash-lite": sum(t["usd"] for (i, mm), t in tot.items() if mm == m and i[:2] in items)
e = sum(t["usd"] for (i, mm), t in tot.items() if i.startswith("E"))
for name, usd in [("must-have (A1 + C1 + D), 2.5 flash-lite", g(["A1", "C1", "D "])),
                  ("must-have, 3.1 flash-lite", g(["A1", "C1", "D "], "gemini-3.1-flash-lite")),
                  ("everything (A1 + A2 + B + C1 + C2 + D + E), 2.5 flash-lite", g(["A1", "A2", "B ", "C1", "C2", "D "]) + e),
                  ("everything, 3.1 flash-lite", g(["A1", "A2", "B ", "C1", "C2", "D "], "gemini-3.1-flash-lite") + e)]:
    print(f"{name:62s} ${usd:7.1f}  NT${usd * TWD:8,.0f}  +30% NT${usd * TWD * MARGIN:8,.0f}  batch +30% NT${usd * TWD * MARGIN / 2:8,.0f}")
