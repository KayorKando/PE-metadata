"""Length and markdown form of the survivors, per run and round (stdlib only; ran on the laptop).
    cd results/nano5-2026-11-20-openreview && python3 ../../figures/openreview-results-2026-11-20/text_stats.py
Writes text_stats_by_round.csv in the current directory (last row: the real test set)."""
import csv, glob, re
csv.field_size_limit(10**9)
out = open("text_stats_by_round.csv", "w", newline="")
w = csv.writer(out)
w.writerow(["eps", "arm", "run", "round", "n", "words_mean", "words_median", "words_p90", "share_over_800",
            "share_markdown_bold", "share_markdown_heading", "share_bullets"])
def stats(texts):
    wc = sorted(len(t.split()) for t in texts)
    n = len(wc)
    return [n, round(sum(wc)/n, 1), wc[n//2], wc[int(.9*n)], round(sum(x > 800 for x in wc)/n, 4),
            round(sum("**" in t for t in texts)/n, 4), round(sum(bool(re.search(r"(?m)^#+ ", t)) for t in texts)/n, 4),
            round(sum(bool(re.search(r"(?m)^\s*[-*\d]+[.)]?\s", t)) for t in texts)/n, 4)]
files = sorted(glob.glob("quota_sweep/eps*/*/lam*/round_*.csv") + glob.glob("augpe/eps4.0/seed*/round_*.csv"))
for f in files:
    parts = f.split("/")
    if parts[0] == "augpe": eps, arm, run = "4.0", "augpe", parts[2]
    else: eps, arm, run = parts[1][3:], parts[2], parts[3]
    rnd = int(re.search(r"round_(\d+)", f).group(1))
    with open(f, newline="") as fh:
        texts = [r["text"] for r in csv.DictReader(fh)]
    w.writerow([eps, arm, run, rnd] + stats(texts))
with open("quota_sweep/test_ref_qwen.csv", newline="") as fh:
    texts = [r["text"] for r in csv.DictReader(fh)]
w.writerow(["test", "real", "test", -1] + stats(texts))
out.close()
