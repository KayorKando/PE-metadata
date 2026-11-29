"""Quick checks of the (g, rho) drift model against the existing runs (2026-11-16).

Reads all_rounds.csv (same folder). Writes:
  drift_model_fit_epsinf.csv   geometric fit  y_t = plateau + c * a^t  on rounds 1..9 of the eps = inf runs
                               (mean JSD over 5 seeds), per arm and attribute. The model predicts this shape.
  drift_model_round0.csv       word_count JSD of the round-0 survivors, t5 vs ft, same pool (selection only).
  drift_model_matched_round.csv  t5 arm at the same round for eps = inf / 4 / 2 (mean and sd over seeds).
Limits: JSD only (no per-value histograms locally), so g and rho cannot be separated here.
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "all_rounds.csv")
df = df[df.lam == 0]
ATTS = [c for c in df.columns if c.startswith("jsd_") and not c.startswith("jsd_gemini")]

# 1. geometric fit, eps = inf
rows = []
for arm in ["maple", "maple-ft"]:
    d = df[(df.eps == "epsinf") & (df.arm == arm)]
    for c in ATTS:
        y = d.groupby("round")[c].mean().to_numpy()
        t = np.arange(1, len(y)); yy = y[1:]; best = None
        for a in np.linspace(0.30, 0.98, 69):
            X = np.c_[np.ones(len(t)), a ** t]
            coef = np.linalg.lstsq(X, yy, rcond=None)[0]
            sse = float(((X @ coef - yy) ** 2).sum())
            if best is None or sse < best[0]: best = (sse, a, coef[0])
        rows.append(dict(arm=arm, attribute=c[4:], round0=y[0], round1=y[1], round9=y[-1],
                         range_r1_r9=yy.max() - yy.min(), rate_a=best[1], plateau=best[2],
                         rmse=np.sqrt(best[0] / len(t))))
fit = pd.DataFrame(rows).round(4); fit.to_csv(HERE / "drift_model_fit_epsinf.csv", index=False)
print(fit.to_string(index=False))

# 2. round-0 survivors, same pool, t5 vs ft
r0 = df[(df["round"] == 0) & df.arm.isin(["maple", "maple-ft"])]
r0 = r0.pivot_table(index=["eps", "seed"], columns="arm", values="jsd_word_count").reset_index()
r0["ft_minus_t5"] = r0["maple-ft"] - r0["maple"]
r0.round(4).to_csv(HERE / "drift_model_round0.csv", index=False)
print("\nround-0 word_count JSD, ft - t5:\n", r0.groupby("eps").ft_minus_t5.agg(["mean", "std"]).round(4))

# 3. t5 arm at matched rounds across eps
m = df[(df.arm == "maple") & df["round"].isin([0, 2, 4])]
cols = ["jsd_word_count", "jsd_dominant_data_type", "jsd_sample_size", "jsd_blind_mean"]
m = m.groupby(["eps", "round"])[cols].agg(["mean", "std"]).round(4)
m.columns = [f"{a[4:]}_{b}" for a, b in m.columns]; m = m.reset_index()
m.to_csv(HERE / "drift_model_matched_round.csv", index=False)
print("\n", m.to_string(index=False))
