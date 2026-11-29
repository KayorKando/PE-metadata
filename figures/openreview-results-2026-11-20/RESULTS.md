# OpenReview results (Nano5, 2026-11-19/20)

Runs: MAPLE with the t5 vote and the ft vote (SciBERT) at ε ∞ / 4 / 2 / 1; at ε 4 also ftt5 (fine-tuned sentence-t5)
and the quota (t5 vote, λ = 0.5, Qwen loop labels); Aug-PE ε 4 (T = 9). 5 seeds each. T = 9 / 4 / 4 / 2 for ε ∞ / 4 / 2 / 1.
JSD: Qwen labels of the 2,000 survivors vs Qwen labels of the 2,798 test reviews (word_count measured).
Blind = word_count, primary_weakness, primary_strength (k-NN κ under t5 within label id: 0.05, 0.12, 0.14; keywords
0.36–0.55). "Other" = the remaining 8 attributes minus area / recommendation; "label" = area, recommendation.
Raw data: `results/nano5-2026-11-20-openreview/`. Tables below: `change_round0_to_last.csv`, `paired_differences.csv`.

## 1. Round 0 → last round (mean over seeds; change with 95% CI, paired by seed)

Blind JSD

| ε | t5 | ft | ftt5 | quota | Aug-PE |
|---|---|---|---|---|---|
| ∞ (T 9) | 0.219 → 0.232 (+0.013 ± 0.008) | 0.186 → 0.137 (−0.048 ± 0.006) | | | |
| 4 (T 4; Aug-PE T 9) | 0.193 → 0.245 (+0.051 ± 0.008) | 0.204 → 0.137 (−0.066 ± 0.008) | 0.212 → 0.148 (−0.064 ± 0.009) | 0.220 → 0.217 (−0.003 ± 0.003) | 0.218 → 0.297 (+0.079 ± 0.013) |
| 2 (T 4) | 0.196 → 0.232 (+0.036 ± 0.008) | 0.196 → 0.161 (−0.035 ± 0.013) | | | |
| 1 (T 2) | 0.193 → 0.179 (−0.014 ± 0.003) | 0.201 → 0.137 (−0.064 ± 0.008) | | | |

Other JSD: rises in every arm. t5 +0.033 / +0.061 / +0.072 / +0.044 (ε ∞ / 4 / 2 / 1); ft +0.027 / +0.046 / +0.055 / +0.042;
ftt5 +0.047; quota +0.052; Aug-PE +0.017 (from a much higher start, 0.204). At ε ∞ the rise slows after ~3 rounds (t5 flat from round 3; ft still about +0.002 per round).
Label JSD (area, recommendation as Qwen reads the text; class counts are fixed by the vote): t5 +0.04 to +0.07, ft +0.02 to +0.06.

## 2. Paired differences at the last round (Aug-PE: round 4)

| comparison | ε | blind JSD | other JSD | label JSD | MAUVE t5 | MAUVE gte |
|---|---|---|---|---|---|---|
| ft − t5 | ∞ | −0.095 ± 0.010 | −0.015 ± 0.006 | −0.049 ± 0.003 | +0.031 ± 0.031 | +0.022 ± 0.005 |
| ft − t5 | 4 | −0.107 ± 0.009 | −0.024 ± 0.006 | −0.034 ± 0.012 | +0.033 ± 0.007 | +0.008 ± 0.003 |
| ft − t5 | 2 | −0.071 ± 0.016 | −0.020 ± 0.009 | −0.023 ± 0.015 | +0.016 ± 0.006 | +0.006 ± 0.002 |
| ft − t5 | 1 | −0.042 ± 0.008 | −0.008 ± 0.004 | −0.018 ± 0.007 | +0.007 ± 0.005 | +0.001 ± 0.007 |
| ftt5 − t5 | 4 | −0.097 ± 0.015 | −0.017 ± 0.008 | −0.015 ± 0.002 | +0.031 ± 0.014 | +0.004 ± 0.004 |
| quota − t5 | 4 | −0.027 ± 0.011 | −0.011 ± 0.003 | −0.010 ± 0.006 | +0.016 ± 0.008 | −0.002 ± 0.006 |
| Aug-PE − t5 (round 4) | 4 | +0.024 ± 0.009 | +0.049 ± 0.005 | +0.111 ± 0.010 | −0.019 ± 0.007 | −0.007 ± 0.003 |

## 3. Per attribute, ε 4 (round 0 → round 4; `fig2_per_attribute_eps4.png`)
- Length carries most of the blind drift: word_count t5 0.234 → 0.406; ft 0.316 → 0.181; ftt5 → 0.196; quota → 0.227; Aug-PE 0.353 → 0.501.
- primary_strength falls under every MAPLE vote (t5 0.204 → 0.154, ft → 0.074). primary_weakness rises a little (t5 0.142 → 0.173, ft 0.133 → 0.157).
- Largest rises in the attributes that are not generation metadata: novelty (t5 0.160 → 0.295, ft → 0.211), contribution type (0.139 → 0.240 / 0.222), and recommendation as read from the text (0.047 → 0.132 / 0.095).
- The ft embedder sees these attributes on the pool (val κ: tone 0.86, clarity 0.86, recommendation 0.85, novelty 0.77, contribution type 0.73) and they still drift. Being visible to the vote slows the drift; it does not stop it.
- Quota: strength gets worse in Qwen space (0.154 → 0.275 vs t5) and better against the Gemini-labelled test set (jsd_gemini 0.335 → 0.200). The target is AIM metadata in Gemini's label space: the same label-space mismatch as sample_size on bioRxiv.

## 4. MAUVE is very low on OpenReview, and the cause is form
- t5 MAUVE 0.04–0.13, gte MAUVE 0.01–0.05 in every arm (bioRxiv: ~0.6–0.7).
- Survivors are formatted differently from real reviews from round 0 on (`fig3_text_form_eps4.png`): **bold** in 55–74% of MAPLE survivors at round 0 (real: 12%), headings 26–40% (real: 11%); generated reviews often name the metadata value in bold ("**Novelty/Originality of Idea:**"). Under the t5 vote both shares rise further (round 4: 83% / 48%); under ft they stay flat.
- Length: MAPLE round 0 ≈ 260–340 words (real mean 395); t5 vote round 4 ≈ 560, ft ≈ 420, ftt5 ≈ 410, quota ≈ 440; Aug-PE round 9 ≈ 480.
- The arm ranking still holds in a third-party space: gte MAUVE ft > t5 at ε ∞, 4, 2 (CI excludes 0), n.s. at ε 1.
- The ε 2 gte job ran 2.5 h (ε 4: 6 min); its values are in line with the other ε.

## 5. Reading
1. C1 holds on a second dataset: under the t5 vote the blind attributes drift at ε 4 and 2, and in Aug-PE (no metadata, 9 rounds). As on bioRxiv, length is most of it.
2. C4 (ft vote) holds at every ε, and ftt5 gives about the same gain: it comes from fine-tuning the vote embedding, not from SciBERT.
3. New on OpenReview: the non-blind attributes drift away from their round-0 values in every MAPLE arm, toward a plateau (ε ∞), including attributes the ft embedder separates well. The ft vote lowers the plateau but does not remove it. This fits the drift bound (selection with contraction g < 1 against a variation step that pulls away), not the "blind only" picture.
4. Absolute fidelity on OpenReview is poor (form mismatch), so MAUVE there is a ranking tool, not a level. MAPLE reports only downstream accuracy on OpenReview.

## Next checks (not run)
- MAUVE on markdown-stripped text (same features, `**` / `#` / list markers removed): does the level rise to bioRxiv's range, and does the ranking stay?
- Per-class label fit: share of survivors whose Qwen-read area / recommendation equals their label id, per round (round CSVs have both).
- Downstream: Aug-PE's roberta-base area / recommendation classification and the ICL task.
