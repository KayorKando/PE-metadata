# Downstream: next-token prediction on bioRxiv (BERT-NTP)

MAPLE's downstream task for bioRxiv (paper Fig. 3–4): train `prajjwal1/bert-small` as a causal language model on a
synthetic set, then measure next-token accuracy on the 2,000 real test abstracts.
`downstream/ntp.py` runs it for every arm; `downstream/summarize_ntp.py` makes the tables.

## What is the same as MAPLE, and what is added

| item | MAPLE (`biorxiv/utility_eval/`, transformers 4.55.4) | here |
|---|---|---|
| model | bert-small, `BertLMHeadModel`, `is_decoder = True` | the same |
| train set | survivors of the last PE round, text only | the same (`full`); also round 0, token-matched subsets, real texts, the round-0 pool |
| recipe | 512 tokens, 64 × 8 texts per update, 50 epochs (200 updates), AdamW lr 3e-4 constant, weight decay 0.01, no clipping, fp32, seed 42, last weights | the same; the loop is written out and tested against the transformers `Trainer` (same weights) |
| metric | correct next tokens / all tokens (`ntp_eval.py`), perplexity | the same formulas (`ntp_acc`, `ppl_maple`); also per predicted token (`ntp_acc_pred`, `loss`) |
| output | two numbers per run | plus one row per test text (`per_text.csv`) and the training-token count |

Three additions, each for one question:

1. **Per-text results.** Any split of the test set (tail / head classes, short / long texts, token position) is a sum
   over rows of `per_text.csv`. No new training is needed for the tail analysis.
2. **Training tokens and a token-matched variant.** Survivors of the t5 vote are longer than those of the ft vote
   (ε 4, round 4, seed 0: 363 vs 202 words on average), so 2,000 of them hold more training text. `full` is MAPLE's
   protocol. `tok<B>` trains every arm on a random subset of its texts with the same token total B (the smallest
   train set of the first call, kept in `ntp/token_budget.json`) and the same number of updates.
3. **Reference rows and noise.** `real` = 2,000 random private training texts (upper bound, not private);
   `pool` = 2,000 random texts of the round-0 pool before any vote. `TRAIN_SEEDS` repeats the training with other
   seeds (order of the texts, dropout): the spread is the noise of one number.

One difference from MAPLE's script: `is_decoder` is given when the model is loaded. MAPLE sets it on the config after
loading; with transformers 4.55.4 a batch in which every text reaches 512 tokens is then trained without the causal
mask. On bioRxiv this is rare (it needs a 16-text batch of only such texts), so the numbers stay comparable. Even
if 90 % of the texts reached 512 tokens, it would be about 10 of the 1,600 batches of a run.

## Run on Nano5 (login node, repo root)

```bash
cd ~/PE-metadata && git pull
bash downstream/nano5_ntp_setup.sh          # once: downloads bert-small (~120 MB), checks the env and the data

# 1. sanity first (1 GPU, 20 trainings, ~1.5 h): t5 vote, ft vote, Aug-PE, real texts; last round; MAPLE's protocol only
SOURCES="maple augpe real" RUNS_GLOB="maple/lam0* maple-ft/lam0* seed*" ROUNDS=last VARIANTS=full \
  sbatch --job-name=ntp-sanity --time=02:30:00 downstream/nano5_ntp.sbatch
cat /work/$USER/PE-metadata/ntp/NTP.md      # when it is done; see "What to check first" below

# 2. everything at eps 4: all arms, round 0 and last round, full + token-matched, real, pool (step 1 is not redone)
sbatch --gres=gpu:8 --cpus-per-task=64 --mem=384G --time=04:00:00 downstream/nano5_ntp.sbatch   # ~2.5 h on 8 GPUs

# 3. noise of one number: two more training seeds for two runs
SOURCES=maple RUNS_GLOB="maple/lam0 maple-ft/lam0" ROUNDS=last VARIANTS=full TRAIN_SEEDS="43 44" \
  sbatch --job-name=ntp-noise --time=00:45:00 downstream/nano5_ntp.sbatch

# 4. other eps (t5 and ft vote; no Aug-PE runs there: that source is skipped)
for e in 2.0 1.0 inf; do
  EPS=$e sbatch --job-name=ntp-eps$e --gres=gpu:2 --cpus-per-task=16 --mem=96G downstream/nano5_ntp.sbatch
done

# summary by hand (every job also writes it at its end)
module load miniconda3/24.11.1 && eval "$(conda shell.bash hook)" && conda activate /work/$USER/envs/maple
python downstream/summarize_ntp.py --root /work/$USER/PE-metadata/ntp \
  --test_ref /work/$USER/PE-metadata/quota_sweep/test_ref_qwen.csv

# results to copy back (small: no model weights; ~100 KB per training)
tar czf ~/ntp_results.tgz -C /work/$USER/PE-metadata ntp
```

Settings of the job (environment variables): `EPS`, `SOURCES` (maple, augpe, real, pool), `RUNS_GLOB`, `ROUNDS`
(`last`, `all`, numbers; `"0 4 last"` adds Aug-PE at MAPLE's last round), `VARIANTS` (`full`, `tok`, `len<L>`),
`TRAIN_SEEDS`, `SAMPLE_SEEDS`, `TOKEN_BUDGET`. They are listed at the top of `nano5_ntp.sbatch`.
One shard per GPU. A job that stops (time limit) is resumed by submitting the same line again: a training with a
`result.json` is skipped. Progress: `/work/$USER/logs/<job name>-<jobid>.out`, per shard
`/work/$USER/logs/ntp-<jobid>-shard<i>.log` (one line per training, with its seconds).

Time: about 4.5 minutes per training on one H100 (measured 2026-11-22: 265–267 s; 1,600 batches with a softmax over
30,522 tokens, fp32). Step 2 is about 270 trainings at ε 4, so about 20 GPU-hours; each other ε is about 50 trainings
(under 4 GPU-hours). Give a job enough `--time`: a job that hits its limit keeps what finished, but does not write
the summary (run it by hand, below).

## What to check first (step 1)

- **MAPLE's numbers.** `maple λ0` and `augpe` at ε 4 should lie in the range of MAPLE's Fig. 3 (next-token accuracy
  0.26–0.34) with MAPLE above Aug-PE. If not, stop and compare with MAPLE's own script before reading anything else.
- **`real` is the best row.** A synthetic set should not beat 2,000 real texts.
- **Train sets have 2,000 texts** (`train texts` column). Quota runs made before the survivor-shortfall fix
  (2026-11-19) have 1,924–1,999.
- **Training tokens** per arm (`train tokens` column, and `ntp/token_counts.csv` after step 2): how much longer the
  t5 arm is in bert-small tokens, and how many texts are cut at 512.

## Output

```
$PE_DATA/ntp/
  quota_sweep/eps4.0/<arm>/<run>/round<t>/<variant>-ts<seed>/{result.json, per_text.csv}
  augpe/eps4.0/seed<s>/round<t>/<variant>-ts<seed>/...
  real/n2000_s<k>/...      pool_eps4.0/n2000_s<k>/...
  token_counts.csv, token_budget.json
  NTP.md, ntp_runs.csv, ntp_settings.csv, ntp_paired.csv, ntp_groups.csv, ntp_noise.csv
```

- `result.json`: the train set (texts, tokens, texts at the 512 limit, mean words), the training (updates, epochs,
  first and final loss, seconds), the test metrics, versions and the git commit.
- `per_text.csv`: `idx` (row of the test CSV), `n_tokens` (with [CLS] and [SEP]), `n_correct`, `nll` (summed loss of
  the `n_tokens − 1` predicted tokens), `k0..k3` / `c0..c3` (predicted / correct tokens at positions 0–127,
  128–255, 256–383, 384–511).
- `ntp_settings.csv`: mean, sd, n over PE seeds per (tree, arm, λ, round, variant).
- `ntp_paired.csv`: differences to the t5 vote (`maple`, λ 0), paired by PE seed, with the 95% t-interval. Aug-PE is
  compared "last vs last" (each at its own last round) and at every round both have.
- `ntp_groups.csv`: the same inside groups of the test set:
  `category` (bioRxiv's own field, no annotator) and every `ref_<attribute>` (Qwen labels): tail / head / rare, where
  tail = the smallest classes summing to at most 20 % of the test set, each with at least 10 test texts (the rule
  of `figures/tail-counts-2026-11-18`); rare = small classes with fewer than 10 test texts;
  `length`: short / middle / long test texts (50-word bins; middle = the bins holding the bulk of the test set);
  `position`: position of the predicted token.
- `ntp_noise.csv`: sd over training seeds of one train set.

## How to read `full` against `tok<B>`

- `full`: what a user of the synthetic set gets (2,000 texts, as released). This is the number comparable with MAPLE.
- `tok<B>`: the same amount of training text for every arm. If an arm wins under `full` and loses or ties under
  `tok<B>`, its gain came from longer texts, not from better text.
- The `position` groups show where a gain sits: an arm trained on longer texts sees more tokens at positions above
  256, where few test tokens are (the real abstracts have about 220 words).

## Tests

`python -m pytest tests/test_ntp.py` (tiny random BERT, CPU, ~10 s; the comparison with the `Trainer` needs
`accelerate` and is skipped without it). They check: the model is causal and padding changes nothing; the evaluation
equals MAPLE's `ntp_eval.py` formulas; the training loop ends with the same weights as `transformers.Trainer` called
with MAPLE's arguments; token-matched subsets; run discovery, `last` round, shards, resuming; the summary's means,
paired differences and groups; the job script.

# Downstream: ICL autocomplete (inference only)

`downstream/icl_autocomplete.py` asks: does an LLM continue a **real** test text better when its prompt holds texts
from a synthetic set? A synthetic set helps only if it has texts close to each real text, so the gain reads how well
the set covers the real data (diversity). Design: the advisor's sketch of 2026-11-24 (project doc
`claude/advisor-notes-2026-11-24.md`, item 5). Summary: `downstream/summarize_icl.py`.

| item | setting |
|---|---|
| query | first 64 tokens of a real test text (`PREFIX`; LLM tokens) |
| target | the rest of the same text, at most 1,024 tokens (`CONT`): the full text for almost every abstract; texts with fewer than 32 target tokens are left out, the same texts for every row (`MIN_TEXT`: also the same texts across prefix lengths) |
| demos | 2,048 text tokens per prompt (`BUDGET`), at most 512 per demo (`DEMO_MAX`), at most 16 demos (`K`). Every set gets the same amount of demo text (no length confound as in NTP), and most demos are whole texts: with a low cap long texts lose their endings and short ones do not, which would favour sets of short texts on the late part of the target. A set of short texts gets more demos (`demos` column) |
| `retr` | the demos nearest to the query prefix (gte-base-en-v1.5 on the prefix only, never on the target; nearest demo last) |
| `rand` | random demos of the same set (in-domain text without relevance) |
| `meta` (optional, `MODES=meta`) | the demos nearest to the query **by metadata**: Hamming distance over the schema attributes (word_count left out), ties broken at random (`RAND_SEEDS`), nearest demo last. `META_SOURCE=qwen`: Qwen labels on both sides (`ref_*` of the test text, `eval_*` of the survivor; PE runs only, the real / pool CSVs have none and are skipped). `META_SOURCE=inherited`: MAPLE's Gemini label of the test text vs the AIM metadata a MAPLE set was generated from (what a MAPLE user receives; the real CSV: Gemini labels; Aug-PE has none and is skipped). The query's labels describe the whole test text, target included: compare sets within `meta`, not `meta` with `retr` |
| `zeroshot` | no demos; once per output root; the baseline of every gain |
| score | zero-shot NLL minus NLL on the same target tokens, nats per token (> 0: the demos help); also top-1 accuracy. See "Length" below |
| LLM | Llama-3.1-8B base (outside Qwen / Gemini / Claude); no chat template. Knowledge cutoff December 2023 overlaps the first months of the bioRxiv abstracts (April 2023 – August 2024). A seen text cannot favour one set (the gain is paired), but it leaves the demos less to add (smaller, noisier gain): the pilot checks that real demos still help. Clean alternative: `LLM_REPO=meta-llama/Meta-Llama-3-8B` (cutoff March 2023) |
| reference sets | `real` = 2,000 random private training texts (upper bound, not private), `pool` = round-0 pool (before any vote) |

Also per text: `sim_top1` (cosine of the query to its nearest set text = coverage) and `sim_used` (mean cosine of the
demos shown). `retr-...-minus-rand-...` in the summary = retr gain minus rand gain of the same set: what relevance
adds over in-domain text; `meta-<source>-minus-rand-...` the same for nearness by metadata. With labels, every mode also
records metadata coverage: `share_exact` (queries with at least one set text of the same label profile),
`meta_n_exact`, `meta_dist_top1`, `meta_dist_used` (table "Metadata coverage"). Encoder embeddings of each set are cached in `$PE_DATA/cache` (`iclretr_*.npy`, float16,
~3 MB per 2,000 texts): a set is embedded once for both modes and every prefix length.

**Length.** Every condition scores the same tokens of the same texts, so text length cannot bias a comparison between
sets; it only decides the weights when tokens are pooled into one number. Demos should help most right after the
prefix and less later (the LLM has read more of the real text by then), so pooling all tokens lets long texts and
late positions dominate. The summary therefore takes the gain per bucket of target positions (0–31, 32–63, 64–127,
128–255, 256–511, 512+; per-text columns `k_b<b>`, `nll_b<b>`, `c_b<b>`) and reports as `gain` the mean over target
positions 0–255 with each position weighted equally and each text weighted equally within a position. Robustness
columns: `gain_tok` (all tokens pooled) and `gain_text` (every text weighted equally).

## Run on Nano5 (login node, repo root)

```bash
cd ~/PE-metadata && git pull
# once: the LLM (~16 GB) into /work/$USER/models with curl (no Python on the login node). Llama-3.1 is gated:
# accept its license on huggingface.co first, then pass a read token (used for this download only).
hfsquota
HF_TOKEN=hf_xxx bash downstream/nano5_icl_setup.sh
#   no access: LLM_REPO=allenai/OLMo-2-1124-7B bash ..., then LLM=/work/$USER/models/OLMo-2-1124-7B (no token, but its
#   training data are newer than the bioRxiv abstracts: it may have seen the test texts; a fallback only)

# 1. pilot: prefix 32 / 64 / 128 on the same 200 test texts (MIN_TEXT=160), t5 and ft seed 0 + one real sample;
#    each prefix length has its own output root (..._p<P>_c1024_min160_test200)
for P in 32 64 128; do
  PREFIX=$P MIN_TEXT=160 MAX_TEST=200 SOURCES="maple real" RUNS_GLOB="maple/lam0 maple-ft/lam0" SAMPLE_SEEDS=0 \
    sbatch --job-name=icl-pilot-p$P --time=00:40:00 downstream/nano5_icl.sbatch
done
cat /work/$USER/PE-metadata/icl_ac/Llama-3.1-8B_p{32,64,128}_c1024_min160_test200/ICL.md

# 2. eps 4: t5 and ft vote (5 seeds each), Aug-PE, real and pool (5 samples each), retr + rand (pilot 12/14: P = 128)
PREFIX=128 sbatch --gres=gpu:4 --cpus-per-task=32 --mem=256G downstream/nano5_icl.sbatch

# 3. optional: demos nearest by metadata (same root: the zero-shot and rand runs are reused)
PREFIX=128 MODES=meta META_SOURCE=qwen sbatch --gres=gpu:4 --cpus-per-task=32 --mem=256G downstream/nano5_icl.sbatch
PREFIX=128 MODES=meta META_SOURCE=inherited sbatch --gres=gpu:4 --cpus-per-task=32 --mem=256G downstream/nano5_icl.sbatch

# summary by hand (every job also writes it at its end)
module load miniconda3/24.11.1 && eval "$(conda shell.bash hook)" && conda activate /work/$USER/envs/maple
python downstream/summarize_icl.py --root /work/$USER/PE-metadata/icl_ac/Llama-3.1-8B_p128_c1024 \
  --test_ref /work/$USER/PE-metadata/quota_sweep/test_ref_qwen.csv
tar czf ~/icl_results.tgz -C /work/$USER/PE-metadata icl_ac        # small: per-text CSVs, no model output
```

The summary needs Python: run it as part of a job (it is the last step of every job) or in an interactive `dev`
job, not on the login node. Settings are listed at the top of `nano5_icl.sbatch`. PMC: `PE_DATASET=pmc` with its own
data root; reference sets then have 5,000 texts and the header is "Patient summary:". Time is not measured yet:
about 2,000 prompts of ~2.4k tokens per job, expected a few minutes per job on one H100, plus ~1 min to load the LLM.

## What to check first (pilot)

- **Zero-shot NLL** looks sane (a rough guide, not measured: about 2 nats per token for an 8B base model on
  abstracts; values above 4 would point to a prompt or tokenization bug).
- **`real` retr gain > `real` rand gain > 0.** If real retrieved demos do not help, the task has no room for the
  synthetic sets: change the prefix / target split or the budget before the full run.
- **Which prefix length.** Pick the one where `real` retr minus rand is largest relative to its noise (the ± over
  test texts is not computed by the summary yet: compare the three `By target position` tables, and the t5 − ft Δ).
  The three roots use the same 200 texts (`MIN_TEXT=160`), so their numbers can be compared directly.
- **Gain by target position** (`By target position` table): expected to fall with position. If it is ~0 after the
  first buckets, the main number (positions 0–255) is the right summary; if it stays positive late, also look at
  `gain_tok`.
- **`n_near_dup`** in `result.json` (queries with a set text at cosine ≥ 0.95): for `real` this would be a near copy
  of a test abstract in the training split; it should be 0 or close to it.
- **`demo_tokens` = 2,048** for most queries (`share_full_budget`): if a set's texts are short, it gets more demos
  (`demos` column).

## Output

```
$PE_DATA/icl_ac/<LLM>_p<PREFIX>_c<CONT>[_min<MIN_TEXT>][_test<N>]/
  config.json                                   LLM, prefix / target lengths, test set: a later call must match
  zeroshot/{result.json, per_text.csv}
  quota_sweep/eps4.0/<arm>/<run>/round<t>/<tag>/{result.json, per_text.csv}      augpe/..., real/n2000_s<k>/...
  ICL.md, icl_runs.csv, icl_settings.csv, icl_paired.csv, icl_groups.csv
```

`<tag>` = `retr-gte-b2048m512k16` or `rand-b2048m512k16-s<seed>`. `per_text.csv`: one row per kept test text
(`idx` = row of the test CSV): `nll`, `n_correct`, `n_cont`, `n_demos`, `demo_tokens`, `sim_top1`, `sim_used`,
`demo_ids` (rows of the demo set, in prompt order), and per target-position bucket `k_b<b>`, `nll_b<b>`, `c_b<b>`. `icl_paired.csv`: differences to the t5 vote (`maple` λ0), paired
by PE seed. `icl_groups.csv`: the same inside tail / head classes (`ref_<attr>`, `category`), length groups and target-position
buckets (grouping `position`).

## Tests

`python -m pytest tests/test_icl_autocomplete.py` (tiny random Llama, CPU, ~30 s). They check: left padding and
batching do not change the scores, which equal a direct computation, also per target-position bucket; the
embedding cache gives the same numbers on a hit and a miss; the prompt layout and that the target ids are
the same in every condition; the demo budget, per-demo cap and order (nearest last); random draws fixed by the seed;
jobs, shards, resuming and the config guard; the summary's position-balanced, pooled and per-text gains, retr
minus rand, paired differences, groups and position groups;
the job script and the setup script (stub curl).

# Downstream: OpenReview classification (roberta-base, area / recommendation)

MAPLE's downstream task for OpenReview (paper Fig. 3, bottom; the same protocol as Aug-PE): fine-tune roberta-base on
a synthetic set to predict the review's area (12 classes) or recommendation (5), select the epoch by validation
accuracy, report test accuracy on the 2,798 real test reviews. `downstream/cls.py`; its docstring lists every setting
and where it comes from (MAPLE `openreview/downstream_eval_openreview.sh`, `utility_eval/run_classification.py`).
Labels of a synthetic text: the ones it was made for (MAPLE runs: the row's area / recommendation; Aug-PE runs: its
PE.LABEL_ID). No checkpoint is written: the test set is scored after every epoch and the best validation epoch's
score is kept (what MAPLE's load_best_model_at_end + predict gives). tests/test_cls.py checks the loop against the
transformers Trainer called with MAPLE's arguments.

```bash
cd ~/PE-metadata && git pull
bash downstream/nano5_cls_setup.sh      # once, curl only: roberta-base (~0.5 GB) + tiktoken's cl100k_base file; checks
# 1. small check first (1 GPU, 2 trainings, ~15 min): MAPLE t5 vote, eps 4, area only, seeds 0-1
EPS=4.0 SOURCES=maple RUNS_GLOB="maple/lam0 maple/lam0_seed1" TASKS=area \
  sbatch --job-name=or-cls-check --time=01:00:00 downstream/nano5_cls.sbatch
cat /work/$USER/PE-openreview/cls/CLS.md   # MAPLE Fig. 3: area ~0.42-0.47, recommendation ~0.44-0.46 at eps 4
# 2. everything: every eps, every arm, Aug-PE (+ ft), real reviews; last round (resumes; the check is not redone)
sbatch --gres=gpu:4 --cpus-per-task=32 --mem=192G --time=08:00:00 downstream/nano5_cls.sbatch
```
Settings (environment): `EPS` ("4.0 2.0 1.0 inf"), `SOURCES` (maple augpe augpe-ft real; also pool), `RUNS_GLOB`,
`ROUNDS` (last; "0 last" adds round 0), `TASKS`, `TRAIN_SEEDS` (42 = MAPLE's; Aug-PE used 0 1 2), `SAMPLE_SEEDS`.
Outputs: `/work/$USER/PE-openreview/cls/<tree>/<run>/round<t>/<task>-ts<seed>/{result.json, per_text.csv}`,
summary `cls/CLS.md`, `cls/runs.csv`, `cls/paired.csv` (arm − MAPLE t5, Aug-PE + ft − Aug-PE, same PE seed).
Time: not measured; estimate 4–6 min per training on one H100 (10 epochs of ~2,000 texts at 512 tokens, fp32, plus
validation + test after every epoch), ~140 trainings for everything = ~12 GPU-hours.

# Bonus downstream tasks A and B (2026-12-31)

Two tasks added beyond MAPLE's / Aug-PE's protocols, to answer "what does drift break". Design, controls and the
predictions written before any run: project docs `claude/downstream-bonus-tasks-2026-12-31.md` and
`claude/downstream-A-trts-openreview-2026-12-30.md`. Every text is stripped of markdown form first (MAUVE's `--clean`).

**A, OpenReview, `downstream/trts.py`: does a synthetic review still say what its label says?** Train on real,
test on synthetic (TRTS). Judges: roberta-base with cls.py's recipe, trained on the 8,396 real private reviews (true
area / recommendation), best validation epoch, weights kept in `trts/judge/` (~0.5 GB each). They read every round
of the t5 / ft runs (ours and MAPLE's T), Aug-PE (+ ft) and the Aug-PE runs' `prior.csv` (the LLM's unprompted texts).
Per set: agreement with the label the text was made for (also per class and / ceiling = the judge's real test
accuracy) and the JSD of the judge's predicted distribution to the made-for labels and to the prior's.
Control: area (topic, seen by the t5 vote) vs recommendation (tone, expected unseen): `precheck` checks that premise.

**B, bioRxiv, `downstream/tstr_attr.py`: one SciBERT classifier per attribute, synthetic → real (TSTR).** Labels:
the 8 content attributes (Claude, both sides) and ACTG-ARL's research domain (Claude with ACTG-ARL's prompt, copied
verbatim to `downstream/prompts/`; the only label the ft vote never trained on). Train sets: round 0 and the last
round of the t5 / ft runs, plus 5 real samples of 2,000. Recipe: ACTG-ARL's, with warmup 10 % of the steps (their
500 steps exceed our ~250). Variant `rw`: weighted to the attribute's AIM marginal (control (i)). Main figure:
drift (Δ JSD of the train labels to the test labels, round 0 → last) against Δ macro-F1, one point per label.

```bash
cd ~/PE-metadata && git pull                 # login node; nothing below runs Python there
S="--gres=gpu:1 --cpus-per-task=8 --mem=48G --time=00:30:00"      # small jobs (Nano5 refuses CPU-only jobs)
# A: premise first, then the run (2 judges on 2 GPUs; reads every round; ends with the summary)
MODE=precheck sbatch $S downstream/nano5_trts.sbatch;  cat /work/$USER/PE-openreview/trts/precheck/PRECHECK.md
sbatch downstream/nano5_trts.sbatch;                    cat /work/$USER/PE-openreview/trts/TRTS.md
# B: texts to label -> Mac (Claude API) -> precheck -> run (4 GPUs, ends with the summary)
MODE=export sbatch $S downstream/nano5_tstr.sbatch
#   Mac, repo root:  for k in domain schema; do for c in pull count submit; do bash downstream/mac_bonus_labels.sh $k $c; done; done
#                    later: bash downstream/mac_bonus_labels.sh <k> status | fetch | push   (both k)
MODE=precheck sbatch $S downstream/nano5_tstr.sbatch;  cat /work/$USER/PE-metadata/tstr/PRECHECK.md
sbatch downstream/nano5_tstr.sbatch;                    cat /work/$USER/PE-metadata/tstr/TSTR.md
```
Both jobs resume (a finished judge / reading / training is skipped): after a time limit, or when new runs exist
(e.g. orT's), submit the same line again. Settings are listed at the top of each `.sbatch`.
Outputs: `trts/{judge,read}/…`, `TRTS.md`, `runs.csv`, `curves.csv` (data of `trts_curves.png`), `paired.csv`
(ft − t5, Aug-PE + ft − Aug-PE, per round and of the per-seed slopes), `slopes.csv`, `priors.csv`;
`tstr/<tree>/<run>/round<t>/<label>-<variant>-ts<seed>/{result.json, per_text.csv}`, `TSTR.md`, `runs.csv`,
`settings.csv`, `paired.csv` (ft − t5, t5+rw − t5, ft − t5+rw, ft+rw − t5+rw), `drift.csv` (data of
`drift_vs_downstream_eps4.0.png`), `PRECHECK.md`.
Time (estimates, not measured): A ≈ 20 min per judge + ≈ 15 min of reading per shard; B ≈ 300 trainings of 1–2 min
on 4 GPUs ≈ 2 h; Claude labels for B ≈ 45k short domain calls + ≈ 9k schema calls (`count` gives the cost).
Tests: `python -m pytest tests/test_bonus_downstream.py` (tiny random BERT, CPU, ~10 s): metrics by hand, the
reweighting and the warmup schedule, the domain-label patch of annotate_claude.py, tiny end-to-end runs that resume
and summarize, and the job / Mac scripts (stubs).

## Running A and B on the lab GPU box
See `lab/README.md` (3x RTX Pro 6000, no Slurm: `bash lab/run.sh downstream/nano5_tstr.sbatch 1,1,2,2 MODE=run`).
