# PMC-Patients runs (third dataset)

Why: the advisor (2026-12-12) wants PMC-Patients in the paper because ACTG-ARL reports on it, with the labels we make
ourselves and every comparison controlled to one LLM (2026-12-14). Kando's design (2026-12-14):

| labels of | annotator | role |
|---|---|---|
| private set (240,294), val, test | **Claude** (Haiku 5.5, MAPLE's PMC prompt, Batch API from the Mac) | ground truth: AIM's input, the donated examples, the test reference |
| round-0 pool | **Qwen** (guided JSON, greedy), in the prep job | trains the ft vote embedder (as on bioRxiv / OpenReview) |
| survivors, in the loop | Qwen (`eval_` labels, test reference `test_ref_qwen.csv`) | diagnostic, written by every run |
| survivors, for the paper | **Claude** (`annotator_check/claude_full.py`, as the bioRxiv / OpenReview relabel) | JSD against the Claude test labels |

So the ground truth and the paper's evaluation come from one LLM (Claude), and the ft embedder never sees Claude
labels (no circularity). This plays the role MAPLE's Gemini labels play on bioRxiv / OpenReview.

## What is different from bioRxiv / OpenReview

| item | PMC |
|---|---|
| data | MAPLE ships `pmc/` code only. `pmc/prepare_data.py` splits PMC-Patients V2 (250,294 summaries, CC BY-NC-SA 4.0) into **240,294 private + 5,000 val + 5,000 test**, seeded shuffle. 240,294 is the n behind MAPLE's PMC noise multipliers (checked: `privacy.pe_noise`) and ACTG-ARL's train size; their split itself is not released |
| ground truth | Claude on all 250,294 texts (`pmc/mac_pmc_gt.sh`), merged by `pmc/finalize_labels.py` into `MAPLE/pmc/pmc_{train,valid,test}_metadata.csv` (+ `label_ok`). Failed calls (refusals): train rows kept but left out of AIM's input, val rows dropped, test rows left out of every JSD |
| schema | MAPLE `pmc/utility_eval/extract_metadata.py` (= ACTG-ARL's PMC schema): medical_specialty (21), clinical_focus (4), patient_age_group (5), condition_chronicity (5), narrative_structure (4), primary_intervention_type (4), diagnostic_certainty (4), patient_outcome (7); word_count measured |
| AIM | `pmc/run_aim.py`: MAPLE's `aim/` code, mbi 1.0.0, on the Claude labels; rho_AIM = 0.1 rho, delta = 1/n (n = 240,294); word_count clipped to [50, 650], bins of 50 (as MAPLE's bioRxiv script) |
| prompts | MAPLE `pmc/MAPLE/PE_M+E.py` (loaded as `MAPLE` by `pe_data.import_maple`) and `PE.py` (Aug-PE) |
| size | **5,000 survivors per round** (MAPLE's PMC `PE_num_syn`; ACTG-ARL's PMC sets are 5,000 too): 35,000 round-0 prompts |
| eps -> (T, sigma), MAPLE | 4: (4, 2.830), 2: (4, 5.280), 1: (4, 9.983), inf: (9, 0) (MAPLE `pmc/MAPLE/main_experiment.sh`) |
| eps -> (T, sigma), Aug-PE | 4: (9, 3.558), 2: (9, 6.598), 1: (9, 12.409) |
| vote | not class-conditional (one label id), as bioRxiv |
| blind attributes | from the eps-4 round-0 pool (k-NN screen) -> `$NANO5_DATA/blind.json`, as OpenReview |
| ft vote | BiomedBERT (as bioRxiv), normsoftmax, trained on Qwen labels of the round-0 pool |
| downstream | bert-small NTP, MAPLE's recipe (MAPLE `pmc/utility_eval`), with 5,000 texts per set: `--n 5000 --updates 500` |

## 1. Ground truth, on the Mac (repo root)

```bash
bash pmc/mac_pmc_gt.sh download     # PMC-Patients-V2.json, ~1 GB -> ~/pe-local/PE-pmc/raw/
bash pmc/mac_pmc_gt.sh split        # pmc_texts.csv + pmc_texts.json (sizes, duplicate texts across splits)
bash pmc/mac_pmc_gt.sh count        # free token count + cost (expected roughly USD 15-30)
bash pmc/mac_pmc_gt.sh count --limit 20 && bash pmc/mac_pmc_gt.sh submit --loop 30   # waves of <= 190,000 requests
bash pmc/mac_pmc_gt.sh status       # then fetch; submit --retry_errors; fetch again
bash pmc/mac_pmc_gt.sh fetch
bash pmc/mac_pmc_gt.sh finalize     # metadata CSVs, pmc_test_labels_claude.csv, pmc_labels.json
bash pmc/mac_pmc_gt.sh push         # to /work/kando1014/PE-pmc/MAPLE/pmc (one ssh, one OTP)
```
The batch queue limit is per API account: do not run the bioRxiv / OpenReview relabel (`mac_claude_full.sh`) at the
same time. MAPLE's PMC prompt is read from `~/CovPE/MAPLE` (`MAPLE_DIR=...` for another clone).
Check `pmc_labels.json`: failed calls per split (bioRxiv had 0.3 % refusals; case reports may have more) and
`age_group_matches_real_age` (Claude's patient_age_group against PMC-Patients' real age field).

## 2. Nano5

Rules (NCHC, 2026-12-14): the login node only runs `git pull`, `sbatch`, short copies and installs; every Python job
goes through `sbatch`. `pmc/nano5_setup.sh` follows that.

```bash
# Mac: commit and push the code first. Then on the Nano5 login node, repo root:
cd ~/PE-metadata && git pull
hfsquota                                       # PMC adds ~5-8 GB under /work
bash pmc/nano5_setup.sh                        # once: /work/$USER/PE-pmc, MAPLE pmc/ + aim/ code, aim env

export PE_DATASET=pmc NANO5_DATA=/work/$USER/PE-pmc     # every command below needs these two

# a. AIM at eps 4 / 2 / 1 on the Claude labels (CPU work, 1 GPU held), after the push from the Mac
A=$(sbatch --parsable pmc/nano5_aim.sbatch)

# b. prep per eps (round-0 pool on 4 GPUs, Qwen labels of the pool, BiomedBERT ft embedder; the eps-4 job also makes
#    the Qwen test reference, the sentence-t5 embeddings of the 240k private texts, and blind.json)
P4=$(EPS=4.0 SHARDS=4 sbatch --parsable --job-name=pmc-prep-eps4.0 --gres=gpu:4 --cpus-per-task=32 --mem=256G \
     --time=06:00:00 --dependency=afterok:$A quota_sweep/nano5_prep_eps.sbatch)

# c. PE runs, 5 seeds = 1 job of 5 H100
S="0 1 2 3 4"
EPS=4.0 AFTER=$P4 GROUP_BY=lam VOTE_EMBS="t5 ft" LAMS=0 SEEDS="$S" TIME=06:00:00 bash quota_sweep/nano5_pe_submit.sh

# later, same pattern: other eps (prep with EPS=2.0 / 1.0 / inf, AFTER=$P4:<own prep>); Aug-PE
#   EPS=4.0 AFTER=$P4 SEEDS="$S" TIME=12:00:00 bash augpe/nano5_augpe_submit.sh
# third-party MAUVE (gte), as openreview/README.md step 3; NTP:
#   sbatch --gres=gpu:4 --cpus-per-task=32 --mem=192G downstream/nano5_ntp.sbatch      (PE_DATASET=pmc set above)

unset PE_DATASET NANO5_DATA                    # back to bioRxiv in this shell
```

## 3. Evaluation with the ground-truth LLM (Claude)

As the bioRxiv / OpenReview relabel (`annotator_check/README.md`, "Full relabel"), with `pmc` for the dataset:
`PE_DATASET=pmc sbatch annotator_check/nano5_claude_full.sbatch export` (Nano5), then on the Mac
`bash annotator_check/mac_claude_full.sh pmc pull | count | submit | status | fetch | push`, then
`PE_DATASET=pmc sbatch annotator_check/nano5_claude_full.sbatch analyze`. Both Nano5 steps pick up
`MAPLE/pmc/pmc_test_labels_claude.csv` by themselves: export does not send the test texts again, analyze scores the
survivors against those ground-truth test labels. Round 0 + last round of t5 and ft, 5 seeds: at most ~85k unique
texts (round-0 survivors all come from one 35k pool), about USD 5-10.

At most 2 Nano5 jobs run at a time; every job is resumable (rerun the same line).

## Rough cost (estimates)

| step | wall time | cost |
|---|---|---|
| Claude ground truth, 250,294 texts (Batch) | hours (2 waves) | ~USD 15-30 (`count` gives the exact estimate) |
| AIM, 3 levels (CPU) | unknown, likely < 1 h per level | ~1-3 GPU-hours (one GPU held) |
| prep eps 4 (35k prompts on 4 GPUs, then 1 GPU) | ~3 h | ~12 GPU-hours |
| PE eps 4, t5 + ft, 5 seeds each (T = 4, 30k variations per round) | ~2-3 h per job | ~25 GPU-hours |
| Claude labels of the survivors (round 0 + last, t5 + ft) | hours | ~USD 5-10 |
| full grid as OpenReview (4 eps, Aug-PE, MAUVE, NTP) | about a week | ~200 GPU-hours |

## Outputs, under /work/$USER/PE-pmc/

`MAPLE/pmc/` (a real folder, not the bioRxiv clone): MAPLE's PMC code, `pmc_{train,valid,test}_metadata.csv`,
`pmc_test_labels_claude.csv`, `pmc_labels.json`, `pmc_texts.json`, `pmc_train_metadata_aim_eps*_(1,9).csv/.json`;
then as OpenReview: `round0/eps*/pool.csv`, `reannotate/eps*/pool_qwen.csv`, `vote_embedding/eps*/normsoftmax/`,
`quota_sweep/test_ref_qwen.csv`, `blind.json`, `quota_sweep/eps*/maple[-ft]/lam0/`, `augpe/eps4.0/seed*/`, `ntp/`,
`claude_full/`. The Mac keeps `~/pe-local/PE-pmc/` (raw data, `pmc_texts.csv`, Claude's labels and batch state).

## Caveats to state in the paper

- Our split is a seeded shuffle with ACTG-ARL's sizes, not their split; their synthetic PMC sets (ACTG-ARL repo,
  `data/generated/`) can still be scored on our test set, but some of our test texts may be in their training set.
- AIM is fitted on Claude labels, not MAPLE's Gemini labels; the private set's labels come from an API model
  (MAPLE does the same with Gemini on bioRxiv / OpenReview).
- Texts longer than 650 words are requested as 650 (the generator's max_tokens = 1024).
