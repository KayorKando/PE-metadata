#!/usr/bin/env bash
# Nano5 LOGIN node, repo root, after `git pull`: every Nano5 job of the 12/19 plan in one go, chained.
#   DRY=1 bash chain/nano5.sh          # print the plan (sbatch calls with made-up ids), submit nothing
#   bash chain/nano5.sh                # submit; PARTS="cls" or PARTS="pmc" for one part only
# Bash only (no Python on the login node). Run the one-time setup first: bash downstream/nano5_cls_setup.sh.
# The plan (claude/credit-runbook-2026-12-19.md), "A -> B" = B waits for A (ok: only if A succeeded; any: A ended):
#   OpenReview classification   or-cls-check (eps 4, 2 trainings) -ok-> or-cls (everything)
#   PMC, eps 4.0                 pmc-aim (if an AIM file is missing) -ok-> pmc-prep-eps4.0 (if not done) -ok-> PE t5 + ft
#                                x 5 seeds (unfinished runs only); jobs of the 12/15 chain still queued are waited for
#                                instead; then Aug-PE x 5 -ok-> Aug-PE + ft x 5
#   PMC, per eps in 2.0 1.0 inf  pmc-prep-eps<e> (after AIM) -ok-> PE t5 + ft x 5 seeds (2 jobs; also after the eps-4
#                                prep: blind.json, test reference) -any-> gte MAUVE, NTP
#   PMC, Claude export           after every PE / Aug-PE job above (any) -> then the Mac: mac_claude_full.sh pmc pull ...
# Nano5 runs at most 2 of your jobs at a time; the rest wait in the queue, so the whole chain takes days. Jobs that wait
# for others show "(Dependency)" in squeue. Every job skips finished work, so a rerun after a failure is safe.
set -eo pipefail
[ -f chain/nano5.sh ] || { echo "run from the repo root"; exit 1; }
PARTS=${PARTS:-cls pmc}
SEEDS=${SEEDS:-0 1 2 3 4}
PMC_EPS=${PMC_EPS:-2.0 1.0 inf}
PMC_ROOT=${PMC_ROOT:-/work/$USER/PE-pmc}
GTE=Alibaba-NLP/gte-base-en-v1.5
CHAIN_NAME=nano5
unset PE_DATASET NANO5_DATA GEN_TP GEN_MODEL     # each part sets its own dataset; nothing left from this shell
source chain/lib.sh

for p in $PARTS; do case $p in cls|pmc) ;; *) echo "PARTS: cls and / or pmc (got $p)"; exit 1 ;; esac; done
re=()                                             # only the requested parts: PARTS=pmc runs fine while or-cls is queued
if [[ " $PARTS " == *" cls "* ]]; then re+=('or-cls(-check)?'); fi
if [[ " $PARTS " == *" pmc "* ]]; then
  re+=('pmc-(prep-eps(2\.0|1\.0|inf)|pe(2\.0|1\.0|inf)-.*|augpe(-ft)?-eps4\.0|mauve-.*|ntp-.*|claude-export)')
fi
guard "^($(IFS='|'; echo "${re[*]}"))$"
dead '^(or-cls.*|pmc-.*)$'

if [[ " $PARTS " == *" cls "* ]]; then
  echo "== OpenReview classification (data /work/$USER/PE-openreview)"
  sub or-cls-check afterok "" EPS=4.0 SOURCES=maple "RUNS_GLOB=maple/lam0 maple/lam0_seed1" TASKS=area -- \
    --time=01:00:00 downstream/nano5_cls.sbatch
  C=$JOB
  sub or-cls afterok "$C" -- --gres=gpu:4 --cpus-per-task=32 --mem=192G --time=08:00:00 downstream/nano5_cls.sbatch
fi

if [[ " $PARTS " == *" pmc "* ]]; then
  echo "== PMC (data $PMC_ROOT)"
  export PE_DATASET=pmc NANO5_DATA=$PMC_ROOT
  WRAP_PREFIX=pmc-
  [ "$(cat "$PMC_ROOT/DATASET" 2>/dev/null)" = pmc ] || { echo "$PMC_ROOT is not the PMC root (PMC_ROOT=...)"; exit 1; }
  for f in MAPLE/pmc/pmc_train_metadata.csv MAPLE/pmc/pmc_valid_metadata.csv MAPLE/pmc/pmc_test_metadata.csv \
           MAPLE/pmc/MAPLE/PE.py; do                     # the Claude ground truth and MAPLE's code (pmc/README.md)
    [ -s "$PMC_ROOT/$f" ] || { echo "missing $PMC_ROOT/$f (pmc/README.md)"; exit 1; }
  done
  # eps 4 first: AIM, the eps-4 prep (also makes test_ref_qwen.csv and blind.json, which every PMC run reads) and the
  # eps-4 PE runs. Jobs of the 12/15 chain still queued are waited for; what is missing and not queued is submitted;
  # what exists is skipped.
  AIMJ=$(queued '^pmc-aim$'); P4=$(queued '^pmc-prep-eps4\.0$'); OLDPE4=$(queued '^pmc-pe4\.0-.*$')
  [ -z "$AIMJ$P4$OLDPE4" ] || echo "  queued from before (waited for): aim ${AIMJ:--} prep-eps4.0 ${P4:--} pe4.0 ${OLDPE4:--}"
  aim_missing=""
  for e in 4.0 2.0 1.0; do [ -s "$PMC_ROOT/MAPLE/pmc/pmc_train_metadata_aim_eps${e}_(1,9).csv" ] || aim_missing=1; done
  if [ -z "$AIMJ" ] && [ -n "$aim_missing" ]; then
    sub pmc-aim afterok "" -- pmc/nano5_aim.sbatch
    AIMJ=$JOB
  fi
  prep4_done=1
  for f in blind.json quota_sweep/test_ref_qwen.csv round0/eps4.0/pool.csv reannotate/eps4.0/pool_qwen.csv \
           vote_embedding/eps4.0/normsoftmax/heads.pt; do [ -s "$PMC_ROOT/$f" ] || prep4_done=""; done
  if [ -z "$P4" ] && [ -z "$prep4_done" ]; then
    sub pmc-prep-eps4.0 afterok "$AIMJ" EPS=4.0 SHARDS=4 -- --gres=gpu:4 --cpus-per-task=32 --mem=256G \
      --time=06:00:00 quota_sweep/nano5_prep_eps.sbatch
    P4=$JOB
  fi
  PE4=$OLDPE4
  if [ -z "$OLDPE4" ]; then                              # finished runs (DONE) are left out by the submit script
    wrap "$P4" EPS=4.0 GROUP_BY=lam "VOTE_EMBS=t5 ft" LAMS=0 "SEEDS=$SEEDS" TIME=06:00:00 -- quota_sweep/nano5_pe_submit.sh
    PE4=$JOBS
  fi
  ALL=$PE4
  declare -A PE_OF
  PE_OF[4.0]=$PE4
  for e in $PMC_EPS; do
    time=06:00:00; [ "$e" = inf ] && time=12:00:00      # eps inf: T = 9 rounds
    sub pmc-prep-eps$e afterok "$AIMJ" EPS=$e SHARDS=4 -- --gres=gpu:4 --cpus-per-task=32 --mem=256G \
      --time=06:00:00 quota_sweep/nano5_prep_eps.sbatch
    P=$JOB
    wrap "$P:$P4" EPS=$e GROUP_BY=lam "VOTE_EMBS=t5 ft" LAMS=0 "SEEDS=$SEEDS" TIME=$time -- quota_sweep/nano5_pe_submit.sh
    PE_OF[$e]=$JOBS; ALL=$ALL:$JOBS
  done
  wrap "$P4" EPS=4.0 "SEEDS=$SEEDS" TIME=12:00:00 -- augpe/nano5_augpe_submit.sh
  A=$JOBS; ALL=$ALL:$A
  wrap "$A" VOTE_EMB=ft EPS=4.0 "SEEDS=$SEEDS" TIME=16:00:00 -- augpe/nano5_augpe_submit.sh
  AF=$JOBS; ALL=$ALL:$AF
  echo "-- scorers (start when their runs ended, whatever the outcome)"
  for e in 4.0 $PMC_EPS; do
    sub pmc-mauve-eps$e afterany "${PE_OF[$e]}" EPS=$e CLEAN=1 MODEL=$GTE -- --gres=gpu:2 --cpus-per-task=16 \
      --mem=96G --time=04:00:00 quota_sweep/nano5_mauve.sbatch
    dep=${PE_OF[$e]}; [ "$e" = 4.0 ] && dep=$dep:$A      # the eps-4 NTP job also trains on the Aug-PE runs
    sub pmc-ntp-eps$e afterany "$dep" EPS=$e "VARIANTS=full len256" -- --gres=gpu:4 --cpus-per-task=32 \
      --mem=192G --time=12:00:00 downstream/nano5_ntp.sbatch
  done
  sub pmc-mauve-augpe afterany "$A" EPS=4.0 CLEAN=1 MODEL=$GTE "MAUVE_ROOT=$PMC_ROOT/augpe/eps4.0" "RUNS_GLOB=seed*" -- \
    --gres=gpu:2 --cpus-per-task=16 --mem=96G --time=04:00:00 quota_sweep/nano5_mauve.sbatch
  sub pmc-mauve-augpe-ft afterany "$AF" EPS=4.0 CLEAN=1 MODEL=$GTE "MAUVE_ROOT=$PMC_ROOT/augpe-ft/eps4.0" "RUNS_GLOB=seed*" -- \
    --gres=gpu:2 --cpus-per-task=16 --mem=96G --time=04:00:00 quota_sweep/nano5_mauve.sbatch
  sub pmc-claude-export afterany "$ALL" -- --time=02:00:00 annotator_check/nano5_claude_full.sbatch export
  unset PE_DATASET NANO5_DATA
fi
finish
[ -n "$DRY" ] || [[ " $PARTS " != *" pmc "* ]] || \
  echo "after pmc-claude-export ends, on the Mac: bash annotator_check/mac_claude_full.sh pmc pull | count | submit | fetch | push"
