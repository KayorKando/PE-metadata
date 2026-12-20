#!/usr/bin/env bash
# Nano5 LOGIN node, repo root, after `git pull`: every Nano5 job of the 12/19 plan in one go, chained.
#   DRY=1 bash chain/nano5.sh          # print the plan (sbatch calls with made-up ids), submit nothing
#   bash chain/nano5.sh                # submit; PARTS="cls" or PARTS="pmc" for one part only
# Bash only (no Python on the login node). Run the one-time setup first: bash downstream/nano5_cls_setup.sh.
# The plan (claude/credit-runbook-2026-12-19.md), "A -> B" = B waits for A (ok: only if A succeeded; any: A ended):
#   OpenReview classification   or-cls-check (eps 4, 2 trainings) -ok-> or-cls (everything)
#   PMC, per eps in 2.0 1.0 inf  pmc-prep-eps<e> -ok-> PE t5 + ft x 5 seeds (2 jobs) -any-> gte MAUVE, NTP
#   PMC, eps 4.0                 Aug-PE x 5 -ok-> Aug-PE + ft x 5; MAUVE / NTP of eps 4 after Aug-PE and after any
#                                eps-4 PMC job still queued (12/15 chain)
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
  for f in MAPLE/pmc/pmc_train_metadata.csv MAPLE/pmc/MAPLE/PE.py; do      # what the submit scripts check
    [ -s "$PMC_ROOT/$f" ] || { echo "missing $PMC_ROOT/$f (pmc/README.md)"; exit 1; }
  done
  # PMC jobs of the 12/15 chain that are still queued (AIM, eps-4 prep, eps-4 PE): the new jobs that need them wait
  OLD_PREP=$(queued '^pmc-(aim|prep-eps4\.0)$')
  OLD4=$(queued '^pmc-(aim|prep-eps4\.0|pe4\.0-.*)$')
  [ -z "$OLD4" ] || echo "  waiting also for queued eps-4 jobs: $OLD4"
  if [ -z "$OLD_PREP" ]; then           # what the new preps read, made by AIM / the eps-4 prep
    for f in blind.json quota_sweep/test_ref_qwen.csv "MAPLE/pmc/pmc_train_metadata_aim_eps2.0_(1,9).csv" \
             "MAPLE/pmc/pmc_train_metadata_aim_eps1.0_(1,9).csv"; do
      [ -s "$PMC_ROOT/$f" ] || { echo "missing $PMC_ROOT/$f and no AIM / eps-4 prep job queued to make it"; exit 1; }
    done
  fi
  ALL=""
  declare -A PE_OF
  for e in $PMC_EPS; do
    time=06:00:00; [ "$e" = inf ] && time=12:00:00      # eps inf: T = 9 rounds
    sub pmc-prep-eps$e afterok "$OLD_PREP" EPS=$e SHARDS=4 -- --gres=gpu:4 --cpus-per-task=32 --mem=256G \
      --time=06:00:00 quota_sweep/nano5_prep_eps.sbatch
    P=$JOB
    wrap "$P" EPS=$e GROUP_BY=lam "VOTE_EMBS=t5 ft" LAMS=0 "SEEDS=$SEEDS" TIME=$time -- quota_sweep/nano5_pe_submit.sh
    PE_OF[$e]=$JOBS; ALL=$ALL:$JOBS
  done
  wrap "$OLD_PREP" EPS=4.0 "SEEDS=$SEEDS" TIME=12:00:00 -- augpe/nano5_augpe_submit.sh
  A=$JOBS; ALL=$ALL:$A
  wrap "$A" VOTE_EMB=ft EPS=4.0 "SEEDS=$SEEDS" TIME=16:00:00 -- augpe/nano5_augpe_submit.sh
  AF=$JOBS; ALL=$ALL:$AF
  PE_OF[4.0]=$OLD4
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
  sub pmc-claude-export afterany "$ALL:$OLD4" -- --time=02:00:00 annotator_check/nano5_claude_full.sbatch export
  unset PE_DATASET NANO5_DATA
fi
finish
[ -n "$DRY" ] || [[ " $PARTS " != *" pmc "* ]] || \
  echo "after pmc-claude-export ends, on the Mac: bash annotator_check/mac_claude_full.sh pmc pull | count | submit | fetch | push"
