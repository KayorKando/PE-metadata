#!/usr/bin/env bash
# Submit the vanilla Aug-PE drift runs on NCHC Nano5: one job, one H100 per seed, seeds in parallel.
# Run on the login node from the repo root. It only checks inputs and calls sbatch once.
#   bash augpe/nano5_augpe_submit.sh                          # eps 4.0, seeds 0-4 -> 1 job, 5 GPUs
#   SEEDS="0 1" EPS=2.0 AFTER=<jobid> bash augpe/nano5_augpe_submit.sh
# Settings: SEEDS ("0 1 2 3 4"), EPS (4.0), TIME (03:00:00: T = 9 rounds + round-0 pool, ~75-90 min expected),
# CPUS_PER_RUN (8; Nano5 allows at most 12 per GPU), MEM_PER_RUN (64, GB), AFTER (job id), PARTITION (normal),
# EXTRA (augpe_pe.py flags). Finished seeds (DONE) are left out; unfinished ones resume after their last round.
# OpenReview: export PE_DATASET=openreview first (see openreview/README.md); TIME=05:00:00 there (longer texts).
# VOTE_EMB=ft: the ablation "Aug-PE + fine-tuned vote, no MAPLE initialization" -> augpe-ft/eps<eps>/seed<s>; per seed
# it labels the t5 run's round-0 pool with Qwen, trains an embedder on it, then runs Aug-PE with that vote (see
# nano5_augpe.sbatch). Needs the t5 runs' pool.csv (or AFTER=<t5 job>). Default TIME 04:00:00 (+ labels + training).
#   VOTE_EMB=ft bash augpe/nano5_augpe_submit.sh
set -eo pipefail
SEEDS=${SEEDS:-0 1 2 3 4}
EPS=${EPS:-4.0}
VOTE_EMB=${VOTE_EMB:-t5}
case $VOTE_EMB in t5) TIME=${TIME:-03:00:00} ;; ft) TIME=${TIME:-04:00:00} ;; *) echo "VOTE_EMB must be t5 or ft"; exit 1 ;; esac
CPUS_PER_RUN=${CPUS_PER_RUN:-8}
MEM_PER_RUN=${MEM_PER_RUN:-64}
AFTER=${AFTER:-}
PARTITION=${PARTITION:-normal}
[ -f augpe/nano5_augpe.sbatch ] || { echo "run from the repo root"; exit 1; }
source quota_sweep/nano5_lib.sh
export PE_DATASET=${PE_DATASET:-biorxiv}
PE_DATA=$(nano5_data)
[ "$CPUS_PER_RUN" -le 12 ] || { echo "CPUS_PER_RUN $CPUS_PER_RUN > 12 (Nano5 limit per GPU)"; exit 1; }
need="quota_sweep/test_ref_qwen.csv $(private_csv) MAPLE/$(maple_subdir)/MAPLE/PE.py"
[ "$PE_DATASET" = biorxiv ] || need="$need blind.json"
for f in $need; do
  # with AFTER, the eps-4 prep job may still be making the test reference and blind.json (OpenReview)
  [ -n "$AFTER" ] && [ "$PE_DATASET" != biorxiv ] && [[ $f == quota_sweep/test_ref_qwen.csv || $f == blind.json ]] && continue
  [ -s "$PE_DATA/$f" ] || { echo "missing $PE_DATA/$f (see quota_sweep/nano5_pe_setup.sh; OpenReview: openreview/README.md)"; exit 1; }
done
ROOT=$PE_DATA/augpe/eps$EPS
[ "$VOTE_EMB" = t5 ] || ROOT=$PE_DATA/augpe-ft/eps$EPS
todo=()
for s in $SEEDS; do
  if [ -f "$ROOT/seed$s/DONE" ]; then echo "  done already: seed$s"; continue; fi
  if [ "$VOTE_EMB" = ft ] && [ -z "$AFTER" ] && [ ! -s "$PE_DATA/augpe/eps$EPS/seed$s/pool.csv" ]; then
    echo "missing $PE_DATA/augpe/eps$EPS/seed$s/pool.csv: the ft arm starts from the t5 run's round-0 pool"; exit 1
  fi
  todo+=("$s")
done
[ ${#todo[@]} -gt 0 ] || { echo "nothing to submit: all seeds are done"; exit 0; }
n=${#todo[@]}
[ "$n" -le 8 ] || { echo "$n seeds would need $n GPUs (> 8 per node): submit fewer SEEDS at a time"; exit 1; }
dep=(); [ -z "$AFTER" ] || dep=(--dependency=afterok:"$AFTER")
export EPS EXTRA=${EXTRA:-} NANO5_DATA=$PE_DATA PE_DATASET SEEDS="${todo[*]}" VOTE_EMB  # sbatch passes the env on
name=augpe-eps$EPS; [ "$VOTE_EMB" = t5 ] || name=augpe-ft-eps$EPS
echo "job $name ($PE_DATASET, $PE_DATA): seeds ${todo[*]} on $n GPU(s), limit $TIME${AFTER:+, after job $AFTER}"
sbatch --job-name="$(job_prefix)$name" --gres=gpu:"$n" --cpus-per-task=$((CPUS_PER_RUN * n)) --mem=$((MEM_PER_RUN * n))G \
  --time="$TIME" --partition="$PARTITION" "${dep[@]}" augpe/nano5_augpe.sbatch
