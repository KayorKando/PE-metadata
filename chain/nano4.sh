#!/usr/bin/env bash
# Nano4 LOGIN node, repo root, after nano4/README.md steps 1-3 (code, data from Nano5, env, models): the 32B jobs in
# one go, chained ("A -> B" = B waits for A; ok = only if A succeeded, any = A ended):
#   nano4-smoke (partition dev) -ok-> prep-gen32b (4 x H200) -ok-> PE t5 x 5 seeds, PE ft x 5 seeds (2 jobs) -any-> gen32b-claude-export
#   DRY=1 bash chain/nano4.sh     # print the plan, submit nothing
#   bash chain/nano4.sh           # submit
# If the smoke test fails, everything behind it waits (DependencyNeverSatisfied): read its log, fix, scancel the
# chain (the line printed at the end), rerun. gte MAUVE on Nano4 is not set up yet (nano4/README.md step 6).
set -eo pipefail
[ -f chain/nano4.sh ] || { echo "run from the repo root"; exit 1; }
[ -n "$CONDA_MODULE" ] && [ -n "$SBATCH_PARTITION" ] || source nano4/env.sh
SEEDS=${SEEDS:-0 1 2 3 4}
ROOT=${GEN_ROOT:-/work/$USER/PE-gen-Qwen2.5-32B-Instruct}
CHAIN_NAME=nano4
unset PE_DATASET NANO5_DATA GEN_TP GEN_MODEL
source chain/lib.sh
[ -s "$ROOT/GENERATOR" ] || { echo "no 32B data root $ROOT yet: bash nano4/setup.sh models"; exit 1; }
guard '^(nano4-smoke|prep-gen32b|pe-(t5|ft)-lam0|gen32b-claude-export)$'
dead '^(nano4-smoke|prep-gen32b|pe-.*|gen32b-claude-export)$'
echo "== 32B generator, bioRxiv eps 4 (root $ROOT, partition $SBATCH_PARTITION)"
sub nano4-smoke afterok "" -- --partition="${SMOKE_PARTITION:-dev}" nano4/smoke.sbatch    # dev: 1 h limit, starts sooner
S=$JOB
sub prep-gen32b afterok "$S" "NANO5_DATA=$ROOT" GEN_TP=1 EPS=4.0 SHARDS=4 -- --gres=gpu:4 --cpus-per-task=32 \
  --mem=256G --time=04:00:00 quota_sweep/nano5_prep_eps.sbatch
P=$JOB
wrap "$P" "NANO5_DATA=$ROOT" GEN_TP=1 GROUP_BY=lam "VOTE_EMBS=t5 ft" LAMS=0 "SEEDS=$SEEDS" CPUS_PER_RUN=8 \
  MEM_PER_RUN=128 TIME=12:00:00 "EXTRA=--gpu_mem 0.8" -- quota_sweep/nano5_pe_submit.sh
R=$JOBS
labels=$(ls /work/$USER/PE-metadata/claude_full/claude_*.csv 2>/dev/null | tr '\n' ' ' || true)
if [ -n "$labels" ] || [ -n "$DRY" ]; then        # the main root's Claude test labels, copied from Nano5 (README step 2)
  sub gen32b-claude-export afterany "$R" "NANO5_DATA=$ROOT" ENV_NAME=maple "EXTRA_LABELS=$labels" -- \
    --time=02:00:00 annotator_check/nano5_claude_full.sbatch export
else
  echo "  (no /work/$USER/PE-metadata/claude_full/claude_*.csv: Claude export left out; copy them from Nano5 to add it)"
fi
finish
