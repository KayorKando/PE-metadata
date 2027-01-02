#!/usr/bin/env bash
# NTP with a ~1B decoder (downstream/ntp_lm.py): one shard per entry of CUDA_VISIBLE_DEVICES, then the summary.
# Start it with lab/run.sh (queue lines split on spaces, so list values take commas):
#   bash lab/run.sh downstream/lab_ntp_lm.sh 0,0 RUNS=maple/lam0,maple-ft/lam0 ROUNDS=0,last REAL_SEEDS=0   # pilot
# Settings: MODEL (EleutherAI/pythia-1b, from the HF cache)   RUNS (maple/lam0*,maple-ft/lam0*)   ROUNDS (0,last)
#   REAL_SEEDS (0,1,2,3,4: real private samples of 2,000)   VARIANTS (len256)   TRAIN_SEEDS (42)   EPS (4.0)
#   OUT ($PE_DATA/ntp_lm)   EXTRA (more flags for ntp_lm.py run)
# Resumable: a job with result.json is skipped. Results: $OUT/NTPLM.md (+ runs.csv, gains.csv, paired.csv).
set -eo pipefail
WORK=${PE_WORK:-/work/$USER}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f downstream/ntp_lm.py ] || { echo "run from the repo root (got $REPO)"; exit 1; }
MODEL=${MODEL:-EleutherAI/pythia-1b}
RUNS=${RUNS:-maple/lam0*,maple-ft/lam0*}
ROUNDS=${ROUNDS:-0,last}
REAL_SEEDS=${REAL_SEEDS:-0,1,2,3,4}
VARIANTS=${VARIANTS:-len256}
TRAIN_SEEDS=${TRAIN_SEEDS:-42}
EPS=${EPS:-4.0}
source quota_sweep/nano5_lib.sh
unset PE_DATASET
export PE_DATA=$(nano5_data) HF_HOME=$WORK/hf_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-$PE_DATA/ntp_lm}
LOGDIR=${NTP_LOGDIR:-$WORK/logs}; mkdir -p "$LOGDIR" "$OUT"
if [ "${PE_SITE:-nano5}" = lab ]; then
  [ -x "$WORK/envs/$ENV_NAME/bin/python" ] || { echo "no $WORK/envs/$ENV_NAME/bin/python"; exit 1; }
  export PATH="$WORK/envs/$ENV_NAME/bin:$PATH"
else
  module load "${CONDA_MODULE:-miniconda3/24.11.1}"
  eval "$(conda shell.bash hook)"
  conda activate "$WORK/envs/$ENV_NAME"
fi
echo "===== Job ${SLURM_JOB_ID:-?}: NTP-LM $MODEL, runs $RUNS, rounds $ROUNDS, real seeds $REAL_SEEDS, start @ $(date)," \
     "repo $(git rev-parse --short HEAD 2>/dev/null) ====="
set -f
args=(run --pe_root "$PE_DATA/quota_sweep/eps$EPS" --runs ${RUNS//,/ } --rounds ${ROUNDS//,/ }
      --test_csv "$PE_DATA/quota_sweep/test_ref_qwen.csv" --out "$OUT" --model "$MODEL" --variants ${VARIANTS//,/ }
      --train_seeds ${TRAIN_SEEDS//,/ })
[ -z "$REAL_SEEDS" ] || args+=(--csv "real=$PE_DATA/MAPLE/biorxiv/biorxiv_train_metadata.csv" --sample_seeds ${REAL_SEEDS//,/ })
args+=($EXTRA)
set +f
IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
n=${#gpus[@]}
nvidia-smi -L
python downstream/ntp_lm.py "${args[@]}" --list | head -n 1
pids=()
for i in "${!gpus[@]}"; do
  log=$LOGDIR/ntplm-${SLURM_JOB_ID:-x}-shard$i.log
  echo "[$(date '+%T')] shard $i/$n on GPU ${gpus[$i]} -> $log"
  CUDA_VISIBLE_DEVICES=${gpus[$i]} python downstream/ntp_lm.py "${args[@]}" --shard "$i" --num_shards "$n" > "$log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "[$(date '+%T')] shard $i FAILED (see its log)"; fail=1; }; done
python downstream/ntp_lm.py summary --out "$OUT" || echo "summary failed"
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date), failed: $fail ====="
exit $fail
