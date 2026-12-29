#!/bin/bash
#SBATCH --job-name=or-cls
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=/work/%u/logs/%x-%j.out
# OpenReview downstream classification (downstream/cls.py): roberta-base trained on each synthetic set to predict
# area and recommendation, scored on the 2,798 real test reviews, MAPLE's protocol. One shard of the trainings per GPU,
# in parallel; resumable (finished trainings are skipped). No checkpoints are written (~150 KB per training).
# Setup once on the login node: bash downstream/nano5_cls_setup.sh          Details: downstream/README.md
# From the repo root (PE_DATASET=openreview is set by the job itself):
#   sbatch --gres=gpu:4 --cpus-per-task=32 --mem=192G downstream/nano5_cls.sbatch     # every eps, every arm, last round
#   EPS=4.0 SOURCES=maple RUNS_GLOB="maple/lam0*" TASKS=area sbatch downstream/nano5_cls.sbatch   # one small check
# Settings (environment):
#   EPS ("4.0 2.0 1.0 inf")     privacy levels; a tree that does not exist at an eps is skipped
#   SOURCES ("maple augpe augpe-ft real")  maple = quota_sweep/eps<e> (every arm: maple, maple-ft, maple-ftt5, qwen ...),
#                               mapleT = quota_sweep-mapleT/eps<e> (MAPLE's own T and noise: the baseline of MAPLE's paper),
#                               augpe = augpe/eps<e>, augpe-ft = augpe-ft/eps<e>, real = 2,000 random private reviews
#                               (upper bound, not private), pool = 2,000 random texts of the round-0 pool
#   RUNS_GLOB ("*")  ROUNDS (last)  TASKS ("area recommendation")  TRAIN_SEEDS (42 = MAPLE's)  SAMPLE_SEEDS ("0 1 2 3 4")
#   CLS_MODEL (/work/$USER/models/roberta-base)   EXTRA (more flags for cls.py)
# The number of shards = number of GPUs of the job (--gres). Nano5 allows at most 12 CPUs per GPU: change --gres,
# --cpus-per-task and --mem together. Results: $PE_DATA/cls, summary: $PE_DATA/cls/CLS.md (+ runs.csv, paired.csv).
set -eo pipefail
EPS=${EPS:-4.0 2.0 1.0 inf}
SOURCES=${SOURCES:-maple augpe augpe-ft real}
RUNS_GLOB=${RUNS_GLOB:-*}
ROUNDS=${ROUNDS:-last}
TASKS=${TASKS:-area recommendation}
TRAIN_SEEDS=${TRAIN_SEEDS:-42}
SAMPLE_SEEDS=${SAMPLE_SEEDS:-0 1 2 3 4}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
[ -f "$REPO/downstream/cls.py" ] || { echo "submit from the repo root (got $REPO)"; exit 1; }
cd "$REPO"
source quota_sweep/nano5_lib.sh
export PE_DATASET=${PE_DATASET:-openreview}
[ "$PE_DATASET" = openreview ] || { echo "classification is MAPLE's OpenReview task, not $PE_DATASET: unset PE_DATASET"; exit 1; }
export PE_DATA=$(nano5_data) HF_HOME=/work/$USER/hf_cache PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # compute nodes have no internet
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-/work/$USER/tiktoken_cache}    # cl100k_base, from the setup
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=${CLS_MODEL:-/work/$USER/models/roberta-base}
if [ "$(cat "$PE_DATA/DATASET" 2>/dev/null || echo biorxiv)" != openreview ]; then
  echo "the data root $PE_DATA does not hold OpenReview data: unset NANO5_DATA (default /work/$USER/PE-openreview)"; exit 1
fi
M=$PE_DATA/MAPLE/openreview
OUT=$PE_DATA/cls
LOGDIR=${CLS_LOGDIR:-/work/$USER/logs}; mkdir -p "$LOGDIR" "$OUT"

roots=(); csvs=()
for s in $SOURCES; do
  case $s in
    maple|mapleT|augpe|augpe-ft)
      for e in $EPS; do
        case $s in maple) d=$PE_DATA/quota_sweep/eps$e ;; mapleT) d=$PE_DATA/quota_sweep-mapleT/eps$e ;; *) d=$PE_DATA/$s/eps$e ;; esac
        if [ -d "$d" ]; then roots+=("$d"); else echo "no $s runs at eps $e: skipped"; fi
      done ;;
    real) csvs+=("real=$PE_DATA/$(private_csv)") ;;
    pool) for e in $EPS; do
            if [ -s "$PE_DATA/round0/eps$e/pool.csv" ]; then csvs+=("pool_eps$e=$PE_DATA/round0/eps$e/pool.csv"); fi
          done ;;
    *) echo "unknown source '$s' (maple, mapleT, augpe, augpe-ft, real, pool)"; exit 1 ;;
  esac
done
set -f                                          # no filename expansion: RUNS_GLOB holds patterns for cls.py
args=(--label_map_csv "$PE_DATA/$(private_csv)" --val_csv "$M/val_dataset_with_metadata_v4.csv"
      --test_csv "$M/test_dataset_with_metadata_v4.csv" --model "$MODEL" --out "$OUT"
      --runs $RUNS_GLOB --rounds $ROUNDS --tasks $TASKS --train_seeds $TRAIN_SEEDS --sample_seeds $SAMPLE_SEEDS)
[ ${#roots[@]} -eq 0 ] || args+=(--pe_root "${roots[@]}")
[ ${#csvs[@]} -eq 0 ] || args+=(--csv "${csvs[@]}")
args+=($EXTRA)
set +f

IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
n=${#gpus[@]}
threads=$(( ${SLURM_CPUS_PER_TASK:-$((8 * n))} / n ))
echo "===== Job ${SLURM_JOB_ID:-?}: OpenReview classification, eps $EPS, sources: $SOURCES, runs: $RUNS_GLOB, rounds: $ROUNDS," \
     "tasks: $TASKS, training seeds: $TRAIN_SEEDS, $n shard(s), start @ $(date) on $(hostname), repo $(git rev-parse --short HEAD 2>/dev/null) ====="
nvidia-smi -L
module load "${CONDA_MODULE:-miniconda3/24.11.1}"
eval "$(conda shell.bash hook)"
conda activate "/work/$USER/envs/$ENV_NAME"
python downstream/cls.py "${args[@]}" --list > "$LOGDIR/cls-${SLURM_JOB_ID:-x}-todo.txt"    # what is left to train
head -n 1 "$LOGDIR/cls-${SLURM_JOB_ID:-x}-todo.txt"
pids=()
for i in "${!gpus[@]}"; do
  log=$LOGDIR/cls-${SLURM_JOB_ID:-x}-shard$i.log
  echo "[$(date '+%T')] shard $i/$n on GPU ${gpus[$i]} -> $log"
  CUDA_VISIBLE_DEVICES=${gpus[$i]} OMP_NUM_THREADS=$threads python downstream/cls.py "${args[@]}" \
    --shard "$i" --num_shards "$n" > "$log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "[$(date '+%T')] shard $i FAILED (see its log)"; fail=1; }; done
python downstream/cls.py --out "$OUT" --summary || echo "summary failed (rerun it by hand, see downstream/README.md)"
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date), failed: $fail ====="
exit $fail
