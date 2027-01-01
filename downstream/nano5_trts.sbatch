#!/bin/bash
#SBATCH --job-name=or-trts
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=/work/%u/logs/%x-%j.out
# Bonus task A (OpenReview, downstream/trts.py): judges trained on real reviews read every round's survivors.
# Needs what downstream/nano5_cls.sbatch needs (bash downstream/nano5_cls_setup.sh once: roberta-base, tiktoken) and
# sentence-t5-base in the HF cache (openreview/nano5_setup.sh). From the repo root on the login node:
#   MODE=precheck sbatch --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=00:30:00 downstream/nano5_trts.sbatch
#   sbatch downstream/nano5_trts.sbatch                    # MODE=run: 2 judges (area, recommendation), one per GPU
#   MODE=summary sbatch --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:15:00 downstream/nano5_trts.sbatch
# MODE=run ends with the summary. Resumable: a judge with judge.json is loaded, a set with result.json is skipped, so
# new runs (e.g. orT's) are read by submitting the same line again.
# Settings (environment):
#   MODE (run)            precheck | run | summary
#   EPS (4.0)             privacy levels; a tree that does not exist at an eps is skipped
#   SOURCES ("maple mapleT augpe augpe-ft")  maple = quota_sweep/eps<e> (our T), mapleT = quota_sweep-mapleT/eps<e>
#                         (MAPLE's own T, 12/29), augpe / augpe-ft = <source>/eps<e>; the Aug-PE trees' prior.csv
#                         are read as the LLM-prior reference
#   RUNS_GLOB ("maple/lam0* maple-ft/lam0* seed*")   ROUNDS (all)   TASKS ("area recommendation")
#   JUDGE_SEEDS (42)      one judge per task and seed; shards = tasks x seeds, spread over the job's GPUs
#   CLS_MODEL ($WORK/models/roberta-base)   EXTRA (more flags for trts.py run)
#   PE_WORK (/work/$USER: envs, hf_cache, models, logs)   PE_SITE (nano5; lab = no module/conda, see lab/run.sh)
# Results: $PE_DATA/trts (judge/, read/, precheck/), summary $PE_DATA/trts/TRTS.md (+ CSVs, trts_curves.png).
set -eo pipefail
MODE=${MODE:-run}
EPS=${EPS:-4.0}
SOURCES=${SOURCES:-maple mapleT augpe augpe-ft}
RUNS_GLOB=${RUNS_GLOB:-maple/lam0* maple-ft/lam0* seed*}
ROUNDS=${ROUNDS:-all}
TASKS=${TASKS:-area recommendation}
JUDGE_SEEDS=${JUDGE_SEEDS:-42}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
WORK=${PE_WORK:-/work/$USER}                 # lab box: /data/$USER (lab/run.sh)
REPO=${SLURM_SUBMIT_DIR:-$PWD}
[ -f "$REPO/downstream/trts.py" ] || { echo "submit from the repo root (got $REPO)"; exit 1; }
cd "$REPO"
case $MODE in precheck|run|summary) ;; *) echo "MODE: precheck, run or summary (got $MODE)"; exit 1 ;; esac
source quota_sweep/nano5_lib.sh
export PE_DATASET=${PE_DATASET:-openreview}
[ "$PE_DATASET" = openreview ] || { echo "TRTS is an OpenReview task, not $PE_DATASET: unset PE_DATASET"; exit 1; }
export PE_DATA=$(nano5_data) HF_HOME=$WORK/hf_cache PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # compute nodes have no internet
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$WORK/tiktoken_cache}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$(cat "$PE_DATA/DATASET" 2>/dev/null || echo biorxiv)" != openreview ]; then
  echo "the data root $PE_DATA does not hold OpenReview data: unset NANO5_DATA (default /work/$USER/PE-openreview)"; exit 1
fi
M=$PE_DATA/MAPLE/openreview
OUT=$PE_DATA/trts
MODEL=${CLS_MODEL:-$WORK/models/roberta-base}
LOGDIR=${TRTS_LOGDIR:-$WORK/logs}; mkdir -p "$LOGDIR" "$OUT"
if [ "${PE_SITE:-nano5}" = lab ]; then            # lab GPU box (lab/run.sh): no modules, env = a folder with bin/python
  [ -x "$WORK/envs/$ENV_NAME/bin/python" ] || { echo "no $WORK/envs/$ENV_NAME/bin/python (PE_WORK, MAPLE_ENV_NAME)"; exit 1; }
  export PATH="$WORK/envs/$ENV_NAME/bin:$PATH"
else
  module load "${CONDA_MODULE:-miniconda3/24.11.1}"
  eval "$(conda shell.bash hook)"
  conda activate "$WORK/envs/$ENV_NAME"
fi
echo "===== Job ${SLURM_JOB_ID:-?}: TRTS $MODE, eps $EPS, sources: $SOURCES, start @ $(date) on $(hostname)," \
     "repo $(git rev-parse --short HEAD 2>/dev/null) ====="

if [ "$MODE" = summary ]; then
  python downstream/trts.py summary --out "$OUT"
  exit 0
fi
priors=()
for e in $EPS; do [ -d "$PE_DATA/augpe/eps$e" ] && priors+=("$PE_DATA/augpe/eps$e"); done
if [ "$MODE" = precheck ]; then
  python downstream/trts.py precheck --private_csv "$M/train_dataset_with_metadata_v4.csv" --out "$OUT" \
    --cache_dir "$OUT/cache" $EXTRA
  exit 0
fi

roots=()
for s in $SOURCES; do
  case $s in
    maple|mapleT|augpe|augpe-ft)
      for e in $EPS; do
        case $s in maple) d=$PE_DATA/quota_sweep/eps$e ;; mapleT) d=$PE_DATA/quota_sweep-mapleT/eps$e ;; *) d=$PE_DATA/$s/eps$e ;; esac
        if [ -d "$d" ]; then roots+=("$d"); else echo "no $s runs at eps $e: skipped"; fi
      done ;;
    *) echo "unknown source '$s' (maple, mapleT, augpe, augpe-ft)"; exit 1 ;;
  esac
done
[ ${#roots[@]} -gt 0 ] || { echo "no run trees found"; exit 1; }
set -f                                          # RUNS_GLOB holds patterns for trts.py
args=(run --private_csv "$M/train_dataset_with_metadata_v4.csv" --val_csv "$M/val_dataset_with_metadata_v4.csv"
      --test_csv "$M/test_dataset_with_metadata_v4.csv" --model "$MODEL" --out "$OUT" --pe_root "${roots[@]}"
      --runs $RUNS_GLOB --rounds $ROUNDS --tasks $TASKS --judge_seeds $JUDGE_SEEDS)
[ ${#priors[@]} -eq 0 ] || args+=(--prior_root "${priors[@]}")
args+=($EXTRA)
set +f
IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
n=${#gpus[@]}
threads=$(( ${SLURM_CPUS_PER_TASK:-$((8 * n))} / n ))
nvidia-smi -L
python downstream/trts.py "${args[@]}" --list > "$LOGDIR/trts-${SLURM_JOB_ID:-x}-todo.txt"
head -n 1 "$LOGDIR/trts-${SLURM_JOB_ID:-x}-todo.txt"
pids=()
for i in "${!gpus[@]}"; do
  log=$LOGDIR/trts-${SLURM_JOB_ID:-x}-shard$i.log
  echo "[$(date '+%T')] shard $i/$n on GPU ${gpus[$i]} -> $log"
  CUDA_VISIBLE_DEVICES=${gpus[$i]} OMP_NUM_THREADS=$threads python downstream/trts.py "${args[@]}" \
    --shard "$i" --num_shards "$n" > "$log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "[$(date '+%T')] shard $i FAILED (see its log)"; fail=1; }; done
python downstream/trts.py summary --out "$OUT" || echo "summary failed (MODE=summary to rerun it)"
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date), failed: $fail ====="
exit $fail
