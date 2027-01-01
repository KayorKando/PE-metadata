#!/bin/bash
#SBATCH --job-name=tstr
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --output=/work/%u/logs/%x-%j.out
# Bonus task B (bioRxiv, downstream/tstr_attr.py): one SciBERT classifier per attribute, trained on synthetic, tested
# on real. SciBERT comes from the HF cache (allenai/scibert_scivocab_uncased, already there for the OpenReview ft
# embedder; else: bash tools/hf_get.sh allenai/scibert_scivocab_uncased --cache /work/$USER/hf_cache).
# Order, from the repo root on the login node (small jobs: --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=00:30:00):
#   MODE=export   sbatch <small> downstream/nano5_tstr.sbatch    texts to label -> $PE_DATA/claude_bonus/texts_*.csv
#   (Mac)         bash downstream/mac_bonus_labels.sh domain pull|count|submit|fetch|push   (and the same for schema)
#   MODE=precheck sbatch <small> downstream/nano5_tstr.sbatch    AIM vs Claude marginals (no labels from the Mac needed)
#   sbatch downstream/nano5_tstr.sbatch                          MODE=run: every training, one shard per GPU; summary
#   MODE=summary  sbatch <small> downstream/nano5_tstr.sbatch
# Resumable: a training with result.json is skipped (submit the same line again after a time limit).
# Settings (environment):
#   MODE (run)          export | precheck | run | summary
#   EPS (4.0)           RUNS_GLOB ("maple/lam0* maple-ft/lam0*")   ROUNDS ("0 last": the rounds of the Claude relabel)
#   LABELS              which labels to train (default: the 8 content attributes + research_domain)
#   VARIANTS ("plain rw")   TRAIN_SEEDS (42)   REAL_SEEDS ("0 1 2 3 4": real private samples of 2,000)
#   TSTR_MODEL (allenai/scibert_scivocab_uncased)   EXTRA (more flags for tstr_attr.py)
#   PE_WORK (/work/$USER: envs, hf_cache, logs)   PE_SITE (nano5; lab = no module/conda, see lab/run.sh)
# Results: $PE_DATA/tstr, summary $PE_DATA/tstr/TSTR.md (+ runs.csv, settings.csv, paired.csv, drift.csv, figure).
set -eo pipefail
MODE=${MODE:-run}
EPS=${EPS:-4.0}
RUNS_GLOB=${RUNS_GLOB:-maple/lam0* maple-ft/lam0*}
ROUNDS=${ROUNDS:-0 last}
VARIANTS=${VARIANTS:-plain rw}
TRAIN_SEEDS=${TRAIN_SEEDS:-42}
REAL_SEEDS=${REAL_SEEDS:-0 1 2 3 4}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
WORK=${PE_WORK:-/work/$USER}                 # lab box: /data/$USER (lab/run.sh)
REPO=${SLURM_SUBMIT_DIR:-$PWD}
[ -f "$REPO/downstream/tstr_attr.py" ] || { echo "submit from the repo root (got $REPO)"; exit 1; }
cd "$REPO"
case $MODE in export|precheck|run|summary) ;; *) echo "MODE: export, precheck, run or summary (got $MODE)"; exit 1 ;; esac
source quota_sweep/nano5_lib.sh
export PE_DATASET=${PE_DATASET:-biorxiv}
[ "$PE_DATASET" = biorxiv ] || { echo "TSTR is set up for bioRxiv (schema + ACTG-ARL domain), not $PE_DATASET"; exit 1; }
export PE_DATA=$(nano5_data) HF_HOME=$WORK/hf_cache PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$PE_DATA/tstr
MODEL=${TSTR_MODEL:-allenai/scibert_scivocab_uncased}
LOGDIR=${TSTR_LOGDIR:-$WORK/logs}; mkdir -p "$LOGDIR" "$OUT"
if [ "${PE_SITE:-nano5}" = lab ]; then            # lab GPU box (lab/run.sh): no modules, env = a folder with bin/python
  [ -x "$WORK/envs/$ENV_NAME/bin/python" ] || { echo "no $WORK/envs/$ENV_NAME/bin/python (PE_WORK, MAPLE_ENV_NAME)"; exit 1; }
  export PATH="$WORK/envs/$ENV_NAME/bin:$PATH"
else
  module load "${CONDA_MODULE:-miniconda3/24.11.1}"
  eval "$(conda shell.bash hook)"
  conda activate "$WORK/envs/$ENV_NAME"
fi
echo "===== Job ${SLURM_JOB_ID:-?}: TSTR $MODE, eps $EPS, start @ $(date) on $(hostname)," \
     "repo $(git rev-parse --short HEAD 2>/dev/null) ====="
set -f
common=(--data "$PE_DATA" --eps $EPS)
sets=(--runs $RUNS_GLOB --rounds $ROUNDS --real_seeds $REAL_SEEDS)
lab=(); [ -z "$LABELS" ] || lab=(--labels_to_train $LABELS)
set +f
case $MODE in
  export)   python downstream/tstr_attr.py export "${common[@]}" "${sets[@]}" $EXTRA; exit 0 ;;
  precheck) python downstream/tstr_attr.py precheck "${common[@]}" --out "$OUT" $EXTRA; exit 0 ;;
  summary)  python downstream/tstr_attr.py summary --out "$OUT"; exit 0 ;;
esac
[ -s "$PE_DATA/claude_bonus/claude_domain.csv" ] || echo "WARNING: no claude_bonus/claude_domain.csv yet: research_domain" \
  "trainings will be skipped (no labels); push the labels from the Mac first, or LABELS=<the 8 attributes>"
[ -s "$PE_DATA/claude_bonus/claude_schema.csv" ] || echo "WARNING: no claude_bonus/claude_schema.csv yet: the real" \
  "reference samples have no Claude labels and are skipped"
args=(run "${common[@]}" "${sets[@]}" --out "$OUT" --model "$MODEL" --variants $VARIANTS --train_seeds $TRAIN_SEEDS
      "${lab[@]}" $EXTRA)
IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
n=${#gpus[@]}
threads=$(( ${SLURM_CPUS_PER_TASK:-$((8 * n))} / n ))
nvidia-smi -L
python downstream/tstr_attr.py "${args[@]}" --list > "$LOGDIR/tstr-${SLURM_JOB_ID:-x}-todo.txt"
head -n 1 "$LOGDIR/tstr-${SLURM_JOB_ID:-x}-todo.txt"
pids=()
for i in "${!gpus[@]}"; do
  log=$LOGDIR/tstr-${SLURM_JOB_ID:-x}-shard$i.log
  echo "[$(date '+%T')] shard $i/$n on GPU ${gpus[$i]} -> $log"
  CUDA_VISIBLE_DEVICES=${gpus[$i]} OMP_NUM_THREADS=$threads python downstream/tstr_attr.py "${args[@]}" \
    --shard "$i" --num_shards "$n" > "$log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "[$(date '+%T')] shard $i FAILED (see its log)"; fail=1; }; done
python downstream/tstr_attr.py summary --out "$OUT" || echo "summary failed (MODE=summary to rerun it)"
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date), failed: $fail ====="
exit $fail
