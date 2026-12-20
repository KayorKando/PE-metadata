#!/bin/bash
#SBATCH --job-name=icl
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/work/%u/logs/%x-%j.out
# Downstream ICL autocomplete (downstream/icl_autocomplete.py): a base LLM continues real test texts with demos
# from each synthetic set (retrieved / random) or none (zeroshot). Inference only. One shard of the jobs per GPU,
# in parallel; resumable (finished jobs are skipped). Setup once on the login node: bash downstream/nano5_icl_setup.sh
# From the repo root:
#   for P in 32 64 128; do                                       # pilot first: three prefix lengths, the same texts
#     PREFIX=$P MIN_TEXT=160 MAX_TEST=200 SOURCES="maple real" RUNS_GLOB="maple/lam0 maple-ft/lam0" SAMPLE_SEEDS=0 \
#       sbatch --job-name=icl-pilot-p$P --time=00:40:00 downstream/nano5_icl.sbatch
#   done
#   SOURCES="maple augpe real pool" RUNS_GLOB="maple/lam0* maple-ft/lam0* seed*" sbatch --gres=gpu:4 --cpus-per-task=32 \
#     --mem=256G downstream/nano5_icl.sbatch
# Time (estimate, not measured): 2,000 prompts of ~2.4k tokens per job (2,048 demo tokens + query + target), a few
# minutes per job on an H100 for an 8B model, plus ~1 min to load the LLM per shard.
# Settings (environment):
#   EPS (4.0)              SOURCES ("maple augpe real pool"), as nano5_ntp.sbatch: maple = $PE_DATA/quota_sweep/eps$EPS,
#                          augpe = $PE_DATA/augpe/eps$EPS, real = random private training texts (upper bound, not
#                          private), pool = random texts of the round-0 pool (before any vote)
#   RUNS_GLOB ("maple/lam0* maple-ft/lam0* seed*")   ROUNDS ("last")
#   MODES ("retr rand"; add meta: demos nearest by metadata Hamming distance)   META_SOURCE (qwen; inherited)
#   RETRIEVER (gte; specter2, tfidf)    RAND_SEEDS (0; also the tie-break of meta)    SAMPLE_SEEDS ("0 1 2 3 4")
#   LLM (/work/$USER/models/Llama-3.1-8B)   PREFIX (64)   CONT (1024: the target is the rest of the text, at most this)
#   MIN_CONT (32)   MIN_TEXT (0; e.g. 160 keeps the same test texts for PREFIX 32, 64 and 128)
#   BUDGET (2048)  DEMO_MAX (512)  K (16)   MAX_TEST (0 = all test texts; > 0: the first N, its own output root)
#   EXTRA (more flags for icl_autocomplete.py, e.g. --clean_demos)
# Results: $PE_DATA/icl_ac/<LLM name>_p<PREFIX>_c<CONT>[_min<MIN_TEXT>][_test<N>]/, summary ICL.md there.
# Encoder embeddings of the demo sets are cached in $PE_DATA/cache (iclretr_*.npy, ~3 MB per set of 2,000 texts).
# Nano5 allows at most 12 CPUs per GPU: change --gres, --cpus-per-task and --mem together.
set -eo pipefail
EPS=${EPS:-4.0}
SOURCES=${SOURCES:-maple augpe real pool}
RUNS_GLOB=${RUNS_GLOB:-maple/lam0* maple-ft/lam0* seed*}
ROUNDS=${ROUNDS:-last}
MODES=${MODES:-retr rand}
META_SOURCE=${META_SOURCE:-qwen}
RETRIEVER=${RETRIEVER:-gte}
RAND_SEEDS=${RAND_SEEDS:-0}
SAMPLE_SEEDS=${SAMPLE_SEEDS:-0 1 2 3 4}
LLM=${LLM:-/work/$USER/models/Llama-3.1-8B}
PREFIX=${PREFIX:-64}; CONT=${CONT:-1024}; MIN_CONT=${MIN_CONT:-32}; MIN_TEXT=${MIN_TEXT:-0}
BUDGET=${BUDGET:-2048}; DEMO_MAX=${DEMO_MAX:-512}; K=${K:-16}
MAX_TEST=${MAX_TEST:-0}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
[ -f "$REPO/downstream/icl_autocomplete.py" ] || { echo "submit from the repo root (got $REPO)"; exit 1; }
cd "$REPO"
source quota_sweep/nano5_lib.sh
export PE_DATASET=${PE_DATASET:-biorxiv}
case $PE_DATASET in biorxiv|pmc|openreview) ;; *) echo "unknown PE_DATASET '$PE_DATASET'"; exit 1 ;; esac
export PE_DATA=$(nano5_data) HF_HOME=/work/$USER/hf_cache PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # compute nodes have no internet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$(cat "$PE_DATA/DATASET" 2>/dev/null || echo biorxiv)" != "$PE_DATASET" ]; then
  echo "the data root $PE_DATA holds $(cat "$PE_DATA/DATASET") data, not $PE_DATASET: unset NANO5_DATA or set PE_DATASET"; exit 1
fi
[ -f "$LLM/config.json" ] || { echo "no LLM at $LLM (bash downstream/nano5_icl_setup.sh on the login node)"; exit 1; }
OUT=$PE_DATA/icl_ac/$(basename "$LLM")_p${PREFIX}_c${CONT}
[ "$MIN_TEXT" = 0 ] || OUT=${OUT}_min$MIN_TEXT
[ "$MAX_TEST" = 0 ] || OUT=${OUT}_test$MAX_TEST
TEST=$PE_DATA/quota_sweep/test_ref_qwen.csv      # the test set (bioRxiv: MAPLE's biorxiv_test_metadata.csv) + labels
LOGDIR=${ICL_LOGDIR:-/work/$USER/logs}; mkdir -p "$LOGDIR" "$OUT"

set -f                                          # no filename expansion: RUNS_GLOB holds patterns for the script
roots=(); csvs=()
for s in $SOURCES; do
  case $s in
    maple) roots+=("$PE_DATA/quota_sweep/eps$EPS") ;;
    augpe) if [ -d "$PE_DATA/augpe/eps$EPS" ]; then roots+=("$PE_DATA/augpe/eps$EPS"); else echo "no Aug-PE runs at eps $EPS: skipped"; fi ;;
    real) csvs+=("real=$PE_DATA/$(private_csv)") ;;
    pool) csvs+=("pool_eps$EPS=$PE_DATA/round0/eps$EPS/pool.csv") ;;
    *) echo "unknown source '$s' (maple, augpe, real, pool)"; exit 1 ;;
  esac
done
args=(--test_csv "$TEST" --out "$OUT" --llm "$LLM" --dataset "$PE_DATASET" --runs $RUNS_GLOB --rounds $ROUNDS
      --modes $MODES --meta_source "$META_SOURCE" --retriever "$RETRIEVER" --rand_seeds $RAND_SEEDS --sample_seeds $SAMPLE_SEEDS
      --prefix_tokens "$PREFIX" --cont_tokens "$CONT" --min_cont "$MIN_CONT" --min_text_tokens "$MIN_TEXT" --demo_budget "$BUDGET"
      --demo_max_tokens "$DEMO_MAX" --k "$K" --max_test "$MAX_TEST" --cache_dir "$PE_DATA/cache")
[ ${#roots[@]} -eq 0 ] || args+=(--pe_root "${roots[@]}")
[ ${#csvs[@]} -eq 0 ] || args+=(--csv "${csvs[@]}")
[ "$PE_DATASET" = pmc ] && args+=(--n 5000)     # PMC synthetic sets have 5,000 texts: reference sets of the same size
args+=($EXTRA)
set +f

IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
n=${#gpus[@]}
threads=$(( ${SLURM_CPUS_PER_TASK:-$((8 * n))} / n ))
echo "===== Job ${SLURM_JOB_ID:-?}: ICL autocomplete eps $EPS, $PE_DATASET, sources: $SOURCES, runs: $RUNS_GLOB, rounds: $ROUNDS," \
     "modes: $MODES, LLM $LLM, out $OUT, $n shard(s), start @ $(date) on $(hostname), repo $(git rev-parse --short HEAD 2>/dev/null) ====="
nvidia-smi -L
module load "${CONDA_MODULE:-miniconda3/24.11.1}"   # Nano4: CONDA_MODULE if its name differs
eval "$(conda shell.bash hook)"
conda activate "/work/$USER/envs/$ENV_NAME"

pids=()
for i in "${!gpus[@]}"; do
  log=$LOGDIR/icl-${SLURM_JOB_ID:-x}-shard$i.log
  echo "[$(date '+%T')] shard $i/$n on GPU ${gpus[$i]} -> $log"
  CUDA_VISIBLE_DEVICES=${gpus[$i]} OMP_NUM_THREADS=$threads python downstream/icl_autocomplete.py "${args[@]}" \
    --shard "$i" --num_shards "$n" > "$log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "[$(date '+%T')] shard $i FAILED (see its log)"; fail=1; }; done
python downstream/summarize_icl.py --root "$OUT" --test_ref "$TEST" || echo "summary failed (rerun it by hand, see downstream/README.md)"
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date), failed: $fail ====="
exit $fail
