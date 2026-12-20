#!/bin/bash
#SBATCH --job-name=augpe
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/work/%u/logs/%x-%j.out
# Vanilla Aug-PE drift runs (augpe/augpe_pe.py), one seed per GPU, all seeds of the job in parallel.
# Submit with augpe/nano5_augpe_submit.sh: it sets SEEDS and the GPU / CPU / memory request.
# Progress: tail -f /work/$USER/logs/<job name>-<jobid>.out and the per-seed logs /work/$USER/logs/augpe-<jobid>-seed<s>.log
# VOTE_EMB=ft (ablation "Aug-PE + fine-tuned vote embedding, no MAPLE initialization"), per seed on its GPU:
#   1. Qwen labels of the t5 run's round-0 pool (augpe/eps<eps>/seed<s>/pool.csv; no private data, no metadata)
#      -> vote_embedding/augpe-eps<eps>/seed<s>/pool_qwen.csv                       (reannotate/annotate_qwen.py)
#   2. ft embedder on it (train_embedder.py, normsoftmax, split by text) -> .../seed<s>/normsoftmax  (FT_PYTHON env)
#   3. Aug-PE with the ft vote from the same pool (--pool_from the t5 run)  -> augpe-ft/eps<eps>/seed<s>
#   Steps already done are skipped (rerun after a TIMEOUT resumes).
set -eo pipefail
EPS=${EPS:-4.0}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
source quota_sweep/nano5_lib.sh
export PE_DATASET=${PE_DATASET:-biorxiv}
export PE_DATA=$(nano5_data) HF_HOME=/work/$USER/hf_cache PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1                  # compute nodes have no internet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VOTE_EMB=${VOTE_EMB:-t5}
ROOT_T5=$PE_DATA/augpe/eps$EPS
case $VOTE_EMB in
  t5) ROOT=$ROOT_T5 ;;
  ft) ROOT=$PE_DATA/augpe-ft/eps$EPS ;;
  *) echo "VOTE_EMB must be t5 or ft, got $VOTE_EMB"; exit 1 ;;
esac
FT_PYTHON=${FT_PYTHON:-/work/$USER/envs/${FT_ENV_NAME:-pe-metadata}/bin/python}   # train_embedder.py's env
LOGDIR=/work/$USER/logs; mkdir -p "$LOGDIR" "$ROOT"
read -ra seeds <<< "${SEEDS:?SEEDS not set: submit with augpe/nano5_augpe_submit.sh}"
IFS=',' read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((${#seeds[@]} - 1)))}"
[ "${#gpus[@]}" -ge "${#seeds[@]}" ] || { echo "${#seeds[@]} seeds but only ${#gpus[@]} GPUs"; exit 1; }
threads=$(( ${SLURM_CPUS_PER_TASK:-$((8 * ${#seeds[@]}))} / ${#seeds[@]} ))
dataset_flags "$PE_DATA"

echo "===== Job ${SLURM_JOB_ID:-?} ($PE_DATASET): Aug-PE ($VOTE_EMB vote) eps $EPS, seeds ${seeds[*]} on GPUs ${gpus[*]}, start @ $(date) on $(hostname)," \
     "repo $(git rev-parse --short HEAD 2>/dev/null) ====="
nvidia-smi -L
module load "${CONDA_MODULE:-miniconda3/24.11.1}"   # Nano4: CONDA_MODULE if its name differs
eval "$(conda shell.bash hook)"
conda activate "/work/$USER/envs/$ENV_NAME"

pids=(); names=()
for i in "${!seeds[@]}"; do
  s=${seeds[$i]}
  out=$ROOT/seed$s
  if [ -f "$out/DONE" ]; then echo "[$(date '+%T')] skip seed$s (done)"; continue; fi
  tag=augpe; [ "$VOTE_EMB" = t5 ] || tag=augpe-ft
  log=$LOGDIR/$tag-${SLURM_JOB_ID:-x}-seed$s.log
  echo "[$(date '+%T')] start seed$s on GPU ${gpus[$i]} -> $log"
  if [ "$VOTE_EMB" = ft ]; then
    ve=$PE_DATA/vote_embedding/augpe-eps$EPS/seed$s
    (
      set -e
      export CUDA_VISIBLE_DEVICES=${gpus[$i]} OMP_NUM_THREADS=$threads
      [ -s "$ROOT_T5/seed$s/pool.csv" ] || { echo "missing $ROOT_T5/seed$s/pool.csv: run the t5 Aug-PE seed first"; exit 1; }
      mkdir -p "$ve"
      if [ ! -s "$ve/pool_qwen.csv" ]; then
        echo "[$(date '+%T')] 1. Qwen labels of the round-0 pool"
        python reannotate/annotate_qwen.py --csv "$ROOT_T5/seed$s/pool.csv" --maple_dir "$PE_DATA/MAPLE" --out "$ve/pool_qwen.csv"
      fi
      if [ ! -s "$ve/normsoftmax/heads.pt" ]; then
        echo "[$(date '+%T')] 2. ft embedder"
        "$FT_PYTHON" vote_embedding/train_embedder.py --loss normsoftmax --eps "$EPS" --pool_qwen "$ve/pool_qwen.csv" \
          --out "$ve/normsoftmax"
      fi
      echo "[$(date '+%T')] 3. Aug-PE with the ft vote"
      python augpe/augpe_pe.py --maple_dir "$PE_DATA/MAPLE" --eps "$EPS" --seed "$s" \
        --test_ref "$PE_DATA/quota_sweep/test_ref_qwen.csv" --out "$out" --vote_emb ft --vote_emb_path "$ve/normsoftmax" \
        --pool_from "$ROOT_T5/seed$s" "${DATASET_FLAGS[@]}" $EXTRA
    ) > "$log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=${gpus[$i]} OMP_NUM_THREADS=$threads python augpe/augpe_pe.py --maple_dir "$PE_DATA/MAPLE" \
      --eps "$EPS" --seed "$s" --test_ref "$PE_DATA/quota_sweep/test_ref_qwen.csv" --out "$out" "${DATASET_FLAGS[@]}" \
      $EXTRA > "$log" 2>&1 &
  fi
  pids+=($!); names+=("seed$s")
done
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "[$(date '+%T')] done ${names[$i]}"; else echo "[$(date '+%T')] FAILED ${names[$i]}"; fail=1; fi
done
python augpe/summarize_augpe.py --augpe_root "$ROOT" --maple_root "$PE_DATA/quota_sweep/eps$EPS/maple" > /dev/null 2>&1 || true
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date), failed: $fail ====="
exit $fail
