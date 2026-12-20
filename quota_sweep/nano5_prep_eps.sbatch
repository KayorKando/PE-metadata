#!/bin/bash
#SBATCH --job-name=prep-eps
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/work/%u/logs/%x-%j.out
# Everything a new privacy level needs before its PE runs, on one H100 (eps 4.0 was done on the lab cluster):
#   1. round-0 pool (gen_round0.py: AIM metadata at this eps, Qwen, MAPLE's prompt)   -> round0/eps$EPS/pool.csv
#   2. Qwen labels of the pool (reannotate/annotate_qwen.py)                          -> reannotate/eps$EPS/pool_qwen.csv
#   3. the ft vote embedder on it (train_embedder.py, normsoftmax, seed 0)            -> vote_embedding/eps$EPS/normsoftmax
# The test reference (quota_sweep/test_ref_qwen.csv) and the private set do not depend on eps and are shared.
# OpenReview (PE_DATASET=openreview): step 3 trains SciBERT, and the eps-$BLIND_EPS job (4.0) also makes
#   2b. the Qwen-labelled test reference (quota_pe.py --prep_only)                    -> quota_sweep/test_ref_qwen.csv
#   2c. the blind attributes, k-NN screen on its round-0 pool (pick_blind.py)          -> blind.json (all eps use it)
# so the PE jobs of every eps wait for that job too (AFTER=<eps-4 prep>:<own prep>). Give OpenReview preps
# --time=04:00:00 (14k few-shot prompts of ~5k tokens + 14k reviews to label + SciBERT).
# PMC (PE_DATASET=pmc): as OpenReview (test reference and blind.json from the eps-4 job). Its pool has 35,000 prompts
#   (5,000 x 7, pe_data.NUM_SYN): SHARDS=4 with --gres=gpu:4 runs step 1 on 4 GPUs in parallel (pmc/README.md).
# eps = inf: true metadata, no vote noise (non-private reference). From the repo root:
#   for e in 1.0 2.0 inf; do EPS=$e sbatch --job-name=prep-eps$e quota_sweep/nano5_prep_eps.sbatch; done
#   EPS=2.0 GROUP_BY=lam VOTE_EMBS="t5 ft" LAMS=0 SEEDS="0 1 2 3 4" AFTER=<prep job> bash quota_sweep/nano5_pe_submit.sh
# Generator (step 1 only; step 2 labels with Qwen2.5-7B whatever made the pool): the data root's GENERATOR file
# (nano5_lib.sh gen_model). GEN_TP = GPUs per shard (vLLM tensor parallel): ask SHARDS x GEN_TP GPUs, e.g. a 32B model
#   NANO5_DATA=<its root> SHARDS=2 GEN_TP=2 EPS=4.0 sbatch --gres=gpu:4 --cpus-per-task=32 --mem=256G --time=04:00:00 ...
# Finished steps are skipped on a rerun.
set -eo pipefail
EPS=${EPS:?set EPS (1.0, 2.0 or inf)}
BLIND_EPS=${BLIND_EPS:-4.0}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
source quota_sweep/nano5_lib.sh
export PE_DATASET=${PE_DATASET:-biorxiv}
export PE_DATA=$(nano5_data) HF_HOME=/work/$USER/hf_cache PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GEN_MODEL=$(gen_model "$PE_DATA")
GEN_TP=${GEN_TP:-1}
R0=$PE_DATA/round0/eps$EPS
RA=$PE_DATA/reannotate/eps$EPS
VE=$PE_DATA/vote_embedding/eps$EPS/normsoftmax
mkdir -p "$R0" "$RA"
stamp() { echo "[$(date '+%F %T')] $*"; }
stamp "job ${SLURM_JOB_ID:-?} $PE_DATASET eps $EPS on $(hostname), repo $(git rev-parse --short HEAD 2>/dev/null), data $PE_DATA," \
  "generator $GEN_MODEL x $GEN_TP GPU(s)"
module load "${CONDA_MODULE:-miniconda3/24.11.1}"   # Nano4: CONDA_MODULE if its name differs
eval "$(conda shell.bash hook)"

conda activate "/work/$USER/envs/${MAPLE_ENV_NAME:-maple}"
SHARDS=${SHARDS:-1}
GEN=(--model_id "$GEN_MODEL" --tp "$GEN_TP")
if [ ! -s "$R0/pool.csv" ]; then
  stamp "1. round-0 pool ($SHARDS shard(s))"
  if [ "$SHARDS" = 1 ]; then
    [ -s "$R0/pool_shard0of1.csv" ] || python gen_round0.py --maple_dir "$PE_DATA/MAPLE" --eps "$EPS" --shard 0 --num_shards 1 \
      --out "$R0" "${GEN[@]}"
  else
    GPU_LIST=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((SHARDS * GEN_TP - 1)))}
    pids=()
    for ((i = 0; i < SHARDS; i++)); do
      [ -s "$R0/pool_shard${i}of$SHARDS.csv" ] && continue
      CUDA_VISIBLE_DEVICES=$(gpu_slice "$GPU_LIST" "$i" "$GEN_TP") python gen_round0.py --maple_dir "$PE_DATA/MAPLE" --eps "$EPS" \
        --shard "$i" --num_shards "$SHARDS" --out "$R0" "${GEN[@]}" > "$R0/gen_shard${i}of$SHARDS.log" 2>&1 &
      pids+=($!)
    done
    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    [ "$fail" = 0 ] || { stamp "a round-0 shard failed: see $R0/gen_shard*of$SHARDS.log"; exit 1; }
  fi
  python gen_round0.py --maple_dir "$PE_DATA/MAPLE" --eps "$EPS" --merge --num_shards "$SHARDS" --out "$R0"
else stamp "1. pool exists"; fi
if [ ! -s "$RA/pool_qwen.csv" ]; then
  stamp "2. Qwen labels of the pool"
  python reannotate/annotate_qwen.py --csv "$R0/pool.csv" --maple_dir "$PE_DATA/MAPLE" --out "$RA/pool_qwen.csv"
else stamp "2. pool_qwen exists"; fi
if [ "$PE_DATASET" != biorxiv ] && [ "$EPS" = "$BLIND_EPS" ]; then
  TEST_REF=$PE_DATA/quota_sweep/test_ref_qwen.csv
  if [ ! -s "$TEST_REF" ]; then
    stamp "2b. Qwen labels of the test set (+ t5 embedding of the private set, cached)"
    python quota_sweep/quota_pe.py --maple_dir "$PE_DATA/MAPLE" --pool_csv "$R0/pool.csv" --eps "$EPS" --lam 0 \
      --test_ref "$TEST_REF" --out "$PE_DATA/quota_sweep/_prep_test_ref" --prep_only
  else stamp "2b. test reference exists"; fi
  if [ ! -s "$PE_DATA/blind.json" ]; then
    stamp "2c. blind attributes (k-NN screen on the round-0 pool)"
    python blindness/pick_blind.py --pool_csv "$R0/pool.csv" --out "$PE_DATA/blind.json"
  else stamp "2c. blind.json exists: $(python -c "import json; print(json.load(open('$PE_DATA/blind.json'))['blind'])")"; fi
fi
conda deactivate

conda activate "/work/$USER/envs/${ENV_NAME:-pe-metadata}"
if [ ! -s "$VE/heads.pt" ]; then
  stamp "3. ft embedder"
  python vote_embedding/train_embedder.py --loss normsoftmax --eps "$EPS" --pool_qwen "$RA/pool_qwen.csv" --out "$VE"
else stamp "3. embedder exists"; fi
stamp "done"
