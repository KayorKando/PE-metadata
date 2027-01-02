#!/usr/bin/env bash
# Train a fine-tuned vote embedding on the lab box (vote_embedding/train_embedder.py, the paper's ft recipe: normsoftmax,
# BiomedBERT, seed 0, 3 epochs, lr 2e-5), optionally on a subset of the content attributes. Start it with lab/run.sh:
#   bash lab/run.sh vote_embedding/lab_train.sh 1 ATTRIBUTES=primary_research_area,model_organism OUT_NAME=normsoftmax-half
# Settings: ATTRIBUTES (comma list; empty = all)   OUT_NAME (normsoftmax)   EPS (4.0)
#   PE_SRC ($PE_WORK/PE-metadata: reannotate/eps<EPS>/pool_qwen.csv, the Qwen labels of the round-0 pool)
#   EXTRA (more flags for train_embedder.py)
# Output: $PE_DATA/vote_embedding/eps<EPS>/<OUT_NAME>/ (split.npz is written last). Skipped if split.npz exists.
set -eo pipefail
WORK=${PE_WORK:-/work/$USER}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f vote_embedding/train_embedder.py ] || { echo "run from the repo root (got $REPO)"; exit 1; }
EPS=${EPS:-4.0}
OUT_NAME=${OUT_NAME:-normsoftmax}
PE_SRC=${PE_SRC:-$WORK/PE-metadata}
source quota_sweep/nano5_lib.sh
unset PE_DATASET
export PE_DATA=$(nano5_data) HF_HOME=$WORK/hf_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ "${PE_SITE:-nano5}" = lab ]; then
  [ -x "$WORK/envs/$ENV_NAME/bin/python" ] || { echo "no $WORK/envs/$ENV_NAME/bin/python"; exit 1; }
  export PATH="$WORK/envs/$ENV_NAME/bin:$PATH"
else
  module load "${CONDA_MODULE:-miniconda3/24.11.1}"
  eval "$(conda shell.bash hook)"
  conda activate "$WORK/envs/$ENV_NAME"
fi
OUT=$PE_DATA/vote_embedding/eps$EPS/$OUT_NAME
POOL=$PE_SRC/reannotate/eps$EPS/pool_qwen.csv
[ -s "$POOL" ] || { echo "missing $POOL"; exit 1; }
if [ -s "$OUT/split.npz" ]; then echo "$OUT exists (split.npz): skipped"; exit 0; fi
echo "===== Job ${SLURM_JOB_ID:-?}: train vote embedding -> $OUT, attributes ${ATTRIBUTES:-all}, start @ $(date) ====="
sub=(); [ -z "$ATTRIBUTES" ] || sub=(--attributes ${ATTRIBUTES//,/ })
python vote_embedding/train_embedder.py --pool_qwen "$POOL" --loss normsoftmax --eps "$EPS" --out "$OUT" "${sub[@]}" $EXTRA
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date) ====="
