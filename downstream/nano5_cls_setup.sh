#!/usr/bin/env bash
# LOGIN node, once, from the repo root:   bash downstream/nano5_cls_setup.sh
# For downstream/nano5_cls.sbatch (OpenReview classification). curl only, no Python (NCHC rule, downstream/README.md):
#   1. roberta-base (~0.5 GB, PyTorch weights + tokenizer) -> /work/$USER/models/roberta-base     (CLS_MODEL to move it)
#   2. tiktoken's cl100k_base file (~1.7 MB), which MAPLE's cleaning step counts tokens with, into
#      /work/$USER/tiktoken_cache under the name tiktoken looks for (sha1 of its URL): compute nodes cannot fetch it
#   3. checks: tiktoken in the conda env, OpenReview data and finished runs
# Rerun after a cut download: complete files are skipped.
set -eo pipefail
WORK=${WORK:-/work/$USER}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
MODEL_DIR=${CLS_MODEL:-$WORK/models/roberta-base}
TIK=${TIKTOKEN_CACHE_DIR:-$WORK/tiktoken_cache}
[ -f downstream/nano5_cls_setup.sh ] || { echo "run from the repo root"; exit 1; }
hfsquota 2>/dev/null || true

echo "1. roberta-base -> $MODEL_DIR"
bash tools/hf_get.sh FacebookAI/roberta-base --dest "$MODEL_DIR"

echo "2. tiktoken cl100k_base -> $TIK"
url=https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken
key=$( (printf '%s' "$url" | sha1sum 2>/dev/null || printf '%s' "$url" | shasum) | cut -d' ' -f1)
mkdir -p "$TIK"
if [ -s "$TIK/$key" ]; then echo "  have $key"
else curl -fL --retry 5 -o "$TIK/$key.part" "$url" && mv "$TIK/$key.part" "$TIK/$key"; echo "  got  $key"; fi
lines=$(wc -l < "$TIK/$key" | tr -d ' ')
[ "$lines" -gt 100000 ] || { echo "  $TIK/$key has only $lines lines (expected ~100k): a cut download? move it away, rerun"; exit 1; }

echo "3. checks"
if ls -d "$WORK/envs/$ENV_NAME"/lib/python3*/site-packages/tiktoken >/dev/null 2>&1; then
  echo "  ok       tiktoken in $WORK/envs/$ENV_NAME"
else
  echo "  MISSING  tiktoken in $WORK/envs/$ENV_NAME: install it here (an install, allowed on the login node):"
  echo "           module load ${CONDA_MODULE:-miniconda3/24.11.1} && eval \"\$(conda shell.bash hook)\" && conda activate $WORK/envs/$ENV_NAME && pip install tiktoken==0.9.0"
fi
source quota_sweep/nano5_lib.sh
PE_DATASET=openreview; PE_DATA=$(nano5_data)
need() { if [ -e "$PE_DATA/$1" ]; then echo "  ok       $1"; else echo "  MISSING  $1   $2"; fi; }
need MAPLE/openreview/train_dataset_with_metadata_v4.csv "(label map, source 'real')"
need MAPLE/openreview/val_dataset_with_metadata_v4.csv   "(model selection, label list)"
need MAPLE/openreview/test_dataset_with_metadata_v4.csv  "(test set)"
for e in 4.0 2.0 1.0 inf; do
  n=$( (find "$PE_DATA/quota_sweep/eps$e" -mindepth 3 -maxdepth 3 -name DONE 2>/dev/null || true) | wc -l | tr -d ' ')
  a=$( (find "$PE_DATA/augpe/eps$e" "$PE_DATA/augpe-ft/eps$e" -mindepth 2 -maxdepth 2 -name DONE 2>/dev/null || true) | wc -l | tr -d ' ')
  echo "  eps $e: $n finished MAPLE-tree runs, $a Aug-PE / Aug-PE + ft runs"
done
echo "Then, from the repo root: the small check, then the full job (downstream/README.md, OpenReview classification)."
