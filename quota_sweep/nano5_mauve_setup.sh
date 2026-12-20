#!/usr/bin/env bash
# LOGIN node, once: make gpt2-large loadable offline from /work/$USER/hf_cache for nano5_mauve.sbatch.
# Other featurizers: MODEL=Alibaba-NLP/gte-base-en-v1.5 (~0.55 GB, remote code), MODEL=allenai/specter2_base (~0.44 GB).
# Reuses the copy already in /work/$USER/hf (another project) via a symlink, so no extra /work quota;
# downloads only if there is none (safetensors + tokenizer, ~3.3 GB). Check `hfsquota` first.
set -eo pipefail
WORK=/work/$USER
MODEL=${MODEL:-gpt2-large}
export HF_HOME=$WORK/hf_cache
mkdir -p "$HF_HOME/hub"
for id in "$MODEL" "openai-community/$MODEL"; do
  d=models--${id//\//--}
  for src in "$WORK/hf/hub/$d" "$WORK/hf/$d"; do
    if [ -d "$src" ] && [ ! -e "$HF_HOME/hub/$d" ]; then ln -s "$src" "$HF_HOME/hub/$d"; echo "linked $src"; fi
  done
done
module load "${CONDA_MODULE:-miniconda3/24.11.1}"   # Nano4: CONDA_MODULE if its name differs
eval "$(conda shell.bash hook)"
conda activate "$WORK/envs/${MAPLE_ENV_NAME:-maple}"
TRUST=False; case $MODEL in *gte-*) TRUST=True ;; esac      # gte's modeling code is remote code (Alibaba-NLP/new-impl)
LOAD="from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('$MODEL', trust_remote_code=$TRUST); AutoModel.from_pretrained('$MODEL', trust_remote_code=$TRUST)"
if HF_HUB_OFFLINE=1 python -c "$LOAD" >/dev/null 2>&1; then
  echo "$MODEL loads offline from $HF_HOME: ok"
else
  echo "downloading $MODEL into $HF_HOME (the files from_pretrained needs, remote code included)"
  python -c "$LOAD"
  HF_HUB_OFFLINE=1 python -c "$LOAD; print('$MODEL loads offline: ok')"
fi
