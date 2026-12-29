#!/usr/bin/env bash
# One-time setup for the PMC-Patients runs on NCHC Nano5. LOGIN node, repo root, after the bioRxiv setup:
#   cd ~/PE-metadata && git pull && bash pmc/nano5_setup.sh
# No Python job runs here (NCHC: no workloads on the login node). This script only makes folders, copies MAPLE's
# pmc/ and aim/ code from GitHub and installs the AIM env (conda + pip; the lab's Nano5 manual: installs must be done
# on the login node, compute nodes have no internet). The data come from the Mac (pmc/mac_pmc_gt.sh push).
#   1. data root /work/$USER/PE-pmc with a DATASET file (pmc). Its MAPLE/ is a real folder (the PMC data live in
#      MAPLE/pmc/, not in the bioRxiv clone): pmc/ and aim/ code copied from GitHub, biorxiv -> the bioRxiv clone's
#      biorxiv/ (MAPLE's MAUVE code is there)
#   2. env /work/$USER/envs/aim with mbi 1.0.0 (MAPLE's AIM; the PMC AIM metadata are made by pmc/nano5_aim.sbatch)
#   3. checks: the models of the bioRxiv / OpenReview runs are in hf_cache (PMC needs no new model); the ground-truth
#      CSVs from the Mac are there (or not yet)
# Then: pmc/README.md. Check `hfsquota` first: PMC adds ~5-8 GB (data ~1 GB, private-set embeddings ~1.5 GB, runs).
set -eo pipefail
WORK=/work/$USER
SRC=${SRC:-$WORK/PE-metadata}
ROOT=${NANO5_DATA:-$WORK/PE-pmc}
AIM_ENV=${AIM_ENV:-$WORK/envs/aim}
[ -f pmc/nano5_setup.sh ] || { echo "run from the repo root"; exit 1; }

# 1. data root and MAPLE code
if [ -s "$ROOT/DATASET" ] && [ "$(cat "$ROOT/DATASET")" != pmc ]; then
  echo "$ROOT/DATASET says $(cat "$ROOT/DATASET"): not a PMC root"; exit 1
fi
[ ! -L "$ROOT/MAPLE" ] || { echo "$ROOT/MAPLE is a symlink: remove it (rm $ROOT/MAPLE) and rerun"; exit 1; }
mkdir -p "$ROOT/cache" "$ROOT/quota_sweep" "$ROOT/MAPLE/pmc" "$WORK/logs"
echo pmc > "$ROOT/DATASET"
M=$ROOT/MAPLE
if [ ! -s "$M/pmc/MAPLE/PE_M+E.py" ] || [ ! -s "$M/aim/generate.py" ]; then
  tmp=$(mktemp -d "$WORK/maple-src.XXXX")
  git clone --depth 1 https://github.com/elichien-google/MAPLE.git "$tmp/MAPLE"
  mkdir -p "$M/aim"
  cp -rn "$tmp/MAPLE/pmc/." "$M/pmc/"
  cp -rn "$tmp/MAPLE/aim/." "$M/aim/"
  rm -rf "$tmp"
  echo "copied MAPLE/pmc and MAPLE/aim from GitHub"
fi
[ -e "$M/biorxiv" ] || { ln -s "$SRC/MAPLE/biorxiv" "$M/biorxiv"; echo "linked $M/biorxiv -> $SRC/MAPLE/biorxiv"; }
for f in "pmc/MAPLE/PE_M+E.py" pmc/MAPLE/PE.py pmc/MAPLE/util.py pmc/utility_eval/extract_metadata.py \
         aim/generate.py aim/aim.py aim/domain.py aim/common.py aim/transformations.py aim/accounting.py \
         biorxiv/utility_eval/compute_mauve.py; do
  [ -s "$M/$f" ] || { echo "MISSING $M/$f"; exit 1; }
done
echo "MAPLE pmc + aim code: ok"

# 2. AIM env (MAPLE README: a separate env, python 3.12, mbi 1.0.0)
module load "${CONDA_MODULE:-miniconda3/24.11.1}"   # Nano4: CONDA_MODULE if its name differs
eval "$(conda shell.bash hook)"
if [ ! -x "$AIM_ENV/bin/python" ]; then
  conda create -y -p "$AIM_ENV" python=3.12
fi
# third-party imports of MAPLE's aim/ code: absl, attr, jax, mbi, more_itertools, numpy, pandas, scipy (mbi 1.0.0 brings
# jax, scipy, numpy, pandas, networkx; more_itertools it does not: job 530771 of 2026-12-15 failed on it).
# pandas < 3: pandas 3 drops the grouping columns in groupby().apply(), which mbi 1.0.0's synthetic_data relies on
# (job 536903 of 2026-12-20 fitted AIM, then failed with KeyError: 'word_count')
"$AIM_ENV/bin/pip" install -q "mbi==1.0.0" absl-py attrs "pandas<3" more-itertools
echo "AIM env: $AIM_ENV"

# 3. checks (no download: the bioRxiv / OpenReview setups put the models in hf_cache)
for m in models--Qwen--Qwen2.5-7B-Instruct models--sentence-transformers--sentence-t5-base \
         models--microsoft--BiomedNLP-BiomedBERT-base-uncased-abstract models--Alibaba-NLP--gte-base-en-v1.5; do
  if [ -d "$WORK/hf_cache/hub/$m" ]; then echo "model ok: $m"; else echo "MISSING model $m in $WORK/hf_cache/hub"; fi
done
for f in pmc_train_metadata.csv pmc_valid_metadata.csv pmc_test_metadata.csv pmc_test_labels_claude.csv; do
  if [ -s "$M/pmc/$f" ]; then echo "data ok: $f"; else echo "not yet: $M/pmc/$f (Mac: bash pmc/mac_pmc_gt.sh push)"; fi
done
hfsquota 2>/dev/null || true
echo
echo "PMC root ready: $ROOT. Next (pmc/README.md): the ground truth from the Mac, then sbatch pmc/nano5_aim.sbatch."
