#!/usr/bin/env bash
# NCHC Nano4 (晶創26, H200) from nothing to a working PE setup, on the LOGIN node, from the repo root, in 4 steps:
#   bash nano4/setup.sh look      what Nano4 has: partitions, limits, conda module, internet, quota (paste it to Claude)
#   bash nano4/setup.sh env       conda env /work/$USER/envs/maple: the pins of quota_sweep/nano5_pe_setup.sh, then
#                                 every package at the version the Nano5 env has (nano5_maple_distinfo.txt, from
#                                 nano4/README.md step 2). pip is an install: allowed on the login node
#   bash nano4/setup.sh models    Qwen2.5-7B-Instruct (pool labels), sentence-t5-base (t5 vote), BiomedBERT (ft vote)
#                                 into /work/$USER/hf_cache, curl only (tools/hf_get.sh, ~16 GB); then the 32B
#                                 generator into /home/$USER/models and its data root (generator/nano5_setup.sh, 65.5 GB)
#   bash nano4/setup.sh check     files, sizes, quota; then the compute-node smoke test: sbatch nano4/smoke.sbatch
# No Python runs here (NCHC rule, downstream/README.md) except pip itself. Every step can be rerun: finished parts
# are skipped, cut downloads resume. `source nano4/env.sh` first (account, partition, conda module, caches).
set -eo pipefail
WORK=${WORK:-/work/$USER}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
ENV_PATH=$WORK/envs/$ENV_NAME
BASE=${BASE:-$WORK/PE-metadata}
[ -f nano4/setup.sh ] || { echo "run from the repo root"; exit 1; }
step=${1:?usage: bash nano4/setup.sh look | env | models | check}
web() { local c; c=$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$1" || true); echo "  $1 -> HTTP $c"; }

case $step in
look)
  echo "== login banner (first lines)"; head -n 25 /etc/motd 2>/dev/null || true
  echo "== partitions: name, CPUs per node, memory per node (MB), GPUs, time limit, nodes"
  sinfo -o "%20P %6c %10m %25G %12l %6D" 2>/dev/null || echo "  sinfo not found"
  echo "== your Slurm associations (account, partition, QOS)"
  sacctmgr -n show assoc user="$USER" format=account%15,partition%15,qos%40 2>/dev/null || true
  echo "== QOS limits (jobs, GPUs per user)"
  { sacctmgr -n show qos format=name%20,maxjobspu%10,maxsubmitpu%10,maxtrespu%40 2>/dev/null || true; } | head -n 15 || true
  echo "== conda / cuda modules"; { module avail 2>&1 || true; } | grep -i -E "conda|cuda" | head -n 20 || true
  echo "== internet from the login node"
  web https://huggingface.co; web https://pypi.org/simple/; web https://github.com
  echo "== tools"; for t in qs wallet hfsquota sbatch git curl; do printf '  %-9s %s\n' "$t" "$(command -v $t || echo missing)"; done
  echo "== quota"; hfsquota 2>/dev/null || df -h "$WORK" "$HOME" 2>/dev/null || true
  echo "== login-node session rules (Nano5: KillUserProcesses=yes kills tmux / nohup at logout; TMOUT=300)"
  echo "  KillUserProcesses: $(grep -h -E '^[^#]*KillUserProcesses' /etc/systemd/logind.conf /etc/systemd/logind.conf.d/*.conf 2>/dev/null | tail -n 1 || true)"
  echo "  TMOUT: ${TMOUT:-unset}"
  echo "== settings in use: SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-unset} SBATCH_PARTITION=${SBATCH_PARTITION:-unset}" \
       "CONDA_MODULE=${CONDA_MODULE:-unset} (source nano4/env.sh)" ;;

env)
  module load "${CONDA_MODULE:-miniconda3/24.11.1}"
  eval "$(conda shell.bash hook)"
  export PIP_CACHE_DIR=$WORK/.cache/pip CONDA_PKGS_DIRS=$WORK/.conda/pkgs
  # conda-forge only: newer conda (Nano4 has miniconda3/26.1.1) stops a non-interactive create on the defaults
  # channels until their Terms of Service are accepted; Python itself is all this env takes from conda
  [ -x "$ENV_PATH/bin/python" ] || conda create -y -p "$ENV_PATH" --override-channels -c conda-forge python=3.11
  conda activate "$ENV_PATH"
  # the same pins as quota_sweep/nano5_pe_setup.sh (tests/test_nano4.py checks that they stay the same)
  pip install vllm==0.10.1.1 transformers==4.55.4 "numpy<2.3" sentence-transformers scikit-learn pandas scipy \
    matplotlib joblib faiss-cpu mauve-text "huggingface_hub>=0.34,<1.0" datasets   # hub < 1.0 for transformers 4.55.4
  pip install --no-deps "private-evolution @ git+https://github.com/microsoft/DPSDA.git@c109ea5e90cddfd309903e8c877bdea1565fe366"
  pip install --no-deps antlr4-python3-runtime==4.9.3 clean-fid==0.1.35 generalimport==0.5.2 omegaconf==2.3.1 \
    PyYAML==6.0.3 tenacity==9.2.1 "fld @ git+https://github.com/marcojira/fld.git@e5a9d577383a938dc27342a7b03e8b6a808b43a0" \
    "clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
  # then every package at the Nano5 env's version (its site-packages listing, no Python needed on either side);
  # torch / CUDA / triton stay as vLLM installed them, git-installed packages stay as above (clip 1.0 is
  # OpenAI's CLIP from GitHub; the "clip" on PyPI is an unrelated package with no 1.0)
  list=$WORK/nano5_maple_distinfo.txt
  if [ -s "$list" ]; then
    sed -n 's/^\([^-]*\)-\(.*\)\.dist-info$/\1==\2/p' "$list" | tr '[:upper:]' '[:lower:]' | sed 's/_/-/g' | \
      grep -v -E '^(torch|torchvision|torchaudio|triton|vllm|pip|setuptools|wheel|private-evolution|fld|clip|nvidia-[^=]*|cuda-[^=]*)==' \
      > "$WORK/nano5_pins.txt" || true
    echo "pinning $(wc -l < "$WORK/nano5_pins.txt" | tr -d ' ') packages to the Nano5 env's versions"
    if ! pip install --no-deps -r "$WORK/nano5_pins.txt"; then
      echo "one pin failed: pinning one by one"
      while read -r p; do pip install -q --no-deps "$p" || echo "  could not pin $p (kept the installed version)"; done < "$WORK/nano5_pins.txt"
    fi
  else
    echo "no $list (nano4/README.md step 2): kept pip's choices; the smoke test shows whether that is enough"
  fi
  pip check || echo "pip check reports conflicts (the Nano5 env has the same ones if they are from the pins)"
  echo "env ready: $ENV_PATH ($(du -sh "$ENV_PATH" | cut -f1)). Next: bash nano4/setup.sh models" ;;

models)
  for repo in Qwen/Qwen2.5-7B-Instruct sentence-transformers/sentence-t5-base \
              microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract; do
    bash tools/hf_get.sh "$repo" --cache "$WORK/hf_cache"
  done
  [ -d "$BASE/MAPLE/biorxiv" ] && [ -s "$BASE/quota_sweep/test_ref_qwen.csv" ] || \
    { echo "no bioRxiv data under $BASE yet: copy it from Nano5 first (nano4/README.md step 2), then rerun"; exit 1; }
  bash generator/nano5_setup.sh                    # 32B weights to /home/$USER/models (curl), data root on /work
  echo "Next: bash nano4/setup.sh check, then sbatch nano4/smoke.sbatch" ;;

check)
  ok() { if [ -e "$1" ]; then echo "  ok       $1"; else echo "  MISSING  $1   $2"; fi; }
  ok "$ENV_PATH/bin/python" "(bash nano4/setup.sh env)"
  for m in Qwen--Qwen2.5-7B-Instruct sentence-transformers--sentence-t5-base \
           microsoft--BiomedNLP-BiomedBERT-base-uncased-abstract; do
    ok "$WORK/hf_cache/hub/models--$m/refs/main" "(bash nano4/setup.sh models)"
  done
  ok "$BASE/MAPLE/biorxiv/biorxiv_train_metadata.csv" "(nano4/README.md step 2)"
  ok "$BASE/MAPLE/biorxiv/MAPLE/MAPLE.py" "(nano4/README.md step 2)"
  ok "$BASE/quota_sweep/test_ref_qwen.csv" "(nano4/README.md step 2)"
  ok "/home/$USER/models/Qwen2.5-32B-Instruct/config.json" "(bash nano4/setup.sh models)"
  ok "$WORK/PE-gen-Qwen2.5-32B-Instruct/GENERATOR" "(bash nano4/setup.sh models)"
  ok "$WORK/logs" "(source nano4/env.sh)"
  { du -sh "$WORK/hf_cache" "/home/$USER/models" "$ENV_PATH" 2>/dev/null || true; } | sed "s/^/  /"
  hfsquota 2>/dev/null || true
  echo "Next: sbatch nano4/smoke.sbatch (compute node: imports, the models offline, the 32B on one H200)" ;;

*) echo "usage: bash nano4/setup.sh look | env | models | check"; exit 1 ;;
esac
