#!/usr/bin/env bash
# Lab GPU box, from the repo root (Python and internet are fine here, unlike Nano5's login node):
#   bash lab/setup.sh look        GPUs, disk, the env's packages (torch + CUDA on the Blackwell cards), data, models
#   bash lab/setup.sh unpack F    unpack a lab_bundle.tgz (lab/nano5_bundle.sh) into $LAB_DATA (default /data/$USER/n5)
#   bash lab/setup.sh models      roberta-base -> $PE_WORK/models/roberta-base; SciBERT and sentence-t5-base -> the HF
#                                 cache $PE_WORK/hf_cache; tiktoken's cl100k_base -> $PE_WORK/tiktoken_cache (curl)
#   bash lab/setup.sh install     pip install what look reports missing into the env (tiktoken, scikit-learn, ...)
# Settings: PE_WORK (/data/$USER), LAB_DATA ($PE_WORK/n5), MAPLE_ENV_NAME (maple: the env $PE_WORK/envs/maple that the
# job scripts use, the same one the October runs used).
set -eo pipefail
[ -f lab/setup.sh ] || { echo "run from the repo root"; exit 1; }
PE_WORK=${PE_WORK:-/data/$USER}
LAB_DATA=${LAB_DATA:-$PE_WORK/n5}
ENV=$PE_WORK/envs/${MAPLE_ENV_NAME:-maple}
PY=$ENV/bin/python
PKGS="torch transformers sklearn scipy matplotlib sentence_transformers tiktoken"
pip_name() { case $1 in sklearn) echo scikit-learn ;; sentence_transformers) echo sentence-transformers ;;
             tiktoken) echo tiktoken==0.9.0 ;; *) echo "$1" ;; esac; }
need() { if [ -e "$1" ]; then echo "  ok       ${1#$LAB_DATA/}"; else echo "  MISSING  ${1#$LAB_DATA/}   $2"; fi; }

case ${1:-look} in
  look)
    echo "== GPUs"; nvidia-smi -L || echo "  no nvidia-smi"
    echo "== disk"; df -h "$PE_WORK" | tail -n 1
    echo "== env $ENV"
    [ -x "$PY" ] || { echo "  no $PY: make the env first (README: python -m venv + torch cu128)"; exit 1; }
    "$PY" - $PKGS <<'PY'
import importlib, sys
for m in sys.argv[1:]:
    try:
        mod = importlib.import_module(m)
        print(f"  ok       {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  MISSING  {m} ({type(e).__name__})")
try:
    import torch
    ok = torch.cuda.is_available()
    print(f"  torch CUDA {torch.version.cuda}, available: {ok}, devices: "
          + (", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) if ok else "-"))
    if ok:
        x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        print(f"  bf16 matmul on cuda:0 ok ({float((x @ x).float().abs().mean()):.2f}); capability {torch.cuda.get_device_capability(0)}")
except Exception as e:
    print(f"  torch CUDA check failed: {e!r}  (Blackwell needs a CUDA 12.8+ build of torch)")
PY
    echo "== models"
    need "$PE_WORK/models/roberta-base/config.json" "(bash lab/setup.sh models)"
    for r in allenai/scibert_scivocab_uncased sentence-transformers/sentence-t5-base; do
      need "$PE_WORK/hf_cache/hub/models--${r//\//--}" "(bash lab/setup.sh models)"
    done
    echo "== data in $LAB_DATA"
    B=$LAB_DATA/PE-metadata; A=$LAB_DATA/PE-openreview
    need "$B/quota_sweep/eps4.0/maple" "(bash lab/setup.sh unpack <lab_bundle.tgz>)"
    need "$B/quota_sweep/eps4.0/maple-ft"
    need "$B/quota_sweep/test_ref_qwen.csv"
    need "$B/MAPLE/biorxiv/biorxiv_train_metadata.csv"
    need "$B/MAPLE/biorxiv/biorxiv_train_metadata_aim_eps4.0_(1,9).csv"
    need "$B/claude_full" "(Claude labels of round 0 / last round and of the test set)"
    need "$B/claude_bonus/claude_domain.csv" "(research domain, from the Mac: research_domain rows wait for it)"
    need "$B/claude_bonus/claude_schema.csv" "(real reference samples, from the Mac: those rows wait for it)"
    need "$A/DATASET"
    need "$A/MAPLE/openreview/train_dataset_with_metadata_v4.csv"
    for d in quota_sweep/eps4.0/maple quota_sweep/eps4.0/maple-ft quota_sweep-mapleT/eps4.0 augpe/eps4.0 augpe-ft/eps4.0; do
      need "$A/$d"
    done
    if [ -d "$B/quota_sweep" ]; then
      echo "  runs with DONE: bioRxiv $(find "$B/quota_sweep" -name DONE | wc -l | tr -d ' '), OpenReview" \
           "$(find "$A" -name DONE 2>/dev/null | wc -l | tr -d ' ')"
    fi
    ;;
  unpack)
    F=${2:?usage: bash lab/setup.sh unpack <lab_bundle.tgz>}
    mkdir -p "$LAB_DATA"
    tar xzf "$F" -C "$LAB_DATA"
    echo "unpacked into $LAB_DATA: $(tar tzf "$F" | wc -l | tr -d ' ') files; $(du -sh "$LAB_DATA" | cut -f1) in all"
    ;;
  models)
    bash tools/hf_get.sh FacebookAI/roberta-base --dest "$PE_WORK/models/roberta-base"
    bash tools/hf_get.sh allenai/scibert_scivocab_uncased --cache "$PE_WORK/hf_cache"
    bash tools/hf_get.sh sentence-transformers/sentence-t5-base --cache "$PE_WORK/hf_cache"
    url=https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken
    key=$(printf '%s' "$url" | sha1sum | cut -d' ' -f1)
    T=$PE_WORK/tiktoken_cache; mkdir -p "$T"
    if [ -s "$T/$key" ]; then echo "tiktoken: have $key"
    else curl -fL --retry 5 -o "$T/$key.part" "$url" && mv "$T/$key.part" "$T/$key" && echo "tiktoken: got $key"; fi
    ;;
  install)
    miss=()
    for m in $PKGS; do [ "$m" = torch ] && continue; "$PY" -c "import $m" 2>/dev/null || miss+=("$(pip_name "$m")"); done
    if [ ${#miss[@]} -eq 0 ]; then echo "nothing missing"; exit 0; fi
    echo "pip install ${miss[*]} into $ENV"
    "$ENV/bin/pip" install "${miss[@]}"
    ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
