#!/usr/bin/env bash
# LOGIN node, once, from the repo root:   HF_TOKEN=hf_... bash downstream/nano5_icl_setup.sh
# Downloads the base LLM of the ICL autocomplete task into /work/$USER/models/<name> with curl (no Python runs here:
# NCHC rule, see downstream/README.md), then checks the retriever in hf_cache and the data the job reads.
#   LLM_REPO (meta-llama/Meta-Llama-3-8B)  a gated repo: accept its license on huggingface.co with your account first,
#                                        then make a read token (Settings > Access Tokens) and pass it as HF_TOKEN.
#                                        The token is used for this download only and is not stored.
#   Without access: LLM_REPO=allenai/OLMo-2-1124-7B (open, no token; outside Qwen / Gemini, but its training data are
#   newer than the bioRxiv abstracts, so it may have seen the test texts: a fallback only).
# Size: ~16 GB for an 8B model in bf16 (only the safetensors shards, tokenizer and config; not original/*.pth).
# Check `hfsquota` first (/work quota 100 GB). curl resumes a cut download (-C -): run the script again.
set -eo pipefail
WORK=${WORK:-/work/$USER}
LLM_REPO=${LLM_REPO:-meta-llama/Meta-Llama-3-8B}
DEST=${DEST:-$WORK/models/$(basename "$LLM_REPO")}
EPS=${EPS:-4.0}
[ -f downstream/nano5_icl_setup.sh ] || { echo "run from the repo root"; exit 1; }
mkdir -p "$DEST" "$WORK/logs"
hfsquota 2>/dev/null || true

auth=()
[ -z "$HF_TOKEN" ] || auth=(-H "Authorization: Bearer $HF_TOKEN")
get() {        # get <file> [optional]: one file of the repo into $DEST (resumed if cut, skipped if complete)
  local url="https://huggingface.co/$LLM_REPO/resolve/main/$1" code
  code=$(curl -sIL "${auth[@]}" -o /dev/null -w '%{http_code}' "$url")
  case $code in
    200) ;;
    401|403) echo "no access yet to $LLM_REPO (HTTP $code): accept its license on huggingface.co, pass HF_TOKEN"; exit 1 ;;
    *) [ -n "$2" ] && return 0
       echo "cannot get $1 from $LLM_REPO (HTTP $code)"; exit 1 ;;
  esac
  local size have
  size=$(curl -sIL "${auth[@]}" "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}')
  have=0; [ -f "$DEST/$1" ] && have=$(wc -c < "$DEST/$1" | tr -d ' ')     # not stat -c: GNU only, fails on macOS
  if [ -n "$size" ] && [ "$have" = "$size" ]; then echo "  have $1"; return 0; fi
  echo "  get  $1 ($(( ${size:-0} / 1000000 )) MB)"
  curl -fL --retry 5 -C - "${auth[@]}" -o "$DEST/$1" "$url"
}
echo "LLM $LLM_REPO -> $DEST"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json; do
  get "$f" optional
done
[ -s "$DEST/config.json" ] && [ -s "$DEST/tokenizer.json" ] || { echo "config.json / tokenizer.json missing"; exit 1; }
if get model.safetensors.index.json optional && [ -s "$DEST/model.safetensors.index.json" ]; then
  for f in $(grep -o '"[^"]*\.safetensors"' "$DEST/model.safetensors.index.json" | tr -d '"' | sort -u); do get "$f"; done
else
  get model.safetensors
fi
du -sh "$DEST"

echo
echo "Retriever and data:"
for m in models--Alibaba-NLP--gte-base-en-v1.5 models--allenai--specter2_base; do
  if [ -d "$WORK/hf_cache/hub/$m" ]; then echo "  ok       $m"; else echo "  MISSING  $m in $WORK/hf_cache/hub (quota_sweep/nano5_mauve_setup.sh)"; fi
done
source quota_sweep/nano5_lib.sh
PE_DATASET=${PE_DATASET:-biorxiv}; PE_DATA=$(nano5_data)
need() { if [ -e "$PE_DATA/$1" ]; then echo "  ok       $1"; else echo "  MISSING  $1   $2"; fi; }
need quota_sweep/test_ref_qwen.csv  "(test texts and their labels)"
need "$(private_csv)"               "(source 'real')"
need round0/eps$EPS/pool.csv        "(source 'pool')"
need quota_sweep/eps$EPS            "(source 'maple': the PE runs)"
need augpe/eps$EPS                  "(source 'augpe'; skipped by the job if missing)"
echo "Then, from the repo root: the pilot in downstream/README.md (section ICL autocomplete)."
