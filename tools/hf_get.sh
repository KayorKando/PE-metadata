#!/usr/bin/env bash
# Download a Hugging Face model repo with curl only: no Python runs (NCHC login-node rule, downstream/README.md).
#   bash tools/hf_get.sh <repo> --dest <dir>       a plain folder: load it with from_pretrained(<dir>)
#   bash tools/hf_get.sh <repo> --cache <HF_HOME>  the HF cache layout under <HF_HOME>/hub: load it by repo id with
#                                                  HF_HOME=<HF_HOME> HF_HUB_OFFLINE=1 (what the PE jobs do)
#   SIZE_ONLY=1 bash tools/hf_get.sh ...           list the files and the total size, download nothing
# Kept: config, tokenizer and PyTorch weights, also in subfolders (sentence-transformers' 1_Pooling/, 2_Dense/).
# Skipped: other frameworks' weights (onnx, openvino, TF, Flax, Rust, GGUF, CoreML, original/*.pth) and
# pytorch_model*.bin when the same folder has safetensors weights. The files come from the repo's current commit
# (one API call), so a cache snapshot is one consistent revision. A cut download resumes (curl -C -), a complete
# file is skipped: run the same line again. HF_TOKEN=hf_... for gated repos (used for this download only).
set -eo pipefail
REPO=${1:?usage: bash tools/hf_get.sh <repo> --dest <dir> | --cache <HF_HOME>}
MODE=$2; TARGET=$3
case $MODE in --dest|--cache) [ -n "$TARGET" ] || { echo "$MODE needs a folder"; exit 1; } ;;
  *) echo "usage: bash tools/hf_get.sh <repo> --dest <dir> | --cache <HF_HOME>"; exit 1 ;; esac
HF=${HF_ENDPOINT:-https://huggingface.co}
auth=()
[ -z "$HF_TOKEN" ] || auth=(-H "Authorization: Bearer $HF_TOKEN")

code=$(curl -sL "${auth[@]}" -o /dev/null -w '%{http_code}' "$HF/api/models/$REPO/revision/main" || true)
case $code in
  200) ;;
  401|403) echo "no access to $REPO (HTTP $code): gated repo? accept its license on huggingface.co, pass HF_TOKEN"; exit 1 ;;
  *) echo "cannot read $REPO from $HF (HTTP $code): repo name? internet on this node?"; exit 1 ;;
esac
info=$(curl -sfL "${auth[@]}" "$HF/api/models/$REPO/revision/main")
sha=$(printf '%s' "$info" | grep -o '"sha": *"[0-9a-f]\{40\}"' | head -n 1 | cut -d'"' -f4)
[ -n "$sha" ] || { echo "no commit hash in the API answer for $REPO"; exit 1; }
all=$(printf '%s' "$info" | grep -o '"rfilename": *"[^"]*"' | cut -d'"' -f4)

keep() {       # keep <file>: 0 if the file is wanted
  case $1 in
    *.onnx|*.onnx_data|onnx/*|*/onnx/*|openvino/*|*/openvino/*|*.h5|*.msgpack|*.ot|*.gguf|coreml/*|original/*|*.pth) return 1 ;;
    tf_model*|flax_model*|rust_model*|*/tf_model*|*/flax_model*|*/rust_model*) return 1 ;;
    .gitattributes|README.md|*.png|*.jpg|*.gif) return 1 ;;
  esac
  case $1 in
    pytorch_model*.bin|*/pytorch_model*.bin)          # skip when the same folder has safetensors weights
      local dir; dir=$(dirname "$1"); [ "$dir" = . ] && dir=
      printf '%s\n' $all | grep -q "^${dir:+$dir/}model.*\.safetensors\(\.index\.json\)\{0,1\}$" && return 1 ;;
  esac
  return 0
}
files=()
for f in $all; do keep "$f" && files+=("$f"); done
[ ${#files[@]} -gt 0 ] || { echo "no files to get from $REPO"; exit 1; }

if [ "$MODE" = --cache ]; then
  base=$TARGET/hub/models--${REPO//\//--}
  DEST=$base/snapshots/$sha
else
  DEST=$TARGET
fi
size_of() { curl -sIL "${auth[@]}" "$HF/$REPO/resolve/$sha/$1" | tr -d '\r' | \
  awk 'tolower($1) == "content-length:" {n = $2} END {print n}'; }
total=0
declare -A SIZE
for f in "${files[@]}"; do s=$(size_of "$f"); SIZE[$f]=${s:-0}; total=$((total + ${s:-0})); done
echo "$REPO @ ${sha:0:10}: ${#files[@]} files, $((total / 1000000)) MB -> $DEST"
if [ -n "$SIZE_ONLY" ]; then
  for f in "${files[@]}"; do printf '  %8d MB  %s\n' $(( ${SIZE[$f]} / 1000000 )) "$f"; done
  exit 0
fi
mkdir -p "$DEST"
for f in "${files[@]}"; do
  mkdir -p "$DEST/$(dirname "$f")"
  have=0; [ -f "$DEST/$f" ] && have=$(wc -c < "$DEST/$f" | tr -d ' ')     # not stat -c: GNU only
  if [ "${SIZE[$f]}" != 0 ] && [ "$have" = "${SIZE[$f]}" ]; then echo "  have $f"; continue; fi
  echo "  get  $f ($(( ${SIZE[$f]} / 1000000 )) MB)"
  curl -fL --retry 5 -C - "${auth[@]}" -o "$DEST/$f" "$HF/$REPO/resolve/$sha/$f"
done
if [ "$MODE" = --cache ]; then           # refs/main -> this snapshot: what an offline from_pretrained(<repo>) reads
  mkdir -p "$base/refs"
  printf '%s' "$sha" > "$base/refs/main"
fi
du -sh "$DEST" | cut -f1 | sed "s|^|  on disk: |"
