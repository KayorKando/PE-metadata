#!/usr/bin/env bash
# LOGIN node, once, from the repo root:   SIZE_ONLY=1 bash generator/nano5_setup.sh   (size + quota, nothing downloaded)
#                                         bash generator/nano5_setup.sh                (download + data root)
# A data root for bioRxiv PE runs with another generator LLM, next to the main root (generator/README.md):
#   1. the model into DEST (default /home/$USER/models/<repo name>: /work is full) with curl. No Python runs here
#      (NCHC rule, downstream/README.md); same downloader as downstream/nano5_icl_setup.sh. curl resumes a cut
#      download: run the script again.
#   2. the root ROOT (default /work/$USER/PE-gen-<repo name>): MAPLE/ and quota_sweep/test_ref_qwen.csv linked from the
#      main root BASE (read only; private set, AIM metadata, test set and its Qwen2.5-7B labels are the same), and
#      GENERATOR = DEST, which the prep / PE / Claude jobs read (quota_sweep/nano5_lib.sh gen_model).
# GEN_REPO (Qwen/Qwen2.5-32B-Instruct, open, no token; gated repos need HF_TOKEN). Keep "Qwen" in DEST's folder name
# for a Qwen model: MAPLE's API turns its Chinese-token filter on only when "Qwen" is in the model path.
set -eo pipefail
GEN_REPO=${GEN_REPO:-Qwen/Qwen2.5-32B-Instruct}
NAME=$(basename "$GEN_REPO")
DEST=${DEST:-/home/$USER/models/$NAME}
BASE=${BASE:-/work/$USER/PE-metadata}
ROOT=${ROOT:-/work/$USER/PE-gen-$NAME}
[ -f generator/nano5_setup.sh ] || { echo "run from the repo root"; exit 1; }
case $GEN_REPO in *Qwen*)
  case $(basename "$DEST") in *Qwen*) ;; *) echo "keep 'Qwen' in the folder name of DEST ($DEST): MAPLE's filter"; exit 1 ;; esac
esac
[ -d "$BASE/MAPLE/biorxiv" ] && [ -s "$BASE/quota_sweep/test_ref_qwen.csv" ] || \
  { echo "BASE=$BASE is not the bioRxiv root (needs MAPLE/biorxiv and quota_sweep/test_ref_qwen.csv)"; exit 1; }
if [ -s "$ROOT/GENERATOR" ] && [ "$(head -n 1 "$ROOT/GENERATOR")" != "$DEST" ]; then
  echo "$ROOT already holds runs of $(head -n 1 "$ROOT/GENERATOR"): pick another ROOT"; exit 1
fi
hfsquota 2>/dev/null || true

auth=()
[ -z "$HF_TOKEN" ] || auth=(-H "Authorization: Bearer $HF_TOKEN")
get() {        # get <file> [optional]: one file of the repo into $DEST (resumed if cut, skipped if complete)
  local url="https://huggingface.co/$GEN_REPO/resolve/main/$1" code
  code=$(curl -sIL "${auth[@]}" -o /dev/null -w '%{http_code}' "$url")
  case $code in
    200) ;;
    401|403) echo "no access to $GEN_REPO (HTTP $code): gated repo? accept its license, pass HF_TOKEN"; exit 1 ;;
    *) [ -n "$2" ] && return 0
       echo "cannot get $1 from $GEN_REPO (HTTP $code)"; exit 1 ;;
  esac
  local size have
  size=$(curl -sIL "${auth[@]}" "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}')
  have=0; [ -f "$DEST/$1" ] && have=$(wc -c < "$DEST/$1" | tr -d ' ')
  if [ -n "$size" ] && [ "$have" = "$size" ]; then echo "  have $1"; return 0; fi
  echo "  get  $1 ($(( ${size:-0} / 1000000 )) MB)"
  curl -fL --retry 5 -C - "${auth[@]}" -o "$DEST/$1" "$url"
}
echo "1. generator $GEN_REPO -> $DEST"
mkdir -p "$DEST"
get model.safetensors.index.json
total=$(grep -o '"total_size": *[0-9]*' "$DEST/model.safetensors.index.json" | grep -o '[0-9]*$' || true)
shards=$(grep -o '"[^"]*\.safetensors"' "$DEST/model.safetensors.index.json" | tr -d '"' | sort -u)
echo "   weights: $(( ${total:-0} / 1000000000 )) GB in $(echo "$shards" | wc -w | tr -d ' ') files; free that much on $(dirname "$DEST")'s quota first (hfsquota above)"
[ -z "$SIZE_ONLY" ] || exit 0
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt; do
  get "$f" optional
done
[ -s "$DEST/config.json" ] && [ -s "$DEST/tokenizer.json" ] || { echo "config.json / tokenizer.json missing"; exit 1; }
for f in $shards; do get "$f"; done
du -sh "$DEST"

echo "2. data root $ROOT"
mkdir -p "$ROOT/quota_sweep"
[ -e "$ROOT/MAPLE" ] || ln -s "$BASE/MAPLE" "$ROOT/MAPLE"
[ -e "$ROOT/quota_sweep/test_ref_qwen.csv" ] || ln -s "$BASE/quota_sweep/test_ref_qwen.csv" "$ROOT/quota_sweep/test_ref_qwen.csv"
echo "$DEST" > "$ROOT/GENERATOR"
ls -l "$ROOT" "$ROOT/quota_sweep"
echo "Next: the prep job (generator/README.md), with NANO5_DATA=$ROOT GEN_TP=2."
