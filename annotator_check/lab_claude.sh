#!/usr/bin/env bash
# Claude labels for new PE runs, end to end on the lab box, no one at the Mac: export -> cost check -> Batch API submit
# -> wait and fetch -> resend failed rows once -> analyze. Start it with lab/run.sh (no GPU):
#   bash lab/run.sh annotator_check/lab_claude.sh - FAMILIES="maple-biomedbert maple-mpnet maple-labcheck" TAG=phi
# The API key: ANTHROPIC_API_KEY, else the file $KEYFILE (default ~/.config/pe-metadata/anthropic_key, mode 600, one
# line). Python: the env $PE_WORK/envs/claude-api (anthropic, pandas, scipy, scikit-learn; kept apart from the maple env
# so installing anthropic cannot change vLLM's packages).
# Settings (environment):
#   FAMILIES (required)   run families to export (claude_full.py --families, glob patterns)
#   TAG (required)        file tag: $PE_DATA/claude_full/texts_<TAG>.csv -> claude_<TAG>.csv
#   EPS (4.0)   ROUNDS (first_last)   MAX_USD (10: stop before submitting if the batch estimate is higher)
#   WAIT_MIN (10: minutes between fetches)   MAX_WAIT_H (24)   KEYFILE   CLAUDE_ENV ($PE_WORK/envs/claude-api)
#   MODE (all)            all | export | labels (count..fetch, retry) | analyze
# Texts already labelled (claude_first_last.csv, the pilot's sample_claude.csv) are not sent again; analyze reads every
# label file, so the new arms are paired with the Nano5 runs (maple-<v> - maple, same seed) in analysis/REPORT.md.
# Resumable: the batch state lives in claude_<TAG>.csv.batches.json; running it again never pays for a row twice.
set -eo pipefail
WORK=${PE_WORK:-/work/$USER}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f annotate_claude.py ] || { echo "run from the repo root (got $REPO)"; exit 1; }
: "${FAMILIES:?set FAMILIES (run families to label)}"
FAMILIES=${FAMILIES//,/ }                # spaces or commas (queue lines split on spaces)
: "${TAG:?set TAG (file tag, e.g. phi)}"
MODE=${MODE:-all}
EPS=${EPS:-4.0}
ROUNDS=${ROUNDS:-first_last}
MAX_USD=${MAX_USD:-10}
WAIT_MIN=${WAIT_MIN:-10}
MAX_WAIT_H=${MAX_WAIT_H:-24}
KEYFILE=${KEYFILE:-$HOME/.config/pe-metadata/anthropic_key}
CLAUDE_ENV=${CLAUDE_ENV:-$WORK/envs/claude-api}
PY=$CLAUDE_ENV/bin/python
[ -x "$PY" ] || { echo "no $PY (python -m venv $CLAUDE_ENV && $CLAUDE_ENV/bin/pip install anthropic pandas scipy scikit-learn)"; exit 1; }
source quota_sweep/nano5_lib.sh
export PE_DATA=$(nano5_data) PYTHONUNBUFFERED=1
[ "${PE_DATASET:-biorxiv}" = biorxiv ] && unset PE_DATASET
OUT=$PE_DATA/claude_full
TEXTS=$OUT/texts_$TAG.csv
LABELS=$OUT/claude_$TAG.csv
MAPLE_DIR=$PE_DATA/MAPLE
say() { echo "[$(date '+%F %T')] $*"; }
all_labels() {                          # every label file analyze should read, the new one included if it exists
  local f; for f in "$OUT"/claude_*.csv "$PE_DATA/annotator_pilot/eps4.0/sample_claude.csv"; do [ -s "$f" ] && echo "$f"; done
}
key() {
  if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    [ -s "$KEYFILE" ] || { say "no API key: set ANTHROPIC_API_KEY or put it in $KEYFILE (chmod 600)"; exit 3; }
    ANTHROPIC_API_KEY=$(head -n 1 "$KEYFILE" | tr -d '[:space:]'); export ANTHROPIC_API_KEY
  fi
}
claude() { "$PY" annotate_claude.py "$1" --csv "$TEXTS" --out "$LABELS" --maple_dir "$MAPLE_DIR" "${@:2}"; }
pending() {                             # batches of this tag not fetched yet
  "$PY" -c 'import json,sys
try: st = json.load(open(sys.argv[1]))
except FileNotFoundError: print(0); sys.exit()
print(sum(1 for b in st.get("batches", []) if not b.get("fetched")))' "$LABELS.batches.json"
}
wait_fetch() {
  local t=0
  while :; do
    claude fetch | tail -n 4
    [ "$(pending)" = 0 ] && return 0
    [ $((t * WAIT_MIN)) -ge $((MAX_WAIT_H * 60)) ] && { say "batches still running after $MAX_WAIT_H h: run MODE=labels again later"; exit 5; }
    sleep $((WAIT_MIN * 60)); t=$((t + 1))
  done
}
say "Claude labels, tag $TAG, families: $FAMILIES, eps $EPS, rounds $ROUNDS, mode $MODE, data $PE_DATA"

if [ "$MODE" = all ] || [ "$MODE" = export ]; then
  skip=(); for f in "$OUT/claude_first_last.csv" "$PE_DATA/annotator_pilot/eps4.0/sample_claude.csv"; do [ -s "$f" ] && skip+=("$f"); done
  sk=(); [ ${#skip[@]} -eq 0 ] || sk=(--skip_labelled "${skip[@]}")
  set -f
  "$PY" annotator_check/claude_full.py export --data "$PE_DATA" --out "$OUT" --eps $EPS --families $FAMILIES \
    --rounds "$ROUNDS" --tag "$TAG" "${sk[@]}"
  set +f
  say "export: $(($(wc -l < "$TEXTS") - 1)) rows in $TEXTS (texts with rows split over lines count more)"
fi

if [ "$MODE" = all ] || [ "$MODE" = labels ]; then
  key
  if [ ! -s "$LABELS.batches.json" ]; then              # first submit: check the cost first
    est=$(claude count | tee /dev/stderr | sed -n 's/.*; batch ≈ USD \([0-9.]*\);.*/\1/p')
    [ -n "$est" ] || { say "could not read the cost estimate from count"; exit 4; }
    if awk -v e="$est" -v m="$MAX_USD" 'BEGIN {exit !(e > m)}'; then
      say "estimate USD $est is over MAX_USD $MAX_USD: nothing submitted"; exit 4
    fi
    say "estimate USD $est (batch, no cache) <= MAX_USD $MAX_USD: submitting"
  fi
  claude submit --loop 10
  wait_fetch
  say "resending failed rows once (if any)"
  # --no_preflight: the first failed row is often a refusal that fails again; a failed resend keeps the labels as they are
  if claude submit --retry_errors --no_preflight --loop 10; then wait_fetch
  else say "resend failed (those rows stay failed)"; fi
fi

if [ "$MODE" = all ] || [ "$MODE" = analyze ]; then
  mapfile -t labs < <(all_labels)
  "$PY" annotator_check/claude_full.py analyze --data "$PE_DATA" --out "$OUT" --labels "${labs[@]}"
  say "analysis: $OUT/analysis/REPORT.md"
fi
say "done"
