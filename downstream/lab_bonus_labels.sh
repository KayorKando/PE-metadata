#!/usr/bin/env bash
# Bonus task B's Claude labels, fetched on the lab box instead of the Mac (no one at the Mac needed): for each kind,
# fetch ended batches until none is left, resend failed rows once, fetch again. Start it with lab/run.sh (no GPU):
#   bash lab/run.sh downstream/lab_bonus_labels.sh - KINDS=domain,schema
# Needs the batch state that the Mac's downstream/mac_bonus_labels.sh wrote (claude_<kind>.csv.batches.json and
# .jsonl, copied into $PE_DATA/claude_bonus/) and the same texts_<kind>.csv (check md5 against the Mac's). From then on
# the box's copy is the live one: run the API steps only here, never on the Mac as well.
# API key: ANTHROPIC_API_KEY, else $KEYFILE (default ~/.config/pe-metadata/anthropic_key). Python: $PE_WORK/envs/claude-api.
# Settings: KINDS (domain,schema)   WAIT_MIN (10)   MAX_WAIT_H (24)   KEYFILE   CLAUDE_ENV
# Output: $PE_DATA/claude_bonus/claude_<kind>.csv, read by downstream/tstr_attr.py run (B's later queue lines).
set -eo pipefail
WORK=${PE_WORK:-/work/$USER}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f downstream/annotate_domain.py ] || { echo "run from the repo root (got $REPO)"; exit 1; }
KINDS=${KINDS:-domain,schema}
WAIT_MIN=${WAIT_MIN:-10}
MAX_WAIT_H=${MAX_WAIT_H:-24}
KEYFILE=${KEYFILE:-$HOME/.config/pe-metadata/anthropic_key}
CLAUDE_ENV=${CLAUDE_ENV:-$WORK/envs/claude-api}
PY=$CLAUDE_ENV/bin/python
[ -x "$PY" ] || { echo "no $PY"; exit 1; }
source quota_sweep/nano5_lib.sh
export PYTHONUNBUFFERED=1
unset PE_DATASET                                          # bioRxiv
PE_DATA=$(nano5_data)
B=$PE_DATA/claude_bonus
say() { echo "[$(date '+%F %T')] $*"; }
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  [ -s "$KEYFILE" ] || { say "no API key: set ANTHROPIC_API_KEY or put it in $KEYFILE (chmod 600)"; exit 3; }
  ANTHROPIC_API_KEY=$(head -n 1 "$KEYFILE" | tr -d '[:space:]'); export ANTHROPIC_API_KEY
fi
api() {                                                   # api <kind> <subcommand> [args]
  local kind=$1 cmd=$2; shift 2
  local a=(--csv "$B/texts_$kind.csv" --out "$B/claude_$kind.csv")
  if [ "$kind" = domain ]; then "$PY" downstream/annotate_domain.py "$cmd" "${a[@]}" --max_tokens 64 "$@"
  else "$PY" annotate_claude.py "$cmd" "${a[@]}" --maple_dir "$PE_DATA/MAPLE" "$@"; fi
}
pending() {
  "$PY" -c 'import json,sys
try: st = json.load(open(sys.argv[1]))
except FileNotFoundError: print(0); sys.exit()
print(sum(1 for b in st.get("batches", []) if not b.get("fetched")))' "$B/claude_$1.csv.batches.json"
}
wait_fetch() {
  local kind=$1 t=0
  while :; do
    api "$kind" fetch | tail -n 3
    [ "$(pending "$kind")" = 0 ] && return 0
    [ $((t * WAIT_MIN)) -ge $((MAX_WAIT_H * 60)) ] && { say "$kind: batches still running after $MAX_WAIT_H h"; return 5; }
    sleep $((WAIT_MIN * 60)); t=$((t + 1))
  done
}
fail=0
for kind in ${KINDS//,/ }; do
  case $kind in domain|schema) ;; *) say "unknown kind $kind (domain, schema)"; exit 2 ;; esac
  for f in "$B/texts_$kind.csv" "$B/claude_$kind.csv.batches.json"; do
    [ -s "$f" ] || { say "$kind: missing $f"; fail=1; continue 2; }
  done
  say "$kind: $(pending "$kind") batches not fetched yet"
  wait_fetch "$kind" || { fail=1; continue; }
  say "$kind: resending failed rows once (if any)"
  # --no_preflight: the first failed row is often a refusal that fails again; a failed resend keeps the labels as they are
  if api "$kind" submit --retry_errors --no_preflight --loop 10; then wait_fetch "$kind" || fail=1
  else say "$kind: resend failed (the rows stay failed; the labels file is complete otherwise)"; fi
  say "$kind: $B/claude_$kind.csv"
done
say "done, failed: $fail"
exit $fail
