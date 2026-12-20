#!/bin/bash
# Full Claude relabel, the API steps, on the Mac (they need internet; Nano5's compute nodes have none, and long
# Python on the login node gets killed and can suspend the account). Export and analyze run on a Nano5 compute node:
# annotator_check/nano5_claude_full.sbatch. Nothing here runs Python on Nano5: pull and push are one ssh login each
# (one OTP) that only runs tar there.
# From the repo root (any shell; the script runs in bash, macOS bash 3.2 is fine):
#   bash annotator_check/mac_claude_full.sh biorxiv pull     # texts_<tag>.csv (+ batch state from earlier runs) from Nano5
#   bash annotator_check/mac_claude_full.sh biorxiv count    # free token count + cost estimate
#   bash annotator_check/mac_claude_full.sh biorxiv submit   # one wave of batches; or: submit --loop 30
#   bash annotator_check/mac_claude_full.sh biorxiv status
#   bash annotator_check/mac_claude_full.sh biorxiv fetch    # then: submit --retry_errors, status, fetch
#   bash annotator_check/mac_claude_full.sh biorxiv push     # labels + batch state back to Nano5 (overwrites Nano5's copies)
#   bash annotator_check/mac_claude_full.sh biorxiv orphans  # account batches not in the state file (after a failed submit)
#   bash annotator_check/mac_claude_full.sh biorxiv adopt --batch <id>   # add such a batch once it has ended
# openreview or pmc instead of biorxiv for the other datasets. TAG=middle|last|all for the other export tags (default first_last).
# Extra arguments go to annotate_claude.py (e.g. submit --loop 30, submit --retry_errors, count --limit 50).
# submit and fetch run under caffeinate -i (no idle sleep while they run); keep the lid open for submit --loop.
# Settings: NANO5 (ssh target, default kando1014@nano5.nchc.org.tw), NANO5_WORK (default /work/kando1014),
#   LOCAL (the Mac's mirror of NANO5_WORK, default ~/pe-local), PYTHON (default python).
#   CLAUDE_ROOT: the data root (folder name under NANO5_WORK) whose claude_full/ to use, when it is not the dataset's
#   default, e.g. a root of another generator: CLAUDE_ROOT=PE-gen-Qwen2.5-32B-Instruct ... biorxiv pull (generator/README.md).
# The API key comes from ANTHROPIC_API_KEY; if unset you are asked for it (typed, not shown, not stored).
# After the first pull the Mac's batch state (<labels>.jsonl, <labels>.batches.json) is the live copy: run the API
# steps only here, never on Nano5 as well, or rows can be paid twice.
set -eo pipefail
usage() {
  echo "usage: [TAG=first_last|middle|last|all] bash annotator_check/mac_claude_full.sh biorxiv|openreview|pmc pull|count|submit|status|fetch|orphans|adopt|push [args]" >&2
  exit 2
}
[ $# -ge 2 ] || usage
DATASET=$1; CMD=$2; shift 2
TAG=${TAG:-first_last}
NANO5=${NANO5:-kando1014@nano5.nchc.org.tw}
NANO5_WORK=${NANO5_WORK:-/work/kando1014}
LOCAL=${LOCAL:-$HOME/pe-local}
PYTHON=${PYTHON:-python}
REPO=$(cd "$(dirname "$0")/.." && pwd)
case "$DATASET" in
  biorxiv) ROOT=PE-metadata ;;
  openreview) ROOT=PE-openreview ;;
  pmc) ROOT=PE-pmc ;;
  *) usage ;;
esac
case "$TAG" in first_last|middle|last|all) ;; *) echo "TAG must be first_last, middle, last or all (got '$TAG')" >&2; exit 2 ;; esac
REL=${CLAUDE_ROOT:-$ROOT}/claude_full
TEXTS=$REL/texts_$TAG.csv
LABELS=$REL/claude_$TAG.csv
STATE="$LABELS.jsonl $LABELS.batches.json"
# MAPLE's annotation prompt of the dataset (OpenReview: ours, in pe_data.py, nothing to pull)
case "$DATASET" in
  biorxiv) PROMPT=PE-metadata/MAPLE/biorxiv/utility_eval/extract_metadata.py ;;
  pmc) PROMPT=PE-pmc/MAPLE/pmc/utility_eval/extract_metadata.py ;;
  *) PROMPT= ;;
esac

need_key() {
  if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    read -rsp "ANTHROPIC_API_KEY (typed, not shown): " ANTHROPIC_API_KEY; echo
    export ANTHROPIC_API_KEY
  fi
}

case "$CMD" in
  pull)
    want="$TEXTS $STATE $PROMPT"
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    echo "pulling from $NANO5:$NANO5_WORK: $want"
    ssh "$NANO5" "cd $NANO5_WORK && ls -d $want 2>/dev/null | tar cf - -T -" | tar xf - -C "$tmp"
    [ -f "$tmp/$TEXTS" ] || { echo "no $NANO5_WORK/$TEXTS on Nano5: run the export job first (nano5_claude_full.sbatch export)" >&2; exit 1; }
    mkdir -p "$LOCAL/$REL"
    mv -f "$tmp/$TEXTS" "$LOCAL/$TEXTS"; echo "  $LOCAL/$TEXTS"
    if [ -n "$PROMPT" ] && [ -f "$tmp/$PROMPT" ]; then mkdir -p "$LOCAL/$(dirname "$PROMPT")"; mv -f "$tmp/$PROMPT" "$LOCAL/$PROMPT"; fi
    for f in $STATE; do
      [ -f "$tmp/$f" ] || continue
      if [ ! -f "$LOCAL/$f" ]; then mv "$tmp/$f" "$LOCAL/$f"; echo "  $LOCAL/$f (batch state from Nano5)"
      elif cmp -s "$tmp/$f" "$LOCAL/$f"; then :
      else echo "  kept the Mac's $LOCAL/$f (differs from Nano5's copy; the Mac's is the live one)"; fi
    done
    ;;
  push)
    [ -f "$LOCAL/$LABELS" ] || { echo "no $LOCAL/$LABELS yet: run fetch first" >&2; exit 1; }
    files=("$LABELS"); for f in $STATE; do if [ -f "$LOCAL/$f" ]; then files+=("$f"); fi; done
    echo "pushing to $NANO5:$NANO5_WORK: ${files[*]}"
    (cd "$LOCAL" && tar czf - "${files[@]}") | ssh "$NANO5" "mkdir -p $NANO5_WORK/$REL && tar xzf - -C $NANO5_WORK"
    echo "done. Next, on the Nano5 login node: PE_DATASET=$DATASET${CLAUDE_ROOT:+ NANO5_DATA=$NANO5_WORK/$CLAUDE_ROOT}" \
      "sbatch annotator_check/nano5_claude_full.sbatch analyze"
    ;;
  count|submit|status|fetch|orphans|adopt)
    case "$CMD" in
      status|orphans|adopt) ;;
      *) [ -f "$LOCAL/$TEXTS" ] || { echo "no $LOCAL/$TEXTS: run pull first" >&2; exit 1; } ;;
    esac
    A=(--csv "$LOCAL/$TEXTS" --out "$LOCAL/$LABELS")
    if [ -n "$PROMPT" ]; then A+=(--maple_dir "$LOCAL/$ROOT/MAPLE"); fi
    need_key
    awake=()
    if { [ "$CMD" = submit ] || [ "$CMD" = fetch ]; } && command -v caffeinate >/dev/null; then awake=(caffeinate -i); fi
    cd "$REPO"
    if [ "$DATASET" = biorxiv ]; then unset PE_DATASET; else export PE_DATASET=$DATASET; fi
    "${awake[@]}" "$PYTHON" annotate_claude.py "$CMD" "${A[@]}" "$@"
    ;;
  *) usage ;;
esac
