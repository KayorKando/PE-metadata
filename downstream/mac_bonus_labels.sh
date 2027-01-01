#!/bin/bash
# Claude labels for bonus task B (downstream/tstr_attr.py), the API steps, on the Mac (Nano5's compute nodes have no
# internet; long Python on its login node gets killed). As annotator_check/mac_claude_full.sh, for two label sets:
#   domain   research domain (ACTG-ARL's prompt, downstream/annotate_domain.py) of every train and test text of B
#   schema   the 8 content attributes (MAPLE's prompt, annotate_claude.py) of the real reference samples, which the
#            full relabel did not cover
# Export first on Nano5: MODE=export sbatch ... downstream/nano5_tstr.sbatch. Then, from the repo root:
#   bash downstream/mac_bonus_labels.sh domain pull      # texts_domain.csv (+ batch state) from Nano5: one ssh login
#   bash downstream/mac_bonus_labels.sh domain count     # free token count + cost estimate
#   bash downstream/mac_bonus_labels.sh domain submit    # one wave of batches (or: submit --loop 30)
#   bash downstream/mac_bonus_labels.sh domain status
#   bash downstream/mac_bonus_labels.sh domain fetch     # then: submit --retry_errors, status, fetch
#   bash downstream/mac_bonus_labels.sh domain push      # labels + batch state back to Nano5 (one ssh login)
# The same with schema. Extra arguments go to the Python script (e.g. submit --loop 30, count --limit 50).
# Settings: NANO5 (default kando1014@nano5.nchc.org.tw), NANO5_WORK (/work/kando1014), LOCAL (the Mac's mirror of
# NANO5_WORK, default ~/pe-local), PYTHON (python). The API key comes from ANTHROPIC_API_KEY (asked for if unset).
# After the first pull the Mac's batch state is the live copy: run the API steps only here.
set -eo pipefail
usage() {
  echo "usage: bash downstream/mac_bonus_labels.sh domain|schema pull|count|submit|status|fetch|orphans|adopt|push [args]" >&2
  exit 2
}
[ $# -ge 2 ] || usage
KIND=$1; CMD=$2; shift 2
case "$KIND" in domain|schema) ;; *) usage ;; esac
NANO5=${NANO5:-kando1014@nano5.nchc.org.tw}
NANO5_WORK=${NANO5_WORK:-/work/kando1014}
LOCAL=${LOCAL:-$HOME/pe-local}
PYTHON=${PYTHON:-python}
REPO=$(cd "$(dirname "$0")/.." && pwd)
REL=PE-metadata/claude_bonus
TEXTS=$REL/texts_$KIND.csv
LABELS=$REL/claude_$KIND.csv
STATE="$LABELS.jsonl $LABELS.batches.json"
PROMPT=""; [ "$KIND" = schema ] && PROMPT=PE-metadata/MAPLE/biorxiv/utility_eval/extract_metadata.py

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
    [ -f "$tmp/$TEXTS" ] || { echo "no $NANO5_WORK/$TEXTS on Nano5: run MODE=export of downstream/nano5_tstr.sbatch first" >&2; exit 1; }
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
    echo "done. Next, on the Nano5 login node: sbatch downstream/nano5_tstr.sbatch   (MODE=run)"
    ;;
  count|submit|status|fetch|orphans|adopt)
    case "$CMD" in
      status|orphans|adopt) ;;
      *) [ -f "$LOCAL/$TEXTS" ] || { echo "no $LOCAL/$TEXTS: run pull first" >&2; exit 1; } ;;
    esac
    A=(--csv "$LOCAL/$TEXTS" --out "$LOCAL/$LABELS")
    if [ "$KIND" = schema ]; then
      script=annotate_claude.py; A+=(--maple_dir "$LOCAL/PE-metadata/MAPLE")
    else
      script=downstream/annotate_domain.py; A+=(--max_tokens 64)
      if [ "$CMD" = count ]; then A+=(--est_output_tokens 20); fi    # {"research_domain": "..."}
    fi
    need_key
    awake=()
    if { [ "$CMD" = submit ] || [ "$CMD" = fetch ]; } && command -v caffeinate >/dev/null; then awake=(caffeinate -i); fi
    cd "$REPO"
    unset PE_DATASET                                       # bioRxiv
    "${awake[@]}" "$PYTHON" "$script" "$CMD" "${A[@]}" "$@"
    ;;
  *) usage ;;
esac
