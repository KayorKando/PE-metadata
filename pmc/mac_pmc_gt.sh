#!/bin/bash
# PMC ground truth on the Mac: download PMC-Patients V2, split it, label every text with Claude (MAPLE's PMC prompt,
# Batch API), build the metadata CSVs, push them to Nano5. The API steps need internet, which Nano5's compute nodes do
# not have, and the login node runs no Python (NCHC); so all of it runs here and Nano5 gets the finished CSVs.
# From the repo root (macOS bash 3.2 is fine), in order:
#   bash pmc/mac_pmc_gt.sh download    # PMC-Patients-V2.json (~1 GB) -> $LOCAL/PE-pmc/raw/
#   bash pmc/mac_pmc_gt.sh split       # 240,294 private + 5,000 val + 5,000 test -> pmc_texts.csv (pmc/prepare_data.py)
#   bash pmc/mac_pmc_gt.sh count       # free token count + cost estimate (expect roughly USD 15-30 for 250,294 texts)
#   bash pmc/mac_pmc_gt.sh submit      # batches in waves (<= 190,000 queued per API account): submit --loop 30 sends
#                                      # the second wave by itself; do not run the bioRxiv / OpenReview relabel meanwhile
#   bash pmc/mac_pmc_gt.sh status
#   bash pmc/mac_pmc_gt.sh fetch       # then: submit --retry_errors, status, fetch (refusals stay unlabelled)
#   bash pmc/mac_pmc_gt.sh finalize    # pmc_{train,valid,test}_metadata.csv, pmc_test_labels_claude.csv, pmc_labels.json;
#                                      # refuses while any row has no result yet (one step at a time, not all at once)
#   bash pmc/mac_pmc_gt.sh push        # those files to Nano5 (one ssh, one OTP, only tar runs there)
# Then on Nano5: pmc/README.md (AIM job, prep, PE). Extra arguments go to annotate_claude.py (e.g. count --limit 50).
# Settings: LOCAL (default ~/pe-local), MAPLE_DIR (a MAPLE clone with pmc/utility_eval/extract_metadata.py, default
#   ~/CovPE/MAPLE), PYTHON (default python), NANO5 (default kando1014@nano5.nchc.org.tw), NANO5_WORK (/work/kando1014),
#   PMC_URL. The API key comes from ANTHROPIC_API_KEY; if unset you are asked for it (typed, not shown, not stored).
set -eo pipefail
usage() {
  echo "usage: bash pmc/mac_pmc_gt.sh download|split|count|submit|status|fetch|finalize|push [args]" >&2
  exit 2
}
[ $# -ge 1 ] || usage
CMD=$1; shift
LOCAL=${LOCAL:-$HOME/pe-local}
MAPLE_DIR=${MAPLE_DIR:-$HOME/CovPE/MAPLE}
PYTHON=${PYTHON:-python}
NANO5=${NANO5:-kando1014@nano5.nchc.org.tw}
NANO5_WORK=${NANO5_WORK:-/work/kando1014}
URL=${PMC_URL:-https://huggingface.co/datasets/THUMedInfo/PMC-Patients/resolve/main/PMC-Patients-V2.json}
REPO=$(cd "$(dirname "$0")/.." && pwd)
RAW=$LOCAL/PE-pmc/raw/PMC-Patients-V2.json
D=$LOCAL/PE-pmc/MAPLE/pmc                        # mirrors $NANO5_WORK/PE-pmc/MAPLE/pmc
TEXTS=$D/pmc_texts.csv
LABELS=$D/claude/pmc_texts_claude.csv           # annotate_claude.py output (+ .jsonl cache, .batches.json state)
PUSH="pmc_train_metadata.csv pmc_valid_metadata.csv pmc_test_metadata.csv pmc_test_labels_claude.csv pmc_labels.json pmc_texts.json"
export PE_DATASET=pmc

need_key() {
  if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    read -rsp "ANTHROPIC_API_KEY (typed, not shown): " ANTHROPIC_API_KEY; echo
    export ANTHROPIC_API_KEY
  fi
}

case "$CMD" in
  download)
    mkdir -p "$(dirname "$RAW")"
    if [ -s "$RAW" ]; then echo "exists: $RAW"; else
      curl -L --fail --retry 3 -C - -o "$RAW.part" "$URL"
      mv "$RAW.part" "$RAW"
    fi
    ls -lh "$RAW"
    ;;
  split)
    [ -s "$RAW" ] || { echo "no $RAW: run download first" >&2; exit 1; }
    mkdir -p "$D"
    cd "$REPO" && "$PYTHON" pmc/prepare_data.py --json "$RAW" --out "$D" "$@"
    ;;
  count|submit|status|fetch)
    [ "$CMD" = status ] || [ -s "$TEXTS" ] || { echo "no $TEXTS: run split first" >&2; exit 1; }
    [ -s "$MAPLE_DIR/pmc/utility_eval/extract_metadata.py" ] || \
      { echo "no MAPLE PMC prompt in $MAPLE_DIR (set MAPLE_DIR to a MAPLE clone)" >&2; exit 1; }
    mkdir -p "$(dirname "$LABELS")"
    need_key
    awake=()
    if { [ "$CMD" = submit ] || [ "$CMD" = fetch ]; } && command -v caffeinate >/dev/null; then awake=(caffeinate -i); fi
    cd "$REPO"
    "${awake[@]}" "$PYTHON" annotate_claude.py "$CMD" --csv "$TEXTS" --out "$LABELS" --maple_dir "$MAPLE_DIR" "$@"
    ;;
  finalize)
    [ -s "$LABELS" ] || { echo "no $LABELS: run fetch first" >&2; exit 1; }
    cd "$REPO" && "$PYTHON" pmc/finalize_labels.py --texts "$TEXTS" --labels "$LABELS" --annotator claude --out "$D" "$@"
    ;;
  push)
    for f in $PUSH; do [ -s "$D/$f" ] || { echo "no $D/$f: run finalize first" >&2; exit 1; }; done
    echo "pushing to $NANO5:$NANO5_WORK/PE-pmc/MAPLE/pmc: $PUSH"
    (cd "$D" && tar czf - $PUSH) | ssh "$NANO5" "mkdir -p $NANO5_WORK/PE-pmc/MAPLE/pmc && tar xzf - -C $NANO5_WORK/PE-pmc/MAPLE/pmc"
    echo "done. Next, on the Nano5 login node: pmc/README.md (export PE_DATASET=pmc NANO5_DATA=...; sbatch pmc/nano5_aim.sbatch)"
    ;;
  *) usage ;;
esac
