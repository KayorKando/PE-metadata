#!/usr/bin/env bash
# Nano5 LOGIN node (bash, find and tar only: no Python there), from the repo root:
#   DRY=1 bash lab/nano5_bundle.sh      list what would be packed, with sizes
#   bash lab/nano5_bundle.sh            -> /work/$USER/lab_bundle.tgz
# Packs what bonus tasks A (OpenReview TRTS) and B (bioRxiv TSTR per attribute) read, so they can run on the lab box.
# Paths in the archive are relative to /work/$USER (PE-metadata/..., PE-openreview/...); on the lab box it is unpacked
# into /data/$USER/n5 (lab/run.sh reads the data from there). Only files the tasks read:
#   run dirs: round_*.csv, metrics.jsonl, DONE, config.json, prior.csv, prior_metrics.json (no pools, caches, models)
#   bioRxiv:  quota_sweep/eps<e>/{maple,maple-ft}, quota_sweep/test_ref_qwen.csv, MAPLE/biorxiv's train / valid / test
#             / AIM eps<e> CSVs and utility_eval/extract_metadata.py (the Claude schema prompt), claude_full/claude_*.csv,
#             annotator_pilot/eps4.0/sample_claude.csv, claude_bonus/
#   OpenReview: DATASET, MAPLE/openreview's CSVs, quota_sweep/eps<e> and quota_sweep-mapleT/eps<e> ({maple,maple-ft}),
#             augpe/eps<e>, augpe-ft/eps<e>
# Settings: EPS ("4.0"), OUT (/work/$USER/lab_bundle.tgz), WORK (/work/$USER).
# Login-node rule: tar + gzip of a few hundred MB takes well under a minute of CPU (limit: 15 CPU minutes).
set -eo pipefail
WORK=${WORK:-/work/$USER}
EPS=${EPS:-4.0}
OUT=${OUT:-$WORK/lab_bundle.tgz}
cd "$WORK"
list=$(mktemp); trap 'rm -f "$list"' EXIT
missing=()
add() { if [ -e "$1" ]; then echo "$1" >> "$list"; else missing+=("$1"); fi; }
runs() {                                   # run files under one or more dirs (relative to $WORK)
  local d
  for d in "$@"; do
    if [ -d "$d" ]; then
      find "$d" -type f \( -name 'round_*.csv' -o -name metrics.jsonl -o -name DONE -o -name config.json \
        -o -name prior.csv -o -name prior_metrics.json \) >> "$list"
    else missing+=("$d/"); fi
  done
}
B=PE-metadata
for e in $EPS; do runs "$B/quota_sweep/eps$e/maple" "$B/quota_sweep/eps$e/maple-ft"; done
add "$B/quota_sweep/test_ref_qwen.csv"
for f in biorxiv_train_metadata.csv biorxiv_valid_metadata.csv biorxiv_test_metadata.csv utility_eval/extract_metadata.py; do
  add "$B/MAPLE/biorxiv/$f"
done
for e in $EPS; do [ "$e" = inf ] || add "$B/MAPLE/biorxiv/biorxiv_train_metadata_aim_eps${e}_(1,9).csv"; done
ls "$B"/claude_full/claude_*.csv >> "$list" 2>/dev/null || missing+=("$B/claude_full/claude_*.csv")
add "$B/annotator_pilot/eps4.0/sample_claude.csv"
[ -d "$B/claude_bonus" ] && find "$B/claude_bonus" -type f >> "$list"
A=PE-openreview
add "$A/DATASET"
for f in train_dataset_with_metadata_v4.csv val_dataset_with_metadata_v4.csv test_dataset_with_metadata_v4.csv; do
  add "$A/MAPLE/openreview/$f"
done
for e in $EPS; do
  runs "$A/quota_sweep/eps$e/maple" "$A/quota_sweep/eps$e/maple-ft" "$A/augpe/eps$e" "$A/augpe-ft/eps$e"
  if [ -d "$A/quota_sweep-mapleT/eps$e" ]; then runs "$A/quota_sweep-mapleT/eps$e/maple" "$A/quota_sweep-mapleT/eps$e/maple-ft"
  else missing+=("$A/quota_sweep-mapleT/eps$e/ (orT not run yet: A reads it later)"); fi
done
sort -u -o "$list" "$list"
n=$(wc -l < "$list" | tr -d ' ')
echo "$n files from $WORK:"
for top in "$B/quota_sweep" "$B/MAPLE" "$B/claude_full" "$B/annotator_pilot" "$B/claude_bonus" \
           "$A/quota_sweep/" "$A/quota_sweep-mapleT" "$A/augpe/" "$A/augpe-ft" "$A/MAPLE" "$A/DATASET"; do
  sel=$(grep -F "$top" "$list" || true)
  [ -n "$sel" ] || continue
  size=$(echo "$sel" | tr '\n' '\0' | du -ch --files0-from=- 2>/dev/null | tail -n 1 | cut -f1)
  printf '  %-32s %5s files  %s\n' "$top" "$(echo "$sel" | wc -l | tr -d ' ')" "$size"
done
echo "  total: $(tr '\n' '\0' < "$list" | du -ch --files0-from=- | tail -n 1 | cut -f1)"
echo "  run dirs with DONE: $(grep -c '/DONE$' "$list" || true)"
for m in "${missing[@]}"; do echo "  not found: $m"; done
[ -z "${DRY:-}" ] || exit 0
tar czf "$OUT.part" -T "$list"
mv "$OUT.part" "$OUT"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1)). Next, on the Mac:"
echo "  mkdir -p ~/Desktop/PE-metadata/transfer && scp $USER@nano5.nchc.org.tw:$OUT ~/Desktop/PE-metadata/transfer/"
