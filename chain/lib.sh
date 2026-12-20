# Shared by chain/nano5.sh and chain/nano4.sh (sourced, not run). Bash only: safe on a login node.
# A chain = every job of a plan submitted at once, each waiting for the jobs it needs (Slurm --dependency):
#   afterok   start only if those jobs ended OK  (PE runs after their prep; a failed prep stops its branch)
#   afterany  start when those jobs ended, however (scorers: they are resumable and score what finished)
# If a job fails, the jobs that need it with afterok stay PENDING with reason DependencyNeverSatisfied: cancel them
# (scancel <id>); the afterany jobs behind them then start. Nothing runs twice: every job script skips finished work.
# DRY=1: print every sbatch call with made-up job ids, submit nothing. FORCE=1: submit even if jobs of the same names
# are already queued. The plan goes to $CHAIN_LOG/chain-<name>-<time>.tsv (job id, name, dependency).
CHAIN_LOG=${CHAIN_LOG:-/work/$USER/logs}
mkdir -p "$CHAIN_LOG"
MANIFEST=$CHAIN_LOG/chain-${CHAIN_NAME:-x}-$(date +%Y%m%d-%H%M%S)${DRY:+-dry}.tsv
: > "$MANIFEST"
if [ -n "$DRY" ]; then
  DRY_COUNTER=$(mktemp); echo 0 > "$DRY_COUNTER"; export DRY_COUNTER
  sbatch() {                                  # stands in for sbatch, also inside the repo's submit scripts
    local n; n=$(( $(cat "$DRY_COUNTER") + 1 )); echo "$n" > "$DRY_COUNTER"
    echo "    [dry] sbatch $*" >&2
    case " $* " in *" --parsable "*) echo $((900000 + n)) ;; *) echo "Submitted batch job $((900000 + n))" ;; esac
  }
  export -f sbatch
  echo "DRY RUN: nothing is submitted; job ids 9000xx are made up"
fi

# a stop half-way (a submit script refused): say what is already in the queue and how to take it out
trap 'rc=$?; if [ $rc -ne 0 ] && [ -z "$DRY" ] && [ -s "$MANIFEST" ]; then
  echo "STOPPED after submitting $(grep -c . "$MANIFEST") job(s), listed in $MANIFEST"
  echo "take them out: scancel \$(cut -f1 $MANIFEST)   then fix and rerun"; fi' EXIT

# queued <regex> -> ids (colon list) of your queued / running jobs whose names match, except those that can never
# start (pending with reason DependencyNeverSatisfied: a job they wait for failed)
queued() {                                    # read-only: also in a dry run
  squeue -u "$USER" -h -o "%i %200j %r" 2>/dev/null | \
    RE="$1" awk '$2 ~ ENVIRON["RE"] && $3 !~ /DependencyNeverSatisfied/ {print $1}' | paste -sd: - || true
}
# dead <regex>: stop if jobs of these names wait for a failed job: they never start, and new jobs must not wait for them
dead() {
  local d
  d=$(squeue -u "$USER" -h -o "%i %200j %r" 2>/dev/null | \
      RE="$1" awk '$2 ~ ENVIRON["RE"] && $3 ~ /DependencyNeverSatisfied/ {print $1}' | paste -sd' ' - || true)
  [ -z "$d" ] && return 0
  echo "jobs that will never start (a job they wait for failed): $d"
  echo "take them out first:  scancel $d"
  [ -n "$DRY" ] || exit 1
}
# guard <regex>: stop if jobs this chain would submit are already queued (no double submission)
guard() {
  local q; q=$(queued "$1")
  if [ -n "$q" ] && [ -n "$DRY" ]; then echo "note: jobs of this chain are already queued ($q); a real run would stop here"
  elif [ -n "$q" ] && [ -z "$FORCE" ]; then
    echo "jobs of this chain are already queued ($q):"; squeue -u "$USER" -o "%.10i %.30j %.9T %R" 2>/dev/null | head -n 30
    echo "cancel them or rerun with FORCE=1"; exit 1
  fi
}
# ids <list...> -> the job ids in the arguments, colon-joined (empty and non-numeric parts dropped)
ids() { printf '%s\n' "$@" | tr ':' '\n' | grep -E '^[0-9]+$' | paste -sd: - || true; }
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$MANIFEST"; printf '  %-8s %-32s %s\n' "$1" "$2" "${3:+after $3}"; }

# sub <name> <afterok|afterany> <ids> [VAR=value ...] -- <sbatch args>    -> JOB = the new job id
sub() {
  local name=$1 kind=$2 dep; shift 2
  dep=$(ids "$1"); shift
  local vars=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do vars+=("$1"); shift; done; shift
  JOB=$( [ ${#vars[@]} -eq 0 ] || export "${vars[@]}"
         sbatch --parsable --job-name="$name" ${dep:+--dependency=$kind:$dep} "$@" ) || { echo "sbatch failed: $name"; exit 1; }
  JOB=${JOB%%;*}
  record "$JOB" "$name" "${dep:+$kind:$dep}"
}
# wrap <ids> [VAR=value ...] -- <submit script>: one of the repo's submit scripts (nano5_pe_submit.sh,
# nano5_augpe_submit.sh) with AFTER=<ids> (afterok); -> JOBS = the ids it submitted, colon-joined (empty: all done)
wrap() {
  local after; after=$(ids "$1"); shift
  local vars=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do vars+=("$1"); shift; done; shift
  local out
  out=$( export AFTER="$after"; [ ${#vars[@]} -eq 0 ] || export "${vars[@]}"; bash "$@" 2>&1 ) || {
    echo "$out" | sed 's/^/    /'; echo "submit script failed: $*"; exit 1; }
  JOBS=""
  local name="?" l id
  while IFS= read -r l; do
    case $l in
      "job "*) name=${l#job }; name=${name%%[ :(]*}
               [ -z "$WRAP_PREFIX" ] || [[ $name == "$WRAP_PREFIX"* ]] || name=$WRAP_PREFIX$name ;;
      "Submitted batch job "*) id=${l##* }; record "$id" "$name" "${after:+afterok:$after}"; JOBS=${JOBS:+$JOBS:}$id ;;
      "nothing to submit"*|"  done already"*) echo "    $l" ;;
      *"[dry] sbatch"*) echo "$l" >&2 ;;
    esac
  done <<< "$out"
}
finish() {
  local n; n=$(grep -c . "$MANIFEST" || true)
  echo
  echo "$n job(s) in this chain -> $MANIFEST"
  [ -n "$DRY" ] && { rm -f "$DRY_COUNTER"; return 0; }
  echo "watch:      squeue -u \$USER -o \"%.10i %.30j %.9T %.10M %R\"      (R: Dependency = waiting for its jobs)"
  echo "a failure:  its afterok jobs show DependencyNeverSatisfied -> scancel them; then fix and rerun this chain"
  echo "cancel all: scancel \$(cut -f1 $MANIFEST)"
}
