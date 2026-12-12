# Full Claude relabel on Nano5: source this in bash on the login node, once per shell (also after every new login):
#   source annotator_check/nano5_claude_env.sh biorxiv            # or: openreview
#   source annotator_check/nano5_claude_env.sh biorxiv middle     # later: the rounds between first and last
# It loads conda (module miniconda3 + the pe-metadata env), sets the dataset variables (PE_DATASET, PE_DATA, OUT, A),
# asks for the API key once (typed, kept only in this shell's environment) and defines:
#   rl_export [args]    claude_full.py export of this dataset (--rounds = the tag; pilot labels skipped if present)
#   rl <cmd> [args]     annotate_claude.py <cmd> on this dataset's files: count, submit, status, fetch
#   rl_analyze [args]   claude_full.py analyze with every claude_*.csv of OUT (+ the pilot labels if present)
# PE_ROOT (default /work/$USER) is only for tests.
if [ -z "${BASH_VERSION:-}" ]; then echo "use bash: bash, then source this file"; return 1 2>/dev/null || exit 1; fi
if [ "${BASH_SOURCE[0]}" = "$0" ]; then echo "source it: source annotator_check/nano5_claude_env.sh biorxiv|openreview"; exit 1; fi
RL_DATASET=${1:-}
RL_TAG=${2:-first_last}
_root=${PE_ROOT:-/work/$USER}
case "$RL_DATASET" in
  biorxiv)    unset PE_DATASET; export PE_DATA=$_root/PE-metadata ;;
  openreview) export PE_DATASET=openreview; export PE_DATA=$_root/PE-openreview ;;
  *) echo "usage: source annotator_check/nano5_claude_env.sh biorxiv|openreview [first_last|middle|last|all]"; return 1 ;;
esac
case "$RL_TAG" in first_last|middle|last|all) ;; *) echo "rounds tag must be first_last, middle, last or all"; return 1 ;; esac
RL_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

module load miniconda3/24.11.1 || return 1                   # Nano5's conda comes from the module system
eval "$(conda shell.bash hook)"
conda activate "$_root/envs/pe-metadata" || { echo "no env $_root/envs/pe-metadata: ls $_root/envs/"; return 1; }
export PIP_CACHE_DIR=$_root/.cache/pip                        # keep pip's cache off /home

OUT=$PE_DATA/claude_full
PILOT=$PE_DATA/annotator_pilot/eps4.0/sample_claude.csv
RL_SKIP=(); RL_PILOT=()
if [ -f "$PILOT" ]; then RL_SKIP=(--skip_labelled "$PILOT"); RL_PILOT=("$PILOT"); fi
A=(--csv "$OUT/texts_$RL_TAG.csv" --out "$OUT/claude_$RL_TAG.csv")
if [ "$RL_DATASET" = biorxiv ]; then A+=(--maple_dir "$PE_DATA/MAPLE"); fi
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  read -rsp "ANTHROPIC_API_KEY (typed, not shown): " ANTHROPIC_API_KEY; echo; export ANTHROPIC_API_KEY
fi

rl_export()  { python "$RL_REPO/annotator_check/claude_full.py" export --data "$PE_DATA" --out "$OUT" --rounds "$RL_TAG" "${RL_SKIP[@]}" "$@"; }
rl()         { local c=$1; shift; python "$RL_REPO/annotate_claude.py" "$c" "${A[@]}" "$@"; }
rl_analyze() { python "$RL_REPO/annotator_check/claude_full.py" analyze --data "$PE_DATA" --out "$OUT" --labels "$OUT"/claude_*.csv "${RL_PILOT[@]}" "$@"; }

echo "dataset $RL_DATASET (PE_DATASET=${PE_DATASET:-unset}), PE_DATA=$PE_DATA, OUT=$OUT, rounds '$RL_TAG'"
echo "pilot labels: ${RL_PILOT[*]:-none found (all texts will be sent)}"
echo "commands: rl_export | rl count | rl submit [--loop 30] | rl status | rl fetch | rl submit --retry_errors | rl_analyze"
