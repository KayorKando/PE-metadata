#!/bin/bash
#SBATCH --job-name=claude-full
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/work/%u/logs/%x-%j.out
# Full Claude relabel, the two steps that need no internet (export, analyze), on a compute node.
# Never run them on the login node: Nano5 kills login-node work over 15 CPU minutes without warning, and repeated
# kills can suspend the account (2026-12-12). The API steps (count / submit / status / fetch) run on the Mac:
# annotator_check/mac_claude_full.sh. Nano5's queues refuse CPU-only jobs, so this job holds one GPU it does not use.
# From the repo root on the login node (sbatch passes the environment and the arguments after the script name):
#   sbatch annotator_check/nano5_claude_full.sbatch export                     # bioRxiv, rounds first_last
#   PE_DATASET=openreview sbatch annotator_check/nano5_claude_full.sbatch export        # pmc likewise (pmc/README.md)
#   TAG=middle sbatch annotator_check/nano5_claude_full.sbatch export --eps 4.0 --families maple maple-ft 'augpe*'
#   sbatch annotator_check/nano5_claude_full.sbatch analyze                    # every claude_*.csv of the dataset
# TAG (first_last | middle | last | all, default first_last) is the export's --rounds; analyze reads all tags.
# Progress: the log /work/$USER/logs/claude-full-<jobid>.out (read it; do not loop squeue). TIMEOUT: --time=02:00:00.
set -eo pipefail
CMD=${1:-}
shift || true
TAG=${TAG:-first_last}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
source quota_sweep/nano5_lib.sh
case "$CMD" in export|analyze) ;; *) echo "usage: sbatch annotator_check/nano5_claude_full.sbatch export|analyze [args]" >&2; exit 2 ;; esac
case "$TAG" in first_last|middle|last|all) ;; *) echo "TAG must be first_last, middle, last or all (got '$TAG')" >&2; exit 2 ;; esac
export PE_DATASET=${PE_DATASET:-biorxiv}
export PE_DATA=$(nano5_data) PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
OUT=$PE_DATA/claude_full
# Claude labels made before this relabel: the pilot's sample; PMC: the ground-truth test labels (pmc/mac_pmc_gt.sh)
PRE=()
for f in "$PE_DATA/annotator_pilot/eps4.0/sample_claude.csv" "$PE_DATA/MAPLE/pmc/pmc_test_labels_claude.csv"; do
  [ -f "$f" ] && PRE+=("$f")
done
# EXTRA_LABELS: more Claude label files (space-separated, globs allowed), e.g. another root's claude_*.csv, so a root
# of another generator (generator/README.md) reuses the test-set labels instead of relabelling the test texts
for f in $EXTRA_LABELS; do
  [ -f "$f" ] || { echo "EXTRA_LABELS: no file $f" >&2; exit 1; }
  PRE+=("$f")
done
stamp() { echo "[$(date '+%F %T')] $*"; }
stamp "job ${SLURM_JOB_ID:-?} on $(hostname): $CMD $PE_DATASET (data $PE_DATA, out $OUT, tag $TAG) $*"
module load "${CONDA_MODULE:-miniconda3/24.11.1}"   # Nano4: CONDA_MODULE if its name differs
eval "$(conda shell.bash hook)"
conda activate "/work/$USER/envs/${ENV_NAME:-pe-metadata}"
mkdir -p "$OUT"
if [ "$CMD" = export ]; then
  skip=(); [ ${#PRE[@]} -eq 0 ] || skip=(--skip_labelled "${PRE[@]}")
  python annotator_check/claude_full.py export --data "$PE_DATA" --out "$OUT" --rounds "$TAG" "${skip[@]}" "$@"
  stamp "done: $OUT/texts_$TAG.csv. Next, on the Mac: TAG=$TAG bash annotator_check/mac_claude_full.sh $PE_DATASET pull"
else
  shopt -s nullglob
  labels=("$OUT"/claude_*.csv)
  [ ${#labels[@]} -gt 0 ] || { echo "no $OUT/claude_*.csv: push the labels from the Mac first (mac_claude_full.sh ... push)" >&2; exit 1; }
  python annotator_check/claude_full.py analyze --data "$PE_DATA" --out "$OUT" --labels "${labels[@]}" "${PRE[@]}" "$@"
  stamp "done: $OUT/analysis/REPORT.md"
fi
