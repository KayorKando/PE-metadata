#!/usr/bin/env bash
# Run one of this repo's Slurm job scripts on the lab GPU box (3x RTX Pro 6000, no Slurm), in its own tmux session, so it
# survives the ssh session and can be watched live. From the repo root on the lab box:
#   bash lab/run.sh <job script> <GPUS> [VAR=value ...]
#   bash lab/run.sh downstream/nano5_trts.sbatch 0,0 MODE=run          # A: 2 shards (2 judges) on GPU 0
#   bash lab/run.sh downstream/nano5_tstr.sbatch 1,1,2,2 MODE=run      # B: 4 shards, 2 on GPU 1, 2 on GPU 2
#   WAIT=1 bash lab/run.sh downstream/nano5_tstr.sbatch 0 MODE=precheck   # short job: wait for it, then print its log
# GPUS: comma list, one shard per entry; an id may repeat (several small trainings share one 96 GB card). "-" = no GPU.
# tmux: session <name>-<tag> (e.g. tstr-lab0101-201502). Watch: tmux attach -t <session> (leave: Ctrl-b d). The window
# stays open after the job ends (exit code on its last line); close it with tmux kill-session -t <session>, which also
# stops a job that is still running. lab/status.sh lists the sessions.
# What it sets for the job (a VAR=value argument overrides any of them):
#   PE_SITE=lab                 the job scripts skip module/conda and put $PE_WORK/envs/<env>/bin first on PATH
#   PE_WORK=/data/$USER         envs/, hf_cache/, models/, tiktoken_cache/, logs/ (the Nano5 /work/$USER layout)
#   NANO5_DATA                  the data root: $LAB_DATA/PE-metadata (bioRxiv) or $LAB_DATA/PE-<dataset>, where
#                               LAB_DATA=$PE_WORK/n5 holds the copy of Nano5's /work/$USER (lab/nano5_bundle.sh). Kept
#                               apart from the October lab runs in $PE_WORK/PE-metadata, so no old run is picked up.
#   PE_DATASET                  from the script's own default (PE_DATASET=${PE_DATASET:-...}) unless given
#   CUDA_VISIBLE_DEVICES=GPUS   SLURM_JOB_ID=lab<MMDD-HHMMSS> (log names)   SLURM_CPUS_PER_TASK (nproc / jobs running + 1)
# Files in $PE_WORK/logs: <name>-<tag>.out (the job's output), .sh (the exact command), .rc (exit code, once it ended);
# one line per job in lab-jobs.tsv (tag, tmux session, script, GPUS, vars).
set -eo pipefail
usage() { sed -n '2,24p' "$0" >&2; exit 2; }
[ $# -ge 2 ] || usage
SCRIPT=$1; GPUS=$2; shift 2
[ -f "$SCRIPT" ] || { echo "no job script $SCRIPT (run from the repo root)" >&2; exit 1; }
[ -f lab/run.sh ] || { echo "run from the repo root" >&2; exit 1; }
[[ "$GPUS" =~ ^(-|[0-9]+(,[0-9]+)*)$ ]] || { echo "GPUS: comma list of GPU ids, e.g. 0 or 1,1,2 (got '$GPUS')" >&2; exit 2; }
for kv in "$@"; do [[ "$kv" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || { echo "not VAR=value: '$kv'" >&2; exit 2; }; done
command -v tmux >/dev/null || { echo "tmux not found on this machine" >&2; exit 1; }

PE_WORK=${PE_WORK:-/data/$USER}
LAB_DATA=${LAB_DATA:-$PE_WORK/n5}
for kv in "$@"; do case $kv in PE_WORK=*) PE_WORK=${kv#*=} ;; LAB_DATA=*) LAB_DATA=${kv#*=} ;; esac; done
ds=${PE_DATASET:-}
for kv in "$@"; do case $kv in PE_DATASET=*) ds=${kv#*=} ;; esac; done
if [ -z "$ds" ]; then
  ds=$(sed -n 's/.*PE_DATASET=\${PE_DATASET:-\([a-z]*\)}.*/\1/p' "$SCRIPT" | head -n 1)
  ds=${ds:-biorxiv}
fi
if [ "$ds" = biorxiv ]; then data=$LAB_DATA/PE-metadata; else data=$LAB_DATA/PE-$ds; fi

name=$(basename "$SCRIPT"); name=${name%.*}; name=${name#nano5_}
tag=lab$(date +%m%d-%H%M%S)
sess=$name-$tag
logs=$PE_WORK/logs; mkdir -p "$logs"
out=$logs/$name-$tag.out
running=$( { ps -eo args 2>/dev/null || true; } | grep -c "^bash .*\.sbatch" || true)
cpus=$(( $(nproc) / (running + 1) )); [ "$cpus" -ge 4 ] || cpus=4
cuda=$GPUS; [ "$GPUS" = - ] && cuda=""

vars=(PE_SITE=lab "PE_WORK=$PE_WORK" "NANO5_DATA=$data" "PE_DATASET=$ds" "CUDA_VISIBLE_DEVICES=$cuda"
      "SLURM_JOB_ID=$tag" "SLURM_CPUS_PER_TASK=$cpus" "SLURM_SUBMIT_DIR=$PWD" "$@")
cmd=$logs/$name-$tag.sh
{
  echo "#!/usr/bin/env bash"
  echo "# lab/run.sh $SCRIPT $GPUS $*   ($(date '+%F %T'))"
  printf 'cd %q\n' "$PWD"
  printf 'env'; printf ' %q' "${vars[@]}"; printf ' bash %q 2>&1 | tee %q\n' "$SCRIPT" "$out"
  echo 'rc=${PIPESTATUS[0]}'
  printf 'echo "$rc" > %q\n' "$logs/$name-$tag.rc"
  printf 'echo "[lab/run.sh] exit $rc at $(date "+%%F %%T"); close with: tmux kill-session -t %s" | tee -a %q\n' "$sess" "$out"
  echo '[ -n "$LAB_RUN_NO_SHELL" ] || exec bash      # keep the window open for a look'
} > "$cmd"
tmux new-session -d -s "$sess" -x 200 -y 50 "bash $(printf %q "$cmd")"
printf '%s\t%s\t%s\t%s\t%s\n' "$tag" "$sess" "$SCRIPT" "$GPUS" "$*" >> "$logs/lab-jobs.tsv"
echo "$name [$tag]: $SCRIPT on GPUs '$GPUS', data $data, $cpus CPUs"
echo "tmux session $sess   watch: tmux attach -t $sess   log: $out   stop: tmux kill-session -t $sess"
if [ -n "${WAIT:-}" ]; then
  while [ ! -f "$logs/$name-$tag.rc" ]; do sleep 2; done
  [ -n "${LAB_RUN_QUIET:-}" ] || cat "$out"
  exit "$(cat "$logs/$name-$tag.rc")"
fi
