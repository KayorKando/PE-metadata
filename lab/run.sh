#!/usr/bin/env bash
# Run one of this repo's Slurm job scripts on the lab GPU box (3x RTX Pro 6000, no Slurm), detached from the ssh session.
# From the repo root on the lab box:
#   bash lab/run.sh <job script> <GPUS> [VAR=value ...]
#   bash lab/run.sh downstream/nano5_trts.sbatch 0,0 MODE=run          # A: 2 shards (2 judges) on GPU 0
#   bash lab/run.sh downstream/nano5_tstr.sbatch 1,1,2,2 MODE=run      # B: 4 shards, 2 on GPU 1, 2 on GPU 2
#   WAIT=1 bash lab/run.sh downstream/nano5_tstr.sbatch 0 MODE=precheck   # short job: in the foreground
# GPUS: comma list, one shard per entry; an id may repeat (several small trainings share one 96 GB card). "-" = no GPU.
# What it sets for the job (a VAR=value argument overrides any of them):
#   PE_SITE=lab                 the job scripts skip module/conda and put $PE_WORK/envs/<env>/bin first on PATH
#   PE_WORK=/data/$USER         envs/, hf_cache/, models/, tiktoken_cache/, logs/ (the Nano5 /work/$USER layout)
#   NANO5_DATA                  the data root: $LAB_DATA/PE-metadata (bioRxiv) or $LAB_DATA/PE-<dataset>, where
#                               LAB_DATA=$PE_WORK/n5 holds the copy of Nano5's /work/$USER (lab/nano5_bundle.sh). Kept
#                               apart from the October lab runs in $PE_WORK/PE-metadata, so no old run is picked up.
#   PE_DATASET                  from the script's own default (PE_DATASET=${PE_DATASET:-...}) unless given
#   CUDA_VISIBLE_DEVICES=GPUS   SLURM_JOB_ID=lab<MMDD-HHMMSS> (log names)   SLURM_CPUS_PER_TASK (nproc / jobs running + 1)
# Output: $PE_WORK/logs/<name>-<tag>.out; one line per job in $PE_WORK/logs/lab-jobs.tsv (tag, pid, script, GPUS, vars).
# Stop a job: kill -- -<pid> (the job runs in its own process group; lab/status.sh lists the pids).
set -eo pipefail
usage() { sed -n '2,19p' "$0" >&2; exit 2; }
[ $# -ge 2 ] || usage
SCRIPT=$1; GPUS=$2; shift 2
[ -f "$SCRIPT" ] || { echo "no job script $SCRIPT (run from the repo root)" >&2; exit 1; }
[ -f lab/run.sh ] || { echo "run from the repo root" >&2; exit 1; }
[[ "$GPUS" =~ ^(-|[0-9]+(,[0-9]+)*)$ ]] || { echo "GPUS: comma list of GPU ids, e.g. 0 or 1,1,2 (got '$GPUS')" >&2; exit 2; }
for kv in "$@"; do [[ "$kv" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || { echo "not VAR=value: '$kv'" >&2; exit 2; }; done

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
logs=$PE_WORK/logs; mkdir -p "$logs"
out=$logs/$name-$tag.out
running=$( { ps -eo args 2>/dev/null || true; } | grep -c "^bash .*\.sbatch" || true)
cpus=$(( $(nproc) / (running + 1) )); [ "$cpus" -ge 4 ] || cpus=4
cuda=$GPUS; [ "$GPUS" = - ] && cuda=""

vars=(PE_SITE=lab "PE_WORK=$PE_WORK" "NANO5_DATA=$data" "PE_DATASET=$ds" "CUDA_VISIBLE_DEVICES=$cuda"
      "SLURM_JOB_ID=$tag" "SLURM_CPUS_PER_TASK=$cpus" "SLURM_SUBMIT_DIR=$PWD" "$@")
echo "$name [$tag]: $SCRIPT on GPUs '$GPUS', data $data, $cpus CPUs -> $out"
if [ -n "${WAIT:-}" ]; then
  env "${vars[@]}" bash "$SCRIPT" 2>&1 | tee "$out"
  exit "${PIPESTATUS[0]}"
fi
setsid nohup env "${vars[@]}" bash "$SCRIPT" > "$out" 2>&1 < /dev/null &
pid=$!
printf '%s\t%s\t%s\t%s\t%s\n' "$tag" "$pid" "$SCRIPT" "$GPUS" "$*" >> "$logs/lab-jobs.tsv"
echo "pid $pid   follow: tail -f $out   stop: kill -- -$pid"
