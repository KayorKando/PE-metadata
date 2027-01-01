#!/usr/bin/env bash
# What runs on the lab box and how far it got. From the repo root on the lab box:   bash lab/status.sh [N]
# Lists the jobs of $PE_WORK/logs/lab-jobs.tsv (running / ended, with the last N lines of each log, default 3), the
# GPUs, the finished trainings of bonus tasks A (trts/) and B (tstr/), and the free space on /data. ALL=1: every log.
PE_WORK=${PE_WORK:-/data/$USER}
LAB_DATA=${LAB_DATA:-$PE_WORK/n5}
N=${1:-3}
logs=$PE_WORK/logs
echo "== $(date '+%F %T') on $(hostname)"
if [ -s "$logs/lab-jobs.tsv" ]; then
  total=$(wc -l < "$logs/lab-jobs.tsv"); i=0
  while IFS=$'\t' read -r tag pid script gpus vars; do
    i=$((i + 1))
    name=$(basename "$script"); name=${name%.*}; name=${name#nano5_}
    s=$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ -n "$s" ] && [ "${s#Z}" = "$s" ]; then st="RUNNING"; else st="ended  "; fi      # a zombie has ended
    echo "-- $st $tag pid $pid  $script  GPUs $gpus  $vars"
    if [ "$st" = "RUNNING" ] || [ -n "${ALL:-}" ] || [ "$i" -gt $((total - 4)) ]; then     # running + last 4
      tail -n "$N" "$logs/$name-$tag.out" 2>/dev/null | sed 's/^/     /'
    fi
  done < "$logs/lab-jobs.tsv"
else
  echo "no jobs started with lab/run.sh yet ($logs/lab-jobs.tsv)"
fi
echo "== GPUs"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null \
  || echo "nvidia-smi not available"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/   app /'
echo "== finished trainings (result.json)"
for d in "$LAB_DATA/PE-openreview/trts" "$LAB_DATA/PE-metadata/tstr"; do
  [ -d "$d" ] || continue
  n=$(find "$d" -name result.json 2>/dev/null | wc -l | tr -d ' ')
  todo=$(ls -t "$logs"/$( [ "${d##*/}" = trts ] && echo trts || echo tstr )-lab*-todo.txt 2>/dev/null | head -n 1)
  echo "   $d: $n done${todo:+; latest to-do list: $(head -n 1 "$todo")}"
done
echo "== disk"
df -h "$PE_WORK" 2>/dev/null | tail -n 1
