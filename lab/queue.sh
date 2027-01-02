#!/usr/bin/env bash
# Run lab/run.sh jobs one after another, so the GPUs go straight from one job to the next with nobody logged in. The
# queue itself runs in a tmux session (q-<queue name>); each job gets its own session as with lab/run.sh.
# From the repo root on the lab box:
#   bash lab/queue.sh <queue file>           start (tmux session q-<file name without .txt>)
#   bash lab/queue.sh <queue file> --status  which line runs, how many are done
# Queue file: one job per line, the arguments of lab/run.sh (<job script> <GPUS> [VAR=value ...]); blank lines and
# '#' comments are skipped. Two more line types:
#   wait_for <file> <max minutes>   wait until <file> exists (e.g. Claude labels copied over later), at most that long
#   sleep <minutes>
#   wait_gpu_free <ids> <max minutes>  wait until no process (anyone's) runs on those GPUs (comma list, nvidia-smi ids),
#                                   at most that long; after that the queue goes on (give a large max to really wait)
# $PE_WORK and $LAB_DATA in a line are replaced by their values. A job runs after the previous line ended, whatever its
# exit code (the queue log notes failures). The file is read again before every line, so lines can be appended while
# the queue runs; when no line is left, the queue waits QUEUE_IDLE minutes (default 0) for new lines, then ends.
# Several queues can run side by side (e.g. one per GPU group); give them jobs that do not overlap.
# Log: $PE_WORK/logs/queue-<name>.log; progress: $PE_WORK/logs/queue-<name>.pos (lines done).
set -eo pipefail
[ -f lab/queue.sh ] || { echo "run from the repo root" >&2; exit 1; }
Q=${1:?usage: bash lab/queue.sh <queue file> [--status]}
[ -f "$Q" ] || { echo "no queue file $Q" >&2; exit 1; }
Q=$(cd "$(dirname "$Q")" && pwd)/$(basename "$Q")
PE_WORK=${PE_WORK:-/data/$USER}
LAB_DATA=${LAB_DATA:-$PE_WORK/n5}
name=$(basename "$Q"); name=${name%.txt}
logs=$PE_WORK/logs; mkdir -p "$logs"
log=$logs/queue-$name.log; pos=$logs/queue-$name.pos
sess=q-$name

lines() { grep -v '^[[:space:]]*\(#\|$\)' "$Q" || true; }            # the job lines, in order

case ${2:-} in
  --status)
    done_n=$(cat "$pos" 2>/dev/null || echo 0); total=$(lines | wc -l | tr -d ' ')
    if tmux has-session -t "=$sess" 2>/dev/null; then st=running; else st="not running"; fi
    echo "queue $name ($st): $done_n of $total lines done"
    tail -n 3 "$log" 2>/dev/null | sed 's/^/  /'
    exit 0 ;;
  --inside) ;;
  "")
    command -v tmux >/dev/null || { echo "tmux not found on this machine" >&2; exit 1; }
    if tmux has-session -t "=$sess" 2>/dev/null; then echo "queue $name already runs (tmux attach -t $sess)" >&2; exit 1; fi
    [ -f "$pos" ] && echo "resuming queue $name after line $(cat "$pos") (delete $pos to start over)"
    tmux new-session -d -s "$sess" -x 200 -y 50 \
      "PE_WORK=$(printf %q "$PE_WORK") LAB_DATA=$(printf %q "$LAB_DATA") QUEUE_IDLE=${QUEUE_IDLE:-0} QUEUE_POLL=${QUEUE_POLL:-60} bash lab/queue.sh $(printf %q "$Q") --inside"
    echo "queue $name started: tmux session $sess, log $log, $(lines | wc -l | tr -d ' ') lines"
    exit 0 ;;
  *) echo "unknown option $2" >&2; exit 2 ;;
esac

say() { echo "[$(date '+%F %T')] $*" | tee -a "$log"; }
busy_gpus() {                          # the ids of $1 (comma list) that some process uses, with user and pid
  local uuids apps id u p
  uuids=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  for id in ${1//,/ }; do
    u=$(echo "$uuids" | awk -F, -v i="$id" '$1 == i {print $2}')
    [ -n "$u" ] || continue
    for p in $(echo "$apps" | awk -F, -v u="$u" '$1 == u {print $2}'); do
      echo -n "GPU $id: $(ps -o user= -p "$p" 2>/dev/null | tr -d ' ') pid $p; "
    done
  done
}
POLL=${QUEUE_POLL:-60}                 # seconds between checks of wait_for / wait_gpu_free
say "queue $name start ($Q)"
idle=0
while :; do
  n=$(cat "$pos" 2>/dev/null || echo 0)
  line=$(lines | sed -n "$((n + 1))p")
  if [ -z "$line" ]; then
    if [ "$idle" -lt "${QUEUE_IDLE:-0}" ]; then sleep 60; idle=$((idle + 1)); continue; fi
    say "queue $name: no lines left, end"; break
  fi
  idle=0
  line=${line//\$PE_WORK/$PE_WORK}; line=${line//\$LAB_DATA/$LAB_DATA}
  read -ra w <<< "$line"
  case ${w[0]} in
    wait_for)
      f=${w[1]}; max=${w[2]:-60}; t=0
      say "line $((n + 1)): wait for $f (at most $max min)"
      while [ ! -e "$f" ] && [ $((t * POLL)) -lt $((max * 60)) ]; do sleep "$POLL"; t=$((t + 1)); done
      if [ -e "$f" ]; then say "  $f is there"; else say "  gave up waiting for $f after $max min"; fi ;;
    sleep)
      say "line $((n + 1)): sleep ${w[1]} min"; sleep $(( ${w[1]} * 60 )) ;;
    wait_gpu_free)
      ids=${w[1]}; max=${w[2]:-60}; t=0
      say "line $((n + 1)): wait until GPUs $ids are free (at most $max min)"
      while [ -n "$(busy_gpus "$ids")" ] && [ $((t * POLL)) -lt $((max * 60)) ]; do sleep "$POLL"; t=$((t + 1)); done
      b=$(busy_gpus "$ids")
      if [ -z "$b" ]; then say "  GPUs $ids are free"; else say "  gave up after $max min: still busy: $b"; fi ;;
    *)
      say "line $((n + 1)): $line"
      set +e
      WAIT=1 LAB_RUN_QUIET=1 PE_WORK=$PE_WORK LAB_DATA=$LAB_DATA bash lab/run.sh "${w[@]}" >> "$log" 2>&1
      rc=$?
      set -e
      if [ "$rc" -eq 0 ]; then say "  done"; else say "  FAILED (exit $rc): see its .out in $logs"; fi ;;
  esac
  echo $((n + 1)) > "$pos"
done
