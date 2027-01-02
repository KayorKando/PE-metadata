#!/usr/bin/env bash
# Stop this user's lab-box work at a set time (end of a booking), in a tmux session of its own:
#   bash lab/stop_at.sh "2027-01-02 19:55"          # local time of TZ_STOP (default Asia/Taipei)
#   bash lab/stop_at.sh --cancel                    # remove a pending stop
# At that time, in this order: the queues (tmux sessions q-*) end, so they start nothing new; the job sessions listed
# in $PE_WORK/logs/lab-jobs.tsv end; GPU processes still owned by $USER get SIGTERM, then SIGKILL after 30 s. Nothing
# of other users is touched. Every job resumes where it stopped (finished runs / trainings are kept), so the same
# queue files can be started again at the next booking (bash lab/queue.sh <file> resumes after the last done line).
# Log: $PE_WORK/logs/stop_at.log.
set -eo pipefail
PE_WORK=${PE_WORK:-/data/$USER}
logs=$PE_WORK/logs; mkdir -p "$logs"
sess=stop-at
case ${1:-} in
  --cancel) tmux kill-session -t "=$sess" 2>/dev/null && echo "pending stop cancelled" || echo "no pending stop"; exit 0 ;;
  --now) ;;
  "") sed -n '2,11p' "$0"; exit 2 ;;
  *)
    target=$(TZ=${TZ_STOP:-Asia/Taipei} date -d "$1" +%s) || { echo "cannot read the time '$1'" >&2; exit 2; }
    now=$(date +%s)
    [ "$target" -gt "$now" ] || { echo "'$1' is in the past" >&2; exit 2; }
    tmux kill-session -t "=$sess" 2>/dev/null || true
    tmux new-session -d -s "$sess" "sleep $((target - now)); PE_WORK=$(printf %q "$PE_WORK") bash $(printf %q "$(cd "$(dirname "$0")" && pwd)/stop_at.sh") --now"
    echo "stop set for $1 (${TZ_STOP:-Asia/Taipei}), in $(( (target - now) / 60 )) min: tmux session $sess; cancel: bash lab/stop_at.sh --cancel"
    exit 0 ;;
esac
say() { echo "[$(date '+%F %T')] $*" | tee -a "$logs/stop_at.log"; }
say "stop: ending queues, then jobs"
for s in $(tmux ls -F '#S' 2>/dev/null | grep '^q-' || true); do tmux kill-session -t "=$s" && say "  queue session $s ended"; done
if [ -s "$logs/lab-jobs.tsv" ]; then
  cut -f2 "$logs/lab-jobs.tsv" | while read -r s; do
    tmux has-session -t "=$s" 2>/dev/null && tmux kill-session -t "=$s" && say "  job session $s ended"
  done
fi
sleep 5
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | while read -r p; do
  [ -n "$p" ] && [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$USER" ] && echo "$p"; done)
if [ -n "$pids" ]; then
  say "  SIGTERM to GPU processes of $USER: $(echo $pids)"; kill -TERM $pids 2>/dev/null || true
  sleep 30
  left=$(for p in $pids; do kill -0 "$p" 2>/dev/null && echo "$p"; done)
  [ -z "$left" ] || { say "  SIGKILL: $(echo $left)"; kill -KILL $left 2>/dev/null || true; }
fi
say "stop done"
