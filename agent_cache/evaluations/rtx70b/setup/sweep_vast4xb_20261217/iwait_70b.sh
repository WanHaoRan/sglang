#!/usr/bin/env bash
# Waits until the interference watch (iwatch_70b.py) logs more ALERT, KILL or ERROR lines than $1 (exit 0), or has
# stopped (exit 1): the pid of its last START line is gone or runs something else, or its last STAT line is more than
# 3 min old (it writes one a minute). Then prints the new lines, or the log's last lines.
#   bash evaluations/rtx70b/setup/sweep_vast4xb_20261217/iwait_70b.sh [count]   (count: the lines seen so far; default all)
L=${IWAIT_LOG:-/home/wanhr/sglang/agent_cache/evaluations/rate/interference_70B_vast4xb_20261217.log}
count() { grep -cE '^(ALERT|KILL|ERROR) ' "$L" 2> /dev/null || true; }
stopped() { echo "$(date -u +%TZ) the watch has stopped ($1); its last lines:"; tail -n 5 "$L" | cut -c1-400; exit 1; }
n0=${1:-$(count)}
while :; do
  n=$(count)
  if [ "${n:-0}" -gt "$n0" ]; then
    echo "$(date -u +%TZ) $((n - n0)) new line(s); count now $n"
    grep -E '^(ALERT|KILL|ERROR) ' "$L" | tail -n +$((n0 + 1)) | cut -c1-400
    exit 0
  fi
  pid=$(grep -E '^START ' "$L" | tail -n 1 | sed -n 's/^START [^ ]* pid \([0-9]*\);.*/\1/p')
  [ -n "$pid" ] || stopped "no START line"
  { tr '\0' ' ' < "/proc/$pid/cmdline"; } 2> /dev/null | grep -q 'iwatch_70b\.py' || stopped "pid $pid is gone"
  last=$(grep -E '^STAT ' "$L" | tail -n 1 | cut -d' ' -f2)
  start=$(grep -E '^START ' "$L" | tail -n 1 | cut -d' ' -f2)
  # a STAT older than the last START belongs to the watch before; the new one writes its first within a minute
  ref=$last; [ -z "$last" ] || [[ "$last" < "$start" ]] && ref=$start
  age=$(( $(date -u +%s) - $(date -u -d "$ref" +%s 2> /dev/null || date -u +%s) ))
  [ "$age" -le 180 ] || stopped "no STAT line for $age s"
  sleep 15
done
