#!/usr/bin/env bash
# How the drive's write rate recovers while idle after ~150 GB of test writes (LOG.md, 2026-12-16, the disk): a burst
# of 4 writers x 25 page files (0.52 GB) every 3 min, until two bursts in a row write at 3 GB/s or more, or 45 min.
AC=/home/wanhr/sglang/agent_cache
OUT=$AC/evaluations/rtx70b/setup/disk_bench/recovery.log
ok=0
for i in $(seq 1 15); do
  r=$(python3 -I "$AC/evaluations/rtx70b/setup/disk_bench/page_files.py" 25 4 2>&1)
  w=$(grep -oE 'write [0-9.]+' <<< "$r" | awk '{print $2}')
  echo "$(date -u +%FT%TZ) $r" >> "$OUT"
  if awk -v w="$w" 'BEGIN {exit !(w >= 3)}'; then ok=$((ok + 1)); else ok=0; fi
  [ "$ok" -ge 2 ] && { echo "$(date -u +%FT%TZ) recovered" >> "$OUT"; exit 0; }
  sleep 180
done
echo "$(date -u +%FT%TZ) not recovered after 45 min" >> "$OUT"
