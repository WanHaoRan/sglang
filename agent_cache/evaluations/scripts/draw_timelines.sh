#!/usr/bin/env bash
# The per-point figures of every point with a finished run (evaluations/rate/README.md, "Per-rate figures"): TTFT over
# the run (plot_ttft_over_time.py), a timeline per method (timeline_point.py) and the comparison (compare_point.py),
# drawn in the container sglang_hicache as the host user into the figures/ folder beside each points/ folder.
#
#   host: bash evaluations/scripts/draw_timelines.sh [--out <dir>] [<cell> ...]
#     <cell>       a rate cell, e.g. 14B_GAIA (its points evaluations/rate/r*/<cell>/points/n*_s*), or a folder holding
#                  points/, relative to agent_cache/ (e.g. evaluations/headline/14B_FreeInference); by default the four
#                  GAIA and Terminal-Bench cells
#     --out <dir>  an absolute container folder (e.g. /tmp/x) to draw into instead: each point folder is copied to
#                  <dir>/<point path>, so its figures land in <dir>/<cell path>/figures/ (copy them out with
#                  docker cp sglang_hicache:/tmp/x <host dir>)
#   Takes about 4 min a complete rate cell; CPU only. Prints a line a point, the "wrote ..." line of each figure and
#   compare_point.py's "cut: ..." line; skips points with an empty manifest.txt. Stops at the first script that fails.
set -euo pipefail
AC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BOX=sglang_hicache
CAC=/sgl-workspace/sglang/agent_cache
OUT=
CELLS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) [ $# -ge 2 ] && [[ "$2" == /* ]] || { echo "STOP: --out needs an absolute container folder"; exit 1; }
           OUT=$2; shift 2 ;;
    *) CELLS+=("$1"); shift ;;
  esac
done
[ ${#CELLS[@]} -gt 0 ] || CELLS=(14B_GAIA 30B_GAIA 14B_TerminalBench 30B_TerminalBench)

cd "$AC"
shopt -s nullglob
POINTS=()
for c in "${CELLS[@]}"; do
  case "$c" in
    */*) found=("$c"/points/n*_s*) ;;
    *) found=(evaluations/rate/r*/"$c"/points/n*_s*) ;;
  esac
  [ ${#found[@]} -gt 0 ] || { echo "STOP: no point folder for $c"; exit 1; }
  POINTS+=("${found[@]}")
done

for P in "${POINTS[@]}"; do
  n=$(grep -c . "$P/manifest.txt" 2> /dev/null || true)
  [ "${n:-0}" -gt 0 ] || { echo "== $P: no finished run, skipped"; continue; }
  echo "== $P ($n runs)"
  docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w "$CAC" "$BOX" bash -c '
set -euo pipefail
P=$1; OUT=$2
if [ -n "$OUT" ]; then   # a copy of the point (small text files), so the scripts write beside it, under OUT
  M=$OUT/$P; mkdir -p "$M"
  cp -pR "$P"/. "$M"/
  P=$M
fi
S=evaluations/scripts
nice -n 19 ionice -c3 python3 -B $S/plot_ttft_over_time.py "$P" 2>&1 | sed "/findfont/d" | tail -n 1
nice -n 19 ionice -c3 python3 -B $S/timeline_point.py "$P" 2>&1 | sed "/findfont/d"
nice -n 19 ionice -c3 python3 -B $S/compare_point.py "$P" 2>&1 | sed "/findfont/d" | tail -n 1' draw_timelines "$P" "$OUT"
done
echo "ALL DRAWN $(date -u +%FT%TZ)"
