#!/usr/bin/env bash
# The per-point figures of the 70B rate points on the 4x RTX PRO 6000 box, drawn as main's
# evaluations/scripts/draw_timelines.sh draws them: TTFT over the run (plot_ttft_over_time.py), a timeline per method
# (timeline_point.py) and the comparison (compare_point.py), into the figures/ folder beside each points/ folder.
# The box has no docker (its `docker` is a stand-in that runs as root), so this runs the same scripts natively, as the
# calling user, with the SGLang image's own Python (/opt/sglang/bin/python3: matplotlib 3.11.1, numpy 2.3.5), niced
# on NUMA node 1 so that a measured run on node 0 is not disturbed. The only difference from main's figures is the
# TTFT figure's footnote: --gpus and --host-memory say where the GPU pool sits and how much host memory every method
# has, since run.txt states it a TP rank for the SGLang methods and Continuum (100 GB) and in all for vLLM + LMCache
# and TokenCake (400 GB).
#
#   host: bash evaluations/rtx70b/setup/draw_figures_70b.sh [<point> ...]
#     <point>  a point folder relative to agent_cache/, e.g. evaluations/rate/r0805/70B_FreeInference/points/n40_s0;
#              by default every evaluations/rate/r*/70B_FreeInference/points/n*_s* (a point whose manifest.txt is
#              empty has no finished run and is skipped; a point still running is drawn with the runs it has)
#   Takes about 15 s a point; CPU only. Prints a line a point and the "wrote ..." line of each figure. Stops at the
#   first script that fails.
set -euo pipefail
AC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PY=/opt/sglang/bin/python3
GPUS="four RTX PRO 6000 GPUs (TP 4)"
HOST="400 GB of host memory (100 GB a GPU for unified, SGLang + HiCache and Continuum + LMCache)"
cd "$AC"
[ -x "$PY" ] || { echo "STOP: no $PY (the SGLang image's Python)"; exit 1; }
shopt -s nullglob
POINTS=("$@")
[ ${#POINTS[@]} -gt 0 ] || POINTS=(evaluations/rate/r*/70B_FreeInference/points/n*_s*)
[ ${#POINTS[@]} -gt 0 ] || { echo "STOP: no 70B point folder"; exit 1; }
run() { taskset -c 64-127,192-255 nice -n 19 ionice -c3 "$PY" -B "$@" 2>&1 | sed "/findfont/d"; }
for P in "${POINTS[@]}"; do
  [ -f "$P/settings.env" ] || { echo "STOP: $P is not a point folder"; exit 1; }
  n=$(grep -c . "$P/manifest.txt" 2> /dev/null || true)
  [ "${n:-0}" -gt 0 ] || { echo "== $P: no finished run, skipped"; continue; }
  echo "== $P ($n runs)"
  run evaluations/scripts/plot_ttft_over_time.py "$P" --gpus "$GPUS" --host-memory "$HOST" | tail -n 1
  run evaluations/scripts/timeline_point.py "$P"
  run evaluations/scripts/compare_point.py "$P" | tail -n 1
done
echo "ALL DRAWN $(date -u +%FT%TZ)"
