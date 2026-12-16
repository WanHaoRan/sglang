#!/usr/bin/env bash
# One rate-sweep cell's ten figures (evaluations/rate/README.md, "The figures, a folder a cell"), drawn in the container
# sglang_hicache as the host user, by default into evaluations/rate/figures/<cell>/ (the scripts' default).
#
#   host: bash evaluations/scripts/draw_cell_figures.sh <cell> <cap> [--partial] [--out <dir>]
#     <cell> <cap>  e.g. 14B_GAIA 48: the points evaluations/rate/r*/<cell>/points/n<cap>_s0
#     --partial     also draw points still missing a method (the titles say "(interim)")
#     --out <dir>   write there instead: relative to agent_cache/, or an absolute container path (/tmp/x stays in the
#                   container; copy it out with docker cp sglang_hicache:/tmp/x <host dir>)
#   Takes about a minute; CPU only. Prints each script's table, then its "rates ...; wrote ..." line; a CHECK: line
#   names a run with requests unanswered at the client's stop. Stops at the first script that fails.
set -euo pipefail
BOX=sglang_hicache
CAC=/sgl-workspace/sglang/agent_cache
[ $# -ge 2 ] || { echo "STOP: name the cell and its cap, e.g. 14B_GAIA 48"; exit 1; }
CELL=$1; CAP=$2; shift 2
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --partial) EXTRA+=(--partial); shift ;;
    --out) [ $# -ge 2 ] || { echo "STOP: --out needs a folder"; exit 1; }; EXTRA+=(--out "$2"); shift 2 ;;
    *) echo "STOP: unknown argument $1"; exit 1 ;;
  esac
done
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w "$CAC" "$BOX" bash -c '
set -euo pipefail
ulimit -v 4000000
X=(--cell "$1" --cap "$2" "${@:3}")
S=evaluations/scripts
nice -n 19 ionice -c3 python3 -B $S/plot_rate_sweep.py "${X[@]}"
for a in "" "--stat p95" "--stat p99" "--x throughput" "--tail p95" "--tail p95 --panels"; do
  nice -n 19 ionice -c3 python3 -B $S/plot_rate_ttft.py $a "${X[@]}"
done
nice -n 19 ionice -c3 python3 -B $S/plot_rate_session_time.py "${X[@]}"
nice -n 19 ionice -c3 python3 -B $S/plot_rate_prefill_decode.py "${X[@]}"' draw_cell_figures "$CELL" "$CAP" "${EXTRA[@]}"
