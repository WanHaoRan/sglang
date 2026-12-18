#!/usr/bin/env bash
# The 70B rate points on the 4x RTX PRO 6000 box (evaluations/rtx70b/LOG.md): one point a rate under
# evaluations/rate/r<tag>/<cell>/points/n<CAP>_s0, the five methods' frozen lines by make_cell.py (method order shuffled
# by the point's name, as main's), then this box's settings, as results/calib_70b_vast4x_20261216/chain.sh's points:
#   RATE; HOST_GB=100 and --hicache-size 100 (SGLang, a rank); continuum_lmcache HOST_GB=100 SSD_CAP_GB=400 (a worker);
#   vllm_lmcache HOST_GB=400 SSD_CAP_GB=1600; tokencake HOST_GB=400 CPU_GIB_MAX=400 (uncapped); unified's engine engine_tp_20261206;
#   L3_BUDGET_GIB=1600; DISK_SETTLE_S=600 with the probe.
# Two of them follow the drive (evaluations/RTX_70B_NEW_BOX_HANDOFF.md), from the environment: SSD_GIB, every disk tier's
# budget B in GiB (default 1600, a multiple of 4: Continuum's is a worker's quarter), and SETTLE=no for a drive whose
# writes hold (no DISK_SETTLE_ lines; default yes, the rest before each boot). On a box of two NUMA nodes,
# HOST_TIER_NODE=<0 or 1> writes that settings.env line, which makes run_baselines.sh bind to that node and make room
# there before each boot (its header; the author's option (b) on vast4xb_20261217, LOG.md 2026-12-17); default unset,
# no line.
# Writes only new points (an existing queue.txt is left as it is) and checks every point it names.
#   host: bash evaluations/rtx70b/setup/sweep/write_points.sh <column> <cap> <tag>:<K> ...
#   e.g.  bash evaluations/rtx70b/setup/sweep/write_points.sh swe-bench 48 0150:55 0300:121
#         SSD_GIB=1800 SETTLE=no bash evaluations/rtx70b/setup/sweep/write_points.sh swe-bench 48 0150:55
#         HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no bash evaluations/rtx70b/setup/sweep/write_points.sh swe-bench 48 0150:55
# <tag> is the rate's digits after "0." (0150 = 0.0150); K from the arrival rule (calib_rule.py's arrivals()).
set -u
cd /home/wanhr/sglang/agent_cache || exit 1
COL=${1:?column}; CAP=${2:?cap}; shift 2
case "$COL" in swe-bench) CELL=70B_FreeInference ;; gaia) CELL=70B_GAIA ;; terminal-bench) CELL=70B_TerminalBench ;;
  *) echo "STOP: column $COL"; exit 1 ;; esac
H=400; R=100; B=${SSD_GIB:-1600}; TC_GIB=400; ENGINE=engine_tp_20261206
SETTLE=${SETTLE:-yes}; SETTLE_S=600; SETTLE_PROBE=evaluations/rtx70b/setup/disk_bench/page_files.py
[[ "$B" =~ ^[0-9]+$ ]] && [ $((B % 4)) = 0 ] || { echo "STOP: SSD_GIB is a whole number of GiB, a multiple of 4 (got $B)"; exit 1; }
case "$SETTLE" in yes|no) ;; *) echo "STOP: SETTLE is yes or no (got $SETTLE)"; exit 1 ;; esac
NODE=${HOST_TIER_NODE:-}
[ -z "$NODE" ] || { [[ "$NODE" =~ ^[01]$ ]] && [ -d /sys/devices/system/node/node1 ] && [ ! -d /sys/devices/system/node/node2 ]; } \
  || { echo "STOP: HOST_TIER_NODE is 0 or 1 on a box of two NUMA nodes, as run_baselines.sh takes it (got $NODE)"; exit 1; }
P=$(bash -c 'set -a; . evaluations/models/llama3_3_70b.env; echo "$GPU_KV_TOKENS"')
[ -n "$P" ] && [ -f "$SETTLE_PROBE" ] && [ -d "frozen/$ENGINE/python" ] || { echo "STOP: profile pool, probe or engine"; exit 1; }
bad=0
for p in "$@"; do
  tag=${p%%:*}; k=${p##*:}
  [[ "$tag" =~ ^[0-9]{3,4}$ ]] && [[ "$k" =~ ^[0-9]+$ ]] || { echo "STOP: $p is not <tag>:<K>"; exit 1; }
  rate="0.$tag"; pt=evaluations/rate/r$tag/$CELL/points/n${CAP}_s0
  if [ ! -f "$pt/queue.txt" ]; then
    python3 -B evaluations/scripts/make_cell.py --model llama3_3_70b --column "$COL" --cap "$CAP" --seed 0 \
        --study "rate/r$tag" --sessions "$k" --wall-s 3600 > /dev/null \
      && sed -i -e "s/^RATE=.*/RATE=$rate/" -e "s/^HOST_GB=.*/HOST_GB=$R/" "$pt/settings.env" \
      && printf 'L3_BUDGET_GIB=%s\n' "$B" >> "$pt/settings.env" \
      && { [ -z "$NODE" ] || printf 'HOST_TIER_NODE=%s\n' "$NODE" >> "$pt/settings.env"; } \
      && { [ "$SETTLE" = no ] || printf 'DISK_SETTLE_S=%s\nDISK_SETTLE_PROBE=%s\n' "$SETTLE_S" "$SETTLE_PROBE" >> "$pt/settings.env"; } \
      && sed -i -E -e "/^(unified|sglang_hicache) /s/\$/ --hicache-size $R/" -e "/^unified /s/engine_main1f68_20261201/$ENGINE/" \
           -e "/^continuum_lmcache /s/\$/ HOST_GB=$R SSD_CAP_GB=$((B / 4))/" -e "/^vllm_lmcache /s/\$/ HOST_GB=$H SSD_CAP_GB=$B/" \
           -e "/^tokencake /s/\$/ HOST_GB=$H CPU_GIB_MAX=$TC_GIB/" "$pt/queue.txt" \
      || { echo "STOP: could not write $pt"; exit 1; }
    echo "$pt: written"
  fi
  ok=1
  for kv in "RATE=$rate" "CAP=$CAP" "HOST_GB=$R" "DURATION=3600" "SEED=0" "L3_BUDGET_GIB=$B" \
            "RUNS=evaluations/rate/r$tag/$CELL" "MODEL_PROFILE=evaluations/models/llama3_3_70b.env"; do
    grep -qx "$kv" "$pt/settings.env" || { echo "  $pt: no $kv"; ok=0; }
  done
  if [ "$SETTLE" = yes ]; then
    for kv in "DISK_SETTLE_S=$SETTLE_S" "DISK_SETTLE_PROBE=$SETTLE_PROBE"; do
      grep -qx "$kv" "$pt/settings.env" || { echo "  $pt: no $kv"; ok=0; }
    done
  else
    ! grep -q '^DISK_SETTLE' "$pt/settings.env" || { echo "  $pt: has DISK_SETTLE_ lines (SETTLE=no)"; ok=0; }
  fi
  if [ -n "$NODE" ]; then
    grep -qx "HOST_TIER_NODE=$NODE" "$pt/settings.env" || { echo "  $pt: no HOST_TIER_NODE=$NODE"; ok=0; }
  else
    ! grep -q '^HOST_TIER_NODE=' "$pt/settings.env" || { echo "  $pt: has a HOST_TIER_NODE line (HOST_TIER_NODE unset)"; ok=0; }
  fi
  [ "$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u)" = "--trees,$k" ] || { echo "  $pt: --trees is not $k"; ok=0; }
  [ "$(grep -vE '^(#|$)' "$pt/queue.txt" | cut -d' ' -f1 | sort | paste -sd, -)" = "continuum_lmcache,sglang_hicache,tokencake,unified,vllm_lmcache" ] \
    || { echo "  $pt: not the five methods"; ok=0; }
  while read -r label _; do
    case "$label" in ''|'#'*) continue ;; esac
    case "$label" in
      unified)           want=" $ENGINE .* --max-total-tokens $P .* --hicache-size $R\$" ;;
      sglang_hicache)    want=" engine_fa3fix_20261122 .* --max-total-tokens $P .* --hicache-size $R\$" ;;
      continuum_lmcache) want=" POLICY=continuum LMCACHE=on .* HOST_GB=$R SSD_CAP_GB=$((B / 4))\$" ;;
      vllm_lmcache)      want=" HOST_GB=$H SSD_CAP_GB=$B\$" ;;
      tokencake)         want=" MODE=offload-agent .* HOST_GB=$H CPU_GIB_MAX=$TC_GIB\$" ;;
      *)                 want="^an unknown method" ;;
    esac
    grep -E "^$label " "$pt/queue.txt" | grep -qE -- "$want" || { echo "  $pt: $label is NOT $want"; ok=0; }
  done < "$pt/queue.txt"
  if [ "$ok" = 1 ]; then echo "$pt: ok (rate $rate, K $k, order $(grep -vE '^(#|$)' "$pt/queue.txt" | cut -d' ' -f1 | paste -sd' ' -))"; else bad=1; fi
done
exit "$bad"
