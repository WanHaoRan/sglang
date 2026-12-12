#!/usr/bin/env bash
# The 70B's arrival-rate sweep on RTX PRO 6000 (RTX_70B_HANDOFF.md sections 5.2 and 5.3; its settings and status in
# README_70B.md here). Writes the four points once, checks every line's host tier, then runs the points in the order
# given, in one launcher call, with each NUMA node's memory every 60 s in numa_memory_70B.tsv.
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/evaluations/rate/sweep_70B.sh <CAP> <H> <tag> <tag> <tag> <tag> \
#           >> /home/wanhr/sglang/agent_cache/evaluations/rate/runner_70B.log 2>&1 < /dev/null &
#   <CAP>: the calibration's cap; <H>: the host tier in GB over the four ranks, 600 or 800; <tag>: a rate's thousandths
#   in three digits (0.017 is 017), in launch order: the two middle rates, then the highest, then the lowest.
#   K, the sessions offered, is the arrivals before 3,600 s at the rate (replay_programs.py, run_arrivals).
#   stop: kill this script and run_baselines.sh; docker exec sglang_hicache pkill -f "[r]eplay_"; then
#         bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh and
#         docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
stamp() { echo "$(date -u +%FT%TZ) $*"; }
[ $# -eq 6 ] || { stamp "STOP: give <CAP> <H> and four rate tags"; exit 1; }
CAP=$1 H=$2; shift 2
case "$H" in 600|800) ;; *) stamp "STOP: the host size is 600 or 800 (got $H)"; exit 1 ;; esac
R=$((H / 4))
ENGINE=engine_tp_20261206
[ -d "frozen/$ENGINE/python" ] || { stamp "STOP: no frozen/$ENGINE"; exit 1; }
pgrep -f '^bash .*(run_tests|run_baselines|check_model|run_campaigns|chain_[a-z_]+)\.sh' > /dev/null \
  && { stamp "STOP: a driver is running"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
[ "$used" -lt 100 ] || { stamp "STOP: $used MiB in use on the GPUs"; exit 1; }
# GPUs 0 to 3 must be four GPUs of NUMA node 0: on 2026-12-08 one of them did not start, and index 3 was then a GPU of
# node 1 (evaluations/rtx70b/LOG.md)
nodes=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -4 | while read -r b; do b=${b,,}; cat "/sys/bus/pci/devices/${b#0000}/numa_node"; done | tr '\n' ' ')
[ "$nodes" = "0 0 0 0 " ] || { stamp "STOP: GPUs 0 to 3 are on NUMA nodes '$nodes', not four GPUs of node 0"; exit 1; }
[ "$(findmnt -n -o SOURCE -T /mnt/ssd)" != "$(findmnt -n -o SOURCE -T /)" ] || { stamp "STOP: /mnt/ssd is not mounted apart from /"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx sglang_hicache || { stamp "STOP: the container is not up (docker start sglang_hicache)"; exit 1; }
grep -q '^BL_NUMA_NODE=0$' evaluations/models/llama3_3_70b.env || { stamp "STOP: the profile does not bind the baselines to node 0"; exit 1; }
git -C baselines/tokencake/src/TokenCake apply --reverse --check "$PWD/baselines/tokencake/patches/0001-pin-the-cpu-tier-at-its-exact-size.patch" 2> /dev/null \
  || { stamp "STOP: TokenCake's patch 0001 is not applied"; exit 1; }

PTS=()
for tag in "$@"; do
  case "$tag" in [0-9][0-9][0-9]) ;; *) stamp "STOP: a rate tag is three digits (got $tag)"; exit 1 ;; esac
  rate=0.$tag
  k=$(python3 -c "
import random, sys
rng, t, k = random.Random('0:arrivals'), 0.0, 0
while t < 3600:
    k += 1
    t += rng.expovariate(float(sys.argv[1]))
print(k)" "$rate")
  study=rate/r$tag
  pt=evaluations/$study/70B_FreeInference/points/n${CAP}_s0
  if [ ! -f "$pt/queue.txt" ]; then
    # each line's host tier: SGLang's --hicache-size and Continuum's HOST_GB are per rank, vLLM + LMCache's and
    # TokenCake's HOST_GB the total (their start scripts), TokenCake's cap CPU_GIB_MAX (GiB) at least the total
    python3 -B evaluations/scripts/make_cell.py --model llama3_3_70b --column swe-bench --cap "$CAP" --seed 0 \
        --study "$study" --sessions "$k" --wall-s 3600 > /dev/null \
      && sed -i -e "s/^RATE=.*/RATE=$rate/" -e "s/^HOST_GB=.*/HOST_GB=$R/" "$pt/settings.env" \
      && sed -i -E -e "/^(unified|sglang_hicache) /s/\$/ --hicache-size $R/" -e "/^unified /s/engine_main1f68_20261201/$ENGINE/" \
           -e "/^continuum_lmcache /s/\$/ HOST_GB=$R SSD_CAP_GB=450/" -e "/^vllm_lmcache /s/\$/ HOST_GB=$H/" \
           -e "/^tokencake /s/\$/ HOST_GB=$H CPU_GIB_MAX=$H/" "$pt/queue.txt" \
      || { stamp "STOP: could not write $pt"; exit 1; }
  fi
  echo "$pt: $(grep -E '^(RATE|CAP|HOST_GB|DURATION|SEED|RUNS)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u | tr '\n' ' ')(K $k)"
  bad=0
  grep -q "^RATE=$rate\$" "$pt/settings.env" && grep -q "^CAP=$CAP\$" "$pt/settings.env" && grep -q "^HOST_GB=$R\$" "$pt/settings.env" \
    && grep -q '^DURATION=3600$' "$pt/settings.env" && grep -q '^SEED=0$' "$pt/settings.env" \
    && grep -q "^RUNS=evaluations/$study/70B_FreeInference\$" "$pt/settings.env" \
    && [ "$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u)" = "--trees,$k" ] || bad=1
  for label in unified sglang_hicache continuum_lmcache vllm_lmcache tokencake; do
    case "$label" in
      unified)           want=" $ENGINE .* --hicache-size $R\$" ;;
      sglang_hicache)    want=" engine_fa3fix_20261122 .* --hicache-size $R\$" ;;
      continuum_lmcache) want=" POLICY=continuum LMCACHE=on .* HOST_GB=$R SSD_CAP_GB=450\$" ;;
      vllm_lmcache)      want=" HOST_GB=$H\$" ;;
      tokencake)         want=" MODE=offload-agent .* HOST_GB=$H CPU_GIB_MAX=$H\$" ;;
    esac
    if [ "$(grep -cE "^$label " "$pt/queue.txt")" = 1 ] && grep -E "^$label " "$pt/queue.txt" | grep -qE -- "$want"; then
      echo "  $label: ok"
    else
      echo "  $label: NOT $want"; bad=1
    fi
  done
  [ "$(grep -cvE '^(#|$)' "$pt/queue.txt")" = 5 ] || { echo "  not five methods"; bad=1; }
  [ "$bad" = 0 ] || { stamp "STOP: $pt is not as intended"; exit 1; }
  PTS+=("$PWD/$pt")
done

# each NUMA node's free memory, page cache (file pages less shmem), shmem, anonymous pages and held memory (used outside
# the page cache: what a strict binding cannot take back), GB, once a minute while the runner lives
sampler() {  # file, runner pid
  local f=$1 pid=$2 row n
  [ -s "$f" ] || printf 'utc\tn0_free\tn0_cache\tn0_shmem\tn0_anon\tn0_held\tn1_free\tn1_cache\tn1_shmem\tn1_anon\tn1_held\n' > "$f"
  while kill -0 "$pid" 2> /dev/null; do
    row=$(date -u +%FT%TZ)
    for n in 0 1; do
      row+=$(awk '{v[$3] = $4} END {g = 1024 / 1e9; printf "\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f", v["MemFree:"] * g, (v["FilePages:"] - v["Shmem:"]) * g, v["Shmem:"] * g, v["AnonPages:"] * g, (v["MemTotal:"] - v["MemFree:"] - v["FilePages:"] + v["Shmem:"] - v["SReclaimable:"]) * g}' "/sys/devices/system/node/node$n/meminfo")
    done
    echo "$row" >> "$f"
    sleep 60
  done
}

stamp "sweep start: cap $CAP, host $H GB ($R a rank), points ${PTS[*]}"
bash baselines/common/run_baselines.sh "${PTS[@]}" < /dev/null &
RB=$!
sampler evaluations/rate/numa_memory_70B.tsv "$RB" &
SPID=$!
renice -n 19 -p "$SPID" > /dev/null; ionice -c3 -p "$SPID"
wait "$RB"; rc=$?
wait "$SPID"
stamp "sweep end (run_baselines rc $rc)"
