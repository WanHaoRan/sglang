#!/usr/bin/env bash
# The host tier for our method, 600 GB against 800 GB in total (the author, 2026-12-08: "try 600GB or 800GB and see which
# one is better for our method"). Our arm (`unified`, frozen/engine_tp_20261206) as in the 160 GB calibration of 12-06
# (results/rate_calib_70b_host160_1206/README.md: FreeInference SWE-bench, seed 0, sessions offered at 0.125 a second,
# K = 461, a 1 h wall cap, so every slot stays in use), at caps 48 and 24, where 40 GB a rank refused 76 % and 56 % of
# the SSD reads host room; --hicache-size 150 (600 GB) or 200 (800 GB) a rank, which settings.env's HOST_GB also
# names (our start script takes it as the per-rank size and records it in run.txt). Order ABBA, so a drift favours
# neither: 48 at 800, 48 at 600, 24 at 600, 24 at 800. A niced sampler records each NUMA node's memory once a minute
# (GPUs 0 to 3 are on node 0, 921.5 GB). Everything stays in this folder (trials stay in results/, the author's rule of
# 2026-12-08): the points under h600/ and h800/, the runs beside them, numa_memory.tsv. About 4 h 40 min, GPUs 0 to 3.
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_host_trial.sh \
#           > /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain.log 2>&1 < /dev/null &
#   watch: tail -f /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain.log
#   stop: kill this script and run_baselines.sh, then bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
#         and docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
stamp() { echo "$(date -u +%FT%TZ) $*"; }
D=results/host_trial_70b_1208
ENGINE=engine_tp_20261206
[ -d "frozen/$ENGINE/python" ] || { stamp "STOP: no frozen/$ENGINE"; exit 1; }
pgrep -f '^bash .*(run_tests|run_baselines|check_model|run_campaigns|chain_decode)\.sh' > /dev/null && { stamp "STOP: a driver is running"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
[ "$used" -lt 100 ] || { stamp "STOP: $used MiB in use on the GPUs"; exit 1; }
[ "$(findmnt -n -o SOURCE -T /mnt/ssd)" != "$(findmnt -n -o SOURCE -T /)" ] || { stamp "STOP: /mnt/ssd is not mounted apart from /"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx sglang_hicache || { stamp "STOP: the container is not up (docker start sglang_hicache)"; exit 1; }

PTS=()
for spec in 800:48 600:48 600:24 800:24; do
  host=${spec%%:*}; cap=${spec##*:}; rank=$((host / 4))
  pt=$D/h$host/70B_FreeInference/points/n${cap}_s0
  if [ ! -f "$pt/queue.txt" ]; then
    # make_cell.py writes under evaluations/<study>; this study climbs back to results/, and the paths it records
    # are then written without the climb
    python3 -B evaluations/scripts/make_cell.py --model llama3_3_70b --column swe-bench --cap "$cap" --seed 0 \
        --study "../$D/h$host" --sessions 461 --wall-s 3600 --systems unified --order fixed > /dev/null \
      && sed -i -e 's#evaluations/\.\./results/#results/#g' -e 's/^RATE=.*/RATE=0.125/' -e "s/^HOST_GB=.*/HOST_GB=$rank/" \
           "$pt/settings.env" \
      && sed -i -E "/^unified /s/\$/ --hicache-size $rank/; /^unified /s/engine_main1f68_20261201/$ENGINE/" "$pt/queue.txt" \
      || { stamp "STOP: could not write $pt"; exit 1; }
  fi
  echo "$pt: $(grep -E '^(RATE|CAP|HOST_GB|DURATION|RUNS)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt") $(grep -o -- "--hicache-size $rank" "$pt/queue.txt") engine $(awk '{print $6}' "$pt/queue.txt")"
  grep -q -- "--hicache-size $rank\$" "$pt/queue.txt" && grep -q " $ENGINE " "$pt/queue.txt" && grep -q '^RATE=0.125$' "$pt/settings.env" \
    && grep -q "^RUNS=$D/h$host/70B_FreeInference\$" "$pt/settings.env" && ! grep -q 'evaluations/\.\.' "$pt/settings.env" \
    || { stamp "STOP: $pt is not as intended"; exit 1; }
  PTS+=("$PWD/$pt")
done

# each NUMA node's used and free memory once a minute, niced, until the runner ends
NUMA=$D/numa_memory.tsv
( echo -e "utc\tnode0_used_gb\tnode1_used_gb\tnode0_free_gb\tnode1_free_gb" > "$NUMA"
  while sleep 60; do
    pgrep -f '^bash .*run_baselines\.sh' > /dev/null || break
    row=$(date -u +%FT%TZ)
    for n in 0 1; do row="$row\t$(awk '/MemUsed/ {printf "%.1f", $4 * 1024 / 1e9}' /sys/devices/system/node/node$n/meminfo)"; done
    for n in 0 1; do row="$row\t$(awk '/MemFree/ {printf "%.1f", $4 * 1024 / 1e9}' /sys/devices/system/node/node$n/meminfo)"; done
    echo -e "$row" >> "$NUMA"
  done ) &
renice -n 19 -p $! > /dev/null; ionice -c3 -p $!

stamp "trial start: ${PTS[*]}"
bash baselines/common/run_baselines.sh "${PTS[@]}" < /dev/null
stamp "trial end (run_baselines rc $?)"
wait
