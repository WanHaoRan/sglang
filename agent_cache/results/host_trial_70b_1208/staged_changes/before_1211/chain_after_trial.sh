#!/usr/bin/env bash
# After the host trial (README.md here), at the host size its rule chose (H GB over the four ranks), two launcher calls:
#  1. the check point check_h<H>/: the sweep's four other methods booted with the sweep's settings (every host tier H
#     in all; the baselines bound to node 0 by the model profile's BL_NUMA_NODE; TokenCake on patches/0001, its tier
#     pinned at its exact size), cap 48, 600 s of arrivals at 0.125 a second (K = 72); each node's memory every 5 s
#     into check_h<H>/numa_memory.tsv. It shows each tier's size and node before the sweep relies on them.
#  2. cap 12 of our arm at H (h<H>/.../n12_s0), the calibration's third cap beside the trial's 24 and 48, as the
#     trial's runs; each node's memory every 60 s into h<H>/numa_memory_n12.tsv.
# A failed check does not stop cap 12. Everything stays in this folder (trials and checks stay in results/, the
# author's rule of 2026-12-08). About 1 h 30 min, then 1 h 10 min; GPUs 0 to 3.
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.sh <600|800> \
#           > /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.log 2>&1 < /dev/null &
#   watch: tail -f /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.log
#   stop: kill this script and run_baselines.sh, then bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
#         and docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
stamp() { echo "$(date -u +%FT%TZ) $*"; }
H=${1:-}
case "$H" in 600|800) ;; *) stamp "STOP: name the host size, 600 or 800 (GB over the four ranks)"; exit 1 ;; esac
R=$((H / 4))
D=results/host_trial_70b_1208
ENGINE=engine_tp_20261206
[ -d "frozen/$ENGINE/python" ] || { stamp "STOP: no frozen/$ENGINE"; exit 1; }
pgrep -f '^bash .*(run_tests|run_baselines|check_model|run_campaigns|chain_decode|chain_host_trial)\.sh' > /dev/null \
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

# write a point once: make_cell.py writes under evaluations/<study>; these studies climb back to results/, and the
# paths they record are then written without the climb. Then each line's host tier: SGLang's --hicache-size and
# Continuum's HOST_GB are per rank, vLLM + LMCache's and TokenCake's HOST_GB the total (their start scripts), and
# TokenCake's cap CPU_GIB_MAX (GiB) at least the total.
make_point() {  # study, cap, sessions, wall s, systems
  local study=$1 cap=$2 k=$3 wall=$4 systems=$5 pt=$1/70B_FreeInference/points/n$2_s0
  if [ ! -f "$pt/queue.txt" ]; then
    python3 -B evaluations/scripts/make_cell.py --model llama3_3_70b --column swe-bench --cap "$cap" --seed 0 \
        --study "../$study" --sessions "$k" --wall-s "$wall" --systems "$systems" --order fixed > /dev/null \
      && sed -i -e 's#evaluations/\.\./results/#results/#g' -e 's/^RATE=.*/RATE=0.125/' -e "s/^HOST_GB=.*/HOST_GB=$R/" \
           "$pt/settings.env" \
      && sed -i -E -e "/^(unified|sglang_hicache) /s/\$/ --hicache-size $R/" -e "/^unified /s/engine_main1f68_20261201/$ENGINE/" \
           -e "/^continuum_lmcache /s/\$/ HOST_GB=$R SSD_CAP_GB=450/" -e "/^vllm_lmcache /s/\$/ HOST_GB=$H/" \
           -e "/^tokencake /s/\$/ HOST_GB=$H CPU_GIB_MAX=$H/" "$pt/queue.txt" \
      || { stamp "STOP: could not write $pt"; return 1; }
  fi
  check_point "$pt" "$study" "$wall"
}

check_point() {  # point, study, wall s: the settings and every line's host tier, as written above
  local pt=$1 study=$2 wall=$3 bad=0 label want
  echo "$pt: $(grep -E '^(RATE|CAP|HOST_GB|DURATION|RUNS)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u | tr '\n' ' ')"
  grep -q '^RATE=0.125$' "$pt/settings.env" && grep -q "^HOST_GB=$R\$" "$pt/settings.env" && grep -q "^DURATION=$wall\$" "$pt/settings.env" \
    && grep -q "^RUNS=$study/70B_FreeInference\$" "$pt/settings.env" && ! grep -q 'evaluations/\.\.' "$pt/settings.env" || bad=1
  while read -r label _; do
    case "$label" in ''|'#'*) continue ;; esac
    case "$label" in
      unified)           want=" $ENGINE .* --hicache-size $R\$" ;;
      sglang_hicache)    want=" engine_fa3fix_20261122 .* --hicache-size $R\$" ;;
      continuum_lmcache) want=" POLICY=continuum LMCACHE=on .* HOST_GB=$R SSD_CAP_GB=450\$" ;;
      vllm_lmcache)      want=" HOST_GB=$H\$" ;;
      tokencake)         want=" MODE=offload-agent .* HOST_GB=$H CPU_GIB_MAX=$H\$" ;;
      *)                 want="^an unknown method" ;;
    esac
    if grep -E "^$label " "$pt/queue.txt" | grep -qE -- "$want"; then echo "  $label: ok"; else echo "  $label: NOT $want"; bad=1; fi
  done < "$pt/queue.txt"
  [ "$bad" = 0 ] || { stamp "STOP: $pt is not as intended"; return 1; }
}

# each NUMA node's free memory, page cache (file pages less shmem), shmem, anonymous pages and held memory (used outside
# the page cache: what a strict binding cannot take back), GB, every <s> seconds while the runner lives
sampler() {  # file, seconds, runner pid
  local f=$1 s=$2 pid=$3 row n
  [ -s "$f" ] || printf 'utc\tn0_free\tn0_cache\tn0_shmem\tn0_anon\tn0_held\tn1_free\tn1_cache\tn1_shmem\tn1_anon\tn1_held\n' > "$f"
  while kill -0 "$pid" 2> /dev/null; do
    row=$(date -u +%FT%TZ)
    for n in 0 1; do
      row+=$(awk '{v[$3] = $4} END {g = 1024 / 1e9; printf "\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f", v["MemFree:"] * g, (v["FilePages:"] - v["Shmem:"]) * g, v["Shmem:"] * g, v["AnonPages:"] * g, (v["MemTotal:"] - v["MemFree:"] - v["FilePages:"] + v["Shmem:"] - v["SReclaimable:"]) * g}' "/sys/devices/system/node/node$n/meminfo")
    done
    echo "$row" >> "$f"
    sleep "$s"
  done
}

run_point() {  # point, sampler file, sampler seconds
  local rb sp rc
  bash baselines/common/run_baselines.sh "$PWD/$1" < /dev/null &
  rb=$!
  sampler "$2" "$3" "$rb" &
  sp=$!
  renice -n 19 -p "$sp" > /dev/null; ionice -c3 -p "$sp"
  wait "$rb"; rc=$?
  wait "$sp"
  return "$rc"
}

CK=$D/check_h$H
P1=$CK/70B_FreeInference/points/n48_s0
make_point "$CK" 48 72 600 sglang_hicache,continuum_lmcache,vllm_lmcache,tokencake || exit 1
P2=$D/h$H/70B_FreeInference/points/n12_s0
make_point "$D/h$H" 12 461 3600 unified || exit 1

stamp "check start: $P1"
run_point "$P1" "$CK/numa_memory.tsv" 5
stamp "check end (run_baselines rc $?)"
stamp "cap 12 start: $P2"
run_point "$P2" "$D/h$H/numa_memory_n12.tsv" 60
stamp "cap 12 end (run_baselines rc $?)"
