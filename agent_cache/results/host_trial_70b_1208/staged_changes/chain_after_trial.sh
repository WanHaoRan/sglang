#!/usr/bin/env bash
# After the host trial (README.md here), at the host size its rule chose (H GB over the four ranks):
#  1. the check: the sweep's four other methods, each in its own point check_h<H>/<method>/ and its own launcher call
#     (a failure stops only its method), TokenCake first (the one on a new patch): booted with the sweep's settings
#     (every host tier H in all; the baselines bound to node 0 by the model profile's BL_NUMA_NODE; TokenCake on
#     patches/0001, its tier pinned at its exact size), cap 48, 600 s of arrivals at 0.125 a second (K = 72); each
#     node's memory every 5 s into check_h<H>/numa_memory_<method>.tsv. check_gate.sh then prints the verdict, which
#     sweep_70B.sh requires. It shows each tier's size and node, at boot and its first offloads, before the sweep relies
#     on them; no tier fills or evicts in 600 s.
#  2. cap 12 of our arm at H (h<H>/.../n12_s0), the calibration's third cap beside the trial's 24 and 48, as the
#     trial's runs; each node's memory every 60 s into h<H>/numa_memory_n12.tsv.
# A failed check does not stop cap 12. Everything stays in this folder (trials and checks stay in results/, the
# author's rule of 2026-12-08). About 1 h 40 min, then 1 h 10 min; GPUs 0 to 3. A relaunch after an interruption is the
# same command (finished points are skipped; the interrupted method's run folder and driver log moved aside first). To
# run a failed check again, move its folder check_h<H>/<method>/ aside first: the chain writes it again, and the gate
# reads only the samples between its new LAUNCH and DONE.
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.sh <600|800> [64 [96 [128]]] \
#           >> /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.log 2>&1 < /dev/null &
#   watch: tail -f /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.log
#   stop: kill this script and run_baselines.sh, then bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
#         and docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
stamp() { echo "$(date -u +%FT%TZ) $*"; }
H=${1:-}
case "$H" in 600|800) ;; *) stamp "STOP: name the host size, 600 or 800 (GB over the four ranks)"; exit 1 ;; esac
shift
# further caps of our arm at H after cap 12, when calib_rule.py finds the throughput still rising at the highest cap
# measured (main's ceiling rule: 64, then 96, 128); a relaunch with them skips every point already finished
EXTRA="$*"
for c in $EXTRA; do
  case "$c" in 64|96|128) ;; *) stamp "STOP: a further cap is 64, 96 or 128 (got $c)"; exit 1 ;; esac
done
R=$((H / 4))
D=results/host_trial_70b_1208
ENGINE=engine_tp_20261206
[ -d "frozen/$ENGINE/python" ] || { stamp "STOP: no frozen/$ENGINE"; exit 1; }
others=$(pgrep -f '(^|/)bash .*(run_tests|run_baselines|check_model|run_campaigns|chain_[a-z_]+|sweep_70B)\.sh')
# leave out this script and its ancestors: a shell that started it can name it on its own command line
anc=" $$ "; p=$$
while p=$(awk '/^PPid:/ {print $2}' "/proc/$p/status" 2> /dev/null) && [ -n "$p" ] && [ "$p" -gt 1 ]; do anc+="$p "; done
others=$(for q in $others; do case "$anc" in *" $q "*) ;; *) echo "$q" ;; esac; done)
[ -z "$others" ] || { stamp "STOP: a driver is running (pids $(echo $others))"; exit 1; }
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
  check_point "$pt" "$study" "$cap" "$k" "$wall" "$systems"
}

check_point() {  # point, study, cap, sessions, wall s, systems: the settings and every line's host tier, as written above
  local pt=$1 study=$2 cap=$3 k=$4 wall=$5 systems=$6 bad=0 label want
  echo "$pt: $(grep -E '^(RATE|CAP|HOST_GB|DURATION|SEED|RUNS)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u | tr '\n' ' ')"
  grep -q '^RATE=0.125$' "$pt/settings.env" && grep -q "^HOST_GB=$R\$" "$pt/settings.env" && grep -q "^DURATION=$wall\$" "$pt/settings.env" \
    && grep -q "^CAP=$cap\$" "$pt/settings.env" && grep -q '^SEED=0$' "$pt/settings.env" \
    && grep -q "^RUNS=$study/70B_FreeInference\$" "$pt/settings.env" && ! grep -q 'evaluations/\.\.' "$pt/settings.env" \
    && [ "$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u)" = "--trees,$k" ] \
    && [ "$(grep -vE '^(#|$)' "$pt/queue.txt" | cut -d' ' -f1 | sort | paste -sd, -)" = "$(tr , '\n' <<< "$systems" | sort | paste -sd, -)" ] \
    || bad=1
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
# the page cache: what a strict binding cannot take back), GB; each node's numa_miss and numa_foreign pages; the
# box's OOM kills, migrated pages (all, and those NUMA balancing moved) and long-term pinned pages; every <s> seconds
# while the runner lives
sampler() {  # file, seconds, runner pid
  local f=$1 s=$2 pid=$3 row n
  [ -s "$f" ] || printf 'utc\tn0_free\tn0_cache\tn0_shmem\tn0_anon\tn0_held\tn1_free\tn1_cache\tn1_shmem\tn1_anon\tn1_held\tn0_miss\tn0_foreign\tn1_miss\tn1_foreign\toom_kill\tpgmigrate\tnuma_migrated\tpins_held\n' > "$f"
  while kill -0 "$pid" 2> /dev/null; do
    row=$(date -u +%FT%TZ)
    for n in 0 1; do
      row+=$(awk '{v[$3] = $4} END {g = 1024 / 1e9; printf "\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f", v["MemFree:"] * g, (v["FilePages:"] - v["Shmem:"]) * g, v["Shmem:"] * g, v["AnonPages:"] * g, (v["MemTotal:"] - v["MemFree:"] - v["FilePages:"] + v["Shmem:"] - v["SReclaimable:"]) * g}' "/sys/devices/system/node/node$n/meminfo")
    done
    for n in 0 1; do
      row+=$(awk '$1 == "numa_miss" {m = $2} $1 == "numa_foreign" {f = $2} END {printf "\t%d\t%d", m, f}' "/sys/devices/system/node/node$n/numastat")
    done
    row+=$(awk '$1 == "oom_kill" {o = $2} $1 == "pgmigrate_success" {p = $2} $1 == "numa_pages_migrated" {m = $2} $1 == "nr_foll_pin_acquired" {a = $2} $1 == "nr_foll_pin_released" {r = $2} END {printf "\t%d\t%d\t%d\t%d", o, p, m, a - r}' /proc/vmstat)
    echo "$row" >> "$f"
    sleep "$s"
  done
}

# a point whose manifest lists every method of its queue is done: a relaunch starts neither its launcher nor a sampler
finished() {  # point
  local label _r
  while read -r label _r; do
    case "$label" in ''|'#'*) continue ;; esac
    awk -v m="$label" '$1 == m {f = 1} END {exit !f}' "$1/manifest.txt" 2> /dev/null || return 1
  done < "$1/queue.txt"
  return 0
}

run_point() {  # point, sampler file, sampler seconds
  local rb sp rc
  if finished "$1"; then echo "  every method of $1 is done: skipped"; return 0; fi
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
METHODS="tokencake vllm_lmcache continuum_lmcache sglang_hicache"
for m in $METHODS; do
  make_point "$CK/$m" 48 72 600 "$m" || exit 1
done
P2=$D/h$H/70B_FreeInference/points/n12_s0
make_point "$D/h$H" 12 461 3600 unified || exit 1
for c in $EXTRA; do
  make_point "$D/h$H" "$c" 461 3600 unified || exit 1
done

stamp "check start, GPUs $(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -4 | paste -sd ' ' -)"
for m in $METHODS; do
  P1=$CK/$m/70B_FreeInference/points/n48_s0
  stamp "check $m: $P1"
  run_point "$P1" "$CK/numa_memory_$m.tsv" 5
  stamp "check $m end (run_baselines rc $?)"
done
bash "$D/check_gate.sh" "$H"
stamp "cap 12 start: $P2"
run_point "$P2" "$D/h$H/numa_memory_n12.tsv" 60
stamp "cap 12 end (run_baselines rc $?)"
for c in $EXTRA; do
  P3=$D/h$H/70B_FreeInference/points/n${c}_s0
  stamp "cap $c start: $P3"
  run_point "$P3" "$D/h$H/numa_memory_n$c.tsv" 60
  stamp "cap $c end (run_baselines rc $?)"
done
