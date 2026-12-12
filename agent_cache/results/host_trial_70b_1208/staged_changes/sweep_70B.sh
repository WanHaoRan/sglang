#!/usr/bin/env bash
# The 70B's arrival-rate sweep on RTX PRO 6000 (RTX_70B_HANDOFF.md 5.2 and 5.3; its settings and status in README_70B.md
# here), laid out as main lays out a cell since 2026-12-09 (EVAL_PLAN.md 4.16.5 and 4.16.6): five rates, 0.5 c to
# 2.5 c; the pair (unified, then continuum_lmcache) at the highest rate and (continuum_lmcache, then unified) at the
# lowest; then the other three methods at both, in each point's seeded order; then the three middle rates, five
# methods each; one chain. It writes the five points once and checks every line's host tier, refuses to start unless
# the check point passed (results/host_trial_70b_1208/check_gate.sh), logs the GPU units at each launch, and records
# each NUMA node's memory every 60 s in numa_memory_70B.tsv. After the pair it prints main's stage-1 rows
# (stage1_70B.py, beside this script) and stops before the rest on main's one stop: unified slows through its plateau
# with reads refused host room.
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/evaluations/rate/sweep_70B.sh <CAP> <H> <X_MAX> <t1> <t2> <t3> <t4> <t5> \
#           >> /home/wanhr/sglang/agent_cache/evaluations/rate/runner_70B.log 2>&1 < /dev/null &
#   <CAP>: the calibration's cap; <H>: the host tier in GB over the four ranks, 600 or 800; <X_MAX>: the calibration's
#   ceiling, requests a second to three decimals; <t1> to <t5>: the five rates' thousandths in three digits (0.017 is
#   017), ascending (0.5 c, c, 1.5 c, 2 c, 2.5 c); calib_rule.py prints the whole line.
#   K, the sessions offered, is the arrivals before 3,600 s at the rate (replay_programs.py, run_arrivals).
#   relaunch after an interruption (its run folder, driver log and launcher.log line removed first, as README_70B.md
#   says): the same command. Finished methods are skipped and the append happens once.
#   stop: pkill -f '[s]weep_70B.sh'; then kill run_baselines.sh; docker exec sglang_hicache pkill -f "[r]eplay_"; then
#         bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh and
#         docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
stamp() { echo "$(date -u +%FT%TZ) $*"; }
[ $# -eq 8 ] || { stamp "STOP: give <CAP> <H> <X_MAX> and five rate tags"; exit 1; }
CAP=$1 H=$2 XMAX=$3; shift 3
TAGS=("$@")
case "$CAP" in [1-9]|[1-9][0-9]) ;; *) stamp "STOP: the cap is a number from 1 to 99 (got $CAP)"; exit 1 ;; esac
case "$H" in 600|800) ;; *) stamp "STOP: the host size is 600 or 800 (got $H)"; exit 1 ;; esac
[[ "$XMAX" =~ ^[0-9]+\.[0-9]{3}$ ]] && [ "$XMAX" != 0.000 ] \
  || { stamp "STOP: X_MAX is the ceiling in requests a second, to three decimals (got $XMAX)"; exit 1; }
S1=$(dirname "$(readlink -f "$0")")/stage1_70B.py
[ -s "$S1" ] || { stamp "STOP: no stage1_70B.py beside this script ($S1)"; exit 1; }
for t in "${TAGS[@]}"; do
  case "$t" in [0-9][0-9][0-9]) ;; *) stamp "STOP: a rate tag is three digits (got $t)"; exit 1 ;; esac
done
[ "$(printf '%s\n' "${TAGS[@]}" | sort -u | paste -sd ' ' -)" = "${TAGS[*]}" ] && [ "${TAGS[0]}" != 000 ] \
  || { stamp "STOP: the five tags must be distinct and ascending (got ${TAGS[*]})"; exit 1; }
R=$((H / 4))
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
# the check point at H (chain_after_trial.sh) must have passed: each method booted with its tier on node 0
gate=$(bash results/host_trial_70b_1208/check_gate.sh "$H") || { echo "$gate"; stamp "STOP: the check point at $H GB did not pass"; exit 1; }
echo "$gate"

PTS=()
for i in 0 1 2 3 4; do
  tag=${TAGS[$i]}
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
  # the two end points start with the pair; the other three wait in queue_append.txt, in the point's seeded order.
  # Split on every launch until the point has launched, so a stop between the write and the split is made good
  first= second=
  case $i in 4) first=unified second=continuum_lmcache ;; 0) first=continuum_lmcache second=unified ;; esac
  if [ -n "$first" ] && [ ! -e "$pt/launcher.log" ] && [ "$(grep -cvE '^(#|$)' "$pt/queue.txt")" = 5 ]; then
    { grep -E "^$first " "$pt/queue.txt"; grep -E "^$second " "$pt/queue.txt"; } > "$pt/queue.pair" \
      && grep -vE "^($first|$second) " "$pt/queue.txt" > "$pt/queue_append.txt" \
      && mv "$pt/queue.pair" "$pt/queue.txt" \
      || { stamp "STOP: could not split $pt"; exit 1; }
  fi
  all=$(cat "$pt/queue.txt" "$pt/queue_append.txt" 2> /dev/null | grep -vE '^(#|$)' | sort -u)
  echo "$pt: $(grep -E '^(RATE|CAP|HOST_GB|DURATION|SEED|RUNS)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' <<< "$all" | sort -u | tr '\n' ' ')(K $k)"
  bad=0
  grep -q "^RATE=$rate\$" "$pt/settings.env" && grep -q "^CAP=$CAP\$" "$pt/settings.env" && grep -q "^HOST_GB=$R\$" "$pt/settings.env" \
    && grep -q '^DURATION=3600$' "$pt/settings.env" && grep -q '^SEED=0$' "$pt/settings.env" \
    && grep -q "^RUNS=evaluations/$study/70B_FreeInference\$" "$pt/settings.env" \
    && [ "$(grep -o -- '--trees,[0-9]*' <<< "$all" | sort -u)" = "--trees,$k" ] || bad=1
  for label in unified sglang_hicache continuum_lmcache vllm_lmcache tokencake; do
    case "$label" in
      unified)           want=" $ENGINE .* --hicache-size $R\$" ;;
      sglang_hicache)    want=" engine_fa3fix_20261122 .* --hicache-size $R\$" ;;
      continuum_lmcache) want=" POLICY=continuum LMCACHE=on .* HOST_GB=$R SSD_CAP_GB=450\$" ;;
      vllm_lmcache)      want=" HOST_GB=$H\$" ;;
      tokencake)         want=" MODE=offload-agent .* HOST_GB=$H CPU_GIB_MAX=$H\$" ;;
    esac
    if [ "$(grep -cE "^$label " <<< "$all")" = 1 ] && grep -E "^$label " <<< "$all" | grep -qE -- "$want"; then
      echo "  $label: ok"
    else
      echo "  $label: NOT $want"; bad=1
    fi
  done
  [ "$(wc -l <<< "$all")" = 5 ] || { echo "  not five methods"; bad=1; }
  if [ -n "$first" ]; then
    # the pair first: queue.txt holds the pair until the append, then the pair and queue_append.txt's three
    q=$(grep -vE '^(#|$)' "$pt/queue.txt"); a=$(grep -vE '^(#|$)' "$pt/queue_append.txt" 2> /dev/null)
    [ "$(head -2 <<< "$q" | cut -d' ' -f1 | paste -sd ' ' -)" = "$first $second" ] \
      || { echo "  queue.txt does not start with the pair, $first then $second"; bad=1; }
    [ -n "$a" ] && [ "$(wc -l <<< "$a")" = 3 ] || { echo "  queue_append.txt does not hold the other three"; bad=1; }
    case "$(wc -l <<< "$q")" in
      2) ;;
      5) [ "$(tail -n +3 <<< "$q")" = "$a" ] || { echo "  queue.txt's last three lines are not queue_append.txt's"; bad=1; } ;;
      *) echo "  queue.txt holds neither the pair nor all five"; bad=1 ;;
    esac
  fi
  [ "$bad" = 0 ] || { stamp "STOP: $pt is not as intended"; exit 1; }
  PTS+=("$PWD/$pt")
done
TOP=${PTS[4]} BOT=${PTS[0]}

# each NUMA node's free memory, page cache (file pages less shmem), shmem, anonymous pages and held memory (used outside
# the page cache: what a strict binding cannot take back), GB; each node's numa_miss and numa_foreign pages; the
# box's OOM kills, migrated pages and long-term pinned pages; once a minute while the runner lives
sampler() {  # file, runner pid
  local f=$1 pid=$2 row n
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
    sleep 60
  done
}
run_rb() {  # points
  local rb sp rc
  bash baselines/common/run_baselines.sh "$@" < /dev/null &
  rb=$!
  sampler evaluations/rate/numa_memory_70B.tsv "$rb" &
  sp=$!
  renice -n 19 -p "$sp" > /dev/null; ionice -c3 -p "$sp"
  wait "$rb"; rc=$?
  wait "$sp"
  return "$rc"
}
gpus() { nvidia-smi --query-gpu=uuid --format=csv,noheader | head -4 | paste -sd ' ' -; }

stamp "70B_FreeInference sweep: cap $CAP, host $H GB ($R a rank), X_max $XMAX, rates ${TAGS[*]}; the pair launched, GPUs $(gpus)"
run_rb "$TOP" "$BOT"; rc=$?
sleep 5
[ "$rc" = 0 ] && tail -n 1 "$BOT/launcher.log" | grep -q '^ALL DONE' \
  || { stamp "70B_FreeInference sweep: the pair ended without ALL DONE (run_baselines rc $rc); the rest not launched"; exit 1; }
# stage 1 (EVAL_PLAN.md 4.16.5) from the pair's runs: exit 3 is main's stop before the rest; a failure to compute it
# is logged and the chain goes on, as main's chain computes nothing (stage 1 is then read by hand)
nice -n 19 ionice -c3 python3 -B "$S1" "$TOP" "$BOT" "$CAP" "$XMAX"; s1=$?
case $s1 in
  0) ;;
  3) stamp "70B_FreeInference sweep: stage 1 stops the chain before the rest (main's action: the next lower multiple of 8 as the cap, or measure it first)"; exit 1 ;;
  *) stamp "70B_FreeInference sweep: stage 1 not computed (rc $s1): read it by hand; the chain goes on" ;;
esac
for pt in "$TOP" "$BOT"; do
  [ -s "$pt/queue_append.txt" ] || continue
  have=0
  while read -r label _; do grep -q "^$label " "$pt/queue.txt" && have=$((have + 1)); done < "$pt/queue_append.txt"
  case $have in
    0) cat "$pt/queue_append.txt" >> "$pt/queue.txt" \
         && stamp "${pt#"$PWD"/}: appended $(cut -d' ' -f1 "$pt/queue_append.txt" | paste -sd ' ' -)" \
         || { stamp "STOP: could not append to $pt"; exit 1; } ;;
    3) ;;
    *) stamp "STOP: $pt/queue.txt holds $have of queue_append.txt's three lines"; exit 1 ;;
  esac
done
stamp "70B_FreeInference sweep: the rest launched, GPUs $(gpus)"
run_rb "$TOP" "$BOT" "${PTS[1]}" "${PTS[2]}" "${PTS[3]}"; rc=$?
stamp "70B_FreeInference sweep end (run_baselines rc $rc)"
