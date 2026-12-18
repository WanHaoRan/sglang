#!/usr/bin/env bash
# The 70B rate sweep on the box vast4xb_20261217 (RTX_70B_NEW_BOX_HANDOFF.md §4.12): one run_baselines.sh over the
# points that write_points.sh wrote with HOST_TIER_NODE=0, every process on node 0's CPUs (the author's NUMA option
# (b), evaluations/rtx70b/LOG.md 2026-12-17), started only once the check at H's gate passes
# (results/calib_70b_vast4xb_20261217/check_gate.sh). Beside the runner log: the cgroup's memory by node every 60 s, in
# chain.sh's columns (evaluations/rate/memory_70B_vast4xb_20261217.tsv), and the drive's rates every 10 s, each line
# dated (evaluations/rate/iomon_70B_vast4xb_20261217.log). A tier that lands partly on node 1 is recorded there and in
# the driver logs' "node memory" lines, not stopped or rerun (the author, LOG.md 2026-12-17, about 03:23Z). No GPU
# sampler: nvidia-smi runs here only before the launcher starts, and the launcher reads the GPU ids at each LAUNCH,
# between arms.
#   host: bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR \
#           -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS setsid nohup bash \
#           evaluations/rtx70b/setup/sweep_vast4xb_20261217/sweep_70B.sh <point> [<point> ...] \
#           >> evaluations/rate/runner_70B.log 2>&1 < /dev/null &'
#   <point>: evaluations/rate/r<tag>/70B_<cell>/points/n<CAP>_s0, relative to agent_cache/ or absolute.
#   RATE_CHECK=1 in its environment: the rate check, unified, vllm_lmcache and continuum_lmcache alone (the author,
#   LOG.md 2026-12-17, about 03:23Z): those three are each point's active methods, sglang_hicache and tokencake its
#   commented lines (run_baselines.sh skips a line led by '#'), and the gate's lines of the three hold no FAIL; the
#   gate's FAIL for the other two is printed, not a stop.
#   METHODS=<method>,<method>... in its environment instead (sorted and distinct, fewer than the five): those methods
#   alone, as the author asked for sglang_hicache and unified at a rate of 0.1 (LOG.md 2026-12-17, about 22:30Z): they
#   are each point's active methods and the other methods of the five its commented lines; the gate must pass, as for
#   the five.
#   relaunch after an interruption: the same command; finished methods are skipped (move the interrupted method's run
#   folder aside first, as its STOP line says).
#   stop: pkill -TERM -s <sid>, the session id in its 'sweep' line (its own pid when launched as above, the driver's
#   when results/calib_70b_vast4xb_20261217/overnight_70b.sh runs it), then docker exec sglang_hicache pkill -f
#   "[r]eplay_", bash baselines/common/stop_server.sh and docker exec sglang_hicache bash
#   /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh (chain.sh:29-30).
set -u
# started elsewhere, it starts itself again on node 0's CPUs, the GPUs' node; all it starts inherits them
N0=$(cat /sys/devices/system/node/node0/cpulist) || { echo "$(date -u +%FT%TZ) STOP: no CPU list for node 0"; exit 1; }
[ "$(taskset -cp $$ | awk '{print $NF}')" = "$N0" ] || [ -n "${NODE_REEXEC:-}" ] \
  || NODE_REEXEC=1 exec taskset -c "$N0" bash "$(readlink -f "$0")" "$@"
cd /home/wanhr/sglang/agent_cache || exit 1
stamp() { echo "$(date -u +%FT%TZ) $*"; }
[ $# -ge 1 ] || { stamp "STOP: name the points"; exit 1; }
case "${RATE_CHECK:-}" in ''|1) ;; *) stamp "STOP: RATE_CHECK is 1 or unset (got $RATE_CHECK)"; exit 1 ;; esac
FIVE=continuum_lmcache,sglang_hicache,tokencake,unified,vllm_lmcache
if [ -n "${METHODS:-}" ]; then
  [ -z "${RATE_CHECK:-}" ] || { stamp "STOP: RATE_CHECK and METHODS together"; exit 1; }
  [ "$(tr , '\n' <<< "$METHODS" | sort -u | paste -sd, -)" = "$METHODS" ] && [ "$METHODS" != "$FIVE" ] \
    && [ -z "$(tr , '\n' <<< "$METHODS" | grep -vxE 'continuum_lmcache|sglang_hicache|tokencake|unified|vllm_lmcache')" ] \
    || { stamp "STOP: METHODS is a sorted list of distinct methods of the five, fewer than five (got $METHODS)"; exit 1; }
fi
[ "$(taskset -cp $$ | awk '{print $NF}')" = "$N0" ] || { stamp "STOP: the sweep runs on CPUs $(taskset -cp $$ | awk '{print $NF}'), not node 0's ($N0)"; exit 1; }
others=$(pgrep -f '(^|/)bash .*(run_tests|run_baselines|check_model|run_campaigns|chain[a-z_]*|sweep_70B)\.sh')
anc=" $$ "; p=$$
while p=$(awk '/^PPid:/ {print $2}' "/proc/$p/status" 2> /dev/null) && [ -n "$p" ] && [ "$p" -gt 1 ]; do anc+="$p "; done
others=$(for q in $others; do case "$anc" in *" $q "*) ;; *) echo "$q" ;; esac; done)
[ -z "$others" ] || { stamp "STOP: a driver is running (pids $(echo $others))"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
[ "$used" -lt 100 ] || { stamp "STOP: $used MiB in use on the GPUs"; exit 1; }
# the GPUs are node 0's, which is why node 0 holds the host tiers (as results/host_trial_70b_1208/staged_changes/sweep_70B.sh)
nodes=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | while read -r b; do b=${b,,}; cat "/sys/bus/pci/devices/${b#0000}/numa_node"; done | tr '\n' ' ')
[ "$nodes" = "0 0 0 0 " ] || { stamp "STOP: the GPUs are on NUMA nodes '$nodes', not four GPUs of node 0"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx sglang_hicache || { stamp "STOP: the container is not up"; exit 1; }
[ "${NCCL_P2P_LEVEL:-}" = SYS ] || { stamp "STOP: export NCCL_P2P_LEVEL=SYS (LOG.md, NCCL)"; exit 1; }
[ "$(docker exec sglang_hicache printenv NCCL_P2P_LEVEL)" = SYS ] || { stamp "STOP: the container lacks NCCL_P2P_LEVEL=SYS"; exit 1; }
[ "${HF_HUB_OFFLINE:-}" = 1 ] || { stamp "STOP: export HF_HUB_OFFLINE=1"; exit 1; }
[ -z "${HF_HOME:-}${VIRTUAL_ENV:-}${UV_PYTHON_INSTALL_DIR:-}" ] || { stamp "STOP: unset HF_HOME, VIRTUAL_ENV and the UV_ variables"; exit 1; }
gate=$(bash results/calib_70b_vast4xb_20261217/check_gate.sh); grc=$?
echo "$gate"
if [ -z "${RATE_CHECK:-}" ]; then
  [ "$grc" = 0 ] || { stamp "STOP: the check at H = 400 did not pass"; exit 1; }
else
  # an empty GPU field fails the gate without the word FAIL (check_gate.sh:116); a spill's mark says "not a FAIL" (:108)
  for m in continuum_lmcache unified vllm_lmcache; do
    l=$(grep -E "^  $m: " <<< "$gate")
    [ "$(grep -c . <<< "$l")" = 1 ] && ! sed 's/not a FAIL//g' <<< "$l" | grep -q FAIL && grep -q 'GPU most in use (MiB):' <<< "$l" \
      || { stamp "STOP: the check at H = 400 did not pass for $m, one of the rate check's methods"; exit 1; }
  done
  if [ "$grc" != 0 ]; then
    fl=$(grep -E '^  (sglang_hicache|tokencake): ' <<< "$gate" | sed 's/not a FAIL//g' | grep -E 'FAIL|; $' | cut -d: -f1 | tr -d ' ' | paste -sd, -)
    stamp "rate check: the check at H = 400 says FAIL for ${fl:-a method outside the three}, which the rate check does not run"
  fi
fi
PTS=()
for p in "$@"; do
  p=$(realpath -m "$p")
  [ -s "$p/settings.env" ] && [ -f "$p/queue.txt" ] || { stamp "STOP: $p is not a point"; exit 1; }
  grep -qx 'HOST_TIER_NODE=0' "$p/settings.env" || { stamp "STOP: $p has no HOST_TIER_NODE=0 (write it with HOST_TIER_NODE=0 write_points.sh)"; exit 1; }
  act=$(grep -vE '^(#|$)' "$p/queue.txt" | cut -d' ' -f1 | sort | paste -sd, -)
  if [ -n "${METHODS:-}" ]; then
    [ "$act" = "$METHODS" ] \
      && [ "$(grep -E '^#' "$p/queue.txt" | sed -E 's/^#+ *//' | cut -d' ' -f1 | sort | paste -sd, -)" = "$(tr , '\n' <<< "$FIVE,$METHODS" | sort | uniq -u | paste -sd, -)" ] \
      || { stamp "STOP: $p is not $METHODS with the other methods of the five commented out"; exit 1; }
  elif [ -z "${RATE_CHECK:-}" ]; then
    [ "$act" = continuum_lmcache,sglang_hicache,tokencake,unified,vllm_lmcache ] || { stamp "STOP: $p is not the five methods"; exit 1; }
  else
    [ "$act" = continuum_lmcache,unified,vllm_lmcache ] \
      && [ "$(grep -E '^#' "$p/queue.txt" | sed -E 's/^#+ *//' | cut -d' ' -f1 | sort | paste -sd, -)" = sglang_hicache,tokencake ] \
      || { stamp "STOP: $p is not the rate check's three methods with sglang_hicache and tokencake commented out"; exit 1; }
  fi
  PTS+=("$p")
done

# chain.sh's sampler (results/calib_70b_vast4xb_20261217/chain.sh, mem_sampler): the cgroup's memory, GB, then its anon,
# shmem and file on node 0 and node 1 and each node's free memory, every <s> s while the runner lives
mem_sampler() {  # file, seconds, runner pid
  local f=$1 s=$2 pid=$3
  [ -s "$f" ] || printf 'utc\tcurrent\tanon\tshmem\tcache\tkernel\theld\theadroom\toom_kill\tanon_n0\tanon_n1\tshmem_n0\tshmem_n1\tfile_n0\tfile_n1\tfree_n0\tfree_n1\n' > "$f"
  while kill -0 "$pid" 2> /dev/null; do
    awk -v t="$(date -u +%FT%TZ)" -v cur="$(cat /sys/fs/cgroup/memory.current)" -v max="$(cat /sys/fs/cgroup/memory.max)" \
        -v oom="$(awk '$1 == "oom_kill" {print $2}' /sys/fs/cgroup/memory.events)" \
        -v nodes="$(awk '$1 == "anon" || $1 == "shmem" || $1 == "file" {printf "%s %s %s ", $1, substr($2, 4), substr($3, 4)}' /sys/fs/cgroup/memory.numa_stat)" \
        -v free="$(awk '$3 == "MemFree:" {printf "%s ", $4 * 1024}' /sys/devices/system/node/node0/meminfo /sys/devices/system/node/node1/meminfo)" \
      '{v[$1] = $2} END {g = 1e9; cache = v["file"] - v["shmem"]; held = cur - cache
        k = split(nodes, a, " "); for (i = 1; i + 2 <= k; i += 3) {n0[a[i]] = a[i + 1]; n1[a[i]] = a[i + 2]}; split(free, fr, " ")
        printf "%s\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%d", t, cur / g, v["anon"] / g, v["shmem"] / g, cache / g, v["kernel"] / g, held / g, (max - held) / g, oom
        printf "\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\n", n0["anon"] / g, n1["anon"] / g, n0["shmem"] / g, n1["shmem"] / g, n0["file"] / g, n1["file"] / g, fr[1] / g, fr[2] / g}' \
      /sys/fs/cgroup/memory.stat >> "$f"
    sleep "$s"
  done
}

stamp "sweep${RATE_CHECK:+ (RATE_CHECK=1: unified, vllm_lmcache, continuum_lmcache)}${METHODS:+ (METHODS=$METHODS)}: ${#PTS[@]} points, on CPUs $(taskset -cp $$ | awk '{print $NF}'), sid $(ps -o sid= -p $$ | tr -d ' '), GPUs $(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd ' ' -)"
bash baselines/common/run_baselines.sh "${PTS[@]}" < /dev/null &
rb=$!
mem_sampler evaluations/rate/memory_70B_vast4xb_20261217.tsv 60 "$rb" &
sp=$!
renice -n 19 -p "$sp" > /dev/null; ionice -c3 -p "$sp"
# the drive's rates; iomon.py prints the time of day only, so each line is led by its UTC date as it comes (read by
# bash: /usr/bin/awk is mawk, which reads a pipe in blocks); stopped at most 10 s after the runner ends, also when this
# script is killed first (chain.sh's io_start)
nice -n 19 ionice -c3 /usr/bin/python3 -I evaluations/rtx70b/setup/disk_bench/iomon.py nvme0n1 10 \
  > >(while IFS= read -r l; do echo "$(date -u +%F) $l"; done >> evaluations/rate/iomon_70B_vast4xb_20261217.log) 2>&1 &
io=$!
( while kill -0 "$rb" 2> /dev/null; do sleep 10; done; kill "$io" 2> /dev/null ) &
wd=$!
wait "$rb"; rc=$?
kill "$io" "$wd" 2> /dev/null; wait "$sp"
stamp "sweep end (run_baselines rc $rc)"
