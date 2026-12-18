#!/usr/bin/env bash
# Copied for the box vast4xb_20261217 from the Vast box's (vast4x_20261216) by new_box_copies.sh, 2026-12-17; B 1600 GiB, settle no.
# The 4x RTX PRO 6000 box (2026-12-16; evaluations/rtx70b/LOG.md), after the checks and the pool's measurement:
#  1. the check at H: each of the five methods in its own point check_h400/<method>/, its own launcher call (a failure
#     stops only its method), TokenCake first: booted with the sweep's settings (H = 400 GB of host tier over the four
#     ranks, TokenCake's 372.53 GiB too, pinned as 4 x 128 GiB; the SSD budget 1,600 GiB; the profile's GPU pool),
#     cap 48, 600 s of arrivals at 0.125 a second (K = 72). Every 5 s the cgroup's memory into
#     check_h400/memory_<method>.tsv and each GPU's memory into check_h400/gpu_<method>.tsv (a check, not a measured
#     run). check_gate.sh then prints the verdict.
#  2. unified's calibration caps at H (h400/70B_FreeInference/points/n<cap>_s0), each 1 h at 0.125 a second (K = 461),
#     the cgroup's memory every 60 s into h400/memory_n<cap>.tsv; no nvidia-smi during them. On this box nothing rests
#     before a boot (settle no: the drive's writes hold; LOG.md, 2026-12-17).
# Adapted from results/host_trial_70b_1208/staged_changes/chain_after_trial.sh for the Vast box: the cgroup's limit
# instead of a node's for what fits, the native image behind /usr/local/bin/docker, TokenCake unpatched at
# CPU_GIB_MAX=400 (uncapped; the author, 2026-12-17), SSD budgets set per method, NCCL_P2P_LEVEL=SYS. This box has two
# NUMA nodes, the GPUs on node 0: the author's option (b) (LOG.md, 2026-12-17) runs the chain and all it starts on
# node 0's CPUs, and every point carries HOST_TIER_NODE=0, so run_baselines.sh checks that bind and makes room on
# node 0 before each boot. Node 0's free memory then decides where a tier lands: a spill to node 1 is recorded (the
# per-node columns, the gate's lines), not stopped (the author, about 03:23Z). Beside each point, the drive's rates
# every 10 s (iomon.py; LOG.md: iomon beside every step), each line dated: check_h400/iomon_<method>.log and
# h400/iomon_n<cap>.log.
# A failed check does not stop the caps. Relaunch after an interruption: the same command (finished points are
# skipped; move the interrupted method's run folder and driver log aside first).
#   host: bash -c 'setsid nohup bash /home/wanhr/sglang/agent_cache/results/calib_70b_vast4xb_20261217/chain.sh <cap> ... \
#           >> /home/wanhr/sglang/agent_cache/results/calib_70b_vast4xb_20261217/chain.log 2>&1 < /dev/null &'
#   (no caps: the check alone; METHODS="<method> ..." in its environment: those checks alone, METHODS=none: no check,
#   the gate and the caps). Its shell must export NCCL_P2P_LEVEL=SYS and HF_HUB_OFFLINE=1, with Vast's HF_HOME,
#   VIRTUAL_ENV and UV_* unset; bash -c, since zsh runs a `&` job at nice 5.
#   stop: kill this script and run_baselines.sh, docker exec sglang_hicache pkill -f "[r]eplay_", then
#         bash baselines/common/stop_server.sh; docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
set -u
# option (b): this script and all it starts on node 0's CPUs; started elsewhere, it starts itself again under taskset
NODE=0; NCPUS=$(cat /sys/devices/system/node/node$NODE/cpulist) || { echo "$(date -u +%FT%TZ) STOP: no CPU list for node $NODE"; exit 1; }
[ "$(taskset -cp $$ | awk '{print $NF}')" = "$NCPUS" ] || [ -n "${NODE_REEXEC:-}" ] \
  || NODE_REEXEC=1 exec taskset -c "$NCPUS" bash "$(readlink -f "$0")" "$@"
cd /home/wanhr/sglang/agent_cache
stamp() { echo "$(date -u +%FT%TZ) $*"; }
H=400; R=100; B=1600; TC_GIB=400
SETTLE_S=600; SETTLE_PROBE=evaluations/rtx70b/setup/disk_bench/page_files.py
D=results/calib_70b_vast4xb_20261217
ENGINE=engine_tp_20261206
PROFILE=evaluations/models/llama3_3_70b.env
CAPS="$*"
for c in $CAPS; do case "$c" in 8|12|16|24|32|40|48|56|64|96|128) ;; *) stamp "STOP: a cap is 8, 12, 16, 24, 32, 40, 48, 56, 64, 96 or 128 (got $c)"; exit 1 ;; esac; done
[ -d "frozen/$ENGINE/python" ] || { stamp "STOP: no frozen/$ENGINE"; exit 1; }
others=$(pgrep -f '(^|/)bash .*(run_tests|run_baselines|check_model|run_campaigns|chain[a-z_]*|sweep_70B)\.sh')
anc=" $$ "; p=$$
while p=$(awk '/^PPid:/ {print $2}' "/proc/$p/status" 2> /dev/null) && [ -n "$p" ] && [ "$p" -gt 1 ]; do anc+="$p "; done
others=$(for q in $others; do case "$anc" in *" $q "*) ;; *) echo "$q" ;; esac; done)
[ -z "$others" ] || { stamp "STOP: a driver is running (pids $(echo $others))"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
[ "$used" -lt 100 ] || { stamp "STOP: $used MiB in use on the GPUs"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx sglang_hicache || { stamp "STOP: the container is not up"; exit 1; }
[ "${NCCL_P2P_LEVEL:-}" = SYS ] || { stamp "STOP: export NCCL_P2P_LEVEL=SYS (LOG.md, NCCL)"; exit 1; }
[ "$(docker exec sglang_hicache printenv NCCL_P2P_LEVEL)" = SYS ] || { stamp "STOP: the container lacks NCCL_P2P_LEVEL=SYS"; exit 1; }
[ "${HF_HUB_OFFLINE:-}" = 1 ] || { stamp "STOP: export HF_HUB_OFFLINE=1"; exit 1; }
[ -z "${HF_HOME:-}${VIRTUAL_ENV:-}${UV_PYTHON_INSTALL_DIR:-}" ] || { stamp "STOP: unset HF_HOME, VIRTUAL_ENV and the UV_ variables"; exit 1; }
[ "$(taskset -cp $$ | awk '{print $NF}')" = "$NCPUS" ] || { stamp "STOP: the chain runs on CPUs $(taskset -cp $$ | awk '{print $NF}'), not node $NODE's ($NCPUS)"; exit 1; }
grep -q -- '--mem-fraction-static' "$PROFILE" || { stamp "STOP: the profile's SGLang flags have no --mem-fraction-static (the pool's measurement)"; exit 1; }
# TokenCake unpatched: its checkout at setup.sh's commit with no change to a tracked file
tc=baselines/tokencake/src/TokenCake
[ "$(git -C $tc rev-parse HEAD)" = "$(awk -F'[= ]' '/^COMMIT=/ {print $2}' baselines/tokencake/setup.sh)" ] \
  && [ -z "$(git -C $tc status --porcelain --untracked-files=no)" ] || { stamp "STOP: TokenCake's checkout is not setup.sh's commit, clean"; exit 1; }
P=$(awk -F= '$1 == "GPU_KV_TOKENS" {print $2}' "$PROFILE")
stamp "GPU pool $P tokens (profile), H $H GB, SSD budget $B GiB, host tiers on node $NODE (the chain on CPUs $(taskset -cp $$ | awk '{print $NF}')), GPUs $(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd ' ' -)"

# write a point once (make_cell.py writes under evaluations/<study>; this study climbs back to results/, and the paths
# it records lose the climb). Each line's tiers: SGLang's --hicache-size and Continuum's HOST_GB and SSD_CAP_GB are a
# rank's (worker's), vLLM + LMCache's HOST_GB the total and its SSD_CAP_GB GiB, TokenCake's HOST_GB the total capped at
# CPU_GIB_MAX GiB; the SGLang L3's budget is settings.env's L3_BUDGET_GIB (run_baselines.sh)
make_point() {  # study, cap, sessions, wall s, systems, settle (yes: the drive rests before each boot)
  local study=$1 cap=$2 k=$3 wall=$4 systems=$5 settle=$6 pt=$1/70B_FreeInference/points/n$2_s0
  if [ ! -f "$pt/queue.txt" ]; then
    python3 -B evaluations/scripts/make_cell.py --model llama3_3_70b --column swe-bench --cap "$cap" --seed 0 \
        --study "../$study" --sessions "$k" --wall-s "$wall" --systems "$systems" --order fixed > /dev/null \
      && sed -i -e 's#evaluations/\.\./results/#results/#g' -e 's/^RATE=.*/RATE=0.125/' -e "s/^HOST_GB=.*/HOST_GB=$R/" \
           "$pt/settings.env" \
      && echo "L3_BUDGET_GIB=$B" >> "$pt/settings.env" \
      && echo "HOST_TIER_NODE=$NODE" >> "$pt/settings.env" \
      && { [ "$settle" != yes ] || printf 'DISK_SETTLE_S=%s\nDISK_SETTLE_PROBE=%s\n' "$SETTLE_S" "$SETTLE_PROBE" >> "$pt/settings.env"; } \
      && sed -i -E -e "/^(unified|sglang_hicache) /s/\$/ --hicache-size $R/" -e "/^unified /s/engine_main1f68_20261201/$ENGINE/" \
           -e "/^continuum_lmcache /s/\$/ HOST_GB=$R SSD_CAP_GB=$((B / 4))/" -e "/^vllm_lmcache /s/\$/ HOST_GB=$H SSD_CAP_GB=$B/" \
           -e "/^tokencake /s/\$/ HOST_GB=$H CPU_GIB_MAX=$TC_GIB/" "$pt/queue.txt" \
      || { stamp "STOP: could not write $pt"; return 1; }
  fi
  check_point "$pt" "$study" "$cap" "$k" "$wall" "$systems" "$settle"
}

check_point() {  # point, study, cap, sessions, wall s, systems, settle: the settings and every line's tiers, as above
  local pt=$1 study=$2 cap=$3 k=$4 wall=$5 systems=$6 settle=$7 bad=0 label want
  echo "$pt: $(grep -E '^(RATE|CAP|HOST_GB|DURATION|SEED|RUNS|L3_BUDGET_GIB|DISK_SETTLE_S|HOST_TIER_NODE)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u | tr '\n' ' ')"
  if [ "$settle" = yes ]; then
    grep -q "^DISK_SETTLE_S=$SETTLE_S\$" "$pt/settings.env" && grep -q "^DISK_SETTLE_PROBE=$SETTLE_PROBE\$" "$pt/settings.env" || bad=1
  else
    ! grep -q '^DISK_SETTLE' "$pt/settings.env" || bad=1
  fi
  [ -f "$SETTLE_PROBE" ] || bad=1
  grep -q '^RATE=0.125$' "$pt/settings.env" && grep -q "^HOST_GB=$R\$" "$pt/settings.env" && grep -q "^DURATION=$wall\$" "$pt/settings.env" \
    && grep -q "^CAP=$cap\$" "$pt/settings.env" && grep -q '^SEED=0$' "$pt/settings.env" && grep -q "^L3_BUDGET_GIB=$B\$" "$pt/settings.env" \
    && grep -q "^RUNS=$study/70B_FreeInference\$" "$pt/settings.env" && ! grep -q 'evaluations/\.\.' "$pt/settings.env" \
    && grep -q "^HOST_TIER_NODE=$NODE\$" "$pt/settings.env" \
    && [ "$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u)" = "--trees,$k" ] \
    && [ "$(grep -vE '^(#|$)' "$pt/queue.txt" | cut -d' ' -f1 | sort | paste -sd, -)" = "$(tr , '\n' <<< "$systems" | sort | paste -sd, -)" ] \
    || bad=1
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
    if grep -E "^$label " "$pt/queue.txt" | grep -qE -- "$want"; then echo "  $label: ok"; else echo "  $label: NOT $want"; bad=1; fi
  done < "$pt/queue.txt"
  [ "$bad" = 0 ] || { stamp "STOP: $pt is not as intended"; return 1; }
}

# the cgroup's memory (GB): in use, anon, shmem, file pages less shmem (page cache), kernel, held (in use less the page
# cache: what reclaim cannot take back), the limit's headroom over held; its OOM kills; then, this box having two NUMA
# nodes, the cgroup's anon, shmem and file on node 0 and node 1 (memory.numa_stat) and each node's free memory, the
# host's (all tenants'); every <s> s while the runner lives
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

# each GPU's memory in use (MiB), every <s> s while the runner lives (the checks only)
gpu_sampler() {  # file, seconds, runner pid
  local f=$1 s=$2 pid=$3
  [ -s "$f" ] || printf 'utc\tgpu0\tgpu1\tgpu2\tgpu3\n' > "$f"
  while kill -0 "$pid" 2> /dev/null; do
    echo "$(date -u +%FT%TZ)	$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd '\t' -)" >> "$f"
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

# the drive's rates (evaluations/rtx70b/setup/disk_bench/iomon.py) every 10 s into <file>, each line led by its UTC date
# (iomon.py prints the time of day only), until 10 s at most after the runner's end, also when this script is killed
# first (the §4.2 monitor once ran on after its test: LOG.md, "A record mistake")
io_start() {  # file, runner pid
  local io
  nice -n 19 ionice -c3 /usr/bin/python3 -I evaluations/rtx70b/setup/disk_bench/iomon.py nvme0n1 10 \
    > >(awk '{print strftime("%F", systime(), 1), $0; fflush()}' >> "$1") 2>&1 &
  io=$!
  ( while kill -0 "$2" 2> /dev/null; do sleep 10; done; kill "$io" 2> /dev/null ) &
}

run_point() {  # point, memory file, memory seconds, GPU file or "" (none); the drive's rates beside the memory file
  local rb sp gp="" rc il=${2%/*}/iomon_${2##*/memory_}
  if finished "$1"; then echo "  every method of $1 is done: skipped"; return 0; fi
  bash baselines/common/run_baselines.sh "$PWD/$1" < /dev/null &
  rb=$!
  mem_sampler "$2" "$3" "$rb" &
  sp=$!
  renice -n 19 -p "$sp" > /dev/null; ionice -c3 -p "$sp"
  io_start "${il%.tsv}.log" "$rb"
  if [ -n "$4" ]; then
    gpu_sampler "$4" 5 "$rb" &
    gp=$!
    renice -n 19 -p "$gp" > /dev/null; ionice -c3 -p "$gp"
  fi
  wait "$rb"; rc=$?
  wait "$sp"; [ -n "$gp" ] && wait "$gp"
  return "$rc"
}

CK=$D/check_h$H
# METHODS (env): the checks to run, in order; a later launch with the rest skips the finished ones
METHODS=${METHODS:-tokencake vllm_lmcache continuum_lmcache sglang_hicache unified}
[ "$METHODS" = none ] && METHODS=""
for m in $METHODS; do case "$m" in tokencake|vllm_lmcache|continuum_lmcache|sglang_hicache|unified) ;; *) stamp "STOP: no method $m"; exit 1 ;; esac; done
for m in $METHODS; do
  make_point "$CK/$m" 48 72 600 "$m" no || exit 1
done
for c in $CAPS; do
  make_point "$D/h$H" "$c" 461 3600 unified no || exit 1
done

stamp "check start"
for m in $METHODS; do
  P1=$CK/$m/70B_FreeInference/points/n48_s0
  stamp "check $m: $P1"
  run_point "$P1" "$CK/memory_$m.tsv" 5 "$CK/gpu_$m.tsv"
  stamp "check $m end (run_baselines rc $?)"
done
bash "$D/check_gate.sh"
for c in $CAPS; do
  P2=$D/h$H/70B_FreeInference/points/n${c}_s0
  stamp "cap $c start: $P2"
  run_point "$P2" "$D/h$H/memory_n$c.tsv" 60 ""
  stamp "cap $c end (run_baselines rc $?)"
done
stamp "chain end"
