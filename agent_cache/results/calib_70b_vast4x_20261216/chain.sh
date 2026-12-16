#!/usr/bin/env bash
# The 4x RTX PRO 6000 box (2026-12-16; evaluations/rtx70b/LOG.md), after the checks and the pool's measurement:
#  1. the check at H: each of the five methods in its own point check_h400/<method>/, its own launcher call (a failure
#     stops only its method), TokenCake first: booted with the sweep's settings (H = 400 GB of host tier over the four
#     ranks, TokenCake's closest size 256 GiB, the SSD budget 1,600 GiB, the profile's GPU pool), cap 48, 600 s of
#     arrivals at 0.125 a second (K = 72). Every 5 s the cgroup's memory into check_h400/memory_<method>.tsv and each
#     GPU's memory into check_h400/gpu_<method>.tsv (a check, not a measured run). check_gate.sh then prints the verdict.
#  2. unified's calibration caps at H (h400/70B_FreeInference/points/n<cap>_s0), each 1 h at 0.125 a second (K = 461),
#     the cgroup's memory every 60 s into h400/memory_n<cap>.tsv; no nvidia-smi during them. Each boots after the drive
#     rests (run_baselines.sh's DISK_SETTLE_S=600 and DISK_SETTLE_PROBE; LOG.md, "The disk"), the checks without it.
# Adapted from results/host_trial_70b_1208/staged_changes/chain_after_trial.sh for this box: one NUMA node (no bind),
# the cgroup's limit instead of a node's, the native image behind /usr/local/bin/docker, TokenCake unpatched at
# CPU_GIB_MAX=256 (the author's "closest available size"), SSD budgets set per method, NCCL_P2P_LEVEL=SYS.
# A failed check does not stop the caps. Relaunch after an interruption: the same command (finished points are
# skipped; move the interrupted method's run folder and driver log aside first).
#   host: bash -c 'setsid nohup bash /home/wanhr/sglang/agent_cache/results/calib_70b_vast4x_20261216/chain.sh <cap> ... \
#           >> /home/wanhr/sglang/agent_cache/results/calib_70b_vast4x_20261216/chain.log 2>&1 < /dev/null &'
#   (no caps: the check alone; METHODS="<method> ..." in its environment: those checks alone, METHODS=none: no check,
#   the gate and the caps). Its shell must export NCCL_P2P_LEVEL=SYS and HF_HUB_OFFLINE=1, with Vast's HF_HOME,
#   VIRTUAL_ENV and UV_* unset; bash -c, since zsh runs a `&` job at nice 5.
#   stop: kill this script and run_baselines.sh, docker exec sglang_hicache pkill -f "[r]eplay_", then
#         bash baselines/common/stop_server.sh; docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
stamp() { echo "$(date -u +%FT%TZ) $*"; }
H=400; R=100; B=1600; TC_GIB=256
SETTLE_S=600; SETTLE_PROBE=evaluations/rtx70b/setup/disk_bench/page_files.py
D=results/calib_70b_vast4x_20261216
ENGINE=engine_tp_20261206
PROFILE=evaluations/models/llama3_3_70b.env
CAPS="$*"
for c in $CAPS; do case "$c" in 12|16|24|32|48|64|96|128) ;; *) stamp "STOP: a cap is 12, 16, 24, 32, 48, 64, 96 or 128 (got $c)"; exit 1 ;; esac; done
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
grep -q -- '--mem-fraction-static' "$PROFILE" || { stamp "STOP: the profile's SGLang flags have no --mem-fraction-static (the pool's measurement)"; exit 1; }
# TokenCake unpatched: its checkout at setup.sh's commit with no change to a tracked file
tc=baselines/tokencake/src/TokenCake
[ "$(git -C $tc rev-parse HEAD)" = "$(awk -F'[= ]' '/^COMMIT=/ {print $2}' baselines/tokencake/setup.sh)" ] \
  && [ -z "$(git -C $tc status --porcelain --untracked-files=no)" ] || { stamp "STOP: TokenCake's checkout is not setup.sh's commit, clean"; exit 1; }
P=$(awk -F= '$1 == "GPU_KV_TOKENS" {print $2}' "$PROFILE")
stamp "GPU pool $P tokens (profile), H $H GB, SSD budget $B GiB, GPUs $(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd ' ' -)"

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
  echo "$pt: $(grep -E '^(RATE|CAP|HOST_GB|DURATION|SEED|RUNS|L3_BUDGET_GIB|DISK_SETTLE_S)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt" | sort -u | tr '\n' ' ')"
  if [ "$settle" = yes ]; then
    grep -q "^DISK_SETTLE_S=$SETTLE_S\$" "$pt/settings.env" && grep -q "^DISK_SETTLE_PROBE=$SETTLE_PROBE\$" "$pt/settings.env" || bad=1
  else
    ! grep -q '^DISK_SETTLE' "$pt/settings.env" || bad=1
  fi
  [ -f "$SETTLE_PROBE" ] || bad=1
  grep -q '^RATE=0.125$' "$pt/settings.env" && grep -q "^HOST_GB=$R\$" "$pt/settings.env" && grep -q "^DURATION=$wall\$" "$pt/settings.env" \
    && grep -q "^CAP=$cap\$" "$pt/settings.env" && grep -q '^SEED=0$' "$pt/settings.env" && grep -q "^L3_BUDGET_GIB=$B\$" "$pt/settings.env" \
    && grep -q "^RUNS=$study/70B_FreeInference\$" "$pt/settings.env" && ! grep -q 'evaluations/\.\.' "$pt/settings.env" \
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
# cache: what reclaim cannot take back), the limit's headroom over held; its OOM kills; every <s> s while the runner lives
mem_sampler() {  # file, seconds, runner pid
  local f=$1 s=$2 pid=$3
  [ -s "$f" ] || printf 'utc\tcurrent\tanon\tshmem\tcache\tkernel\theld\theadroom\toom_kill\n' > "$f"
  while kill -0 "$pid" 2> /dev/null; do
    awk -v t="$(date -u +%FT%TZ)" -v cur="$(cat /sys/fs/cgroup/memory.current)" -v max="$(cat /sys/fs/cgroup/memory.max)" \
        -v oom="$(awk '$1 == "oom_kill" {print $2}' /sys/fs/cgroup/memory.events)" \
      '{v[$1] = $2} END {g = 1e9; cache = v["file"] - v["shmem"]; held = cur - cache
        printf "%s\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%d\n", t, cur / g, v["anon"] / g, v["shmem"] / g, cache / g, v["kernel"] / g, held / g, (max - held) / g, oom}' \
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

run_point() {  # point, memory file, memory seconds, GPU file or "" (none)
  local rb sp gp="" rc
  if finished "$1"; then echo "  every method of $1 is done: skipped"; return 0; fi
  bash baselines/common/run_baselines.sh "$PWD/$1" < /dev/null &
  rb=$!
  mem_sampler "$2" "$3" "$rb" &
  sp=$!
  renice -n 19 -p "$sp" > /dev/null; ionice -c3 -p "$sp"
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
  make_point "$D/h$H" "$c" 461 3600 unified yes || exit 1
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
