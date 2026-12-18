#!/usr/bin/env bash
# Copied for the box vast4xb_20261217 from the Vast box's (vast4x_20261216) by new_box_copies.sh, 2026-12-17; B 1600 GiB, settle no.
# allreduce_bench.py in each method's environment, at NCCL's defaults and with P2P off (NCCL then goes through host
# memory, its SHM transport), with NCCL's INIT and GRAPH logs for the transport it picked. One log a run beside this
# file: <env>_<setting>.log. GPUs 0 to 3 must be idle. About 10 min.
#   bash -c 'bash .../nccl_bench/run_all.sh > .../nccl_bench/run_all.out 2>&1'
set -u
AC=/home/wanhr/sglang/agent_cache
D=$AC/evaluations/rtx70b/setup/nccl_bench_vast4xb_20261217
CD=/sgl-workspace/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_vast4xb_20261217
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
[ "$used" -lt 100 ] || { echo "STOP: $used MiB in use on the GPUs"; exit 1; }
port=29561
run() {  # env label, setting label, then NCCL_* assignments
  local e=$1 s=$2; shift 2
  local log=$D/${e}_$s.log
  port=$((port + 1))
  echo "=== $e $s ($*) $(date -u +%FT%TZ)"
  case "$e" in
    sglang_image)
      local de=(); for kv in "$@"; do de+=(-e "$kv"); done
      # container.env now sets NCCL_P2P_LEVEL=SYS (added after the Vast box's bench); drop it so default means NCCL's
      docker exec -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,GRAPH "${de[@]}" sglang_hicache \
        env -u NCCL_P2P_LEVEL python3 -I "$CD/allreduce_bench.py" "$port" > "$log" 2>&1 ;;
    *)
      env -u VIRTUAL_ENV -u HF_HOME NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH CUDA_VISIBLE_DEVICES=0,1,2,3 "$@" \
        "$AC/baselines/$e/.venv/bin/python" -I "$D/allreduce_bench.py" "$port" > "$log" 2>&1 ;;
  esac
  echo "rc=$?"
  grep -E '^(python|allreduce|gemm)' "$log"
  grep -aoE 'via (P2P|SHM|NET)[^ ]*' "$log" | sort | uniq -c | sort -rn | head -4
}
for e in sglang_image vllm_lmcache tokencake continuum; do
  run "$e" default
  run "$e" p2p_off NCCL_P2P_DISABLE=1
done
echo "=== done $(date -u +%FT%TZ)"
