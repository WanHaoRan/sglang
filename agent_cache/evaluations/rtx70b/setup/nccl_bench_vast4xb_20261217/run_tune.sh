#!/usr/bin/env bash
# Copied for the box vast4xb_20261217 from the Vast box's (vast4x_20261216) by new_box_copies.sh, 2026-12-17; B 1600 GiB, settle no.
# NCCL settings against the defaults' SHM transport over 2 channels (run_all.sh): P2P forced (the GPUs meet only at the
# CPU, PHB, beyond NCCL's default P2P level, though CUDA allows P2P between all four: isAllCudaP2p 1), P2P through the
# copy engines, SHM through the copy engines, and more channels. allreduce_bench.py in the environment named (default
# the SGLang image's), a log a setting: <env>_<setting>.log beside this file. GPUs 0 to 3 idle.
#   bash .../run_tune.sh [sglang_image|vllm_lmcache|tokencake|continuum] [setting ...]
set -u
AC=/home/wanhr/sglang/agent_cache
D=$AC/evaluations/rtx70b/setup/nccl_bench_vast4xb_20261217
CD=/sgl-workspace/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_vast4xb_20261217
e=${1:-sglang_image}; shift
declare -A S=(
  [p2p_sys]="NCCL_P2P_LEVEL=SYS"
  [p2p_sys_ce]="NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1"
  [p2p_sys_ch8]="NCCL_P2P_LEVEL=SYS NCCL_MIN_NCHANNELS=8"
  [shm_ce]="NCCL_SHM_USE_CUDA_MEMCPY=1 NCCL_SHM_MEMCPY_MODE=3"
  [shm_ch8]="NCCL_MIN_NCHANNELS=8"
  [shm_ch16]="NCCL_MIN_NCHANNELS=16"
)
names=("$@"); [ ${#names[@]} -gt 0 ] || names=(p2p_sys p2p_sys_ce p2p_sys_ch8 shm_ce shm_ch8 shm_ch16)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
[ "$used" -lt 100 ] || { echo "STOP: $used MiB in use on the GPUs"; exit 1; }
port=29600
for s in "${names[@]}"; do
  read -r -a kv <<< "${S[$s]}"
  log=$D/${e}_$s.log; port=$((port + 1))
  echo "=== $e $s (${kv[*]}) $(date -u +%FT%TZ)"
  case "$e" in
    sglang_image)
      de=(); for x in "${kv[@]}"; do de+=(-e "$x"); done
      timeout 600 docker exec -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,GRAPH "${de[@]}" sglang_hicache \
        python3 -I "$CD/allreduce_bench.py" "$port" > "$log" 2>&1 ;;
    *)
      timeout 600 env -u VIRTUAL_ENV -u HF_HOME NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH CUDA_VISIBLE_DEVICES=0,1,2,3 \
        "${kv[@]}" "$AC/baselines/$e/.venv/bin/python" -I "$D/allreduce_bench.py" "$port" > "$log" 2>&1 ;;
  esac
  echo "rc=$?"
  grep -ahoE '(allreduce (decode|prefill)|allreduce x160).*' "$log"
  grep -aoE 'via (P2P|SHM|NET)[A-Za-z/_]*' "$log" | sort | uniq -c | sort -rn | head -3
  grep -aoE 'Channel [0-9]+/[0-9]+ : 0 1 2 3' "$log" | tail -1
done
echo "=== done $(date -u +%FT%TZ)"
