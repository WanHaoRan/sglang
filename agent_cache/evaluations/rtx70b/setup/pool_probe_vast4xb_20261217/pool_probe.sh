#!/usr/bin/env bash
# Copied for the box vast4xb_20261217 from the Vast box's (vast4x_20261216) by new_box_copies.sh, 2026-12-17; B 1600 GiB, settle no.
# Boot one vLLM-based method at a GPU pool of P tokens, read each GPU's memory at idle, stop (LOG.md, 2026-12-16,
# "The GPU pool at TP 4": the author's "use up the GPU memory"). The model profile's flags and context; small host
# tiers (the pool is GPU memory; HOST_GB 30 as check_model.sh, SSD 200 GiB). Not a measured run: nvidia-smi is read
# once the server is READY and idle. Run folder: results/pool_probe_70b_vast4xb_20261217/<method>_<P>/.
#   bash .../pool_probe.sh <vllm_lmcache|continuum_lmcache|tokencake> <P tokens>
set -u
# option (b) (LOG.md, 2026-12-17): the probe and its server on node 0's CPUs, as every later boot on this box
N0=$(cat /sys/devices/system/node/node0/cpulist) || { echo "STOP: no CPU list for node 0"; exit 1; }
[ "$(taskset -cp $$ | awk '{print $NF}')" = "$N0" ] || [ -n "${NODE_REEXEC:-}" ] \
  || NODE_REEXEC=1 exec taskset -c "$N0" bash "$(readlink -f "$0")" "$@"
[ "$(taskset -cp $$ | awk '{print $NF}')" = "$N0" ] || { echo "STOP: the probe runs on CPUs $(taskset -cp $$ | awk '{print $NF}'), not node 0's ($N0)"; exit 1; }
AC=/home/wanhr/sglang/agent_cache
BL=$AC/baselines
m=${1:-}; P=${2:-}
case "$m" in vllm_lmcache|continuum_lmcache|tokencake) ;; *) echo "STOP: method?"; exit 1 ;; esac
[[ "$P" =~ ^[0-9]+$ ]] || { echo "STOP: P?"; exit 1; }
# NCCL's P2P buffers live in GPU memory: probe with the sweep's transport (LOG.md, NCCL)
[ "${NCCL_P2P_LEVEL:-}" = SYS ] || { echo "STOP: export NCCL_P2P_LEVEL=SYS"; exit 1; }
cd "$AC" || exit 1
set -a; . evaluations/models/llama3_3_70b.env; set +a
export GPU_KV_TOKENS=$P HF_HUB_OFFLINE=1
unset VIRTUAL_ENV HF_HOME UV_PYTHON_INSTALL_DIR UV_PYTHON_PREFERENCE UV_LINK_MODE
RP=pool_probe_70b_vast4xb_20261217/${m}_$P
[ -e "results/$RP" ] && { echo "STOP: results/$RP exists"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
[ "$used" -lt 100 ] || { echo "STOP: $used MiB in use on the GPUs"; exit 1; }
docker exec sglang_hicache bash -c 'mkdir -p /mnt/ssd/baselines && find /mnt/ssd/hicache_l3 /mnt/ssd/baselines -mindepth 1 -delete; chown '"$(id -u):$(id -g)"' /mnt/ssd/baselines'
echo "$(date -u +%FT%TZ) probe $m at $P tokens ($((P * KV_BYTES_PER_TOKEN)) B of KV a GPU)"
X="--host=127.0.0.1 ${VLLM_MODEL_FLAGS:-}"
case "$m" in
  vllm_lmcache)      env HOST_GB=30 SSD_CAP_GB=200 RUN_PATH="$RP" SERVER_EXTRA="$X" bash "$BL/vllm_lmcache/start_server.sh" | tail -3 ;;
  continuum_lmcache) env HOST_GB=30 SSD_CAP_GB=200 POLICY=continuum LMCACHE=on RUN_PATH="$RP" SERVER_EXTRA="$X" bash "$BL/continuum/start_server.sh" | tail -3 ;;
  tokencake)         env HOST_GB=30 MODE=offload-agent RUN_PATH="$RP" SERVER_EXTRA="$X" bash "$BL/tokencake/start_server.sh" | tail -3 ;;
esac
rc=${PIPESTATUS[0]}
echo "boot rc=$rc"
if [ "$rc" = 0 ]; then
  sleep 20
  nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total --format=csv,noheader | tee "results/$RP/gpu_idle.csv"
fi
grep -ahoE 'Model loading took [0-9.]+ GiB[^.]*|Initial free memory [0-9.]+ GiB, reserved [0-9.]+ GiB|Graph capturing finished in [0-9]+ secs, took [0-9.]+ GiB|GPU KV cache size: [0-9,]+ tokens|Available KV cache memory: [0-9.]+ GiB|CUDA out of memory[^.]*|OutOfMemoryError[^.]*' \
  "results/$RP/server.log" 2> /dev/null | sort | uniq -c
bash "$BL/common/stop_server.sh" | tail -1
