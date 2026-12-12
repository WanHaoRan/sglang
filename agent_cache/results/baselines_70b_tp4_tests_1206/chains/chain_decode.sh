#!/usr/bin/env bash
# The kernel follow-ups' second round (README.md), 2026-12-08, after the author adopted FlashAttention 2 for both
# Continuum arms and settled the check settings: (1) the official checks of continuum, continuum_lmcache and
# vllm_lmcache on the adopted scripts and profile, written to official_checks_1208/ here (checks stay in results/, the
# author's rule of 2026-12-08; evaluations/checks/llama3_3_70b/ keeps the 12-06 record); (2) Continuum's decode speed
# with many long requests at once, FA2 then FlashInfer, at the sweep's pool and context (kernels/decode_level.py).
# About 50 min, GPUs 0 to 3 busy.
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/chains/chain_decode.sh \
#           > /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/tests_driver_decode.log 2>&1 < /dev/null &
#   watch: tail -f /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/tests_driver_decode.log
#   stop: kill -- -<this script's pid> (setsid made it a group leader: the signal reaches check_model.sh and the
#         client too; killing the script alone lets check_model.sh boot its next system), then
#         bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
T=results/baselines_70b_tp4_tests_1206
CK=/sgl-workspace/sglang/agent_cache/$T/kernels
H=/home/wanhr/.local/python312-dev/usr/include
# the box's launch environment (LOG.md section 3.8); Continuum's own (CUDA 12.9, LMCache's rebuilt kernels, the hash
# seed) now comes from the profile through its start script, so none of it is set here
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH HF_HUB_OFFLINE=1 CPATH=$H/python3.12:$H
stamp() { echo "$(date -u +%FT%TZ) $*"; }
quiet_box() {  # what: stop unless the GPUs are idle and the ports free
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
  [ "$used" -lt 100 ] || { stamp "STOP: $used MiB in use on the GPUs before $1"; exit 1; }
  for p in 30000 6555 6580; do
    if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then stamp "STOP: port $p is busy before $1"; exit 1; fi
  done
}
pgrep -f '^bash .*(run_tests|run_baselines|check_model|run_campaigns)\.sh' > /dev/null && { stamp "STOP: a driver is running"; exit 1; }
OUT=/home/wanhr/sglang/agent_cache/$T/official_checks_1208
[ -e "$OUT/summary.txt" ] && { stamp "STOP: $OUT already holds checks"; exit 1; }
quiet_box "the chain"
stamp "chain start; GPUs (index, bus id, memory used MiB):"
nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv,noheader

stamp "(1) official checks: continuum continuum_lmcache vllm_lmcache"
# the engines these checks do not rerun keep their 12-06 rope probes (evaluations/checks/llama3_3_70b/rope/), copied
# here so that check_model.sh's comparison spans every engine
mkdir -p "$OUT/rope"
for e in ours hicache sglang_vanilla vllm_vanilla tokencake; do cp -p evaluations/checks/llama3_3_70b/rope/$e.json "$OUT/rope/"; done
stamp "rope probes copied from the 12-06 checks: $(ls "$OUT/rope" | tr '\n' ' ')"
CHECK_OUT=$OUT bash evaluations/scripts/check_model.sh llama3_3_70b continuum continuum_lmcache vllm_lmcache < /dev/null
stamp "(1) official checks end; summary lines:"
grep -E ": (PASS|FAIL)" "$OUT/summary.txt"

stamp "(2) decode level at the sweep's pool"
set -a; . evaluations/models/llama3_3_70b.env; set +a
for K in FLASH_ATTN2 FLASHINFER; do
  quiet_box "decode $K"
  stamp "decode $K: boot (plain continuum, POLICY=continuum, GPU_KV_TOKENS=$GPU_KV_TOKENS, CTX=$CTX)"
  env CONTINUUM_ATTN_BACKEND=$K POLICY=continuum LMCACHE=off "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" \
    bash baselines/continuum/start_server.sh < /dev/null | tail -7
  [ "${PIPESTATUS[0]}" = 0 ] || { stamp "decode $K: BOOT FAILED"; bash baselines/common/stop_server.sh; continue; }
  R=results/$(cat results/.current_run)
  stamp "decode $K: run $R; client"
  docker exec -e PYTHONDONTWRITEBYTECODE=1 sglang_hicache bash -c "cd $CK && python3 decode_level.py --label $K" \
    > "$T/decode_$K.json"
  stamp "decode $K: client rc $?"
  bash baselines/common/stop_server.sh > /dev/null 2>&1
  cp "$T/decode_$K.json" "$R/decode_$K.json"
  echo "  server's own throughput lines while decoding (vLLM logs every 10 s):"
  LC_ALL=C grep -aoE "Avg generation throughput: [0-9.]+ tokens/s, Running: [0-9]+ reqs, Waiting: [0-9]+ reqs" "$R/server.log" \
    | awk '$7 > 0' | sed 's/^/    /'
  echo "  kernels and graphs in server.log:"
  LC_ALL=C grep -aoE "Using [A-Za-z ]+ backend on V1 engine|Cannot use FA version [0-9]+|cudagraph_mode': <[A-Za-z_.]+: [0-9]+>|'cudagraph_mode': [A-Za-z_.]+|CUDA error: [a-z ]+|no kernel image is available" "$R/server.log" \
    | sort | uniq -c | sed 's/^/    /'
done
stamp "chain end"
