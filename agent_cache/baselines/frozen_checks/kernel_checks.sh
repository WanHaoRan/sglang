#!/usr/bin/env bash
# Boot each baseline once with small pools after the kernel pins: run its cache check, then read the kernels it ran.
set -u
AC=/home/wanhr/sglang/agent_cache; RC=$AC/baselines/common/run_check.sh
one() {
  local label=$1; shift
  local before; before=$(ls -d "$AC"/results/2026*_*/ 2>/dev/null | sort)
  echo; echo "=================== $label   $(date -u +%FT%TZ)"
  bash "$RC" "$@"; local rc=$?
  local R; R=$(comm -13 <(echo "$before") <(ls -d "$AC"/results/2026*_*/ | sort) | tail -1); R=${R%/}
  echo "--- exit $rc   run dir: $R"
  echo "--- kernels in server.log:"
  grep -aoE "Using [A-Z_]+ attention backend|Using FlashAttention version [0-9]|Using [A-Za-z ]+ backend on V1 engine|Using [A-Za-z ]+ Unquantized MoE backend|fused_moe/configs/[^ ]+ for MoE layer|Using MoE kernel config from [^ ]+|Fallback to triton version [0-9.]+|'attention_backend': '[a-z0-9_]+'|'moe_runner_backend': '[a-z_]+'" "$R/server.log" | sort | uniq -c
  echo "--- command line:"; grep -oE -- "--attention-config [^ ]+|--moe-backend [a-z_]+|--attention-backend [a-z0-9]+|VLLM_ATTENTION_BACKEND=[A-Z_]+|VLLM_FLASH_ATTN_VERSION=[0-9]" "$R/command.txt" 2>/dev/null | sort -u
  grep -E "^(attention|moe_backend)=" "$R/run.txt" 2>/dev/null
  echo "--- TTFT by check:"; python3 -c "import json, sys; print([(c['check'], round(c['ttft'], 3)) for c in json.load(open(sys.argv[1]))['checks']])" "$R"/check_kernels.json 2>&1 | tail -1
}
H=SERVER_EXTRA=--host=127.0.0.1
one vllm_vanilla vllm_vanilla kernels GPU_KV_TOKENS=100000 CTX=65536 $H -- check_server.py --backend vllm --prompt-tokens 20000 --block-tokens 64 --stage gpu_evicted:150000:recomputed
one vllm_lmcache vllm_lmcache kernels GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 SSD_CAP_GB=200 $H -- check_server.py --backend vllm --prompt-tokens 20000 --block-tokens 256 --stage l1_cpu:150000:cached --stage l2_ssd:400000:cached --metrics http://127.0.0.1:6580/metrics --metric-match 'lookup_hit_l[12]_tokens|l2_load_completed_requests'
one tokencake tokencake kernels GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 $H -- check_server.py --backend tokencake --prompt-tokens 20000 --block-tokens 64 --recompute-tol 0.25 --stage gpu_evicted:150000:recomputed
one continuum_lmcache continuum kernels GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 SSD_CAP_GB=200 POLICY=continuum LMCACHE=on $H -- check_server.py --backend continuum --prompt-tokens 20000 --block-tokens 256 --stage l1_cpu:150000:cached --stage l2_ssd:400000:cached --metrics http://127.0.0.1:30000/metrics --metric-match 'prefix_cache_hits|external'
one sglang_vanilla sglang_vanilla kernels GPU_KV_TOKENS=100000 $H -- check_server.py --backend openai --backend-opt details=on --prompt-tokens 20000 --block-tokens 64 --stage gpu_evicted:150000:recomputed
echo; echo "ALL CHECKS ENDED $(date -u +%FT%TZ)"
