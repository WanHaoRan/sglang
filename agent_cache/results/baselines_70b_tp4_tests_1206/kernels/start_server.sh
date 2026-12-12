#!/usr/bin/env bash
# Boot Continuum (vllm-continuum, the authors' vLLM 0.10.2 fork) on the host and wait until it is ready, with
# LMCache 0.3.6 attached in-process for the CPU and SSD tiers, as its README's "Continuum Scheduling Mode ... With
# CPU offload" (LMCacheConnectorV1 with LMCache's environment configuration).
#
#   host: bash /home/wanhr/sglang/agent_cache/baselines/continuum/start_server.sh
#
# Knobs (environment):
#   POLICY (continuum: --scheduling-policy continuum | fcfs: the fork's "Original vLLM mode", its own stock base)
#   LMCACHE (on | off: GPU only), HOST_GB (160: LMCache's CPU tier), SSD_CAP_GB (1800: its disk tier, LRU-evicted;
#   0 = no disk tier), ODIRECT (true), CHUNK (256, LMCache's default), GPU_KV_TOKENS (668096), MAX_SEQS (64),
#   BATCH_TOKENS (8192), CTX (262144), MEM_CAP_GB, SERVER_EXTRA, VENV (this directory's .venv, built by setup.sh).
# Kernels are pinned to the level of our SGLang arms, FlashAttention 3 and Triton fused MoE (baselines/FROZEN.md).
# The client sends job_id, is_last_step and this_func_call (baselines/common/backends.py, ContinuumBackend).
# Continuum writes its per-job record (scheduler_timestamps) into the run dir at shutdown (RUN_OUTPUT_DIR).
# The disk tier /mnt/ssd/baselines/lmcache_inproc is not wiped here; run_baselines.sh wipes it before each arm.
# Stop with: bash agent_cache/baselines/common/stop_server.sh
set -uo pipefail
HERE=/home/wanhr/sglang/agent_cache/baselines/continuum  # test copy: the baseline's own folder
. "$HERE/../common/lib.sh"
# test copy: TEST_ATTN picks Continuum's attention kernel: FLASH_ATTN2 (FlashAttention 2, vLLM 0.10.2's own
# default on sm_120: the fork's vllm/platforms/cuda.py:334-364 picks FlashAttention, its
# vllm/attention/utils/fa_utils.py:36-60 version 2 off Hopper) or TRITON (its Triton backend); both keep
# FlashAttention's KV layout. lib.sh's own check passes first, on the profile's ATTN_BACKEND=FLASHINFER.
case "${TEST_ATTN:-}" in
  FLASH_ATTN2) BL_ATTN=FLASH_ATTN2 BL_ATTN_LABEL="FLASH_ATTN fa2" ;;
  TRITON)      BL_ATTN=TRITON BL_ATTN_LABEL="TRITON_ATTN_VLLM_V1" ;;
  "") ;;
  *) echo "STOP: TEST_ATTN is FLASH_ATTN2 or TRITON (got $TEST_ATTN)"; exit 1 ;;
esac
VENV=${VENV:-$HERE/.venv}
[ -x "$VENV/bin/vllm" ] || { echo "STOP: no Continuum build in $VENV (bash $HERE/setup.sh)"; exit 1; }
POLICY=${POLICY:-continuum}; LMCACHE=${LMCACHE:-on}
HOST_GB=${HOST_GB:-160}; SSD_CAP_GB=${SSD_CAP_GB:-1800}; ODIRECT=${ODIRECT:-true}; CHUNK=${CHUNK:-256}
# HOST_GB is decimal GB, as SGLang's --hicache-size (160 GB = 1,627,648 tokens); LMCache sizes in GiB (1024**3)
HOST_GIB=$(awk -v g="$HOST_GB" 'BEGIN { printf "%.2f", g * 1e9 / 2^30 }')
L2_DIR=/mnt/ssd/baselines/lmcache_inproc
KV_BYTES=$((BL_GPU_KV_TOKENS * BL_KV_BYTES_PER_TOKEN))
case "$POLICY" in continuum|fcfs) ;; *) echo "STOP: POLICY is continuum or fcfs (got $POLICY)"; exit 1 ;; esac

ARGS=(
  serve "$BL_MODEL" --host 0.0.0.0 --port "$BL_PORT" --max-model-len "${CTX:-262144}"
  # as the other vLLM baselines: the same GPU KV pool in bytes as SGLang's, and its batching limits
  --kv-cache-memory-bytes "$KV_BYTES" --max-num-batched-tokens "${BATCH_TOKENS:-8192}" --max-num-seqs "${MAX_SEQS:-64}"
  --enable-prompt-tokens-details --generation-config vllm
  --scheduling-policy "$POLICY"
)
ENVV=(VLLM_LOGGING_LEVEL=INFO PATH="$VENV/bin:$PATH" VIRTUAL_ENV="$VENV")
# FlashAttention 3, vLLM 0.10.2's own pick on this H200, pinned (it asserts FA3 is supported). Its MoE needs no pin:
# an unquantized MoE has only the Triton fused_moe path on CUDA in 0.10.2, and this venv has no FlashInfer.
# ATTN_BACKEND=FLASHINFER (common/lib.sh): FlashInfer's FA2 template; the venv then needs flashinfer-python==0.3.0.
case "$BL_ATTN" in
  FLASH_ATTN) ENVV+=(VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=3)
              ATTN_WANT="Flash Attention; version 3 by VLLM_FLASH_ATTN_VERSION, not logged" ;;
  FLASHINFER) ENVV+=(VLLM_ATTENTION_BACKEND=FLASHINFER VLLM_USE_FLASHINFER_SAMPLER=0)
              ATTN_WANT="FlashInfer" ;;
  FLASH_ATTN2) ENVV+=(VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=2 VLLM_USE_FLASHINFER_SAMPLER=0)
              ATTN_WANT="Flash Attention, version 2" ;;
  TRITON)     ENVV+=(VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1 VLLM_USE_FLASHINFER_SAMPLER=0)
              ATTN_WANT="Triton" ;;
esac
if [ "$LMCACHE" = on ]; then
  ARGS+=(--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}')
  # LMCache 0.3.6 reads its configuration from LMCACHE_* variables (lmcache/v1/config.py); sizes in GB
  ENVV+=(LMCACHE_CHUNK_SIZE="$CHUNK" LMCACHE_LOCAL_CPU=True LMCACHE_MAX_LOCAL_CPU_SIZE="$HOST_GIB")
  if [ "$SSD_CAP_GB" != 0 ]; then
    mkdir -p "$L2_DIR" || { echo "STOP: cannot create $L2_DIR"; exit 1; }
    ENVV+=(LMCACHE_LOCAL_DISK="file://$L2_DIR/" LMCACHE_MAX_LOCAL_DISK_SIZE="$SSD_CAP_GB"
           LMCACHE_EXTRA_CONFIG="{\"use_odirect\": $ODIRECT}")
  fi
fi
read -r -a EXTRA <<< "${SERVER_EXTRA:-}"
ARGS+=("${EXTRA[@]}")

RUN=$(bl_new_run "continuum_${POLICY}$([ "$LMCACHE" = on ] && echo _lmcache)") || exit 1
ENVV+=(RUN_OUTPUT_DIR="$RUN")
VERSIONS=$("$VENV/bin/python" -c "import importlib.metadata as m; print('vllm=' + m.version('vllm')); print('lmcache=' + m.version('lmcache')); print('transformers=' + m.version('transformers'))" 2>/dev/null)
FORK=$(git -C "$HERE/src/vllm-continuum" rev-parse --short HEAD 2>/dev/null)
PATCHED=$(git -C "$HERE/src/vllm-continuum" diff --stat 2>/dev/null | tail -1)
echo "system: continuum (fork $FORK; ${PATCHED:-unpatched})  policy: $POLICY  LMCache: $LMCACHE (CPU $HOST_GB GB = $HOST_GIB GiB, disk ${SSD_CAP_GB} GB)  run dir: $RUN"
bl_launch "$RUN" "${ENVV[@]}" -- "$VENV/bin/vllm" "${ARGS[@]}"
printf 'system=continuum\npolicy=%s\nlmcache=%s\nfork_commit=%s\nfork_diff=%s\n%s\nmodel=%s\ngpu_kv_tokens=%s\ngpu_kv_bytes=%s\nbatch_tokens=%s\nmax_seqs=%s\nhost_gb=%s\nssd_cap_gb=%s\nssd_dir=%s\nodirect=%s\nchunk=%s\nattention='"$BL_ATTN_LABEL"'\nmoe_backend=triton\nmem_cap_gb=%s\nstarted_utc=%s\nserver_extra=%s\n' \
  "$POLICY" "$LMCACHE" "$FORK" "${PATCHED:-none}" "$VERSIONS" "$BL_MODEL" "$BL_GPU_KV_TOKENS" "$KV_BYTES" \
  "${BATCH_TOKENS:-8192}" "${MAX_SEQS:-64}" "$HOST_GB" "$SSD_CAP_GB" "$L2_DIR" "$ODIRECT" "$CHUNK" "${MEM_CAP_GB:-none}" \
  "$(date -u +%FT%TZ)" "${SERVER_EXTRA:-}" > "$RUN/run.txt"
echo "launched: pid $(cat "$RUN/server.pid")   (watch: tail -f $RUN/server.log)"
bl_wait_ready "$RUN" 1800 || { bl_stop; exit 1; }

# startup facts, each labelled
echo "versions:         $(echo "$VERSIONS" | tr '\n' ' ')"
echo "GPU KV cache:     $(grep -aoE 'GPU KV cache size: [0-9,]+ tokens' "$RUN/server.log" | head -1)   (want $BL_GPU_KV_TOKENS tokens)"
echo "attention:        $(grep -aoE 'Using [A-Za-z ]+ backend on V1 engine' "$RUN/server.log" | head -1)   (want $ATTN_WANT)"
echo "MoE kernel:       $(grep -aoE 'fused_moe/configs/[^ ]+ for MoE layer' "$RUN/server.log" | head -1)   (want the Triton fused_moe H200 config)"
echo "policy:          $(grep -aoE "'scheduling_policy': '[a-z]+'" "$RUN/server.log" | head -1)   (want $POLICY; absent when fcfs, vLLM's default)"
echo "LMCache:          $(grep -aoE "LMCache[^\n]{0,40}(initialized|Initializing|engine)[^\n]{0,60}" "$RUN/server.log" | head -1)"
