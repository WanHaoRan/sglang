#!/usr/bin/env bash
# Check boots of one model on every system before its matrix runs (EVAL_PLAN.md section 5.2). For each system: boot with
# small pools and the model profile, run its correctness check (check_server.py with the tier stages of
# baselines/frozen_checks/kernel_checks.sh and the baselines' READMEs), probe the rope scaling (check_rope.py), read the
# kernels its server logged, stop it. Then compare the probes across engines against a control without the override.
#
#   host: bash /home/wanhr/sglang/agent_cache/evaluations/scripts/check_model.sh <profile> [system ...]
#     <profile>  a file evaluations/models/<profile>.env, e.g. qwen3_14b
#     systems    ours hicache sglang_vanilla vllm_vanilla vllm_lmcache continuum continuum_lmcache tokencake (default: all)
#     OURS_ENGINE (env) names the frozen engine copy our arm boots (default engine_main1f68_20261201)
#   Takes about 5 to 8 min a system; GPU busy. Watch: tail -f evaluations/checks/<profile>/check_model.log
#   Stop: pkill -f "[c]heck_model.sh"; then bash baselines/common/stop_server.sh and
#         docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
# Output under evaluations/checks/<profile>/: <system>.log (boot tail, check, probe, kernels), rope/<system>.json,
# summary.txt (appended: one PASS/FAIL line a system per run, then the cross-engine rope comparison). The SSD stores
# are wiped first.
set -uo pipefail
AC=/home/wanhr/sglang/agent_cache
CAC=/sgl-workspace/sglang/agent_cache
BL=$AC/baselines
BOX=sglang_hicache
[ $# -ge 1 ] || { echo "STOP: name a model profile (evaluations/models/<profile>.env)"; exit 1; }
M=$1; shift
P=$AC/evaluations/models/$M.env
[ -s "$P" ] || { echo "STOP: no model profile $P"; exit 1; }
set -a; . "$P"; set +a
# CHECK_OUT (env): the folder for the logs, rope probes and summary.txt (default evaluations/checks/<profile>); it must
# lie under agent_cache/, which the container sees as $CAC
OUT=${CHECK_OUT:-$AC/evaluations/checks/$M}
case "$OUT" in "$AC"/*) ;; *) echo "STOP: CHECK_OUT must lie under $AC (got $OUT)"; exit 1 ;; esac
COUT=$CAC${OUT#"$AC"}; mkdir -p "$OUT/rope"
SYSTEMS=("$@")
[ ${#SYSTEMS[@]} -gt 0 ] || SYSTEMS=(ours hicache sglang_vanilla vllm_vanilla vllm_lmcache continuum continuum_lmcache tokencake)
if (exec 3<>/dev/tcp/127.0.0.1/30000) 2>/dev/null; then echo "STOP: port 30000 is busy; stop that server first"; exit 1; fi
pgrep -f "[r]un_baselines.sh|[r]un_campaigns.sh" > /dev/null && { echo "STOP: a launcher is running"; exit 1; }

# small pools, as the frozen checks: 100,000 GPU tokens, a 30 GB host tier, a 200 GB SSD tier; a 65,536 context
# holds the 36,000-token rope probe. CHECK_LMCACHE_L1_GB (a model profile) replaces LMCache's 30 GB: its L1 must hold
# the l1_cpu stage's 170,000 tokens below the 0.80 of L1 at which LMCache evicts. 30 GB does that for the 30B (98,304 B
# a token) but not for the 14B (163,840 B: its l1_cpu stage was served from L2) or the 70B (327,680 B).
SMALL=(GPU_KV_TOKENS=100000 CTX=65536)
HOSTH="--host=127.0.0.1"
read -r -a SGF <<< "${SGLANG_MODEL_FLAGS:-}"
# our arm's server flags: campaign 46's validated line, with the small pool
OURS_FLAGS=$(awk '$1 == "unified_load" { for (i = 6; i <= NF; i++) printf "%s ", $i }' "$AC/results/campaign46/queue.txt" \
  | sed -E 's/--max-total-tokens [0-9]+/--max-total-tokens 100000/')
[ -n "$OURS_FLAGS" ] || { echo "STOP: no unified_load line in results/campaign46/queue.txt"; exit 1; }
SW=(); while IFS= read -r kv; do case "$kv" in ''|'#'*) ;; *) SW+=(-e "$kv") ;; esac; done < "$AC/evaluations/systems/unified.env"

# --settle-s 30 as campaign 46's pre-flight: with the 14B, 400,000 filler tokens are 65 GB of SSD writes in about 22 s,
# more than the volume writes, so without it the checked prompt can leave host memory before its pages land
SGL_TIERS=(--backend openai --backend-opt details=on --prompt-tokens 20000 --block-tokens 64 --settle-s 30 --stage host:150000:cached --stage ssd:400000:cached)
SGL_GPU=(--backend openai --backend-opt details=on --prompt-tokens 20000 --block-tokens 64 --stage gpu_evicted:150000:recomputed)

boot() {  # system: start its server with the profile and small pools; return the boot's status
  case "$1" in
    ours)
      docker exec -e HOST_GB=30 -e MODEL="$MODEL" -e CTX=65536 -e KV_DTYPE=auto -e TEMPLATE= -e L3_CLEANER_PCT=90,80 \
        -e SGLANG_TIMEOUT_KEEP_ALIVE=3600 "${SW[@]}" -e ENGINE_PYTHONPATH="$CAC/frozen/${OURS_ENGINE:-engine_main1f68_20261201}/python" \
        -e SERVER_EXTRA="$OURS_FLAGS ${SGLANG_MODEL_FLAGS:-}" \
        "$BOX" bash "$CAC/scripts/start_server.sh" three_tier_wc_oracle_v2_nu_owned NAT160 | tail -4 ;;
    hicache)        env "${SMALL[@]}" HOST_GB=30 SERVER_EXTRA="--host 127.0.0.1 ${SGF[*]}" bash "$BL/sglang_hicache/start_server.sh" | tail -4 ;;
    sglang_vanilla) env "${SMALL[@]}" SERVER_EXTRA="--host 127.0.0.1 ${SGF[*]}" bash "$BL/sglang_vanilla/start_server.sh" | tail -4 ;;
    vllm_vanilla)   env "${SMALL[@]}" SERVER_EXTRA="$HOSTH ${VLLM_MODEL_FLAGS:-}" bash "$BL/vllm_vanilla/start_server.sh" | tail -4 ;;
    vllm_lmcache)   env "${SMALL[@]}" HOST_GB="${CHECK_LMCACHE_L1_GB:-30}" SSD_CAP_GB=200 SERVER_EXTRA="$HOSTH ${VLLM_MODEL_FLAGS:-}" bash "$BL/vllm_lmcache/start_server.sh" | tail -4 ;;
    tokencake)      env "${SMALL[@]}" HOST_GB=30 SERVER_EXTRA="$HOSTH ${VLLM_MODEL_FLAGS:-}" bash "$BL/tokencake/start_server.sh" | tail -4 ;;
    continuum)      env "${SMALL[@]}" POLICY=continuum LMCACHE=off SERVER_EXTRA="$HOSTH ${VLLM_MODEL_FLAGS:-}" bash "$BL/continuum/start_server.sh" | tail -4 ;;
    continuum_lmcache) env "${SMALL[@]}" HOST_GB=30 SSD_CAP_GB=200 POLICY=continuum LMCACHE=on SERVER_EXTRA="$HOSTH ${VLLM_MODEL_FLAGS:-}" bash "$BL/continuum/start_server.sh" | tail -4 ;;
    *) echo "STOP: unknown system $1"; return 1 ;;
  esac
  return "${PIPESTATUS[0]}"
}

check_args() {  # system: check_server.py's arguments (the README and kernel_checks.sh stages)
  case "$1" in
    ours|hicache) echo "${SGL_TIERS[*]}" ;;
    sglang_vanilla) echo "${SGL_GPU[*]}" ;;
    vllm_vanilla) echo "--backend vllm --prompt-tokens 20000 --block-tokens 64 --stage gpu_evicted:150000:recomputed" ;;
    vllm_lmcache) echo "--backend vllm --prompt-tokens ${CHECK_LMCACHE_PROMPT_TOKENS:-20000} --block-tokens 256 --stage l1_cpu:150000:cached --stage l2_ssd:400000:cached --metrics http://127.0.0.1:6580/metrics --metric-match lookup_hit_l[12]_tokens|l2_load_completed_requests" ;;
    tokencake) echo "--backend tokencake --prompt-tokens 20000 --block-tokens 64 --recompute-tol 0.25 --stage gpu_evicted:150000:recomputed" ;;
    continuum) echo "--backend continuum --prompt-tokens 20000 --block-tokens 64 --stage gpu_evicted:150000:recomputed" ;;
    continuum_lmcache) echo "--backend continuum --prompt-tokens 20000 --block-tokens 256 --stage l1_cpu:150000:cached --stage l2_ssd:400000:cached --metrics http://127.0.0.1:30000/metrics --metric-match prefix_cache_hits|external" ;;
  esac
}

backend_of() { case "$1" in ours|hicache|sglang_vanilla) echo openai ;; vllm_*) echo vllm ;; continuum*) echo continuum ;; tokencake) echo tokencake ;; esac; }

stop_all() { bash "$BL/common/stop_server.sh" > /dev/null 2>&1; docker exec "$BOX" bash "$CAC/scripts/stop_server.sh" > /dev/null 2>&1; }

echo "$(date -u +%FT%TZ) check_model.sh $M: ${SYSTEMS[*]}" | tee -a "$OUT/summary.txt"
docker exec "$BOX" bash -c 'mkdir -p /mnt/ssd/baselines && find /mnt/ssd/hicache_l3 /mnt/ssd/baselines -mindepth 1 -delete; chown '"$(id -u):$(id -g)"' /mnt/ssd/baselines'
for S in "${SYSTEMS[@]}"; do
  LOG=$OUT/$S.log
  {
    echo "=================== $S   $(date -u +%FT%TZ)   profile $M ($MODEL)"
    stop_all
    if ! boot "$S"; then
      echo "BOOT FAILED"; stop_all; echo "$S: FAIL (boot)" >> "$OUT/summary.txt"
    else
    R=$(cat "$AC/results/.current_run"); CR=$CAC/results/$R
    echo "--- run dir: $R"
    read -r -a CA <<< "$(check_args "$S")"
    docker exec -e PYTHONDONTWRITEBYTECODE=1 "$BOX" bash -c "cd $CAC/baselines/common && python3 check_server.py $(printf '%q ' "${CA[@]}") --json $CR/check_$M.json"
    crc=$?
    docker exec -e PYTHONDONTWRITEBYTECODE=1 "$BOX" bash -c "cd $CAC/evaluations/scripts && python3 check_rope.py probe --backend $(backend_of "$S") --label $S --out $COUT/rope"
    prc=$?
    echo "--- kernels and context in server.log:"
    grep -aoE "Using [A-Z_]+ attention backend|Using FlashAttention version [0-9]|Using [A-Za-z ]+ backend on V1 engine|Using AttentionBackendEnum[.][A-Z_]+ backend|'attention_backend': '[a-z0-9_]+'|'context_length': [0-9]+|max_model_len=[0-9]+|GPU KV cache size: [0-9,]+ tokens|max_total_num_tokens=[0-9]+|'json_model_override_args': '[^']*'|hf_overrides=[^,]*|'tp_size': [0-9]+|tensor_parallel_size'?[=:] ?[0-9]+" "$AC/results/$R/server.log" | sort | uniq -c
    stop_all
    if [ "$crc" = 0 ] && [ "$prc" = 0 ]; then echo "$S: PASS (check and probe; run $R)" >> "$OUT/summary.txt"
    else echo "$S: FAIL (check rc $crc, probe rc $prc; run $R)" >> "$OUT/summary.txt"; fi
    fi
  } 2>&1 | tee "$LOG"
done
echo "--- rope probes across engines (control_no_yarn: our engine without the override, if probed):" | tee -a "$OUT/summary.txt"
python3 "$AC/evaluations/scripts/check_rope.py" compare "$OUT/rope" $( [ -f "$OUT/rope/control_no_yarn.json" ] && echo --control control_no_yarn ) 2>&1 | tee -a "$OUT/summary.txt"
echo "$(date -u +%FT%TZ) ALL CHECKS ENDED" | tee -a "$OUT/summary.txt"
