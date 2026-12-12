#!/usr/bin/env bash
# Test runs beside handoff sections 3.8 and 3.9 (not official checks; README.md here), at TP 4 on GPUs 0 to 3:
#   l1     vllm_lmcache: the official check's l1_cpu and l2_ssd stages with a 90 GB L1 (the profile's 60 GB evicts at 0.80)
#   w60    TokenCake's session check with --wait-s 60, with its signals and without (events=off, the control)
#   pool   each vLLM-family system booted at the sweep's pool and context, one short request, stopped
#   lmc120 continuum_lmcache's official check with LMCache 0.3.6's c_ops rebuilt for sm_120 (lmcache036_sm120/build.sh),
#          loaded through PYTHONPATH; the frozen venv is not touched
#   lmc120h, lmc120lwh  follow-ups to lmc120, added after it ran: PYTHONHASHSEED=0, then also LMCache's layerwise mode
#   host: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh l1 w60 lmc120 pool
#   then: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh lmc120h lmc120lwh
#   lmc120lwp  added after those two ran: lmc120lwh with a 20,008-token prompt (a part-filled last KV block)
#   then: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh lmc120lwp
#   kfa2lvl, kfa2, kfilvl  added 2026-12-08 at the author's word (kernels need only be level across systems):
#          continuum's official check (its gpu_evicted stage, the level table's) with Continuum's attention kernel
#          set to FlashAttention 2 (kfa2lvl), continuum_lmcache's official check with lmc120h's environment on
#          FlashAttention 2 (kfa2), and continuum's official check on the profile's FlashInfer pin through the
#          original scripts (kfilvl: the level table's continuum row again, on the GPUs kfa2lvl uses). FlashAttention
#          2 goes through the test copies in kernels/ (start_server.sh, run_check.sh; their diffs beside them).
#          ktr, ktrlvl: the same two checks on Triton attention, to run only if FlashAttention 2 fails
#   then: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh kfa2lvl kfa2 kfilvl
# Launch environment as LOG.md section 3.8: docker shim, HF offline, Python headers; CUDA 12.9 for Continuum only.
set -u
cd /home/wanhr/sglang/agent_cache
H=/home/wanhr/.local/python312-dev/usr/include
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH HF_HUB_OFFLINE=1 CPATH=$H/python3.12:$H
set -a; . evaluations/models/llama3_3_70b.env; set +a
stamp() { echo "$(date -u +%FT%TZ) $*"; }
quiet_box() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
  [ "$used" -lt 100 ] || { stamp "STOP: $used MiB in use on the GPUs before $1"; exit 1; }
  if (exec 3<>/dev/tcp/127.0.0.1/30000) 2>/dev/null; then stamp "STOP: port 30000 is busy before $1"; exit 1; fi
}
wipe_ssd() {  # as check_model.sh does before its checks
  docker exec sglang_hicache bash -c 'mkdir -p /mnt/ssd/baselines && find /mnt/ssd/hicache_l3 /mnt/ssd/baselines -mindepth 1 -delete; chown '"$(id -u):$(id -g)"' /mnt/ssd/baselines'
}

t_l1() {
  quiet_box l1; wipe_ssd
  stamp "l1: vllm_lmcache, l1_cpu and l2_ssd with HOST_GB=90 (the official check: CHECK_LMCACHE_L1_GB=60)"
  bash baselines/common/run_check.sh vllm_lmcache l1at90 GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=90 SSD_CAP_GB=200 \
    "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_server.py --backend vllm --prompt-tokens 20000 \
    --block-tokens 256 --stage l1_cpu:150000:cached --stage l2_ssd:400000:cached \
    --metrics http://127.0.0.1:6580/metrics --metric-match 'lookup_hit_l[12]_tokens|l2_load_completed_requests'
  stamp "l1: rc $?"
}

t_w60() {
  local ev opt
  for ev in on off; do
    quiet_box "w60 $ev"
    opt=(); [ "$ev" = off ] && opt=(--backend-opt events=off)
    stamp "w60: TokenCake's session check, --wait-s 60, events $ev"
    bash baselines/common/run_check.sh tokencake session70b_w60_$ev GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 \
      "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_session.py --backend tokencake "${opt[@]}" \
      --prompt-tokens 20000 --fill 8x16000 --wait-s 60 --metrics http://127.0.0.1:30000/metrics
    stamp "w60 $ev: rc $?"
  done
}

t_pool() {  # the sweep's GPU_KV_TOKENS and CTX from the profile; each script's own default host tier
  local s R model
  for s in vllm_vanilla vllm_lmcache tokencake continuum; do
    quiet_box "pool $s"
    stamp "pool: $s at GPU_KV_TOKENS=$GPU_KV_TOKENS CTX=$CTX"
    case "$s" in
      continuum) ( export CUDA_HOME=/home/wanhr/.local/cuda-12.9 PATH=/home/wanhr/.local/cuda-12.9/bin:$PATH
                   env POLICY=continuum LMCACHE=off SERVER_EXTRA="--host=127.0.0.1 $VLLM_MODEL_FLAGS" bash baselines/$s/start_server.sh | tail -3 ) ;;
      *) env SERVER_EXTRA="--host=127.0.0.1 $VLLM_MODEL_FLAGS" bash baselines/$s/start_server.sh | tail -3 ;;
    esac
    R=results/$(cat results/.current_run)
    model=$(curl -s --max-time 10 http://127.0.0.1:30000/v1/models | python3 -c "import json, sys; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
    echo "  request: $(curl -s --max-time 120 -o /dev/null -w 'HTTP %{http_code} in %{time_total} s' http://127.0.0.1:30000/v1/completions \
      -H 'Content-Type: application/json' -d "{\"model\": \"$model\", \"prompt\": \"The capital of France is\", \"max_tokens\": 8, \"temperature\": 0}")"
    echo "  GPU MiB used (0 to 3): $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3 | tr '\n' ' ')"
    LC_ALL=C grep -aoE "GPU KV cache size: [0-9,]+ tokens|max_model_len=[0-9]+|out of memory|OutOfMemoryError|Graph capturing finished in [0-9]+ secs, took [-0-9.]+ GiB" "$R/server.log" | sort | uniq -c | sed 's/^/  /'
    bash baselines/common/stop_server.sh | tail -1
  done
}

t_lmc120() {
  local O=/home/wanhr/.local/lmcache036_sm120_overlay
  [ -f "$O/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so" ] || { stamp "lmc120: skipped, no rebuilt c_ops in $O"; return; }
  quiet_box lmc120; wipe_ssd
  stamp "lmc120: continuum_lmcache, the official check's stages, c_ops rebuilt for sm_120 from $O"
  ( export CUDA_HOME=/home/wanhr/.local/cuda-12.9 PATH=/home/wanhr/.local/cuda-12.9/bin:$PATH PYTHONPATH=$O \
      PYTHONDONTWRITEBYTECODE=1
    bash baselines/common/run_check.sh continuum lmc120 GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 SSD_CAP_GB=200 \
      POLICY=continuum LMCACHE=on "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_server.py \
      --backend continuum --prompt-tokens 20000 --block-tokens 256 --stage l1_cpu:150000:cached \
      --stage l2_ssd:400000:cached --metrics http://127.0.0.1:30000/metrics --metric-match 'prefix_cache_hits|external' )
  stamp "lmc120: rc $?"
  local R=results/$(cat results/.current_run)
  LC_ALL=C grep -aoE "no kernel image is available|illegal memory access|CUDA error: [a-z ]+|KV cache layout to [A-Z]+" "$R/server.log" | sort | uniq -c | sed 's/^/  /'
}

# Follow-ups to lmc120 (added after it ran; README.md): LMCache 0.3.6 seeds its chunk hashes with vLLM 0.10.2's
# NONE_HASH, os.urandom(32) a process unless PYTHONHASHSEED is set (vllm/v1/core/kv_cache_utils.py:90-93), and at TP 4
# the scheduler's lookup and the workers' stores run in different processes: lmc120 found 0 hits. PYTHONHASHSEED=0 is
# LMCache's own advice (lmcache/v1/token_database.py:63-64); LMCACHE_USE_LAYERWISE=True selects its layerwise connector.
lmc_variant() {  # NAME VAR=VALUE...: lmc120's check with these variables added to the launch environment
  local name=$1 O=/home/wanhr/.local/lmcache036_sm120_overlay R
  shift
  [ -f "$O/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so" ] || { stamp "$name: skipped, no rebuilt c_ops in $O"; return; }
  quiet_box "$name"; wipe_ssd
  stamp "$name: continuum_lmcache as lmc120, with $*"
  ( export CUDA_HOME=/home/wanhr/.local/cuda-12.9 PATH=/home/wanhr/.local/cuda-12.9/bin:$PATH PYTHONPATH=$O \
      PYTHONDONTWRITEBYTECODE=1 "$@"
    bash baselines/common/run_check.sh continuum "$name" GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 SSD_CAP_GB=200 \
      POLICY=continuum LMCACHE=on "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_server.py \
      --backend continuum --prompt-tokens 20000 --block-tokens 256 --stage l1_cpu:150000:cached \
      --stage l2_ssd:400000:cached --metrics http://127.0.0.1:30000/metrics --metric-match 'prefix_cache_hits|external' )
  stamp "$name: rc $?"
  R=results/$(cat results/.current_run)
  LC_ALL=C grep -aoE "no kernel image is available|illegal memory access|CUDA error: [a-z ]+|KV cache layout to [A-Z]+|use_layerwise': [A-Za-z]+|Lookup results \(number of hit tokens\) differ" "$R/server.log" | sort | uniq -c | sed 's/^/  /'
  echo "  LMCache hits of the check's 20,000-token lookups: $(LC_ALL=C grep -aoE 'Total tokens 20000, LMCache hit tokens: [0-9]+' "$R/server.log" | awk '{print $NF}' | tr '\n' ' ')"
}
t_lmc120h() { lmc_variant lmc120h PYTHONHASHSEED=0; }
t_lmc120lwh() { lmc_variant lmc120lwh PYTHONHASHSEED=0 LMCACHE_USE_LAYERWISE=True; }

t_lmc120lwp() {  # lmc120lwh with a 20,008-token prompt and the l1_cpu stage only: 20,000 fills whole 16-token KV blocks,
  # 20,008 leaves the last block part-filled, which LMCache stores and loads in part
  local name=lmc120lwp O=/home/wanhr/.local/lmcache036_sm120_overlay R
  [ -f "$O/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so" ] || { stamp "$name: skipped, no rebuilt c_ops in $O"; return; }
  quiet_box "$name"; wipe_ssd
  stamp "$name: continuum_lmcache as lmc120lwh, with a 20,008-token prompt and the l1_cpu stage only"
  ( export CUDA_HOME=/home/wanhr/.local/cuda-12.9 PATH=/home/wanhr/.local/cuda-12.9/bin:$PATH PYTHONPATH=$O \
      PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 LMCACHE_USE_LAYERWISE=True
    bash baselines/common/run_check.sh continuum "$name" GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 SSD_CAP_GB=200 \
      POLICY=continuum LMCACHE=on "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_server.py \
      --backend continuum --prompt-tokens 20008 --block-tokens 256 --stage l1_cpu:150000:cached \
      --metrics http://127.0.0.1:30000/metrics --metric-match 'prefix_cache_hits|external' )
  stamp "$name: rc $?"
  R=results/$(cat results/.current_run)
  LC_ALL=C grep -aoE "no kernel image is available|illegal memory access|CUDA error: [a-z ]+|KV cache layout to [A-Z]+|use_layerwise': [A-Za-z]+" "$R/server.log" | sort | uniq -c | sed 's/^/  /'
  echo "  LMCache lookups of the 20,008-token prompt: $(LC_ALL=C grep -aoE 'Total tokens 20008, LMCache hit tokens: [0-9]+, need to load: -?[0-9]+' "$R/server.log" | sed 's/Total tokens 20008, //' | tr '\n' ';')"
}

kernel_check() {  # NAME KERNEL on|off: Continuum's official check with its attention kernel set: FLASH_ATTN2 or TRITON
  # through kernels/ (TEST_ATTN), FLASHINFER (the profile's pin) through the original scripts; on: continuum_lmcache's
  # stages with lmc120h's environment; off: continuum's gpu_evicted stage (the level table's)
  local name=$1 attn=$2 lmc=$3 O=/home/wanhr/.local/lmcache036_sm120_overlay R
  local RC=/home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/kernels/run_check.sh
  [ "$attn" = FLASHINFER ] && RC=baselines/common/run_check.sh
  [ "$lmc" = off ] || [ -f "$O/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so" ] || { stamp "$name: skipped, no c_ops in $O"; return; }
  quiet_box "$name"; wipe_ssd
  if [ "$lmc" = on ]; then
    stamp "$name: continuum_lmcache's official check with kernel $attn, the rebuilt c_ops and PYTHONHASHSEED=0"
    ( export CUDA_HOME=/home/wanhr/.local/cuda-12.9 PATH=/home/wanhr/.local/cuda-12.9/bin:$PATH PYTHONPATH=$O \
        PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 TEST_ATTN=$attn
      bash $RC continuum "$name" GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 SSD_CAP_GB=200 \
        POLICY=continuum LMCACHE=on "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_server.py \
        --backend continuum --prompt-tokens 20000 --block-tokens 256 --stage l1_cpu:150000:cached \
        --stage l2_ssd:400000:cached --metrics http://127.0.0.1:30000/metrics --metric-match 'prefix_cache_hits|external' )
  else
    stamp "$name: continuum's official check (stage gpu_evicted, the level table's) with kernel $attn"
    ( export CUDA_HOME=/home/wanhr/.local/cuda-12.9 PATH=/home/wanhr/.local/cuda-12.9/bin:$PATH \
        PYTHONDONTWRITEBYTECODE=1 TEST_ATTN=$([ "$attn" = FLASHINFER ] || echo "$attn")
      bash $RC continuum "$name" GPU_KV_TOKENS=100000 CTX=65536 POLICY=continuum LMCACHE=off \
        "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_server.py --backend continuum --prompt-tokens 20000 \
        --block-tokens 64 --stage gpu_evicted:150000:recomputed )
  fi
  stamp "$name: rc $?"
  R=results/$(cat results/.current_run)
  LC_ALL=C grep -aoE "Using [A-Za-z ]+ backend on V1 engine|Cannot use FA version [0-9]+|no kernel image is available|illegal memory access|CUDA error: [a-z ]+|KV cache layout to [A-Z]+" "$R/server.log" | sort | uniq -c | sed 's/^/  /'
  [ "$lmc" = off ] || echo "  LMCache hits of the check's 20,000-token lookups: $(LC_ALL=C grep -aoE 'Total tokens 20000, LMCache hit tokens: [0-9]+' "$R/server.log" | awk '{print $NF}' | tr '\n' ' ')"
}
t_kfa2() { kernel_check kfa2 FLASH_ATTN2 on; }
t_kfa2lvl() { kernel_check kfa2lvl FLASH_ATTN2 off; }
t_ktr() { kernel_check ktr TRITON on; }
t_ktrlvl() { kernel_check ktrlvl TRITON off; }
t_kfilvl() { kernel_check kfilvl FLASHINFER off; }

for t in "$@"; do "t_$t"; done
stamp "tests end"
