#!/usr/bin/env bash
# The remaining check boots of handoff sections 3.8 and 3.9, one after another, at TP 4 on GPUs 0 to 3.
# Launch environment (LOG.md section 3.8): docker shim, HF offline, Python headers; CUDA 12.9 for Continuum only.
# (Kept here as the record of what ran 2026-12-06 07:16:47Z to 07:33:57Z, output checks_driver.log; it ran from the
# session's scratch folder, which the 07:38Z shutdown cleared.)
set -u
cd /home/wanhr/sglang/agent_cache
H=/home/wanhr/.local/python312-dev/usr/include
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH HF_HUB_OFFLINE=1 CPATH=$H/python3.12:$H
L=evaluations/checks/llama3_3_70b
stamp() { echo "$(date -u +%FT%TZ) $*"; }
gpus_free() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s += $1} END {print s}')
  [ "$used" -lt 100 ] || { stamp "STOP: $used MiB in use on the GPUs after step $1"; exit 1; }
}

stamp "1/4 check: tokencake"
bash evaluations/scripts/check_model.sh llama3_3_70b tokencake >> $L/check_model.log 2>&1 < /dev/null
gpus_free 1

stamp "2/4 TokenCake's session check (section 3.9)"
( set -a; . evaluations/models/llama3_3_70b.env; set +a
  bash baselines/common/run_check.sh tokencake session70b GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 \
    "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_session.py --backend tokencake --prompt-tokens 20000 \
    --fill 8x16000 --wait-s 10 --metrics http://127.0.0.1:30000/metrics ) > $L/tokencake_session.log 2>&1 < /dev/null
tail -8 $L/tokencake_session.log
gpus_free 2

stamp "3/4 check: continuum continuum_lmcache, with CUDA_HOME=/home/wanhr/.local/cuda-12.9"
( export CUDA_HOME=/home/wanhr/.local/cuda-12.9 PATH=/home/wanhr/.local/cuda-12.9/bin:$PATH
  bash evaluations/scripts/check_model.sh llama3_3_70b continuum continuum_lmcache >> $L/check_model.log 2>&1 < /dev/null )
gpus_free 3

stamp "4/4 check: sglang_vanilla vllm_vanilla"
bash evaluations/scripts/check_model.sh llama3_3_70b sglang_vanilla vllm_vanilla >> $L/check_model.log 2>&1 < /dev/null
gpus_free 4
stamp "driver end"
