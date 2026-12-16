#!/usr/bin/env bash
# The diagnostic of 2026-12-16 (evaluations/rtx70b/LOG.md): vllm_lmcache's check at H again with no L2 (SSD_CAP_GB=0),
# after the four checks' chain ends (its second "chain end" line in chain.log). Its shell exports NCCL_P2P_LEVEL=SYS
# and HF_HUB_OFFLINE=1 with Vast's HF_HOME, VIRTUAL_ENV and UV_* unset, as chain.sh's.
cd /home/wanhr/sglang/agent_cache || exit 1
D=results/calib_70b_vast4x_20261216
[ "${NCCL_P2P_LEVEL:-}" = SYS ] && [ "${HF_HUB_OFFLINE:-}" = 1 ] || { echo "$(date -u +%FT%TZ) STOP: the shell's NCCL_P2P_LEVEL or HF_HUB_OFFLINE"; exit 1; }
pgrep -f 'run_baselines.sh' > /dev/null && { echo "$(date -u +%FT%TZ) STOP: another launcher runs"; exit 1; }
echo "$(date -u +%FT%TZ) diag start"
bash baselines/common/run_baselines.sh "$PWD/$D/diag_nol2/vllm_lmcache/70B_FreeInference/points/n48_s0"
echo "$(date -u +%FT%TZ) diag end (run_baselines rc $?)"
