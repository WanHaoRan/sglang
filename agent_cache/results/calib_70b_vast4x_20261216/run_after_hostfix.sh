#!/usr/bin/env bash
# 2026-12-16 (evaluations/rtx70b/LOG.md): the two SGLang checks at H again, after run_baselines.sh's weight-cache drop,
# then the no-L2 diagnostic. Its shell exports NCCL_P2P_LEVEL=SYS and HF_HUB_OFFLINE=1 with Vast's HF_HOME,
# VIRTUAL_ENV and UV_* unset, as chain.sh's.
cd /home/wanhr/sglang/agent_cache || exit 1
D=results/calib_70b_vast4x_20261216
METHODS="sglang_hicache unified" bash $D/chain.sh >> $D/chain.log 2>&1
bash $D/run_diag_nol2.sh >> $D/diag_nol2.log 2>&1
