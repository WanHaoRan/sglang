#!/bin/bash
# The author's request of 2026-12-09 04:05 UTC: 14B_GAIA at cap 48, rate 0.125, unified then continuum_lmcache (the
# cap-32 pair stopped after its 0.125 half). Output: evaluations/rate/runner_14B_GAIA.log.
AC=/home/wanhr/sglang/agent_cache
R=$AC/evaluations/rate
echo "14B_GAIA cap-48 test at 0.125 launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
exec bash $AC/baselines/common/run_baselines.sh $R/r125/14B_GAIA/points/n48_s0
