#!/bin/bash
# 14B_GAIA sweep (EVAL_PLAN.md 4.16, cap 32) in the author's order of 2026-12-09 about 02:00 UTC: unified and
# continuum_lmcache at 0.125, then at 0.025; then the three other methods at both (appended once the pair's runner has
# exited, append_rest.py), then 0.050, 0.075 and 0.100 with all five. Output: evaluations/rate/runner_14B_GAIA.log.
AC=/home/wanhr/sglang/agent_cache
R=$AC/evaluations/rate
P=14B_GAIA/points/n32_s0
echo "14B_GAIA chain: the 0.125/0.025 pair launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
bash $AC/baselines/common/run_baselines.sh $R/r125/$P $R/r025/$P
sleep 5
if ! tail -n 1 $R/r025/$P/launcher.log | grep -q '^ALL DONE'; then
  echo "14B_GAIA chain: the pair ended without ALL DONE at $(date -u +%FT%TZ); the rest not launched"
  exit 1
fi
echo "14B_GAIA chain: the pair ended with ALL DONE; appending at $(date -u +%FT%TZ)"
python3 -B /home/wanhr/agent_cache_dev/gaia_tb_knee/append_rest.py --model qwen3_14b --cell 14B_GAIA --cap 32 \
  || { echo "14B_GAIA chain: the append stopped at $(date -u +%FT%TZ); the rest not launched"; exit 1; }
echo "14B_GAIA chain: launching the rest $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
exec bash $AC/baselines/common/run_baselines.sh $R/r125/$P $R/r025/$P $R/r050/$P $R/r075/$P $R/r100/$P
