#!/bin/bash
# The author's order of 2026-12-09 about 06:20 UTC: once the 0.125 pairs chain (pid 63723) is done, the rest of the four
# cells at the SWE-bench caps, 14B_GAIA (48), 30B_GAIA (64), 14B_TerminalBench (48), 30B_TerminalBench (64). Per cell:
# the 0.025 pair (continuum_lmcache, unified; the 0.125 pair ran already), append_methods.py (the other three methods at
# 0.125 and 0.025), then all of 0.125, 0.025, 0.050, 0.075, 0.100. A cell starts only if the one before ended with
# ALL DONE. Output in each cell's evaluations/rate/runner_<cell>.log.
AC=/home/wanhr/sglang/agent_cache
R=$AC/evaluations/rate
while kill -0 63723 2>/dev/null; do sleep 15; done
sleep 5
last=$R/r125/30B_GAIA/points/n64_s0/launcher.log
for spec in qwen3_14b:14B_GAIA:48 qwen3_30b_a3b:30B_GAIA:64 qwen3_14b:14B_TerminalBench:48 qwen3_30b_a3b:30B_TerminalBench:64; do
  IFS=: read -r model cell cap <<< "$spec"; P=$cell/points/n${cap}_s0; LOG=$R/runner_$cell.log
  if ! tail -n 1 "$last" | grep -q '^ALL DONE'; then
    echo "rest chain: $last did not end with ALL DONE at $(date -u +%FT%TZ); $cell and later not launched" >> $LOG
    exit 1
  fi
  echo "rest chain: $cell the 0.025 pair launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $LOG
  bash $AC/baselines/common/run_baselines.sh $R/r125/$P $R/r025/$P >> $LOG 2>&1
  sleep 5
  if ! tail -n 1 $R/r025/$P/launcher.log | grep -q '^ALL DONE'; then
    echo "rest chain: $cell's pair ended without ALL DONE at $(date -u +%FT%TZ); the rest not launched" >> $LOG
    exit 1
  fi
  python3 -B $AC/evaluations/scripts/append_methods.py --model $model --cell $cell --cap $cap >> $LOG 2>&1 \
    || { echo "rest chain: $cell's append stopped at $(date -u +%FT%TZ); the rest not launched" >> $LOG; exit 1; }
  echo "rest chain: $cell the rest launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $LOG
  bash $AC/baselines/common/run_baselines.sh $R/r125/$P $R/r025/$P $R/r050/$P $R/r075/$P $R/r100/$P >> $LOG 2>&1
  last=$R/r100/$P/launcher.log
done
