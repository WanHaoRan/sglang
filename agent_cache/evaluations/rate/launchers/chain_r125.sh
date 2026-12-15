#!/bin/bash
# The author's check of 2026-12-09 01:20 UTC: unified alone at rate 0.125 with the SWE-bench sweeps' caps (48 on the 14B,
# 64 on the 30B) on GAIA and Terminal-Bench, as the sweep's own r125 points (1 h wall cap, K 461, window 900-3000 s).
# Starts after the running 14B_GAIA cap-32 test flight (pid 8091); each point only if the one before ended with ALL DONE.
AC=/home/wanhr/sglang/agent_cache
R=$AC/evaluations/rate
while kill -0 8091 2>/dev/null; do sleep 15; done
last=$AC/results/eval_knee_14B_GAIA/14B_GAIA/points/n32_s0/launcher.log
for spec in "14B_GAIA:n48_s0" "30B_GAIA:n64_s0" "14B_TerminalBench:n48_s0" "30B_TerminalBench:n64_s0"; do
  cell=${spec%%:*}; pt=$R/r125/$cell/points/${spec#*:}
  if ! tail -n 1 "$last" | grep -q '^ALL DONE'; then
    echo "r125 check: $last did not end with ALL DONE at $(date -u +%FT%TZ); $cell and later not launched" >> $R/runner_$cell.log
    exit 1
  fi
  echo "r125 check: $cell launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $R/runner_$cell.log
  bash $AC/baselines/common/run_baselines.sh $pt >> $R/runner_$cell.log 2>&1
  last=$pt/launcher.log
done
