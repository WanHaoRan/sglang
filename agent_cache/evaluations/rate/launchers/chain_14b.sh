#!/bin/bash
# Test flights of the two 14B cells (EVAL_PLAN.md 4.16.3, two caps each, unified alone, 40 min wall cap):
# 14B_GAIA caps 16 and 32, then 14B_TerminalBench caps 32 and 64 if the first ended with ALL DONE.
AC=/home/wanhr/sglang/agent_cache
G=$AC/results/eval_knee_14B_GAIA/14B_GAIA/points
T=$AC/results/eval_knee_14B_TerminalBench/14B_TerminalBench/points
echo "14B test flights: 14B_GAIA launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $AC/results/eval_knee_14B_GAIA/runner.log
bash $AC/baselines/common/run_baselines.sh $G/n16_s0 $G/n32_s0 >> $AC/results/eval_knee_14B_GAIA/runner.log 2>&1
if tail -n 1 $G/n32_s0/launcher.log | grep -q '^ALL DONE'; then
  echo "14B test flights: 14B_TerminalBench launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $AC/results/eval_knee_14B_TerminalBench/runner.log
  exec bash $AC/baselines/common/run_baselines.sh $T/n32_s0 $T/n64_s0 >> $AC/results/eval_knee_14B_TerminalBench/runner.log 2>&1
fi
echo "14B test flights: 14B_GAIA ended without ALL DONE at $(date -u +%FT%TZ); 14B_TerminalBench not launched" >> $AC/results/eval_knee_14B_GAIA/runner.log
