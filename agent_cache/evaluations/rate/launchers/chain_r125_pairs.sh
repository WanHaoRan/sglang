#!/bin/bash
# The author's request of 2026-12-09 about 04:15 UTC: after the 14B_GAIA cap-48 test (runner pid 61749), unified then
# continuum_lmcache at 0.125 with the SWE-bench caps on 14B_TerminalBench (48), 30B_TerminalBench (64) and 30B_GAIA (64).
# Each cell starts only if the run before ended with ALL DONE; output in each cell's evaluations/rate/runner_<cell>.log.
AC=/home/wanhr/sglang/agent_cache
R=$AC/evaluations/rate
while kill -0 61749 2>/dev/null; do sleep 15; done
sleep 5
last=$R/r125/14B_GAIA/points/n48_s0/launcher.log
for spec in 14B_TerminalBench:n48_s0 30B_TerminalBench:n64_s0 30B_GAIA:n64_s0; do
  cell=${spec%%:*}; pt=$R/r125/$cell/points/${spec#*:}
  if ! tail -n 1 "$last" | grep -q '^ALL DONE'; then
    echo "r125 pairs: $last did not end with ALL DONE at $(date -u +%FT%TZ); $cell and later not launched" >> $R/runner_$cell.log
    exit 1
  fi
  echo "r125 pairs: $cell (unified, continuum_lmcache at 0.125) launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $R/runner_$cell.log
  bash $AC/baselines/common/run_baselines.sh $pt >> $R/runner_$cell.log 2>&1
  last=$pt/launcher.log
done
