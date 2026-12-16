#!/bin/bash
# The remaining test flights (EVAL_PLAN.md 4.16.3, unified alone, 40 min wall cap), after the running 14B_GAIA cap-32
# run (pid 8091): 14B_GAIA 12; 14B_TerminalBench 24, 48; 30B_GAIA 16, 40; 30B_TerminalBench 32, 64. Each cell starts
# only if the one before ended with ALL DONE.
AC=/home/wanhr/sglang/agent_cache
R=$AC/results
while kill -0 8091 2>/dev/null; do sleep 15; done
last=$R/eval_knee_14B_GAIA/14B_GAIA/points/n32_s0/launcher.log
for spec in "14B_GAIA:n12_s0" "14B_TerminalBench:n24_s0 n48_s0" "30B_GAIA:n16_s0 n40_s0" "30B_TerminalBench:n32_s0 n64_s0"; do
  cell=${spec%%:*}; pts=${spec#*:}
  if ! tail -n 1 "$last" | grep -q '^ALL DONE'; then
    echo "test flights: $last did not end with ALL DONE at $(date -u +%FT%TZ); $cell and later not launched" >> $R/eval_knee_$cell/runner.log
    exit 1
  fi
  P=$R/eval_knee_$cell/$cell/points
  args=""; for p in $pts; do args="$args $P/$p"; done
  echo "test flights: $cell ($pts) launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $R/eval_knee_$cell/runner.log
  bash $AC/baselines/common/run_baselines.sh $args >> $R/eval_knee_$cell/runner.log 2>&1
  last=$P/${pts##* }/launcher.log
done
