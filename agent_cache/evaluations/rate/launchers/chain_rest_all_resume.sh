#!/bin/bash
# Relaunch of chain_rest_all.sh after a preemption (resumable; the running chain is not edited). Per cell, in the
# author's order: skip a cell whose r100 launcher.log ends with ALL DONE; run the 0.025 pair and the append only if the
# cell's 0.125 queue still holds two methods; then the runner on all five points (finished methods are skipped).
AC=/home/wanhr/sglang/agent_cache
R=$AC/evaluations/rate
for spec in qwen3_14b:14B_GAIA:48 qwen3_30b_a3b:30B_GAIA:64 qwen3_14b:14B_TerminalBench:48 qwen3_30b_a3b:30B_TerminalBench:64; do
  IFS=: read -r model cell cap <<< "$spec"; P=$cell/points/n${cap}_s0; LOG=$R/runner_$cell.log
  tail -n 1 $R/r100/$P/launcher.log 2>/dev/null | grep -q '^ALL DONE' && continue
  echo "rest chain (resume): $cell launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $LOG
  if [ "$(grep -vc '^#' $R/r125/$P/queue.txt)" = "2" ]; then
    bash $AC/baselines/common/run_baselines.sh $R/r125/$P $R/r025/$P >> $LOG 2>&1
    sleep 5
    tail -n 1 $R/r025/$P/launcher.log | grep -q '^ALL DONE' || { echo "rest chain (resume): $cell's pair ended without ALL DONE" >> $LOG; exit 1; }
    python3 -B $AC/evaluations/scripts/append_methods.py --model $model --cell $cell --cap $cap >> $LOG 2>&1 \
      || { echo "rest chain (resume): $cell's append stopped" >> $LOG; exit 1; }
  fi
  bash $AC/baselines/common/run_baselines.sh $R/r125/$P $R/r025/$P $R/r050/$P $R/r075/$P $R/r100/$P >> $LOG 2>&1
  sleep 5
  tail -n 1 $R/r100/$P/launcher.log | grep -q '^ALL DONE' || { echo "rest chain (resume): $cell ended without ALL DONE" >> $LOG; exit 1; }
done
