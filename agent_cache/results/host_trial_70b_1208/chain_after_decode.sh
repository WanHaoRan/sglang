#!/usr/bin/env bash
# Starts the host trial (chain_host_trial.sh, this folder) when the decode chain ends: the author, 2026-12-08, "go ahead
# with the trial after the chain". The trial runs our arm alone, so it does not wait on the decode chain's verdicts;
# its own checks stop it unless the GPUs are idle and no driver runs.
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_decode.sh <DECODE_PID> \
#           > /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain.log 2>&1 < /dev/null &
set -u
DEC_PID=$1
echo "$(date -u +%FT%TZ) waiting for the decode chain (pid $DEC_PID) to end"
while kill -0 "$DEC_PID" 2>/dev/null; do sleep 15; done
echo "$(date -u +%FT%TZ) the decode chain ended; its last lines:"
tail -4 /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/tests_driver_decode.log
sleep 30  # the last server's GPU memory drains
exec bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_host_trial.sh
