#!/usr/bin/env bash
# Pause the check of 2026-12-16 (check_model.sh, launched 17:21:14Z) once ours has its verdict, so the GPUs are free
# for the NCCL measurement (LOG.md, "Prefill is 3 to 6 times slower than on the first box"); the other seven systems
# run again afterwards into the same CHECK_OUT (summary.txt is appended to). Kills the driver's three bash processes
# (pids given), then stops whatever server is up with the two stop scripts.
#   bash -c 'setsid nohup bash .../pause_checks_after_ours.sh <pids> > .../pause_after_ours.log 2>&1 < /dev/null &'
AC=/home/wanhr/sglang/agent_cache
S=$AC/results/checks_70b_vast4x_20261216/summary.txt
until grep -q '^ours: ' "$S"; do sleep 3; done
echo "$(date -u +%FT%TZ) $(grep '^ours: ' "$S")"
kill "$@" 2>&1
sleep 2
echo "$(date -u +%FT%TZ) drivers left: $(pgrep -fc '^bash evaluations/scripts/check_model\.sh')"
bash "$AC/baselines/common/stop_server.sh" 2>&1 | tail -2
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh 2>&1 | tail -2
sleep 5
echo "$(date -u +%FT%TZ) after stop: python servers $(pgrep -fc 'sglang.launch_server|vllm serve|vllm.entrypoints') ; port 30000 $( (exec 3<>/dev/tcp/127.0.0.1/30000) 2>/dev/null && echo busy || echo free)"
