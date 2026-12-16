#!/bin/bash
# The author's request of 2026-12-12: 0.150 on 14B_TerminalBench, unified then vllm_lmcache, as the next runs. The
# running runner stops before vllm_lmcache at 0.025 (a hold folder created for it); this then removes the hold and its
# STOP lines, runs the 0.150 point, and relaunches the rest with chain_rest_all_resume.sh (finished runs are skipped).
AC=/home/wanhr/sglang/agent_cache; R=$AC/evaluations/rate; LOG=$R/runner_14B_TerminalBench.log
P025=$R/r025/14B_TerminalBench/points/n48_s0; HOLD=$R/r025/14B_TerminalBench/vllm_lmcache/n48_s0
P150=$R/r150/14B_TerminalBench/points/n48_s0
while pgrep -f 'chain_rest_all_resum[e].sh' > /dev/null || pgrep -f '^bash .*baselines/common/run_baseline[s].sh' > /dev/null; do sleep 15; done
tail -n 1 $P025/launcher.log | grep -q '^vllm_lmcache STOP .*exists, left by an earlier attempt' \
  || { echo "r150 chain: the runner did not stop at the hold ($(tail -n 1 $P025/launcher.log | cut -c1-90)); nothing launched" >> $LOG; exit 1; }
[ -d "$HOLD" ] && [ -z "$(ls -A "$HOLD")" ] || { echo "r150 chain: the hold folder is missing or not empty; nothing launched" >> $LOG; exit 1; }
rmdir "$HOLD"
t=$(grep -v '^vllm_lmcache STOP .*exists, left by an earlier attempt' $P025/launcher.log); printf '%s\n' "$t" > $P025/launcher.log
t=$(grep -v -e '^vllm_lmcache STOP .*exists, left by an earlier attempt' -e '^rest chain (resume): 14B_TerminalBench ended without ALL DONE' $LOG); printf '%s\n' "$t" > $LOG
echo "r150 chain: 14B_TerminalBench 0.150 (unified, vllm_lmcache) launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $LOG
bash $AC/baselines/common/run_baselines.sh $P150 >> $LOG 2>&1
sleep 5
tail -n 1 $P150/launcher.log | grep -q '^ALL DONE' || { echo "r150 chain: 0.150 ended without ALL DONE; the rest not relaunched" >> $LOG; exit 1; }
echo "r150 chain: 0.150 done $(date -u +%FT%TZ); relaunching the rest" >> $LOG
exec bash /home/wanhr/agent_cache_dev/gaia_tb_knee/chain_rest_all_resume.sh
