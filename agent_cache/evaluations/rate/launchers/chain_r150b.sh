#!/bin/bash
# The author's requests of 2026-12-12: after 14B_TerminalBench's 0.150 pair (its runner was started by chain_r150.sh,
# which this replaces), 30B_TerminalBench at 0.150 with unified, vllm_lmcache and continuum_lmcache; then the rest of the
# sweep with chain_rest_all_resume.sh (finished runs are skipped).
AC=/home/wanhr/sglang/agent_cache; R=$AC/evaluations/rate
L14=$R/runner_14B_TerminalBench.log; L30=$R/runner_30B_TerminalBench.log
P14=$R/r150/14B_TerminalBench/points/n48_s0; P30=$R/r150/30B_TerminalBench/points/n64_s0
while pgrep -f '^bash .*baselines/common/run_baseline[s].sh' > /dev/null; do sleep 15; done
sleep 5
tail -n 1 $P14/launcher.log | grep -q '^ALL DONE' || { echo "r150 chain: 14B 0.150 ended without ALL DONE; nothing more launched" >> $L14; exit 1; }
echo "r150 chain: 14B_TerminalBench 0.150 done $(date -u +%FT%TZ)" >> $L14
echo "r150 chain: 30B_TerminalBench 0.150 (unified, vllm_lmcache, continuum_lmcache) launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $L30
bash $AC/baselines/common/run_baselines.sh $P30 >> $L30 2>&1
sleep 5
tail -n 1 $P30/launcher.log | grep -q '^ALL DONE' || { echo "r150 chain: 30B 0.150 ended without ALL DONE; the rest not relaunched" >> $L30; exit 1; }
echo "r150 chain: 30B_TerminalBench 0.150 done $(date -u +%FT%TZ); relaunching the rest" >> $L30
exec bash /home/wanhr/agent_cache_dev/gaia_tb_knee/chain_rest_all_resume.sh
