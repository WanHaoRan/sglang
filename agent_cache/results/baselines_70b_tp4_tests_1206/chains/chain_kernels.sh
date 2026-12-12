#!/usr/bin/env bash
# Kernel checks for Continuum (README.md, kernel follow-ups), added 2026-12-08 at the author's word that the kernels
# need only be level across systems: record the GPUs' identity, watch which attention and LMCache libraries the
# Continuum processes map, and run run_tests.sh kfa2lvl kfa2 kfilvl (about 30 min, GPUs 0 to 3 busy).
#   host: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/chains/chain_kernels.sh
#   watch: tail -f /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/tests_driver_kernels.log
#   stop: kill this script and the driver, then bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
set -u
cd /home/wanhr/sglang/agent_cache
T=results/baselines_70b_tp4_tests_1206
LOG=$T/tests_driver_kernels.log MAPS=$T/kernels_maps.txt
pgrep -f '^bash .*run_tests\.sh' > /dev/null && { echo "STOP: a test driver is running"; exit 1; }
echo "$(date -u +%FT%TZ) GPUs before the kernel checks (index, uuid, bus id, driver, memory used):"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,driver_version,memory.used --format=csv,noheader
# each Continuum process's mapped attention and LMCache libraries, one line per new pid and library (niced)
( : > "$MAPS"; declare -A seen
  until grep -q "tests end\|STOP:" "$LOG" 2>/dev/null; do
    for p in $(pgrep -f "continuum/.venv/bin/python" 2>/dev/null); do
      for m in $(grep -oE "/[^ ]*(lmcache[^ ]*/c_ops|vllm_flash_attn/_vllm_fa[23]_C|flashinfer[^ ]*/[^ /]+)\.so" \
                   "/proc/$p/maps" 2>/dev/null | sort -u); do
        [ -n "${seen[$p $m]:-}" ] && continue
        seen[$p $m]=1; echo "$(date -u +%FT%TZ) pid $p: $m" >> "$MAPS"
      done
    done; sleep 15
  done ) &
renice -n 19 -p $! > /dev/null; ionice -c3 -p $!
bash "$T/run_tests.sh" kfa2lvl kfa2 kfilvl > "$LOG" 2>&1 < /dev/null
wait
echo "$(date -u +%FT%TZ) kernel checks end"
grep -a "^20[0-9][0-9]-\|^ok \|^FAIL\|^PASS\|DIFFER\|SAME\|hits of\|attention:\|  *[0-9][0-9]* [A-Z]" "$LOG" | cut -c1-260
echo "libraries mapped (count of process-library pairs):"
sed 's/^[^ ]* pid [0-9]*: //' "$MAPS" | sort | uniq -c
