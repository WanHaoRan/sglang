#!/usr/bin/env bash
# After the checks of 17:51Z: the disk's page-file rate (disk_bench/page_files.py, the disk idle), then the GPU pool
# probes of the three vLLM-based methods at P tokens (pool_probe.sh). Output: results/pool_probe_70b_vast4x_20261216/run.log.
#   bash -c 'setsid nohup bash .../run_after_checks.sh <P> > /dev/null 2>&1 < /dev/null &'   (NCCL_P2P_LEVEL=SYS exported)
AC=/home/wanhr/sglang/agent_cache
P=${1:?P}
OUT=$AC/results/pool_probe_70b_vast4x_20261216
mkdir -p "$OUT"
exec >> "$OUT/run.log" 2>&1
until grep -q 'ALL CHECKS ENDED' "$AC/results/checks_70b_vast4x_20261216_p2p/summary.txt" 2> /dev/null; do sleep 15; done
sleep 10
echo "$(date -u +%FT%TZ) disk: $(python3 -I "$AC/evaluations/rtx70b/setup/disk_bench/page_files.py" 400 4)"
echo "$(date -u +%FT%TZ) disk (16 writers): $(python3 -I "$AC/evaluations/rtx70b/setup/disk_bench/page_files.py" 100 16)"
for m in vllm_lmcache continuum_lmcache tokencake; do
  bash "$AC/evaluations/rtx70b/setup/pool_probe/pool_probe.sh" "$m" "$P"
  sleep 5
done
echo "$(date -u +%FT%TZ) probes done"
