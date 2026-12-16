#!/usr/bin/env bash
# The Terminal-Bench rerun on the v2 trace (2026-12-14), in the order the author asked for: 0.125 for unified,
# continuum_lmcache and vllm_lmcache on the 14B, then on the 30B; a report; then tokencake and sglang_hicache at 0.125
# and the other four rates, the 14B before the 30B. Launch it from zsh with `&`, as every evaluation run was launched,
# so the host-run baselines inherit nice 5 (evaluations/host_activity/README.md); its command line must not name
# run_baselines.sh, which append_methods.py's runner guard looks for.
AC=/home/wanhr/sglang/agent_cache
R=$AC/evaluations/rate
P14=14B_TerminalBench/points/n48_s0
P30=30B_TerminalBench/points/n64_s0
gpu() { nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -; }
echo "tb v2 chain: 0.125 first three launched $(date -u +%FT%TZ), GPU $(gpu)"
bash "$AC/baselines/common/run_baselines.sh" "$R/r125/$P14" "$R/r125/$P30"
sleep 5
for p in "$R/r125/$P14" "$R/r125/$P30"; do
  tail -n 1 "$p/launcher.log" | grep -q '^ALL DONE' || { echo "tb v2 chain: $p has no ALL DONE; the rest not launched"; exit 1; }
done
echo "tb v2 chain: 0.125 first three done $(date -u +%FT%TZ)"
# A failed append leaves only that cell's two 0.125 methods for later; the other rates run anyway.
python3 -B "$AC/evaluations/scripts/append_methods.py" --model qwen3_14b --cell 14B_TerminalBench --cap 48 \
  --points r125:461 --add tokencake,sglang_hicache --after r125 \
  || echo "tb v2 chain: 14B append stopped; its 0.125 tokencake and sglang_hicache are left for later"
python3 -B "$AC/evaluations/scripts/append_methods.py" --model qwen3_30b_a3b --cell 30B_TerminalBench --cap 64 \
  --points r125:461 --add tokencake,sglang_hicache --after r125 \
  || echo "tb v2 chain: 30B append stopped; its 0.125 tokencake and sglang_hicache are left for later"
echo "tb v2 chain: the rest launched $(date -u +%FT%TZ), GPU $(gpu)"
exec bash "$AC/baselines/common/run_baselines.sh" \
  "$R/r125/$P14" "$R/r025/$P14" "$R/r050/$P14" "$R/r075/$P14" "$R/r100/$P14" \
  "$R/r125/$P30" "$R/r025/$P30" "$R/r050/$P30" "$R/r075/$P30" "$R/r100/$P30"
