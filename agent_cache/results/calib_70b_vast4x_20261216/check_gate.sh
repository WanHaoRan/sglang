#!/usr/bin/env bash
# The check at H's verdict (chain.sh, step 1) on the 4x RTX PRO 6000 box. Read-only; prints a line a method, then
# "check: PASS" (exit 0) or "check: FAIL" (exit 1). Per method, all of:
#   - its point's launcher.log has "<method> DONE ... errors 0," after its last "<method> LAUNCH";
#   - its tier as the sweep needs it: SGLang (unified, sglang_hicache) four "host pool: ... 100.00 GB host memory"
#     lines; TokenCake its start script's "CPU KV: 256.00 GiB" and "Allocating N CPU tensors" on each of the four
#     ranks; LMCache (both versions) no allocation or pinning failure in its logs;
#   - over its own run (memory_<method>.tsv rows from that LAUNCH to that DONE): no OOM kill; for the tiers allocated
#     whole at boot, held memory (the cgroup's in-use less its page cache) rising by at least 0.95 of the tier over its
#     earlier low (SGLang 400 GB, Continuum 400 GB, TokenCake 256 GiB = 274.9 GB; vLLM + LMCache's L1 grows as it
#     fills, printed only); the least headroom under the cgroup's limit, printed;
#   - each GPU's most memory in use over the run (gpu_<method>.tsv), printed; FAIL within 512 MiB of its total.
#   host: bash /home/wanhr/sglang/agent_cache/results/calib_70b_vast4x_20261216/check_gate.sh
set -u
AC=/home/wanhr/sglang/agent_cache
CK=$AC/results/calib_70b_vast4x_20261216/check_h400
GPU_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
bad=0
for m in tokencake vllm_lmcache continuum_lmcache sglang_hicache unified; do
  pt=$CK/$m/70B_FreeInference/points/n48_s0
  done_line=$(grep -E "^$m DONE [^ ]+ requests [0-9]+ errors 0," "$pt/launcher.log" 2> /dev/null | tail -1)
  if [ -z "$done_line" ]; then echo "  $m: FAIL, no DONE with errors 0 in $pt/launcher.log"; bad=1; continue; fi
  t0=$(grep -E "^$m LAUNCH " "$pt/launcher.log" | tail -1 | cut -d' ' -f3)
  t1=$(cut -d' ' -f3 <<< "$done_line")
  if [ -z "$t0" ] || [[ "$t0" > "$t1" ]]; then echo "  $m: FAIL, no DONE after its last LAUNCH (${t0:-none})"; bad=1; continue; fi
  run=$(awk -v m="$m" '$1 == m {print $2}' "$pt/manifest.txt" | tail -1)
  log=$AC/results/$run/server.log
  drv=$(ls -t "$pt"/driver_"$m"_*.log 2> /dev/null | head -1)
  [ -s "$log" ] || { echo "  $m: FAIL, no server log at $log"; bad=1; continue; }
  need=0
  case "$m" in
    tokencake)
      nr=$(grep -acE 'Allocating [0-9]+ CPU tensors' "$log"); cfg=$(grep -ac 'CPU KV: 256.00 GiB' "$drv")
      tier="CPU tier: 'CPU KV: 256.00 GiB' lines $cfg, ranks allocating $nr of 4"
      [ "$nr" = 4 ] && [ "$cfg" -ge 1 ] || { tier="$tier (FAIL)"; bad=1; }
      need=261 ;;
    vllm_lmcache|continuum_lmcache)
      f=$(cat "$log" "$AC/results/$run"/lmcache_server.log 2> /dev/null | grep -acE 'cudaHostRegister failed|Failed to allocate|pin_memory failed')
      tier="LMCache allocation or pinning failures: $f; $(grep -aoE 'ssd used: [^;]*; baseline store: .*' "$drv" | tail -1)"
      [ "$f" = 0 ] || { tier="$tier (FAIL)"; bad=1; }
      [ "$m" = continuum_lmcache ] && need=380 ;;
    sglang_hicache|unified)
      n=$(grep -acE 'host pool: [0-9]+ tokens, 100\.00 GB host memory' "$log")
      tier="host pools of 100 GB: $n of 4; $(grep -aoE 'L3 cleaner marks: [0-9.,]+' "$drv" | tail -1)"
      [ "$n" = 4 ] || { tier="$tier (FAIL)"; bad=1; }
      need=380 ;;
  esac
  read -r rise held head oom ns <<< "$(awk -F'\t' -v t0="$t0" -v t1="$t1" 'NR > 1 && $1 >= t0 && $1 <= t1 {
        h = $7 + 0
        if (n == 0) {lo = h; rise = 0; hmax = h; hd = $8 + 0; oa = $9 + 0}
        if (h < lo) lo = h; if (h - lo > rise) rise = h - lo; if (h > hmax) hmax = h; if ($8 + 0 < hd) hd = $8 + 0
        oz = $9 + 0; n++}
      END {if (n) printf "%.1f %.1f %.1f %d %d", rise, hmax, hd, oz - oa, n; else print "- - - - 0"}' "$CK/memory_$m.tsv" 2> /dev/null)"
  [ -n "${ns:-}" ] || ns=0
  mem="held rose $rise GB to $held GB, least headroom $head GB, OOM kills +$oom, over $ns samples"
  if [ "$ns" = 0 ]; then mem="$mem (FAIL: no samples)"; bad=1
  else
    [ "$oom" = 0 ] || { mem="$mem (FAIL: an OOM kill)"; bad=1; }
    awk -v r="$rise" -v n="$need" 'BEGIN {exit !(r >= n)}' || { mem="$mem (FAIL: under $need GB, the tier not all allocated)"; bad=1; }
  fi
  gpu=$(awk -F'\t' -v t0="$t0" -v t1="$t1" -v tot="$GPU_TOTAL" 'NR > 1 && $1 >= t0 && $1 <= t1 {
        for (i = 2; i <= 5; i++) if ($i + 0 > g[i]) g[i] = $i + 0; n++}
      END {if (!n) {print "no samples (FAIL)"; exit}
        s = "GPU most in use (MiB):"; f = 0
        for (i = 2; i <= 5; i++) {s = s " " g[i]; if (tot - g[i] < 512) f = 1}
        printf "%s of %d%s", s, tot, f ? " (FAIL: within 512 MiB of the total)" : ""}' "$CK/gpu_$m.tsv" 2> /dev/null)
  case "$gpu" in *FAIL*|'') bad=1 ;; esac
  echo "  $m: ${done_line%%, ssd*}; $tier; $mem; $gpu"
done
if [ "$bad" = 0 ]; then echo "check: PASS"; else echo "check: FAIL"; exit 1; fi
