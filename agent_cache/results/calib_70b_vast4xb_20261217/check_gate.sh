#!/usr/bin/env bash
# Copied for the box vast4xb_20261217 from the Vast box's (vast4x_20261216) by new_box_copies.sh, 2026-12-17; B 1600 GiB, settle no.
# The check at H's verdict (chain.sh, step 1) on the 4x RTX PRO 6000 box. Read-only; prints a line a method, then
# "check: PASS" (exit 0) or "check: FAIL" (exit 1). Per method, all of:
#   - its point's launcher.log has "<method> DONE ... errors 0," after its last "<method> LAUNCH";
#   - its tier as the sweep needs it: SGLang (unified, sglang_hicache) four "host pool: ... 100.00 GB host memory"
#     lines; TokenCake its start script's "CPU KV: 372.53 GiB" and "Allocating N CPU tensors" on each of the four
#     ranks; LMCache (both versions) no allocation or pinning failure in its logs;
#   - its disk tier on O_DIRECT, so no page cache holds it (TokenCake has none): the lines, printed, one a rank for
#     SGLang and Continuum, one for vLLM + LMCache's server; and no warning of Continuum's LMCache 0.3.6 that it read
#     a file of an unaligned size through the page cache (local_disk_backend.py, read_file);
#   - over its own run (memory_<method>.tsv rows from that LAUNCH to that DONE): no OOM kill; held memory (the cgroup's
#     in-use less its page cache) rising by at least 0.95 of the tier over its earlier low (SGLang, Continuum and
#     vLLM + LMCache 400 GB: LMCache 0.5.7 pins its whole L1 in the background from the boot on, used or not, in 10 GB
#     steps to "(100.0%)" (lazy_memory_allocator.py; results/20261217_015719_vllm_lmcache/lmcache_server.log);
#     TokenCake 549.8 GB: torch pins each rank's 93.13 GiB as 128 GiB, 400 GB of it used); the least headroom under
#     the cgroup's limit, printed;
#   - each GPU's most memory in use over the run (gpu_<method>.tsv), printed; FAIL within 512 MiB of its total;
#   - the author's NUMA option (b) (LOG.md, 2026-12-17): its LAUNCH line's settings hold HOST_TIER_NODE=0, its driver
#     log's "node memory after the boot" line has node 0's CPUs, and the memory samples have the per-node columns
#     (10 to 17). Printed: the rise of the cgroup's anon + shmem on each node over the run, and from the driver log's
#     "node memory before the boot" on (from the LAUNCH when that line is missing; the line names which), node 0's
#     least free memory and our most page cache there. A tier not all on node 0 (node 1 up 10 GB or more, or node 0 up
#     less than the bar above) is marked, not failed: the author takes a spill as it comes and has it recorded
#     (LOG.md, 2026-12-17, about 03:23Z).
#   host: bash /home/wanhr/sglang/agent_cache/results/calib_70b_vast4xb_20261217/check_gate.sh
set -u
AC=/home/wanhr/sglang/agent_cache
CK=$AC/results/calib_70b_vast4xb_20261217/check_h400
GPU_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
N0CPUS=$(cat /sys/devices/system/node/node0/cpulist)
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
      nr=$(grep -acE 'Allocating [0-9]+ CPU tensors' "$log"); cfg=$(grep -ac 'CPU KV: 372.53 GiB' "$drv")
      tier="CPU tier: 'CPU KV: 372.53 GiB' lines $cfg, ranks allocating $nr of 4"
      [ "$nr" = 4 ] && [ "$cfg" -ge 1 ] || { tier="$tier (FAIL)"; bad=1; }
      need=522 ;;
    vllm_lmcache|continuum_lmcache)
      f=$(cat "$log" "$AC/results/$run"/lmcache_server.log 2> /dev/null | grep -acE 'cudaHostRegister failed|Failed to allocate|pin_memory failed')
      tier="LMCache allocation or pinning failures: $f; $(grep -aoE 'ssd used: [^;]*; baseline store: .*' "$drv" | tail -1)"
      [ "$f" = 0 ] || { tier="$tier (FAIL)"; bad=1; }
      need=380 ;;
    sglang_hicache|unified)
      n=$(grep -acE 'host pool: [0-9]+ tokens, 100\.00 GB host memory' "$log")
      tier="host pools of 100 GB: $n of 4; $(grep -aoE 'L3 cleaner marks: [0-9.,]+' "$drv" | tail -1)"
      [ "$n" = 4 ] || { tier="$tier (FAIL)"; bad=1; }
      need=380 ;;
  esac
  case "$m" in
    sglang_hicache|unified) odn=$(grep -ac 'O_DIRECT is active with a file-based backend' "$log"); odw=4 ;;
    continuum_lmcache) odn=$(grep -ac 'Using O_DIRECT for disk I/O: True' "$log"); odw=4 ;;
    vllm_lmcache) odn=$(cat "$AC/results/$run/lmcache_server.log" 2> /dev/null | grep -ac 'odirect=True'); odw=1 ;;
    *) odn=; odw= ;;
  esac
  if [ -z "$odw" ]; then tier="$tier; no disk tier"
  else
    tier="$tier; O_DIRECT lines $odn of $odw"
    [ "$odn" -ge "$odw" ] || { tier="$tier (FAIL)"; bad=1; }
  fi
  if [ "$m" = continuum_lmcache ]; then
    fb=$(grep -ac 'Cannot use O_DIRECT' "$log")
    tier="$tier, buffered-read warnings $fb"
    [ "$fb" = 0 ] || { tier="$tier (FAIL)"; bad=1; }
  fi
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
  # option (b): the bind as recorded, then each node's anon + shmem as its largest rise over an earlier low; node 0's
  # least free memory and our page cache there from the driver log's "node memory before the boot" (after the drop) on
  rec=$(grep -E "^$m LAUNCH " "$pt/launcher.log" | tail -1 | grep -c ' HOST_TIER_NODE=0 ')
  cpus=$(grep -acE "^node memory after the boot \([^)]*\): cpus $N0CPUS;" "$drv" 2> /dev/null)
  tb=$(grep -a '^node memory before the boot (' "$drv" 2> /dev/null | tail -1 | cut -d'(' -f2 | cut -d')' -f1)
  read -r r0 r1 f0 c0 <<< "$(awk -F'\t' -v t0="$t0" -v t1="$t1" -v tb="${tb:-$t0}" 'NR > 1 && NF >= 17 && $1 >= t0 && $1 <= t1 {
        a = $10 + $12; b = $11 + $13
        if (n == 0) {lo0 = a; lo1 = b; r0 = 0; r1 = 0}
        if (a < lo0) lo0 = a; if (a - lo0 > r0) r0 = a - lo0; if (b < lo1) lo1 = b; if (b - lo1 > r1) r1 = b - lo1
        if ($1 >= tb) {if (!k || $16 + 0 < f0) f0 = $16 + 0; if (!k || $14 - $12 > c0) c0 = $14 - $12; k++}
        n++}
      END {if (n) printf "%.1f %.1f %s %s", r0, r1, k ? sprintf("%.1f", f0) : "-", k ? sprintf("%.1f", c0) : "-"; else print "- - - -"}' "$CK/memory_$m.tsv" 2> /dev/null)"
  from=LAUNCH; [ -z "$tb" ] || from="the boot ($tb)"
  place="bound: LAUNCH $rec, boot ${cpus:-0}; anon + shmem rose ${r0:--} GB on node 0, ${r1:--} GB on node 1; from $from, node 0's least free ${f0:--} GB, our page cache there at most ${c0:--} GB"
  [ "$rec" = 1 ] && [ "${cpus:-0}" -ge 1 ] || { place="$place (FAIL: not bound to node 0)"; bad=1; }
  if [ "${r1:--}" = - ]; then place="$place (FAIL: no per-node samples)"; bad=1
  elif ! awk -v a="$r0" -v b="$r1" -v n="$need" 'BEGIN {exit !(b < 10 && a >= n)}'; then
    place="$place (not all on node 0: recorded, not a FAIL; the author, LOG.md 2026-12-17)"
  fi
  gpu=$(awk -F'\t' -v t0="$t0" -v t1="$t1" -v tot="$GPU_TOTAL" 'NR > 1 && $1 >= t0 && $1 <= t1 {
        for (i = 2; i <= 5; i++) if ($i + 0 > g[i]) g[i] = $i + 0; n++}
      END {if (!n) {print "no samples (FAIL)"; exit}
        s = "GPU most in use (MiB):"; f = 0
        for (i = 2; i <= 5; i++) {s = s " " g[i]; if (tot - g[i] < 512) f = 1}
        printf "%s of %d%s", s, tot, f ? " (FAIL: within 512 MiB of the total)" : ""}' "$CK/gpu_$m.tsv" 2> /dev/null)
  case "$gpu" in *FAIL*|'') bad=1 ;; esac
  echo "  $m: ${done_line%%, ssd*}; $tier; $mem; $place; $gpu"
done
if [ "$bad" = 0 ]; then echo "check: PASS"; else echo "check: FAIL"; exit 1; fi
