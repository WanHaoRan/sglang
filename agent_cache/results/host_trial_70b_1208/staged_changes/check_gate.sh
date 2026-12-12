#!/usr/bin/env bash
# The check point's verdict (chain_after_trial.sh, step 1): each of the four other methods booted at the host size H
# with its tier where the sweep needs it. Prints one line a method and ends "check: PASS" (exit 0) or "check: FAIL"
# (exit 1); sweep_70B.sh refuses to start without a PASS. Read-only. Per method, all of:
#   - its point's launcher.log has "<method> DONE ... errors 0," (the launcher's own DONE allows up to 1 %) after its
#     last "<method> LAUNCH";
#   - tokencake: the fork's "Allocating N CPU tensors" on each of the 4 ranks, and a "CPU tier tensor ... pinned True"
#     line (patches/0001) for each of those tensors, none "pinned False";
#   - vllm_lmcache, continuum_lmcache: no LMCache allocation or pinning failure in its logs ("cudaHostRegister failed",
#     LMCache 0.5.7's pin_memory.py; "Failed to allocate", both versions' memory_management.py; "pin_memory failed");
#   - sglang_hicache: 4 "host pool: ... <H/4>.00 GB host memory" lines (one tier a rank);
#   - over the method's own run (its sampler's rows from that LAUNCH to that DONE; a relaunch's rows and a failed
#     attempt's earlier rows are left out): node 1's held memory (used outside its page cache) grew by under
#     10 GB; node 0's numa_foreign rose by at most 1 GiB of pages; no OOM kill; and for the tiers allocated whole at
#     boot (TokenCake, continuum_lmcache, sglang_hicache) node 0's held memory grew by at least 0.95 H. The bind's reach
#     is measured, not read from the code: libcuda makes raw mbind and set_mempolicy calls (a review, 2026-12-11).
#   host: bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/check_gate.sh <600|800>
set -u
AC=/home/wanhr/sglang/agent_cache
H=${1:-}
case "$H" in 600|800) ;; *) echo "STOP: name the host size, 600 or 800"; exit 2 ;; esac
R=$((H / 4))
CK=$AC/results/host_trial_70b_1208/check_h$H
bad=0
for m in tokencake vllm_lmcache continuum_lmcache sglang_hicache; do
  pt=$CK/$m/70B_FreeInference/points/n48_s0
  done_line=$(grep -E "^$m DONE [^ ]+ requests [0-9]+ errors 0," "$pt/launcher.log" 2> /dev/null | tail -1)
  if [ -z "$done_line" ]; then
    echo "  $m: FAIL, no DONE with errors 0 in $pt/launcher.log"; bad=1; continue
  fi
  # the run's span: its last LAUNCH (written before the wait for an idle node 0 and the boot) to its DONE; same
  # format as the samples' first column, so the strings compare as times
  t0=$(grep -E "^$m LAUNCH " "$pt/launcher.log" | tail -1 | cut -d' ' -f3)
  t1=$(cut -d' ' -f3 <<< "$done_line")
  if [ -z "$t0" ] || [[ "$t0" > "$t1" ]]; then
    echo "  $m: FAIL, no DONE with errors 0 after its last LAUNCH (${t0:-none}) in $pt/launcher.log"; bad=1; continue
  fi
  run=$(awk -v m="$m" '$1 == m {print $2}' "$pt/manifest.txt" | tail -1)
  log=$AC/results/$run/server.log
  [ -s "$log" ] || { echo "  $m: FAIL, no server log at $log"; bad=1; continue; }
  case "$m" in
    tokencake)
      # one tensor a rank under the V1 runner's cross-layer layout (this row's), one a layer's K or V otherwise
      read -r nr nt <<< "$(grep -aoE 'Allocating [0-9]+ CPU tensors' "$log" | awk '{n++; s += $2} END {print n + 0, s + 0}')"
      n=$(grep -ac 'CPU tier tensor .* pinned True' "$log"); f=$(grep -ac 'pinned False' "$log")
      tier="CPU tensors $nt on $nr ranks; tier lines pinned True: $n of $nt, pinned False: $f"
      [ "$nr" = 4 ] && [ "$nt" -gt 0 ] && [ "$n" = "$nt" ] && [ "$f" = 0 ] || { tier="$tier (FAIL)"; bad=1; } ;;
    vllm_lmcache|continuum_lmcache)
      f=$(cat "$log" "$AC/results/$run"/lmcache_server.log 2> /dev/null | grep -acE 'cudaHostRegister failed|Failed to allocate|pin_memory failed')
      tier="LMCache allocation or pinning failures: $f"
      [ "$f" = 0 ] || { tier="$tier (FAIL)"; bad=1; } ;;
    sglang_hicache)
      n=$(grep -acE "host pool: [0-9]+ tokens, $R\.00 GB host memory" "$log")
      tier="host pools of $R GB: $n of 4"
      [ "$n" = 4 ] || { tier="$tier (FAIL)"; bad=1; } ;;
  esac
  # this run's samples in numa_memory_<method>.tsv, t0 to t1 (the file also keeps any other launch's rows; its first
  # rows here may still hold the previous method's tier, before the idle wait ends): each node's held memory (columns
  # 6 and 11, GB) as its largest rise over an earlier low, so the previous tier's release is not counted; node 0's
  # numa_foreign (13, pages: an allocation meant for node 0 placed on node 1, which a strict bind never makes) and the
  # OOM kills (16), last - first
  read -r g0 g1 f0 oom ns <<< "$(awk -F'\t' -v t0="$t0" -v t1="$t1" 'NR > 1 && $6 != "" && $1 >= t0 && $1 <= t1 {
        v0 = $6 + 0; v1 = $11 + 0
        if (n == 0) {lo0 = v0; lo1 = v1; g0 = 0; g1 = 0; fa = $13 + 0; oa = $16 + 0}
        if (v0 < lo0) lo0 = v0; if (v0 - lo0 > g0) g0 = v0 - lo0
        if (v1 < lo1) lo1 = v1; if (v1 - lo1 > g1) g1 = v1 - lo1
        fz = $13 + 0; oz = $16 + 0; n++}
      END {if (n) printf "%.1f %.1f %d %d %d", g0, g1, fz - fa, oz - oa, n; else print "- - - - 0"}' \
      "$CK/numa_memory_$m.tsv" 2> /dev/null)"
  [ -n "${ns:-}" ] || ns=0
  place="node 0 held +$g0 GB, node 1 held +$g1 GB, node 0 foreign pages +$f0, OOM kills +$oom, over $ns samples"
  if [ "$ns" = 0 ]; then
    place="$place (FAIL: no samples)"; bad=1
  else
    awk -v g="$g1" 'BEGIN {exit !(g >= 10)}' && { place="$place (FAIL: node 1 took 10 GB or more)"; bad=1; }
    [ "$f0" -le 262144 ] || { place="$place (FAIL: over 1 GiB meant for node 0 went to node 1)"; bad=1; }
    [ "$oom" = 0 ] || { place="$place (FAIL: an OOM kill)"; bad=1; }
    # the tiers allocated whole at boot: SGLang's prefaulted pool, TokenCake's patched tensor, LMCache 0.3.6's
    # alloc_pinned_ptr; vLLM + LMCache 0.5.7's L1 grows as it fills (its LazyMemoryAllocator), so it is printed only
    case "$m" in
      tokencake|continuum_lmcache|sglang_hicache)
        awk -v g="$g0" -v h="$H" 'BEGIN {exit !(g >= 0.95 * h)}' \
          || { place="$place (FAIL: node 0 grew by under 0.95 x $H GB: the tier is not all on node 0)"; bad=1; } ;;
    esac
  fi
  echo "  $m: ${done_line%%, ssd*}; $tier; $place"
done
if [ "$bad" = 0 ]; then echo "check: PASS"; else echo "check: FAIL"; exit 1; fi
