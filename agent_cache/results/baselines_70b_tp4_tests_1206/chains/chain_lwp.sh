#!/usr/bin/env bash
# After the follow-up driver exits: record the GPUs' identity (LOG.md, the restart), add t_lmc120lwp to run_tests.sh
# and run it (README.md, lmc120 follow-ups).
set -u
cd /home/wanhr/sglang/agent_cache
T=results/baselines_70b_tp4_tests_1206
until ! pgrep -f "run_tests.sh lmc120h lmc120lwh" > /dev/null; do sleep 10; done
echo "$(date -u +%FT%TZ) GPUs after the restart (index, uuid, bus id, driver, memory used):"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,driver_version,memory.used --format=csv,noheader
grep -q "^stamp \"tests end\"" "$T/run_tests.sh" || { echo "STOP: unexpected run_tests.sh"; exit 1; }
python3 - <<'PY'
p = "/home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh"
s = open(p).read()
head_old = """#   then: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh lmc120h lmc120lwh"""
head_new = head_old + """
#   lmc120lwp  added after those two ran: lmc120lwh with a 20,008-token prompt (a part-filled last KV block)
#   then: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh lmc120lwp"""
tail_old = """for t in "$@"; do "t_$t"; done"""
add = open("/tmp/claude-1001/s/526613127011/scratchpad/t_lmc_partial.sh").read()
assert s.count(head_old) == 1 and s.count(tail_old) == 1 and "t_lmc120lwp" not in s
s = s.replace(head_old, head_new).replace(tail_old, add.strip("\n") + "\n\n" + tail_old)
open(p, "w", newline="\n").write(s)
PY
bash -n "$T/run_tests.sh" || { echo "STOP: syntax"; exit 1; }
echo "$(date -u +%FT%TZ) lmc120lwp start"
( OUT=$T/lmc120lwp_maps.txt; : > $OUT
  until grep -q "tests end\|STOP:" $T/tests_driver_followup2.log 2>/dev/null; do
    for p in $(pgrep -f "continuum/.venv/bin/python" 2>/dev/null); do
      m=$(grep -o "/[^ ]*lmcache[^ ]*/c_ops[^ ]*\.so" /proc/$p/maps 2>/dev/null | sort -u)
      [ -n "$m" ] && echo "$(date -u +%FT%TZ) pid $p: $m"
    done >> $OUT; sleep 15
  done ) &
bash "$T/run_tests.sh" lmc120lwp > "$T/tests_driver_followup2.log" 2>&1 < /dev/null
wait
echo "$(date -u +%FT%TZ) lmc120lwp end"
grep -a "^20[0-9][0-9]-\|^ok \|^FAIL\|^PASS\|DIFFER\|lookups of\|  *[0-9]* " "$T/tests_driver_followup2.log" | cut -c1-280
