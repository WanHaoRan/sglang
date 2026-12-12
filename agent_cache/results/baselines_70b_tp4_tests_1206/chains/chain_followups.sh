#!/usr/bin/env bash
# After the main test driver exits: add the follow-up tests to run_tests.sh and run them (README.md, lmc120 follow-ups).
set -u
cd /home/wanhr/sglang/agent_cache
T=results/baselines_70b_tp4_tests_1206
until ! pgrep -f "run_tests.sh l1 w60 lmc120 pool" > /dev/null; do sleep 10; done
grep -q "^stamp \"tests end\"" "$T/run_tests.sh" || { echo "STOP: unexpected run_tests.sh"; exit 1; }
python3 - <<'PY'
p = "/home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh"
s = open(p).read()
head_old = """#   host: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh l1 w60 lmc120 pool"""
head_new = """#   lmc120h, lmc120lwh  follow-ups to lmc120, added after it ran: PYTHONHASHSEED=0, then also LMCache's layerwise mode
#   host: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh l1 w60 lmc120 pool
#   then: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/run_tests.sh lmc120h lmc120lwh"""
tail_old = """for t in "$@"; do "t_$t"; done"""
add = open("/tmp/claude-1001/s/526613127011/scratchpad/t_lmc_followups.sh").read()
assert s.count(head_old) == 1 and s.count(tail_old) == 1
s = s.replace(head_old, head_new).replace(tail_old, add.strip("\n") + "\n\n" + tail_old)
open(p, "w", newline="\n").write(s)
PY
bash -n "$T/run_tests.sh" || { echo "STOP: syntax"; exit 1; }
echo "$(date -u +%FT%TZ) follow-ups start"
( OUT=$T/lmc120_followup_maps.txt; : > $OUT
  until grep -q "tests end\|STOP:" $T/tests_driver_followup.log 2>/dev/null; do
    for p in $(pgrep -f "continuum/.venv/bin/python" 2>/dev/null); do
      m=$(grep -o "/[^ ]*lmcache[^ ]*/c_ops[^ ]*\.so" /proc/$p/maps 2>/dev/null | sort -u)
      [ -n "$m" ] && echo "$(date -u +%FT%TZ) pid $p: $m"
    done >> $OUT; sleep 15
  done ) &
bash "$T/run_tests.sh" lmc120h lmc120lwh > "$T/tests_driver_followup.log" 2>&1 < /dev/null
wait
echo "$(date -u +%FT%TZ) follow-ups end"
grep -a "^20[0-9][0-9]-\|ok \|FAIL\|PASS\|DIFFER\|hits of\|  *[0-9]* " "$T/tests_driver_followup.log" | cut -c1-260
