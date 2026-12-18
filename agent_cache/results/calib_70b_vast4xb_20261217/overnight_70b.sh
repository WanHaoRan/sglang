#!/usr/bin/env bash
# The 70B calibration's unattended follow-up on the box vast4xb_20261217 (evaluations/rtx70b/LOG.md 2026-12-17, about
# 05:04Z). Once the chain launched 04:40:42Z (chain.sh 24 12 48, pid 81174) has ended:
#  1. main's calibration rule, with a cap added wherever it cannot settle (calib_next.py; each cap by METHODS=none
#     chain.sh <cap> in the foreground, its lines appended to chain.log), until calib_next.py's ACTION final;
#  2. the five rates by the fill rule, from that line's c, CAP and cycle (rate_grid_70b.py --need 2,3: a problem at
#     points 1, 4 or 5, which the rate check does not run, is a NOTE line, not a stop);
#  3. both SGLang checks at H = 400 rerun (LOG.md 2026-12-17, 06:45Z: unified's passed on the 692,800-token pool the
#     miner left it, HiCache's is void). This script moves nothing under check_h400/: while either check is one
#     launched before the miner's containment ended (05:45:17Z), it waits, the GPUs idle, for that check's folder to
#     be moved aside by hand; then it reruns the checks moved aside by METHODS="<them>" chain.sh with no cap (about
#     14 min a check, its lines appended to chain.log). A check launched after 05:45:17Z, by hand or here, is not
#     rerun; each must have launched and ended (DONE or STOP). unified's must have taken the profile's pool
#     (GPU_KV_TOKENS); sglang_hicache's outcome is recorded (the rate check does not run it). Then the gate's lines of
#     unified, vllm_lmcache and continuum_lmcache must hold no FAIL. The void ones can be moved aside at any time (the
#     chain's checks ended at 05:45Z; an added cap's gate then lacks them, which is recorded, not a stop):
#       cd /home/wanhr/sglang/agent_cache/results/calib_70b_vast4xb_20261217/check_h400 \
#         && mv sglang_hicache sglang_hicache.void_miner && mv unified unified.void_miner
#     GATE_AS_IS=1 in its environment, on the author's decision alone: no rerun, step 4 on the gate as it stands;
#  4. the rate check: the middle point (3s) and the second (2s) written at the sweep's own paths (write_points.sh with
#     HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no), sglang_hicache and tokencake commented out of each queue.txt (the full
#     queue kept beside it as queue.txt.full: copy it back before the sweep), then sweep_70B.sh RATE_CHECK=1 on the
#     middle point, then the second, in the foreground (its lines appended to evaluations/rate/runner_70B.log);
#  5. rate_check_70b.py's summary and the middle point's verdict into rate_check_summary.txt.
# Every step is stamped in UTC on stdout (overnight.log). A stop writes its reason and leaves the GPUs idle; nothing is
# retried. A STOP inside a check (the waited chain's or a rerun) is recorded, not a stop (chain.sh:22, a failed check
# does not stop the caps). A driver started beside this script (a check or a sweep by hand) stops it at its next wait
# for idle (10 min at most), but for step 3's wait, which waits it out.
#   host: bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR \
#           -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS setsid nohup bash \
#           results/calib_70b_vast4xb_20261217/overnight_70b.sh \
#           >> results/calib_70b_vast4xb_20261217/overnight.log 2>&1 < /dev/null &'
#   (bash -c: zsh runs a `&` job at nice 5, which the baselines would inherit; setsid: it must lead its session, for
#   the stop below.) DRY_RUN=1 in its environment: no wait for the chain or in step 3, and the chain.sh,
#   check_gate.sh, write_points.sh, queue edit and sweep_70B.sh commands are printed, not run.
#   stop: pkill -TERM -s <pid>, the pid in its 'overnight start' line: it and all it started (chain.sh or sweep_70B.sh,
#   their launcher and samplers); then docker exec sglang_hicache pkill -f "[r]eplay_", bash
#   baselines/common/stop_server.sh and docker exec sglang_hicache bash
#   /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh (chain.sh:29-30).
#   after a stop in step 3: deal with its cause (a rerun check to repeat: move its folder aside under a new name),
#   then relaunch; the calibration being final, it adds no cap and comes back to step 3.
#   after a stop in step 4: a relaunch stops at the cells written; go on by hand: move the interrupted method's run
#   folder aside (its STOP line says which), run sweep_70B.sh by its header's line with RATE_CHECK=1 on the two points,
#   then rate_check_70b.py as the 'rate check' and step 5 lines of overnight.log show.
set -u
NODE=0; NCPUS=$(cat /sys/devices/system/node/node$NODE/cpulist) || { echo "$(date -u +%FT%TZ) STOP: no CPU list for node $NODE"; exit 1; }
[ "$(taskset -cp $$ | awk '{print $NF}')" = "$NCPUS" ] || [ -n "${NODE_REEXEC:-}" ] \
  || NODE_REEXEC=1 exec taskset -c "$NCPUS" bash "$(readlink -f "$0")" "$@"
cd /home/wanhr/sglang/agent_cache || exit 1
D=results/calib_70b_vast4xb_20261217
SW=evaluations/rtx70b/setup/sweep_vast4xb_20261217
RUNNER=evaluations/rate/runner_70B.log
CHAIN_PID=81174; CHAIN_T0=2026-12-17T04:40:42Z
DRIVERS='(^|/)bash .*(run_tests|run_baselines|check_model|run_campaigns|chain[a-z_]*|sweep_70B)\.sh'
STOPPAT='(^|[ :])STOP[ :]|STAGE FAILED'
CHAIN_CAPS=" 8 12 16 24 32 40 48 56 64 96 128 "
CHECKED="continuum_lmcache unified vllm_lmcache"
MAX_ADDED=4
CK=$D/check_h400
RERUN="sglang_hicache unified"
# the end of the miner's containment (LOG.md 2026-12-17, 05:41:28Z to 05:45:17Z)
CLEAN_T=2026-12-17T05:45:17Z
PROFILE=evaluations/models/llama3_3_70b.env
DRY=${DRY_RUN:-}
GATE_AS_IS=${GATE_AS_IS:-}
stamp() { echo "$(date -u +%FT%TZ) $*"; }
stop() { stamp "STOP: $*"; stamp "overnight end: stopped${DRY:+ (DRY_RUN)}; the GPUs are left idle"; exit 1; }
py() { nice -n 19 ionice -c3 /usr/bin/python3 -I -B "$@" 9<&-; }
indent() { sed 's/^/  | /'; }

[ "$(taskset -cp $$ | awk '{print $NF}')" = "$NCPUS" ] || stop "this script runs on CPUs $(taskset -cp $$ | awk '{print $NF}'), not node $NODE's ($NCPUS)"
! tr '\0' ' ' < /proc/$$/cmdline | grep -qE "$DRIVERS" || stop "this script's command line matches the drivers' pattern, so chain.sh and sweep_70B.sh would refuse to start"
if [ -z "$DRY" ]; then
  # the lock: this file on fd 9, which the long-running children do not inherit (9<&-)
  exec 9< "$(readlink -f "$0")"
  # a second launch writes into the running one's log: one line with its own pid, no STOP
  flock -n 9 || { stamp "pid $$, a second launch: not started, another overnight_70b.sh holds the lock (it goes on)"; exit 1; }
  [ "$(ps -o ni= -p $$ | tr -d ' ')" = 0 ] || stop "this script runs at nice $(ps -o ni= -p $$ | tr -d ' '), which the baselines would inherit: launch it with bash -c"
  [ "$(ps -o sid= -p $$ | tr -d ' ')" = "$$" ] || stop "this script does not lead its session (sid $(ps -o sid= -p $$ | tr -d ' ')), so pkill -s $$ would not stop what it starts: launch it with setsid, as the header shows"
fi
case "$GATE_AS_IS" in ''|1) ;; *) stop "GATE_AS_IS is 1 or unset (got $GATE_AS_IS)" ;; esac
export NCCL_P2P_LEVEL=SYS HF_HUB_OFFLINE=1
unset HF_HOME VIRTUAL_ENV UV_PYTHON_INSTALL_DIR UV_PYTHON_PREFERENCE UV_LINK_MODE
stamp "overnight start: pid $$, sid $(ps -o sid= -p $$ | tr -d ' '), CPUs $(taskset -cp $$ | awk '{print $NF}'), nice $(ps -o ni= -p $$ | tr -d ' ')${DRY:+; DRY_RUN: chain.sh, check_gate.sh, write_points.sh, the queue edits and sweep_70B.sh are printed, not run}${GATE_AS_IS:+; GATE_AS_IS=1: no SGLang check rerun, step 4 on the gate as it stands}"

# pids of the drivers' pattern, but for this script and its ancestors (chain.sh's own test)
drivers() {
  local anc=" $$ " p=$$ q
  while p=$(awk '/^PPid:/ {print $2}' "/proc/$p/status" 2> /dev/null) && [ -n "$p" ] && [ "$p" -gt 1 ]; do anc+="$p "; done
  for q in $(pgrep -f "$DRIVERS"); do case "$anc" in *" $q "*) ;; *) echo "$q" ;; esac; done
}

# 20 s, then until no other driver runs (a chain's drive monitor outlives its runner by up to 10 s), at most 10 min
wait_idle() {
  local i
  sleep 20 9<&-
  for i in $(seq 1 60); do
    [ -z "$(drivers)" ] && return 0
    sleep 10 9<&-
  done
  stop "a driver still runs (pids $(drivers | paste -sd' ' -)) 10 min after the last step"
}

# a STOP or STAGE FAILED line, with the chain's step it fell in: a check (recorded) or anything else (a stop)
chain_stops() {
  awk '$2 == "check" && $3 ~ /:$/ {sec = "check " substr($3, 1, length($3) - 1)}
       $2 == "cap" && $4 == "start:" {sec = "cap " $3}
       /(^|[ :])STOP[ :]|STAGE FAILED/ {print (sec == "" ? "chain" : sec) ": " $0}'
}

wait_chain() {
  local n=0 l0 since bad
  while [ -r /proc/$CHAIN_PID/cmdline ] && tr '\0' ' ' < /proc/$CHAIN_PID/cmdline | grep -q 'calib_70b_vast4xb_20261217/chain\.sh'; do
    [ -z "$DRY" ] || { stamp "DRY_RUN: the chain (pid $CHAIN_PID) still runs; not waited for"; return 0; }
    [ $((n % 60)) = 0 ] && stamp "waiting for the chain (pid $CHAIN_PID); its last step: $(grep -E '^[^ ]+Z (check|cap|chain) ' $D/chain.log | tail -1)"
    n=$((n + 1)); sleep 60 9<&-
  done
  l0=$(grep -n "^$CHAIN_T0 GPU pool " $D/chain.log | tail -1 | cut -d: -f1)
  [ -n "$l0" ] || stop "chain.log has no line of the launch at $CHAIN_T0"
  # its lines end at its first 'chain end': later ones are this script's own chain.sh runs, judged as they ran
  since=$(tail -n +"$l0" $D/chain.log | awk '{print} $2 == "chain" && $3 == "end" && NF == 3 {exit}')
  if ! grep -qE '^[^ ]+ chain end$' <<< "$since"; then
    [ -z "$DRY" ] || { stamp "DRY_RUN: no 'chain end' after $CHAIN_T0 yet"; return 0; }
    stop "the chain (pid $CHAIN_PID) is gone without a 'chain end' line after its launch at $CHAIN_T0"
  fi
  stamp "the chain ended: $(grep -E '^[^ ]+ chain end$' <<< "$since" | tail -1); the gate said: $(grep -E '^check: (PASS|FAIL)$' <<< "$since" | tail -1)"
  chain_stops <<< "$since" | indent
  bad=$(chain_stops <<< "$since" | grep -v '^check ')
  [ -z "$bad" ] || stop "the chain has a STOP or STAGE FAILED line outside its checks (above)"
}

# one added cap; chain.sh's lines and its run_baselines.sh's lines go to chain.log, as the running chain's
run_cap() {
  local cap=$1 sz rc new
  sz=$(stat -c %s $D/chain.log)
  stamp "cap $cap: METHODS=none bash $D/chain.sh $cap >> $D/chain.log 2>&1 < /dev/null (about 1 h 15 min, to about $(date -u -d '+75 min' +%H:%MZ))"
  METHODS=none bash $D/chain.sh "$cap" >> $D/chain.log 2>&1 < /dev/null 9<&-; rc=$?
  new=$(tail -c +$((sz + 1)) $D/chain.log)
  stamp "cap $cap: chain.sh rc $rc; $(grep -E '^[^ ]+ (cap [0-9]+ (start|end)|chain end)' <<< "$new" | cut -d' ' -f2- | sed 's/: .*//' | paste -sd'|' - | sed 's/|/; /g')"
  grep -E "$STOPPAT" <<< "$new" | indent
  ! grep -qE "$STOPPAT" <<< "$new" || stop "cap $cap: a STOP or STAGE FAILED line in chain.log (above)"
  grep -qE "^[^ ]+ cap $cap end \(run_baselines rc 0\)$" <<< "$new" && grep -qE '^[^ ]+ chain end$' <<< "$new" && [ "$rc" = 0 ] \
    || stop "cap $cap: chain.sh (rc $rc) did not end with 'cap $cap end (run_baselines rc 0)' and 'chain end'"
}

# a check's state: absent; new (written, not launched); void (launched before $CLEAN_T); running (launched after it,
# no DONE or STOP since); or "ran: " and its DONE or STOP line
check_state() {
  local m=$1 pt=$CK/$1/70B_FreeInference/points/n48_s0 t0 end
  [ -e "$CK/$m" ] || { echo absent; return; }
  t0=$(grep -E "^$m LAUNCH " "$pt/launcher.log" 2> /dev/null | tail -1 | cut -d' ' -f3)
  [ -n "$t0" ] || { echo new; return; }
  [[ "$t0" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] && [ "${t0//[!0-9]/}" -ge "${CLEAN_T//[!0-9]/}" ] \
    || { echo "void, launched $t0, before the miner's containment ended ($CLEAN_T)"; return; }
  end=$(awk -v m="$m" -v t="${t0//[!0-9]/}" '$1 == m && ($2 == "DONE" || $2 == "STOP") {
          s = substr($3, 1, 20); gsub(/[^0-9]/, "", s); if (s + 0 >= t + 0) l = $0} END {print l}' "$pt/launcher.log")
  if [ -n "$end" ]; then echo "ran: $end"; else echo "running, launched $t0, no DONE or STOP since"; fi
}

# the pool a check's server took (max_total_num_tokens in its server log), or none
check_pool() {
  local m=$1 pt=$CK/$1/70B_FreeInference/points/n48_s0 runs point p=""
  runs=$(sed -n 's/^RUNS=//p' "$pt/settings.env" 2> /dev/null); point=$(sed -n 's/^POINT=//p' "$pt/settings.env" 2> /dev/null)
  [ -z "$runs" ] || [ -z "$point" ] || p=$(grep -aoE 'max_total_num_tokens=[0-9]+' "$runs/$m/$point/server.log" 2> /dev/null | tail -1 | cut -d= -f2)
  echo "${p:-none}"
}

# the SGLang checks by chain.sh with no cap; its lines and its run_baselines.sh's go to chain.log
run_checks() {
  local ms=$1 sz rc new bad m
  sz=$(stat -c %s $D/chain.log)
  stamp "checks: METHODS=\"$ms\" bash $D/chain.sh >> $D/chain.log 2>&1 < /dev/null (about 14 min a check, to about $(date -u -d "+$((14 * $(wc -w <<< "$ms"))) min" +%H:%MZ))"
  METHODS="$ms" bash $D/chain.sh >> $D/chain.log 2>&1 < /dev/null 9<&-; rc=$?
  new=$(tail -c +$((sz + 1)) $D/chain.log)
  stamp "checks: chain.sh rc $rc; $(grep -E '^[^ ]+ (check [a-z_]+ end|chain end)' <<< "$new" | cut -d' ' -f2- | paste -sd'|' - | sed 's/|/; /g'); the gate of all five: $(grep -E '^check: (PASS|FAIL)$' <<< "$new" | tail -1)"
  chain_stops <<< "$new" | indent
  bad=$(chain_stops <<< "$new" | grep -v '^check ')
  [ -z "$bad" ] || stop "the checks' rerun: a STOP or STAGE FAILED line outside its checks (above)"
  for m in $ms; do
    grep -qE "^[^ ]+ check $m end \(run_baselines rc [0-9]+\)$" <<< "$new" || stop "the checks' rerun: no 'check $m end' line (chain.sh rc $rc)"
  done
  grep -qE '^[^ ]+ chain end$' <<< "$new" && [ "$rc" = 0 ] || stop "the checks' rerun: chain.sh (rc $rc) did not end with 'chain end'"
}

# step 3 (LOG.md 06:45Z): wait while a check is void or running (or another driver runs), rerun those absent, then
# unified's pool must be the profile's
rerun_checks() {
  local n=0 m st dr wait_on msg last="" need P
  if [ -n "$GATE_AS_IS" ]; then
    for m in $RERUN; do stamp "GATE_AS_IS=1, $m's check as it stands: $(check_state "$m" | cut -c1-220); its pool $(check_pool "$m") tokens"; done
    return 0
  fi
  while :; do
    dr=$(drivers | paste -sd' ' -); wait_on=""
    for m in $RERUN; do
      st=$(check_state "$m")
      case "$st" in
        void*) wait_on="${wait_on:+$wait_on; }$m: $st: to be moved aside (mv $CK/$m $CK/$m.void_miner)" ;;
        running*) wait_on="${wait_on:+$wait_on; }$m: $st$([ -n "$dr" ] || echo ", and no driver runs: interrupted, to be moved aside under a new name")" ;;
      esac
    done
    [ -n "$wait_on$dr" ] || break
    msg="${wait_on:-no check void or running}${dr:+; a driver runs (pids $dr)}"
    [ -z "$DRY" ] || { stamp "DRY_RUN: step 3 would wait here (LOG.md 06:45Z: both SGLang checks rerun first): $msg"; return 0; }
    if [ $((n % 60)) = 0 ] || [ "$msg" != "$last" ]; then stamp "step 3 waits, the GPUs idle (LOG.md 06:45Z: both SGLang checks rerun first): $msg"; last=$msg; fi
    n=$((n + 1)); sleep 60 9<&-
  done
  need=$(for m in $RERUN; do case "$(check_state "$m")" in absent|new) echo "$m" ;; esac; done | paste -sd' ' -)
  if [ -n "$need" ]; then
    [ -z "$DRY" ] || { stamp "DRY_RUN would run: METHODS=\"$need\" bash $D/chain.sh >> $D/chain.log 2>&1 < /dev/null, then read the checks' pools"; return 0; }
    wait_idle
    run_checks "$need"
  fi
  P=$(awk -F= '$1 == "GPU_KV_TOKENS" {print $2}' "$PROFILE")
  [ -n "$P" ] || stop "no GPU_KV_TOKENS in $PROFILE"
  for m in $RERUN; do
    st=$(check_state "$m")
    stamp "$m's check: $(cut -c1-220 <<< "$st"); its pool $(check_pool "$m") tokens (the profile's $P)"
    case "$st" in ran:*) ;; *) stop "$m's check is not finished after the rerun" ;; esac
  done
  [ "$(check_pool unified)" = "$P" ] \
    || stop "unified's check took a pool of $(check_pool unified) tokens, not the profile's $P: the rate check would run on a pool no check has seen (LOG.md 06:45Z)"
  [ "$(check_pool sglang_hicache)" = "$P" ] \
    || stamp "sglang_hicache's check took a pool of $(check_pool sglang_hicache) tokens, not $P: recorded (the rate check does not run it; the full sweep needs it rerun at $P)"
}

# the gate's lines of the rate check's three methods: one each, no FAIL (a spill's mark says "not a FAIL",
# check_gate.sh:108), the GPUs' field present (check_gate.sh:116)
gate_three() {
  local gate grc m l
  if [ -n "$DRY" ]; then
    stamp "DRY_RUN would run: bash $D/check_gate.sh (it calls nvidia-smi, which a dry run beside a measured run must not), then stop unless the lines of $CHECKED hold no FAIL"
    return 0
  fi
  gate=$(bash $D/check_gate.sh 2>&1 9<&-); grc=$?
  GATE_SAID=$(tail -n 1 <<< "$gate")
  stamp "check_gate.sh (rc $grc):"
  indent <<< "$gate"
  for m in $CHECKED; do
    l=$(grep -E "^  $m: " <<< "$gate")
    [ "$(grep -c . <<< "$l")" = 1 ] && ! sed 's/not a FAIL//g' <<< "$l" | grep -q FAIL && grep -q 'GPU most in use (MiB):' <<< "$l" \
      || stop "the gate's $m line is missing or fails: the rate check cannot run (sweep_70B.sh RATE_CHECK=1 needs it)"
  done
}

# a rate-check point is written only where none was
no_points() {
  local t
  for t in "$T3" "$T2"; do
    [ ! -e "evaluations/rate/r$t/70B_FreeInference" ] || stop "evaluations/rate/r$t/70B_FreeInference exists: a rate-check point is written only where none was"
  done
}

# sglang_hicache and tokencake commented out of a point's queue, its full queue kept as queue.txt.full and compared
narrow() {
  local p=$1
  if [ -n "$DRY" ]; then
    stamp "DRY_RUN would run: cp $p/queue.txt $p/queue.txt.full; sed -i -E 's/^(sglang_hicache|tokencake) /# &/' $p/queue.txt"
    return 0
  fi
  [ ! -e "$p/queue.txt.full" ] || stop "$p/queue.txt.full exists"
  cp "$p/queue.txt" "$p/queue.txt.full" && sed -i -E 's/^(sglang_hicache|tokencake) /# &/' "$p/queue.txt" \
    || stop "could not edit $p/queue.txt"
  sed -E 's/^# //' "$p/queue.txt" | cmp -s - "$p/queue.txt.full" \
    && [ "$(diff "$p/queue.txt.full" "$p/queue.txt" | grep -c '^[<>]')" = 4 ] \
    && [ "$(grep -vE '^(#|$)' "$p/queue.txt" | cut -d' ' -f1 | sort | paste -sd, -)" = continuum_lmcache,unified,vllm_lmcache ] \
    && [ "$(grep -E '^#' "$p/queue.txt" | sed -E 's/^#+ *//' | cut -d' ' -f1 | sort | paste -sd, -)" = sglang_hicache,tokencake ] \
    || stop "$p/queue.txt is not its full queue with sglang_hicache and tokencake commented out"
  stamp "$p: runs $(grep -vE '^(#|$)' "$p/queue.txt" | cut -d' ' -f1 | paste -sd' ' -); sglang_hicache and tokencake commented out (the full queue: $p/queue.txt.full)"
}

# --- 0. the running chain
wait_chain
[ -n "$DRY" ] || wait_idle

# --- 1. the calibration: caps added until the rule settles
added=0
while :; do
  out=$(py $D/calib_rule.py 400 2>&1); rc=$?
  stamp "calib_rule.py 400 (rc $rc), for the record:"
  indent <<< "$out"
  [ "$rc" = 0 ] || stop "calib_rule.py rc $rc (it exits 0 on every outcome but an error)"
  out=$(py $D/calib_next.py 2>&1); rc=$?
  stamp "calib_next.py (rc $rc):"
  indent <<< "$out"
  act=$(grep '^ACTION ' <<< "$out" | tail -1)
  case "$rc ${act:-none}" in
    "0 ACTION final "*) break ;;
    "0 ACTION add "*) ;;
    *) stop "calib_next.py rc $rc: ${act:-no ACTION line}" ;;
  esac
  cap=$(awk '{print $3}' <<< "$act")
  case "$CHAIN_CAPS" in *" $cap "*) ;; *) stop "calib_next.py asks for cap '$cap', which chain.sh does not run" ;; esac
  added=$((added + 1))
  [ "$added" -le "$MAX_ADDED" ] || stop "cap $cap would be the fifth cap added tonight"
  if [ -n "$DRY" ]; then
    stamp "DRY_RUN would run: METHODS=none bash $D/chain.sh $cap >> $D/chain.log 2>&1 < /dev/null, then calib_next.py again; the dry run ends here"
    exit 0
  fi
  wait_idle
  run_cap "$cap"
done
CAP=$(grep -oE ' CAP=[0-9]+' <<< "$act" | cut -d= -f2)
C=$(grep -oE ' C=[0-9.]+' <<< "$act" | cut -d= -f2)
CYCLE=$(grep -oE ' CYCLE=[0-9.]+' <<< "$act" | cut -d= -f2)
[ -n "$CAP" ] && [ -n "$C" ] && [ -n "$CYCLE" ] || stop "calib_next.py's final line lacks CAP, C or CYCLE: $act"
stamp "the calibration is final: CAP $CAP, c $C, cycle at cb $CYCLE s; caps added tonight: $added"

# --- 2. the rates
out=$(py $SW/rate_grid_70b.py --c "$C" --cap "$CAP" --cycle "$CYCLE" --need 2,3 2>&1); rc=$?
stamp "rate_grid_70b.py --c $C --cap $CAP --cycle $CYCLE --need 2,3 (rc $rc):"
indent <<< "$out"
[ "$rc" = 0 ] || stop "rate_grid_70b.py rc $rc: $(grep '^STOP' <<< "$out" | tail -1)"
read -r T3 K3 <<< "$(grep '^RATE point=3 ' <<< "$out" | sed -E 's/.* tag=([0-9]+) K=([0-9]+) .*/\1 \2/')"
read -r T2 K2 <<< "$(grep '^RATE point=2 ' <<< "$out" | sed -E 's/.* tag=([0-9]+) K=([0-9]+) .*/\1 \2/')"
[[ "${T3:-}" =~ ^[0-9]{4}$ && "${T2:-}" =~ ^[0-9]{4}$ && "${K3:-}" =~ ^[0-9]+$ && "${K2:-}" =~ ^[0-9]+$ ]] && [ "$T3" != "$T2" ] \
  || stop "no points 3 and 2 in rate_grid_70b.py's RATE lines"
P3=evaluations/rate/r$T3/70B_FreeInference/points/n${CAP}_s0
P2=evaluations/rate/r$T2/70B_FreeInference/points/n${CAP}_s0
stamp "the rate check's points: the middle $P3 (K $K3), the second $P2 (K $K2); $(grep '^GRID ' <<< "$out" | sed -E 's/^GRID m_mid=([^ ]+) m_nominal=([^ ]+) .*/m_mid \1 set the rates (the fill model at the window-matched rates; at the nominal rates m x c it gives \2)/')"
[ "$(grep -c '^NOTE: ' <<< "$out")" = 0 ] || stamp "rate_grid_70b.py: $(grep -c '^NOTE: ' <<< "$out") NOTE line(s) above, on points the rate check does not run (for the full sweep's grid)"

# --- 3. both SGLang checks rerun (LOG.md 06:45Z), then the gate
no_points
rerun_checks
gate_three

# --- 4. the rate check
no_points
W=(env HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no bash evaluations/rtx70b/setup/sweep/write_points.sh swe-bench "$CAP" "$T3:$K3" "$T2:$K2")
if [ -n "$DRY" ]; then
  stamp "DRY_RUN would run: ${W[*]}"
else
  stamp "write: ${W[*]}"
  out=$("${W[@]}" 2>&1 9<&-); rc=$?
  indent <<< "$out"
  [ "$rc" = 0 ] && grep -q "^$P3: ok " <<< "$out" && grep -q "^$P2: ok " <<< "$out" || stop "write_points.sh (rc $rc) did not write both points ok"
fi
narrow "$P3"
narrow "$P2"
S=(env RATE_CHECK=1 bash $SW/sweep_70B.sh "$P3" "$P2")
if [ -n "$DRY" ]; then
  stamp "DRY_RUN would run: ${S[*]} >> $RUNNER 2>&1 < /dev/null"
  stamp "DRY_RUN would run: rate_check_70b.py --cap $CAP --c $C --cycle $CYCLE --middle $P3 $P3 $P2 > $D/rate_check_summary.txt"
  stamp "overnight end (DRY_RUN)"
  exit 0
fi
wait_idle
sz=$(stat -c %s $RUNNER 2> /dev/null || echo 0)
stamp "rate check: ${S[*]} >> $RUNNER 2>&1 < /dev/null (six runs of about 1 h 10 min, to about $(date -u -d '+420 min' +%H:%MZ))"
"${S[@]}" >> $RUNNER 2>&1 < /dev/null 9<&-; rc=$?
new=$(tail -c +$((sz + 1)) $RUNNER)
stamp "rate check: sweep_70B.sh rc $rc; $(grep -E '^[^ ]+ sweep end' <<< "$new" | tail -1)"
grep -E "$STOPPAT" <<< "$new" | indent
problem=""
! grep -qE "$STOPPAT" <<< "$new" || problem="a STOP or STAGE FAILED line in $RUNNER (above)"
grep -qE '^[^ ]+ sweep end \(run_baselines rc 0\)$' <<< "$new" || problem="${problem:+$problem; }no 'sweep end (run_baselines rc 0)' (rc $rc)"
for p in "$P3" "$P2"; do
  for m in $CHECKED; do
    awk -v m="$m" '$1 == m {f = 1} END {exit !f}' "$p/manifest.txt" 2> /dev/null && grep -qE "^$m DONE " "$p/launcher.log" 2> /dev/null \
      || problem="${problem:+$problem; }$m at $p has no DONE"
  done
  tail -n 1 "$p/launcher.log" 2> /dev/null | grep -q '^ALL DONE' || problem="${problem:+$problem; }$p/launcher.log does not end with ALL DONE"
done

# --- 5. the summary, of whatever finished
out=$(py $SW/rate_check_70b.py --cap "$CAP" --c "$C" --cycle "$CYCLE" --middle "$P3" "$P3" "$P2" 2>&1); rc=$?
{ stamp "rate_check_70b.py --cap $CAP --c $C --cycle $CYCLE --middle $P3 $P3 $P2 (rc $rc)"; echo "$out"; } > $D/rate_check_summary.txt
stamp "rate_check_70b.py (rc $rc) -> $D/rate_check_summary.txt:"
indent <<< "$out"
[ -z "$problem" ] || stop "the rate check did not finish: $problem (the summary covers the finished runs)"
[ "$rc" = 0 ] || stop "rate_check_70b.py rc $rc: $(tail -n 1 <<< "$out")"
stamp "the full sweep later: copy each point's queue.txt.full back over its queue.txt first (sweep_70B.sh needs five methods), and the check at H = 400 must pass (sweep_70B.sh stops otherwise; before the rate check it said ${GATE_SAID:-nothing}${GATE_AS_IS:+, with the SGLang checks not rerun: GATE_AS_IS=1})"
stamp "overnight end: $(grep '^VERDICT ' <<< "$out" || echo 'no VERDICT line')"
