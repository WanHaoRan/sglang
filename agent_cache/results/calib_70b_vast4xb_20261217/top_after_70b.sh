#!/usr/bin/env bash
# The rate check's top point on the box vast4xb_20261217, after the running rate check (the author,
# evaluations/rtx70b/LOG.md 2026-12-17, about 13:26Z: "Put the top rate check for these three methods after the
# current run as well."). The point, rate 0.0805 (K 294, CAP 40), was written at 13:26Z by write_points.sh with
# HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no and narrowed to unified, continuum_lmcache and vllm_lmcache, its full queue
# kept as queue.txt.full (copy it back before the full sweep). Once overnight_70b.sh (session 384310) has ended its
# rate check (both points ALL DONE; a failure of its closing summary alone does not count), this script:
#  1. checks the point again, the pinned inputs against the middle point's inputs.sha256 and its own environment
#     against the middle point's ENV line, then waits for no driver and idle GPUs (sweep_70B.sh refuses either);
#  2. runs sweep_70B.sh RATE_CHECK=1 on the top point in the foreground, its lines appended to
#     evaluations/rate/runner_70B.log (three runs of about 63 min);
#  3. writes rate_check_70b.py's summary of the three points (every point's rows, the middle's VERDICT) into
#     rate_check_summary_top.txt.
# Every step is stamped in UTC on stdout (top_after.log). A stop writes its reason and leaves the GPUs idle; nothing is
# retried. The body is one function, read whole before it runs, so an edit to this file cannot reach a running copy.
#   host: bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR \
#           -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS setsid nohup bash \
#           results/calib_70b_vast4xb_20261217/top_after_70b.sh \
#           >> results/calib_70b_vast4xb_20261217/top_after.log 2>&1 < /dev/null &'
#   (bash -c: zsh runs a `&` job at nice 5, which the baselines would inherit; setsid: it must lead its session, for
#   the stop below.) DRY_RUN=1 in its environment: the checks run (step 1's on the overnight's end too, once its
#   session is gone), nothing is waited for, and the sweep and summary commands are printed, not run.
#   stop while it waits (top_after.log has no 'top rate check:' line yet): pkill -TERM -s <pid>, the pid in its 'top
#   start' line, and nothing else. The replay client and servers running then are the overnight's measured run, which
#   the commands below would kill.
#   stop once its 'top rate check:' line is written: pkill -TERM -s <pid>, then docker exec sglang_hicache pkill -f
#   "[r]eplay_", bash baselines/common/stop_server.sh and docker exec sglang_hicache bash
#   /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh (chain.sh:29-30).
#   to change it after the launch: stop it first, then edit, then relaunch.
#   after a stop in step 2: move the interrupted method's run folder aside (the last LAUNCH in the top point's
#   launcher.log with no DONE), run sweep_70B.sh by its header's line with RATE_CHECK=1 on the top point, then the
#   command of this script's 'summary:' line.
set -u
cd /home/wanhr/sglang/agent_cache || exit 1
D=results/calib_70b_vast4xb_20261217
LOCK=$D/.top_after.lock
SW=evaluations/rtx70b/setup/sweep_vast4xb_20261217
RUNNER=evaluations/rate/runner_70B.log
OVN_SID=384310
OVN_LOG=$D/overnight.log
P3=evaluations/rate/r0495/70B_FreeInference/points/n40_s0
P2=evaluations/rate/r0275/70B_FreeInference/points/n40_s0
P5=evaluations/rate/r0805/70B_FreeInference/points/n40_s0
# calib_next.py's final line (LOG.md 2026-12-17, 10:32Z)
CAP=40; C=0.02205217; CYCLE=18.62
CHECKED="continuum_lmcache unified vllm_lmcache"
DRIVERS='(^|/)bash .*(run_tests|run_baselines|check_model|run_campaigns|chain[a-z_]*|sweep_70B)\.sh'
STOPPAT='(^|[ :])STOP[ :]|STAGE FAILED'
NODE1=64-127,192-255
DRY=${DRY_RUN:-}
stamp() { echo "$(date -u +%FT%TZ) $*"; }
stop() { stamp "STOP: $*"; stamp "top end: stopped${DRY:+ (DRY_RUN)}; the GPUs are left idle"; exit 1; }
py() { nice -n 19 ionice -c3 /usr/bin/python3 -I -B "$@" 9<&-; }
indent() { sed 's/^/  | /'; }
runner_last() { grep -E '^[a-z_]+ (LAUNCH|DONE|STOP) ' $RUNNER | tail -1 | cut -c1-110; }

# pids of the drivers' pattern, but for this script and its ancestors
drivers() {
  local anc=" $$ " p=$$ q
  while p=$(awk '/^PPid:/ {print $2}' "/proc/$p/status" 2> /dev/null) && [ -n "$p" ] && [ "$p" -gt 1 ]; do anc+="$p "; done
  for q in $(pgrep -f "$DRIVERS"); do case "$anc" in *" $q "*) ;; *) echo "$q" ;; esac; done
}

# 20 s, then until no other driver runs (the sweep's drive monitor outlives its runner by up to 10 s), at most 10 min
wait_idle() {
  local i q
  sleep 20 9<&-
  for i in $(seq 1 60); do
    [ -z "$(drivers)" ] && return 0
    sleep 10 9<&-
  done
  stop "a driver still runs 10 min after the overnight ended: $(for q in $(drivers); do ps -o pid=,args= -p "$q"; done | cut -c1-200 | paste -sd';' -)"
}

# sweep_70B.sh:41-42 stops on 100 MiB or more in use. Wait up to 30 min for the last server's memory to go, and on
# this shared box for the interference watch (iwatch_70b.py) or the agent to clear another program off the GPUs.
gpu_idle() {
  local n=0 out mib seen="no reading" end=$((SECONDS + 1800))
  while [ "$SECONDS" -lt "$end" ]; do
    if out=$(timeout -k 10 60 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null 9<&-); then
      mib=$(awk '{s += $1} END {print s + 0}' <<< "$out")
      seen="$mib MiB in use"
      [ "$mib" -lt 100 ] && return 0
    fi
    [ $((n % 30)) = 0 ] && stamp "waiting for idle GPUs ($seen)"
    n=$((n + 1))
    sleep 10 9<&-
  done
  stop "the GPUs are not idle 30 min after the drivers ended (last reading: $seen)"
}

# the top point as written and narrowed at 13:26Z, with no run yet
check_point() {
  local kv m
  [ -s "$P5/settings.env" ] && [ -f "$P5/queue.txt" ] && [ -f "$P5/queue.txt.full" ] || stop "$P5 is not a written point with its queue.txt.full"
  for kv in RATE=0.0805 "CAP=$CAP" DURATION=3600 SEED=0 HOST_GB=100 L3_BUDGET_GIB=1600 HOST_TIER_NODE=0 \
            RUNS=evaluations/rate/r0805/70B_FreeInference MODEL_PROFILE=evaluations/models/llama3_3_70b.env; do
    grep -qx "$kv" "$P5/settings.env" || stop "$P5/settings.env has no $kv"
  done
  ! grep -q '^DISK_SETTLE' "$P5/settings.env" || stop "$P5/settings.env has DISK_SETTLE_ lines (SETTLE=no)"
  [ "$(grep -o -- '--trees,[0-9]*' "$P5/queue.txt" | sort -u)" = "--trees,294" ] || stop "$P5/queue.txt's --trees is not 294"
  [ "$(grep -vE '^(#|$)' "$P5/queue.txt" | cut -d' ' -f1 | sort | paste -sd, -)" = continuum_lmcache,unified,vllm_lmcache ] \
    && [ "$(grep -E '^#' "$P5/queue.txt" | sed -E 's/^#+ *//' | cut -d' ' -f1 | sort | paste -sd, -)" = sglang_hicache,tokencake ] \
    && sed -E 's/^# //' "$P5/queue.txt" | cmp -s - "$P5/queue.txt.full" \
    || stop "$P5/queue.txt is not its full queue with sglang_hicache and tokencake commented out"
  [ ! -e "$P5/manifest.txt" ] && [ ! -e "$P5/launcher.log" ] && [ ! -e "$P5/inputs.sha256" ] \
    || stop "$P5 has runs already (manifest.txt, launcher.log or inputs.sha256): go on by hand, as the header says"
  # make_cell.py made the five method folders empty at 13:26Z; a run fills one
  for m in continuum_lmcache sglang_hicache tokencake unified vllm_lmcache; do
    [ -z "$(ls -A "evaluations/rate/r0805/70B_FreeInference/$m" 2> /dev/null)" ] \
      || stop "evaluations/rate/r0805/70B_FreeInference/$m is not empty: a run was there; go on by hand, as the header says"
  done
  # the launcher side, which inputs.sha256 leaves out: unchanged since the middle point's first launch hashed its inputs
  for m in baselines/common/run_baselines.sh $SW/sweep_70B.sh $D/check_gate.sh evaluations/ENGINES.txt evaluations/models/REVISIONS.txt; do
    [ -f "$m" ] && ! [ "$m" -nt "$P3/inputs.sha256" ] || stop "$m is missing or changed since the middle point's first launch"
  done
}

# run_baselines.sh:239-241's ENV line, from this shell: the variables that reach a host baseline's server
launch_env() {
  compgen -e | grep -E '^(VLLM|LMCACHE|CUDA|HF|PYTORCH|NCCL|OMP)_|^XDG_CACHE_HOME$' | sort | while read -r n; do
    case "$n" in *TOKEN*|*KEY*|*SECRET*|*PASS*) printf ' %s=<redacted>' "$n" ;; *) printf ' %s=%q' "$n" "${!n}" ;; esac
  done
}

check_env() {
  local want got
  want=$(head -n 1 "$P3/launcher.log" | sed -n 's/^ENV .* of its shell://p')
  [ -n "$want" ] || stop "$P3/launcher.log has no ENV line to compare with"
  got=$(launch_env)
  [ "$got" = "$want" ] || stop "this environment differs from the middle point's ENV line: got '$got', want '$want'"
}

# the trace and the pinned scripts as the middle point's first launch hashed them (run_baselines.sh:207, :375-376)
check_pins() {
  taskset -c $NODE1 nice -n 19 ionice -c3 sha256sum --quiet -c "$P3/inputs.sha256" > /dev/null 2>&1 9<&- \
    || stop "a pinned input changed since the middle point's first launch (cd /home/wanhr/sglang/agent_cache && sha256sum -c $P3/inputs.sha256)"
}

# overnight.log from the line 'overnight start: pid $OVN_SID,' up to the next real start line; a DRY_RUN's start and
# end lines (overnight_70b.sh:84 prints them without the lock) are skipped
ovn_segment() {
  awk -v pat=" overnight start: pid $OVN_SID," 'index($0, pat) {on = 1; print; next}
    on && / overnight start: / && !/DRY_RUN/ {exit} on && !/ overnight (start|end).*DRY_RUN/ {print}' "$OVN_LOG"
}

# step 1: the running rate check (overnight_70b.sh) ends; its runs must have finished, its closing summary need not
wait_overnight() {
  local n=0 alive="" ended="" seg last sl p
  while pgrep -s "$OVN_SID" > /dev/null 2>&1; do
    if [ -n "$DRY" ]; then
      stamp "DRY_RUN: the overnight (session $OVN_SID) still runs, not waited for; the runner's last: $(runner_last)"
      alive=1
      break
    fi
    [ -n "$ended" ] || ! ovn_segment | grep -qE '^[^ ]+ overnight end' || ended=$n
    [ -z "$ended" ] || [ $((n - ended)) -lt 10 ] \
      || stop "the overnight wrote its end line 10 min ago, yet its session $OVN_SID still holds: $(ps -o pid=,args= -s "$OVN_SID" | cut -c1-150 | paste -sd';' -)"
    [ $((n % 30)) = 0 ] && stamp "waiting for the overnight (session $OVN_SID); the runner's last: $(runner_last)"
    n=$((n + 1))
    sleep 60 9<&-
  done
  [ -z "$alive" ] || return 0
  seg=$(ovn_segment)
  [ -n "$seg" ] || stop "$OVN_LOG has no 'overnight start: pid $OVN_SID' line"
  last=$(grep -E '^[^ ]+ overnight end' <<< "$seg" | tail -1)
  [ -n "$last" ] || stop "the overnight (session $OVN_SID) is gone without an 'overnight end' line in $OVN_LOG"
  case "$last" in
    *"overnight end: stopped"*)
      sl=$(awk -v e="$last" '$0 == e {print s; exit} /^[^ ]+ STOP: / {s = $0}' <<< "$seg")
      # overnight_70b.sh:372 stops on its summary only after :371 found both points' runs finished
      case "$sl" in
        *" STOP: rate_check_70b.py rc "*) stamp "the overnight's closing summary failed ($sl); its runs passed overnight_70b.sh:371: going on" ;;
        *) stop "the overnight stopped: ${sl:-no STOP line}" ;;
      esac ;;
  esac
  for p in "$P3" "$P2"; do
    tail -n 1 "$p/launcher.log" 2> /dev/null | grep -q '^ALL DONE' || stop "$p/launcher.log does not end with ALL DONE"
  done
  stamp "the overnight ended: $last"
}

main() {
  local frc S R R1 sz rc rc1 new problem m p out out1
  ! tr '\0' ' ' < /proc/$$/cmdline | grep -qE "$DRIVERS" || stop "this script's command line matches the drivers' pattern, so sweep_70B.sh would refuse to start"
  if [ -z "$DRY" ]; then
    # the lock: a fixed file on fd 9, which the long-running children do not inherit (9<&-)
    exec 9>> "$LOCK" || stop "cannot open the lock file $LOCK"
    flock -n -E 75 9; frc=$?
    case "$frc" in
      0) ;;
      75) stamp "pid $$, a second launch: not started, another top_after_70b.sh holds the lock (it goes on)"; exit 1 ;;
      *) stop "flock rc $frc on $LOCK" ;;
    esac
    [ "$(ps -o ni= -p $$ | tr -d ' ')" = 0 ] || stop "this script runs at nice $(ps -o ni= -p $$ | tr -d ' '), which the baselines would inherit: launch it with bash -c"
    [ "$(ps -o sid= -p $$ | tr -d ' ')" = "$$" ] || stop "this script does not lead its session (sid $(ps -o sid= -p $$ | tr -d ' ')), so pkill -s $$ would not stop what it starts: launch it with setsid"
  fi
  export NCCL_P2P_LEVEL=SYS HF_HUB_OFFLINE=1
  unset HF_HOME VIRTUAL_ENV UV_PYTHON_INSTALL_DIR UV_PYTHON_PREFERENCE UV_LINK_MODE NODE_REEXEC
  stamp "top start: pid $$, sid $(ps -o sid= -p $$ | tr -d ' '), nice $(ps -o ni= -p $$ | tr -d ' ')${DRY:+; DRY_RUN: the sweep and the summary are printed, not run}"

  check_point
  check_env
  check_pins
  stamp "the top point $P5: rate 0.0805, K 294, CAP $CAP; runs $(grep -vE '^(#|$)' "$P5/queue.txt" | cut -d' ' -f1 | paste -sd' ' -); the environment matches the middle point's ENV line; the pinned inputs match its inputs.sha256"

  wait_overnight

  S=(env RATE_CHECK=1 bash $SW/sweep_70B.sh "$P5")
  R=($SW/rate_check_70b.py --cap "$CAP" --c "$C" --cycle "$CYCLE" --middle "$P3" "$P3" "$P2" "$P5")
  if [ -n "$DRY" ]; then
    stamp "DRY_RUN would check the point, the environment and the pins again, wait for no driver and idle GPUs, then run: ${S[*]} >> $RUNNER 2>&1 < /dev/null"
    stamp "DRY_RUN would run (summary): /usr/bin/python3 -I -B ${R[*]} > $D/rate_check_summary_top.txt"
    stamp "top end (DRY_RUN)"
    exit 0
  fi
  check_point
  check_env
  check_pins
  wait_idle
  gpu_idle
  sz=$(stat -c %s $RUNNER 2> /dev/null || echo 0)
  stamp "summary: after the sweep, cd /home/wanhr/sglang/agent_cache && /usr/bin/python3 -I -B ${R[*]} > $D/rate_check_summary_top.txt"
  stamp "top rate check: ${S[*]} >> $RUNNER 2>&1 < /dev/null (three runs of about 63 min, to about $(date -u -d '+195 min' +%H:%MZ))"
  "${S[@]}" >> $RUNNER 2>&1 < /dev/null 9<&-; rc=$?
  new=$(tail -c +$((sz + 1)) $RUNNER)
  stamp "top rate check: sweep_70B.sh rc $rc; $(grep -E '^[^ ]+ sweep end' <<< "$new" | tail -1)"
  grep -E "$STOPPAT" <<< "$new" | indent
  problem=""
  ! grep -qE "$STOPPAT" <<< "$new" || problem="a STOP or STAGE FAILED line in $RUNNER (above)"
  grep -qE '^[^ ]+ sweep end \(run_baselines rc 0\)$' <<< "$new" || problem="${problem:+$problem; }no 'sweep end (run_baselines rc 0)' (rc $rc)"
  for m in $CHECKED; do
    awk -v m="$m" '$1 == m {f = 1} END {exit !f}' "$P5/manifest.txt" 2> /dev/null && grep -qE "^$m DONE " "$P5/launcher.log" 2> /dev/null \
      || problem="${problem:+$problem; }$m at $P5 has no DONE"
  done
  tail -n 1 "$P5/launcher.log" 2> /dev/null | grep -q '^ALL DONE' || problem="${problem:+$problem; }$P5/launcher.log does not end with ALL DONE"
  if [ ! -e "$P5/inputs.sha256" ]; then
    problem="${problem:+$problem; }no $P5/inputs.sha256: nothing launched"
  elif ! cmp -s "$P3/inputs.sha256" "$P5/inputs.sha256"; then
    problem="${problem:+$problem; }$P5/inputs.sha256 differs from the middle point's: the top ran on other inputs"
  fi

  # step 3: the summary of whatever finished; rate_check_70b.py stops at the first point it cannot read, so on a
  # failure each point follows alone (the middle with --middle, for its VERDICT)
  out=$(py "${R[@]}" 2>&1); rc=$?
  { stamp "/usr/bin/python3 -I -B ${R[*]} (rc $rc)"; echo "$out"; } > $D/rate_check_summary_top.txt
  if [ "$rc" != 0 ]; then
    for p in "$P3" "$P2" "$P5"; do
      R1=($SW/rate_check_70b.py --cap "$CAP" --c "$C" --cycle "$CYCLE")
      [ "$p" = "$P3" ] && R1+=(--middle "$P3")
      R1+=("$p")
      out1=$(py "${R1[@]}" 2>&1); rc1=$?
      { echo; stamp "/usr/bin/python3 -I -B ${R1[*]} (rc $rc1)"; echo "$out1"; } >> $D/rate_check_summary_top.txt
    done
  fi
  stamp "rate_check_70b.py (rc $rc) -> $D/rate_check_summary_top.txt:"
  indent < $D/rate_check_summary_top.txt
  [ -z "$problem" ] || stop "the top rate check did not finish: $problem (the summary covers the finished runs)"
  [ "$rc" = 0 ] || stop "rate_check_70b.py rc $rc: $(tail -n 1 <<< "$out")"
  stamp "the full sweep later: copy $P5/queue.txt.full back over its queue.txt first, as for the other two points"
  # the VERDICT line is the middle point's: rate_check_70b.py computes it for --middle only
  stamp "top end: $(grep '^VERDICT ' <<< "$out" || echo 'no VERDICT line')"
}

main "$@"; exit $?
