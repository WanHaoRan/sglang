#!/usr/bin/env bash
# One launcher for a comparison across systems: our SGLang arms and the baselines, on the same trace and schedule.
# Host side. For each arm it boots the server (SGLang in the sglang_hicache container, a baseline on the host), runs
# the trace replay from the container, stops the server and records the arm as run_campaigns.sh of campaigns 28 and 29
# does, so compare_arms.py and the checks read the folder unchanged.
#
#   host: setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh <folder> [<folder> ...] \
#           >> /home/wanhr/sglang/agent_cache/results/<folder>/runner.log 2>&1 < /dev/null &
#
# A folder is a name under agent_cache/results/ or an absolute path (an evaluation point, evaluations/scripts/make_cell.py).
# A campaign folder holds
#   settings.env   TRACE RATE CAP HOST_GB DURATION MAX_CONTEXT GAP GAP_CAP SEED, the same for every arm (TRACE is the
#                  path the container sees, /sgl-workspace/sglang/agent_cache/...)
#   queue.txt      one arm per line: <label> <system> <hints> <client flags joined by commas, or -> [arguments ...]
#                    system "sglang"  one of our arms; arguments: <server arm> <engine folder in frozen/> [server flags]
#                    any other system a folder of agent_cache/baselines/ with a start_server.sh; arguments: KEY=VALUE
#                                     knobs of that script; <hints> is "-" (a baseline takes its signals from its
#                                     backend, baselines/<system>/client.env)
#   MODEL_PROFILE  optional in settings.env: a model profile (evaluations/models/<model>.env, relative to agent_cache/)
#                  giving MODEL, MODEL_SNAPSHOTS, CTX, KV_BYTES_PER_TOKEN, GPU_KV_TOKENS, SGLANG_MODEL_FLAGS and
#                  VLLM_MODEL_FLAGS. Every system then boots that model with that context and pool, the SGLang servers
#                  with SGLANG_MODEL_FLAGS and the vLLM ones with VLLM_MODEL_FLAGS; an sglang line must carry
#                  --max-total-tokens GPU_KV_TOKENS. Without it every arm runs Qwen3-30B-A3B as before.
#   L3_BUDGET_GIB  optional in settings.env: the SSD bytes an SGLang arm's L3 may hold, GiB, as the LMCache baselines'
#                  SSD_CAP_GB caps their disk tiers. SGLang's cleaner marks are a share of the whole filesystem (statvfs),
#                  no budget where /mnt/ssd shares its filesystem with other data (the 4x RTX PRO 6000 box,
#                  evaluations/rtx70b/LOG.md, 2026-12-16), so the marks become that filesystem's use after the wipe plus
#                  the budget (high) and plus 8/9 of it (low, main's 80 against 90). Without it: 90,80, as before.
#   DISK_SETTLE_S  optional in settings.env: seconds the SSD rests from an arm's start (the previous arm's stop) to its
#                  boot, so every arm starts on a drive whose write cache has drained; with DISK_SETTLE_PROBE (a script
#                  relative to agent_cache/ taking <files> <writers> and printing "write <x> GB/s"), a 2.1 GB burst of
#                  page files must then write at 3 GB/s or more, retried each minute up to 30 times, then the arm boots
#                  anyway. For the 4x RTX PRO 6000 box's drive (evaluations/rtx70b/LOG.md, 2026-12-16). Without it: no rest.
#   HOST_TIER_NODE optional in settings.env, 0 or 1 on a box of two NUMA nodes: the node the host tiers should land on.
#                  A container that allows no memory bind (vast4xb_20261217; evaluations/rtx70b/LOG.md, 2026-12-17) puts
#                  a page on the node of the CPU that first touches it: the launcher must run on that node's CPUs or it
#                  stops before the first boot, and before each boot node_room drops our page cache and reads the
#                  weights on the other node's CPUs. The driver log records each node's memory; a tier that does not
#                  fit on the node spills to the other, recorded, not stopped (the author, LOG.md 2026-12-17). Only
#                  settings.env sets it, not the launcher's environment. Without it: as before.
# Where the launcher's cgroup has a memory limit, an SGLang arm's weights leave the page cache once every rank has loaded
# them: the engines' host-pool check counts page cache charged to that cgroup as used, and with the weights cached (read
# just before the boot) refused a 100 GB pool a rank on the 4x RTX PRO 6000 box (evaluations/rtx70b/LOG.md,
# 2026-12-16). The driver log records the cgroup's use before and after. With no limit (main's boxes): nothing changes.
#   SWITCHES=<file> optional first server flag of an sglang line: an env file (relative to agent_cache/) whose
#                  KEY=VALUE lines reach that arm's server only (our design's switches, evaluations/systems/unified.env).
#                  settings.env never reaches an SGLang server, so the SGLang + HiCache baseline keeps the stock policy.
#   RUNS, POINT    optional in settings.env, together: each arm's server run dir is agent_cache/$RUNS/<label>/$POINT
#                  instead of results/<UTC>_<arm> (passed to the start scripts as RUN_PATH, relative to results/).
#                  A run dir left by an earlier attempt stops the launcher: delete that attempt first, never reuse it.
#                  The checks before the first boot look for it for every unfinished arm, and refuse sglang_* systems
#                  (their start scripts do not pass RUN_PATH on).
#   manifest.txt   written here, one finished arm per line: <label> <server run dir, relative to results/> <programs dir>
#   launcher.log   written here: <label> LAUNCH | DONE | STOP lines, and an ENV line before a launcher's first LAUNCH
#   inputs.sha256  written at the first launch: the trace and the scripts every arm must run on
# Unfinished queue lines run top to bottom; the queue is re-read after every arm. An arm in the manifest is skipped, so
# after a host outage the same command resumes with the interrupted arm from its start. With nothing left it exits.
# An arm is DONE when its client wrote a summary with errors on at most 1 % of its requests; otherwise the launcher
# stops there. Every arm boots on wiped SSD stores (/mnt/ssd/hicache_l3 and /mnt/ssd/baselines).
# What an arm boots is checked before the first boot and again before each boot. An SGLang arm needs an engine copy
# whose git tree id (evaluations/scripts/tree_id.py) equals its line in evaluations/ENGINES.txt. Every arm needs the HF
# cache's refs/main for its model to name the revision evaluations/models/REVISIONS.txt pins for the folder's profile
# (qwen3_30b_a3b.env's without one), a snapshot holding the weights; this is checked after each arm too, as a host vLLM
# boot resolves main at the Hub. A LAUNCH line ends in key=value fields: engine_tree= (SGLang arms), model_rev=, nice=
# (the launcher's: a host baseline inherits it, a server started by docker exec runs at 0), tz= (the host's UTC
# offset), container_tz=, and the container's image and package versions, read once per launcher start. The ENV line
# lists the launching shell's VLLM_ LMCACHE_ CUDA_ HF_ PYTORCH_ NCCL_ OMP_ variables and XDG_CACHE_HOME, which reach the
# host baselines' servers; gpu= is the GPU unit's UUID at each LAUNCH. Each driver log records its server's nice.
# Stop: pkill -f "[r]un_baselines.sh"; docker exec sglang_hicache pkill -f "[r]eplay_"; then stop the server
#       (bash baselines/common/stop_server.sh; docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh)
set -uo pipefail
unset HOST_TIER_NODE   # from each folder's settings.env alone, which its LAUNCH lines record
AC=/home/wanhr/sglang/agent_cache
CAC=/sgl-workspace/sglang/agent_cache
BL=$AC/baselines
BOX=sglang_hicache
NEEDS="TRACE RATE CAP HOST_GB DURATION MAX_CONTEXT GAP GAP_CAP SEED"
PINNED="scripts/start_server.sh scripts/stop_server.sh scripts/start_programs.sh scripts/replay_programs.py scripts/program_trace.py scripts/gap_hints.py scripts/program_summary.py baselines/common/replay_baseline.py baselines/common/backends.py baselines/common/start_client.sh baselines/common/lib.sh"
# the frozen baseline configuration (baselines/FROZEN.md): each system's start script and client settings
PINNED="$PINNED baselines/common/stop_server.sh baselines/continuum/patches/0001-keep-the-requests-tool-when-the-reply-names-none.patch"
for s in vllm_vanilla vllm_lmcache tokencake continuum; do PINNED="$PINNED baselines/$s/start_server.sh baselines/$s/client.env"; done
PINNED="$PINNED baselines/sglang_vanilla/start_server.sh baselines/sglang_hicache/start_server.sh"
SNAP_GLOB=/home/wanhr/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots
# A folder without MODEL_PROFILE runs this profile's model: SNAP_GLOB's, and the start scripts' default MODEL.
DEFAULT_PROFILE=evaluations/models/qwen3_30b_a3b.env
DEFAULT_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507
ENGINES=$AC/evaluations/ENGINES.txt
REVISIONS=$AC/evaluations/models/REVISIONS.txt
# The HF cache a host baseline's huggingface_hub reads, by its own order of variables; the model check needs the
# pinned snapshot there, not only under the profile's MODEL_SNAPSHOTS
HOSTHUB=$(realpath -m "${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}")
[ $# -ge 1 ] || { echo "STOP: name the campaign folders (under $AC/results, or absolute paths)"; exit 1; }

PIDF=$AC/results/.run_baselines.pid; old=$(cat "$PIDF" 2>/dev/null)
if [ -n "$old" ] && [ "$old" != "$$" ] && grep -qa run_baselines.sh "/proc/$old/cmdline" 2>/dev/null; then
  echo "STOP: run_baselines.sh is already running as pid $old"; exit 1
fi
echo $$ > "$PIDF"
docker ps --format '{{.Names}}' | grep -qx "$BOX" || docker start "$BOX" > /dev/null \
  || { echo "STOP: container $BOX is not running and did not start"; exit 1; }
if docker exec "$BOX" pgrep -f 'python[0-9.]* [r]eplay_(programs|agentic|baseline)\.py' > /dev/null \
   || docker exec "$BOX" pgrep -f '[r]un_campaigns.sh' > /dev/null; then
  echo "STOP: a replay client or run_campaigns.sh is still running in $BOX and would share port 30000"; exit 1
fi

host_path() { echo "${1/#\/sgl-workspace\/sglang/\/home\/wanhr\/sglang}"; }
cell_dir() { case "$1" in /*) echo "$1" ;; *) echo "$AC/results/$1" ;; esac; }
say() { echo "$2" | tee -a "$(cell_dir "$1")/launcher.log"; }   # campaign folder, line

# arm_engine SYSTEM ARGS...: the engine copy an SGLang arm boots, nothing for a baseline. ARGS are an sglang line's
# <server arm> <copy> [flags], or a sglang_* wrapper's KEY=VALUE knobs, whose ENGINE defaults to engine_fa3fix_20261122.
arm_engine() {
  local s=$1 kv e=; shift
  case "$s" in
    sglang) e=${2:-} ;;
    sglang_*) e=engine_fa3fix_20261122; for kv in "$@"; do case "$kv" in ENGINE=*) e=${kv#ENGINE=} ;; esac; done ;;
  esac
  echo "$e"
}

# engine_tree COPY: prints the git tree id of frozen/COPY/python when it equals COPY's line in ENGINES.txt; else why
# not, rc 1
engine_tree() {
  local want got
  want=$(awk -v n="$1" '$1 == n {print $3}' "$ENGINES" 2>/dev/null)
  [ -n "$want" ] || { echo "engine copy '$1' has no line in $ENGINES"; return 1; }
  got=$(python3 -B "$AC/evaluations/scripts/tree_id.py" "$AC/frozen/$1/python" 2>&1 < /dev/null) || { echo "$got"; return 1; }
  [ "$got" = "$want" ] || { echo "frozen/$1/python has tree id $got, not $want: it is not that commit's python/ ($ENGINES)"; return 1; }
  echo "$got"
}

# model_rev PROFILE SNAPSHOTS MODEL: prints the revision REVISIONS.txt pins for PROFILE when MODEL is its repo and the
# HF cache's refs/main beside SNAPSHOTS names it, a snapshot holding the weights; else why not, rc 1
model_rev() {
  local repo rev main f
  read -r repo rev <<< "$(awk -v p="$1" '$1 == p {print $2, $3}' "$REVISIONS" 2>/dev/null)"
  [ -n "${repo:-}" ] || { echo "profile $1 has no line in $REVISIONS"; return 1; }
  [ "$repo" = "$3" ] || { echo "$REVISIONS gives $1 the repo $repo, but the folder runs $3"; return 1; }
  [[ ${rev:-} =~ ^[0-9a-f]{40}$ ]] || { echo "$REVISIONS pins no revision for $1 (got '${rev:-}')"; return 1; }
  case "$2" in */models--"${3//\//--}"/snapshots) ;; *) echo "$2 is not the HF cache folder of $3"; return 1 ;; esac
  case "$(realpath -m "$2")" in "$HOSTHUB"/models--*/snapshots) ;;
    *) echo "$2 is not in the HF cache the host baselines read ($HOSTHUB)"; return 1 ;; esac
  main=$(cat "${2%/snapshots}/refs/main" 2>/dev/null)
  [ "$main" = "$rev" ] || { echo "refs/main of $3 in the HF cache is ${main:-missing}, not the pinned $rev"; return 1; }
  for f in "$2/$rev"/*.safetensors; do [ -s "$f" ] || { echo "snapshot $rev of $3 lacks its weights ($f)"; return 1; }; done
  echo "$rev"
}

# folder_rev FOLDER: model_rev of the model FOLDER's settings.env runs (its MODEL_PROFILE, or the default)
folder_rev() (
  set -a; . "$1/settings.env"; set +a
  if [ -n "${MODEL_PROFILE:-}" ]; then
    set -a; . "$AC/$MODEL_PROFILE"; set +a
    model_rev "$MODEL_PROFILE" "${MODEL_SNAPSHOTS:-}" "${MODEL:-}"
  else
    model_rev "$DEFAULT_PROFILE" "$SNAP_GLOB" "${MODEL:-$DEFAULT_MODEL}"
  fi
)

# Checks before the first boot: a bad setting, trace or queue line would otherwise show hours in.
for C in "$@"; do
  CD=$(cell_dir "$C")
  [ -s "$CD/settings.env" ] && [ -f "$CD/queue.txt" ] || { echo "STOP: $CD needs settings.env and queue.txt"; exit 1; }
  (
    set -a; . "$CD/settings.env"; set +a
    for v in $NEEDS; do [ -n "${!v:-}" ] || { echo "STOP: $CD/settings.env sets no $v"; exit 1; }; done
    if [ -n "${HOST_TIER_NODE:-}" ]; then
      case "$HOST_TIER_NODE" in 0|1) ;; *) echo "STOP: $C: HOST_TIER_NODE is 0 or 1 (got $HOST_TIER_NODE)"; exit 1 ;; esac
      [ -d /sys/devices/system/node/node1 ] && [ ! -d /sys/devices/system/node/node2 ] \
        || { echo "STOP: $C: HOST_TIER_NODE needs a box of two NUMA nodes"; exit 1; }
      NC=$(cat "/sys/devices/system/node/node$HOST_TIER_NODE/cpulist"); LC=$(taskset -cp $$ | awk '{print $NF}')
      [ "$LC" = "$NC" ] || { echo "STOP: $C: HOST_TIER_NODE=$HOST_TIER_NODE needs this launcher on node $HOST_TIER_NODE's CPUs ($NC), not $LC: start it under taskset -c $NC"; exit 1; }
    fi
    if [ -n "${RUNS:-}${POINT:-}" ]; then
      [ -n "${RUNS:-}" ] && [ -n "${POINT:-}" ] || { echo "STOP: $CD/settings.env sets one of RUNS and POINT, not both"; exit 1; }
      [ -d "$AC/$RUNS" ] || { echo "STOP: $C: RUNS folder $AC/$RUNS is missing"; exit 1; }
    fi
    T=$(host_path "$TRACE")
    [ -s "$T" ] && gzip -t "$T" 2>/dev/null || { echo "STOP: $C: trace $T is missing or not a complete gzip"; exit 1; }
    EXTRA_PINS=""
    if [ -n "${MODEL_PROFILE:-}" ]; then
      [ -s "$AC/$MODEL_PROFILE" ] || { echo "STOP: $C: model profile $AC/$MODEL_PROFILE is missing"; exit 1; }
      set -a; . "$AC/$MODEL_PROFILE"; set +a
      for v in MODEL MODEL_SNAPSHOTS CTX KV_BYTES_PER_TOKEN GPU_KV_TOKENS; do
        [ -n "${!v:-}" ] || { echo "STOP: $C: profile $MODEL_PROFILE sets no $v"; exit 1; }
      done
      ls "$MODEL_SNAPSHOTS"/*/*.safetensors > /dev/null 2>&1 || { echo "STOP: $C: no weights under $MODEL_SNAPSHOTS"; exit 1; }
      EXTRA_PINS="$MODEL_PROFILE"
    fi
    R=$(folder_rev "$CD") || { echo "STOP: $C: $R"; exit 1; }
    while read -r L S H CF rest || [ -n "${L:-}" ]; do
      case "${L:-}" in ''|'#'*) continue ;; esac
      [ "$S" = sglang ] || continue
      read -r A E X <<< "$rest"
      case "$X" in
        SWITCHES=*) W=${X%% *}; W=${W#SWITCHES=}
                    [ -s "$AC/$W" ] || { echo "STOP: $C: arm $L names switches $AC/$W, which is missing"; exit 1; }
                    EXTRA_PINS="$EXTRA_PINS $W" ;;
      esac
      if [ -n "${MODEL_PROFILE:-}" ]; then
        case " $X " in *" --max-total-tokens $GPU_KV_TOKENS "*) ;;
          *) echo "STOP: $C: arm $L must carry --max-total-tokens $GPU_KV_TOKENS, the pool of $MODEL_PROFILE"; exit 1 ;;
        esac
      fi
    done < "$CD/queue.txt"
    # shellcheck disable=SC2086
    [ -f "$CD/inputs.sha256" ] || ( cd "$AC" && sha256sum "$T" $PINNED $(printf '%s\n' $EXTRA_PINS | sort -u) > "$CD/inputs.sha256" )
  ) || exit 1
  # "<RUNS> <POINT>" when settings.env places each arm's run dir at agent_cache/<RUNS>/<label>/<POINT>
  RS=$(set -a; . "$CD/settings.env"; [ -n "${RUNS:-}" ] && echo "$RUNS $POINT")
  while read -r L S H CF rest || [ -n "${L:-}" ]; do
    case "${L:-}" in ''|'#'*) continue ;; esac
    [ -n "${CF:-}" ] || { echo "STOP: $CD/queue.txt, arm $L: needs <label> <system> <hints> <client flags or ->"; exit 1; }
    if [ -n "$RS" ]; then
      # the sglang_* wrappers do not pass RUN_PATH on, so their run dir would land in results/ and stop the arm at its end
      case "$S" in sglang_*) echo "STOP: $CD/queue.txt, arm $L: system $S cannot run in a point with RUNS and POINT"; exit 1 ;; esac
      # checked here for every unfinished arm, so a stale run dir stops the launch, not the queue hours later
      if ! grep -qs "^$L " "$CD/manifest.txt" && [ -e "$AC/${RS% *}/$L/${RS#* }" ]; then
        echo "STOP: $C, arm $L: $AC/${RS% *}/$L/${RS#* } exists, left by an earlier attempt; delete it, then relaunch"; exit 1
      fi
    fi
    if [ "$S" = sglang ]; then
      read -r A E _ <<< "$rest"
      [ -n "${E:-}" ] && [ -d "$AC/frozen/$E/python" ] \
        || { echo "STOP: $CD/queue.txt, arm $L: sglang needs <server arm> <engine folder in frozen/> (got '${E:-}')"; exit 1; }
    else
      [ -x "$BL/$S/start_server.sh" ] || { echo "STOP: $CD/queue.txt, arm $L: no $BL/$S/start_server.sh"; exit 1; }
      case "$S" in sglang_*) ;; *) [ -s "$BL/$S/client.env" ] || { echo "STOP: arm $L: no $BL/$S/client.env"; exit 1; } ;; esac
    fi
    # shellcheck disable=SC2086
    ENG=$(arm_engine "$S" $rest)
    if [ -n "$ENG" ]; then ET=$(engine_tree "$ENG") || { echo "STOP: $CD/queue.txt, arm $L: $ET"; exit 1; }; fi
  done < "$CD/queue.txt"
  touch "$CD/manifest.txt"
done

# Once per launcher start: the launching shell's variables that reach a host baseline's server (for the ENV line), and
# the image and package versions of the container that runs the SGLang servers and every client (for each LAUNCH line).
# launcher.log is tracked, so a secret's value (HF_TOKEN, RTX_70B_HANDOFF.md section 3.5) is not written.
LAUNCH_ENV=$(compgen -e | grep -E '^(VLLM|LMCACHE|CUDA|HF|PYTORCH|NCCL|OMP)_|^XDG_CACHE_HOME$' | sort | while read -r n; do
  case "$n" in *TOKEN*|*KEY*|*SECRET*|*PASS*) printf ' %s=<redacted>' "$n" ;; *) printf ' %s=%q' "$n" "${!n}" ;; esac
done)
CONTAINER_FACTS="container_image=$(docker inspect -f '{{.Config.Image}}' "$BOX" 2>/dev/null || echo '?')"
CONTAINER_FACTS+=" container_image_id=$(docker inspect -f '{{.Image}}' "$BOX" 2>/dev/null || echo '?')"
CONTAINER_FACTS+=" $(docker exec "$BOX" python3 -c '
import importlib.metadata as md, sys
def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "none"
print(" ".join(["container_python=" + sys.version.split()[0]] + [f"container_{n}={version(n)}" for n in sys.argv[1:]]))
' torch triton sglang-kernel flashinfer-python nixl transformers 2>/dev/null || echo 'container_versions=?')"
ENV_DONE=""   # the folders whose launcher.log has this start's ENV line

# SGLang's L3 cleaner marks, "high,low" in % of /mnt/ssd's filesystem: 90,80, or with L3_BUDGET_GIB (settings.env) the
# filesystem's use now plus the budget and plus 8/9 of it; called after the wipe, when the L3 holds nothing
l3_marks() {
  [ -n "${L3_BUDGET_GIB:-}" ] || { echo 90,80; return 0; }
  /usr/bin/python3 -I -c '
import os, sys
st = os.statvfs("/mnt/ssd/hicache_l3")
total, budget = st.f_blocks * st.f_frsize, float(sys.argv[1]) * 2**30
used = total - st.f_bavail * st.f_frsize
high, low = 100 * (used + budget) / total, 100 * (used + budget * 8 / 9) / total
if high >= 99:
    sys.exit(f"an L3 budget of {sys.argv[1]} GiB over {used / 2**30:.1f} GiB in use needs {high:.2f} % of the filesystem")
print(f"{high:.3f},{low:.3f}")' "$L3_BUDGET_GIB" 2>&1
}

# DISK_SETTLE_S and DISK_SETTLE_PROBE (settings.env): rest the SSD until DISK_SETTLE_S after $1, the arm's start
disk_settle() {
  [ -n "${DISK_SETTLE_S:-}" ] || return 0
  local t0=$1 left out w n=0
  left=$((t0 + DISK_SETTLE_S - $(date +%s)))
  [ "$left" -gt 0 ] && sleep "$left"
  echo "disk settle: rested $(($(date +%s) - t0)) s since the arm began (DISK_SETTLE_S $DISK_SETTLE_S)"
  [ -n "${DISK_SETTLE_PROBE:-}" ] || return 0
  while :; do
    out=$(/usr/bin/python3 -I "$AC/$DISK_SETTLE_PROBE" 100 4 2>&1)
    w=$(grep -oE 'write [0-9.]+' <<< "$out" | awk '{print $2}')
    n=$((n + 1))
    echo "disk settle: probe $n $(date -u +%FT%TZ): $out"
    awk -v w="${w:-0}" 'BEGIN {exit !(w >= 3)}' && { echo "disk settle: rested"; return 0; }
    [ "$n" -ge 30 ] && { echo "disk settle: under 3 GB/s after $n probes; booting anyway"; return 0; }
    sleep 60
  done
}

# The weights leave the page cache once the server log ($1) holds one "Load weight end" a TP rank; $2: MODEL_SNAPSHOTS
drop_weight_cache() {
  local log=$1 snaps=$2 tp n=0 before after
  tp=$(grep -oE -- '--tp-size [0-9]+' <<< "${SGLANG_MODEL_FLAGS:-}" | awk '{print $2}')
  tp=${tp:-1}
  until [ "$(grep -ao 'Load weight end' "$log" 2> /dev/null | wc -l)" -ge "$tp" ]; do
    sleep 1; n=$((n + 1))
    [ "$n" -ge 2400 ] && { echo "weight cache: no $tp 'Load weight end' lines in $log within 40 min"; return 0; }
  done
  before=$(cat /sys/fs/cgroup/memory.current)
  /usr/bin/python3 -I -c '
import os, sys
for root, _, files in os.walk(sys.argv[1], followlinks=True):
    for f in files:
        try:
            fd = os.open(os.path.join(root, f), os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)' "$snaps"
  after=$(cat /sys/fs/cgroup/memory.current)
  echo "weight cache: dropped $(date -u +%FT%TZ), after $tp 'Load weight end' lines (cgroup memory.max $(cat /sys/fs/cgroup/memory.max) B): cgroup in use $((before / 1000000000)) GB -> $((after / 1000000000)) GB"
}

# HOST_TIER_NODE: a line labelled $1: the launcher's CPUs, then on each node our cgroup's anon + shmem and page cache,
# and the node's free memory (every tenant's), GB
node_mem() {
  awk -v label="$1" -v t="$(date -u +%FT%TZ)" -v cpus="$(taskset -cp $$ | awk '{print $NF}')" '
    FILENAME ~ /numa_stat$/ {for (i = 2; i <= NF; i++) {split($i, a, "="); v[$1, substr(a[1], 2)] = a[2]}}
    FILENAME ~ /meminfo$/ && $3 == "MemFree:" {fr[$2] = $4 * 1024}
    END {g = 1e9; s = label " (" t "): cpus " cpus
      for (n = 0; n <= 1; n++) s = s sprintf("; node %d: ours anon+shmem %.1f GB, page cache %.1f GB, free %.1f GB", n, (v["anon", n] + v["shmem", n]) / g, (v["file", n] - v["shmem", n]) / g, fr[n] / g)
      print s}' /sys/fs/cgroup/memory.numa_stat /sys/devices/system/node/node0/meminfo /sys/devices/system/node/node1/meminfo
}

# HOST_TIER_NODE: room on node $1 before a boot: the last tier gone, our page cache dropped (mapped pages and root-only
# files stay), the weights ($2) read back by the other node's CPUs, as page cache lands on the reader's node
node_room() {
  local n=$1 snaps=$2 held pc i
  for i in $(seq 1 120); do
    held=$(awk -v k="N$n" '$1 == "anon" || $1 == "shmem" {for (i = 2; i <= NF; i++) {split($i, a, "="); if (a[1] == k) s += a[2]}} END {printf "%d", s / 1e9}' /sys/fs/cgroup/memory.numa_stat)
    [ "$held" -lt 40 ] && break
    sleep 5
  done
  [ "$held" -lt 40 ] || { echo "node room: our cgroup still holds $held GB of anon and shmem on node $n after 10 min"; return 1; }
  node_mem "node memory before the drop"
  /usr/bin/python3 -I -c '
import os, stat, sys
for top in sys.argv[1:]:
    for root, _, files in os.walk(top):
        for f in files:
            p = os.path.join(root, f)
            try:
                if not stat.S_ISREG(os.lstat(p).st_mode):
                    continue
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            finally:
                os.close(fd)' /home/wanhr /opt/sglang_image /workspace \
    || { echo "node room: dropping our page cache failed (rc $?)"; return 1; }
  taskset -c "$(cat "/sys/devices/system/node/node$((1 - n))/cpulist")" cat "$snaps"/*/model-*.safetensors > /dev/null \
    || { echo "node room: reading the weights on node $((1 - n)) failed"; return 1; }
  node_mem "node memory before the boot"
  # the drop and the read took if little of our page cache is left on node $n; if not, a tier may spill: said, no stop
  pc=$(awk -v k="N$n" '$1 == "file" || $1 == "shmem" {for (i = 2; i <= NF; i++) {split($i, a, "="); if (a[1] == k) v[$1] = a[2]}} END {printf "%d", (v["file"] - v["shmem"]) / 1e9}' /sys/fs/cgroup/memory.numa_stat)
  [ "$pc" -lt 30 ] || echo "node room: WARNING: $pc GB of our page cache is still on node $n, not under 30 GB: the drop or the read on node $((1 - n)) did not take; booting anyway"
}

stop_servers() {
  bash "$BL/common/stop_server.sh"
  docker exec "$BOX" bash "$CAC/scripts/stop_server.sh"
}

run_arm() {  # campaign folder, label, system, hints, client flags, then the system's arguments
  local C=$1 L=$2 S=$3 H=$4 CF=$5; shift 5
  local CD LOG RUN OUT SUM ERR REQ RP ENG ETREE='' MREV RC
  CD=$(cell_dir "$C")
  [ "$CF" = - ] && CF=
  ( cd "$AC" && sha256sum --quiet -c "$CD/inputs.sha256" ) > /dev/null 2>&1 \
    || { say "$C" "$L STOP $(date -u +%FT%TZ): the trace or a script changed since this folder's first launch (cd $AC && sha256sum -c $CD/inputs.sha256)"; return 1; }
  # RUN_PATH for the start scripts, relative to results/: the arm's run dir when settings.env names RUNS and POINT
  RP=$(set -a; . "$CD/settings.env"; [ -n "${RUNS:-}" ] && echo "../$RUNS/$L/${POINT:-}")
  if [ -n "$RP" ] && [ -e "$AC/results/$RP" ]; then
    say "$C" "$L STOP $(date -u +%FT%TZ): $(realpath -m "$AC/results/$RP") exists, left by an earlier attempt; delete it, then relaunch"
    return 1
  fi
  # checked again before each boot, since a queue runs for days
  ENG=$(arm_engine "$S" "$@")
  if [ -n "$ENG" ] && ! ETREE=$(engine_tree "$ENG"); then
    say "$C" "$L STOP $(date -u +%FT%TZ): $ETREE"; return 1
  fi
  MREV=$(folder_rev "$CD") || { say "$C" "$L STOP $(date -u +%FT%TZ): $MREV"; return 1; }
  LOG="$CD/driver_${L}_$(date -u +%m%d_%H%M%S).log"
  case " $ENV_DONE " in
    *" $C "*) ;;
    *) say "$C" "ENV $(date -u +%FT%TZ) launcher pid $$, the VLLM_ LMCACHE_ CUDA_ HF_ PYTORCH_ NCCL_ OMP_ variables and XDG_CACHE_HOME of its shell:${LAUNCH_ENV:- none}"
       ENV_DONE="$ENV_DONE $C" ;;
  esac
  say "$C" "$L LAUNCH $(date -u +%FT%TZ) system $S hints $H client [${CF//,/ }] args [$*] settings [$(grep -v '^#' "$CD/settings.env" | tr '\n' ' ')] -> $LOG${ETREE:+ engine_tree=$ETREE} model_rev=$MREV nice=$(ps -o ni= -p $$ | tr -d ' ') tz=$(date +%z) gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null | paste -sd, - || echo '?') container_tz=$(docker exec "$BOX" date +%z 2>/dev/null || echo '?') $CONTAINER_FACTS"
  (
    # A subshell, so one arm's settings never reach the next.
    set -a; . "$CD/settings.env"; set +a
    SNAPS=$SNAP_GLOB
    if [ -n "${MODEL_PROFILE:-}" ]; then
      set -a; . "$AC/$MODEL_PROFILE"; set +a
      SNAPS=$MODEL_SNAPSHOTS
    fi
    ARM_T0=$(date +%s)
    stop_servers
    : > "$AC/results/.current_run"
    docker exec "$BOX" bash -c 'mkdir -p /mnt/ssd/baselines && find /mnt/ssd/hicache_l3 /mnt/ssd/baselines -mindepth 1 -delete; chown '"$(id -u):$(id -g)"' /mnt/ssd/baselines; echo "SSD stores wiped: $(find /mnt/ssd/hicache_l3 /mnt/ssd/baselines -type f | wc -l) files left"'
    disk_settle "$ARM_T0"
    if [ -n "${HOST_TIER_NODE:-}" ]; then
      node_room "$HOST_TIER_NODE" "$SNAPS" || { echo "STAGE FAILED $L: no room made on node $HOST_TIER_NODE"; exit 3; }
    else
      # the page cache loses the weights during a run with a large host tier; a boot would then crawl
      cat "$SNAPS"/*/model-*.safetensors > /dev/null
    fi
    if [ "$S" = sglang ]; then
      read -r A E X <<< "$*"
      SW=()
      case "$X" in
        SWITCHES=*)
          W=${X%% *}; W=${W#SWITCHES=}; X=${X#"SWITCHES=$W"}; X=${X# }
          grep -q "  $W\$" "$CD/inputs.sha256" || { echo "STAGE FAILED $L: switches $W are not pinned in inputs.sha256"; exit 3; }
          while IFS= read -r kv; do
            case "$kv" in ''|'#'*) continue ;; esac
            SW+=(-e "$kv")
          done < "$AC/$W"
          echo "switches from $W: ${#SW[@]} env flags" ;;
      esac
      L3M=$(l3_marks) || { echo "STAGE FAILED $L: $L3M"; stop_servers; exit 3; }
      echo "L3 cleaner marks: $L3M (L3_BUDGET_GIB ${L3_BUDGET_GIB:-unset}; $(df -B1G --output=size,used /mnt/ssd | tail -1 | awk '{print $2 " of " $1 " GiB in use"}'))"
      DWC=
      if [ -n "$RP" ] && [ "$(cat /sys/fs/cgroup/memory.max 2> /dev/null || echo max)" != max ]; then
        drop_weight_cache "$AC/results/$RP/server.log" "$SNAPS" &
        DWC=$!
      fi
      docker exec -e HOST_GB="$HOST_GB" -e MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}" -e CTX="${CTX:-262144}" \
        -e RUN_PATH="$RP" -e KV_DTYPE=auto -e TEMPLATE= -e L3_CLEANER_PCT="$L3M" -e SGLANG_TIMEOUT_KEEP_ALIVE=3600 "${SW[@]}" \
        -e ENGINE_PYTHONPATH="$CAC/frozen/$E/python" -e SERVER_EXTRA="$X ${SGLANG_MODEL_FLAGS:-}" \
        "$BOX" bash "$CAC/scripts/start_server.sh" "$A" NAT160; BOOT_RC=$?
      [ -n "$DWC" ] && { kill "$DWC" 2> /dev/null; wait "$DWC" 2> /dev/null; }
      [ "$BOOT_RC" = 0 ] || { echo "STAGE FAILED $L (boot)"; stop_servers; exit 3; }
    else
      case "$S" in sglang_*) MF=${SGLANG_MODEL_FLAGS:-} ;; *) MF=${VLLM_MODEL_FLAGS:-} ;; esac
      KV=(); seen=0
      for kv in "$@"; do
        case "$kv" in SERVER_EXTRA=*) kv="$kv${MF:+ $MF}"; seen=1 ;; esac
        KV+=("$kv")
      done
      [ "$seen" = 1 ] || [ -z "$MF" ] || KV+=("SERVER_EXTRA=$MF")
      env HOST_GB="$HOST_GB" RUN_PATH="$RP" "${KV[@]}" bash "$BL/$S/start_server.sh" || { echo "STAGE FAILED $L (boot)"; stop_servers; exit 3; }
    fi
    [ -z "${HOST_TIER_NODE:-}" ] || node_mem "node memory after the boot"
    # server.pid holds a host pid for a baseline, and a pid in the container for an SGLang server
    SP=$(cat "$AC/results/$(cat "$AC/results/.current_run")/server.pid" 2>/dev/null)
    case "$S" in sglang|sglang_*) SN=$(docker exec "$BOX" ps -o ni= -p "${SP:-0}" 2>/dev/null) ;; *) SN=$(ps -o ni= -p "${SP:-0}" 2>/dev/null) ;; esac
    SN=${SN// /}
    echo "server nice: ${SN:-?} (pid ${SP:-?})"
    case "$S" in
      sglang|sglang_*)
        # shellcheck disable=SC2086
        docker exec -e TRACE="$TRACE" -e RECIPE=none -e RATE="$RATE" -e MAX_ACTIVE="$CAP" -e DURATION="$DURATION" \
          -e HINTS="${H/#-/none}" -e MAX_CONTEXT="$MAX_CONTEXT" -e SEED="$SEED" -e TAG="$L" \
          "$BOX" bash "$CAC/scripts/start_programs.sh" --gap-scale "$GAP" --gap-cap "$GAP_CAP" ${CF//,/ } ;;
      *)
        set -a; . "$BL/$S/client.env"; set +a
        # shellcheck disable=SC2086
        docker exec -e BACKEND="$BACKEND" -e BACKEND_OPTS="${BACKEND_OPTS:-}" -e TRACE="$TRACE" -e RECIPE=none \
          -e RATE="$RATE" -e MAX_ACTIVE="$CAP" -e DURATION="$DURATION" -e MAX_CONTEXT="$MAX_CONTEXT" -e SEED="$SEED" \
          -e TAG="$L" "$BOX" bash "$CAC/baselines/common/start_client.sh" --gap-scale "$GAP" --gap-cap "$GAP_CAP" ${CF//,/ } ;;
    esac
    echo "client rc=$?"
    echo "ssd used: $(df --output=pcent /mnt/ssd | tail -1 | tr -d ' '); baseline store: $(du -sh /mnt/ssd/baselines 2>/dev/null | cut -f1)"
    [ -x "$BL/$S/after_run.sh" ] && bash "$BL/$S/after_run.sh" "$AC/results/$(cat "$AC/results/.current_run")"
    stop_servers
  ) > "$LOG" 2>&1
  RC=$?
  # a stage that failed names itself: the run dir check below would blame results/? for a stop before the boot
  if [ "$RC" != 0 ] && grep -qa '^STAGE FAILED' "$LOG"; then
    say "$C" "$L STOP $(date -u +%FT%TZ): $(grep -am1 '^STAGE FAILED' "$LOG") (rc $RC): read $LOG"
    return 1
  fi
  # a vLLM boot on the host resolves main at the Hub: a main that moved during the arm loaded another revision
  MREV=$(folder_rev "$CD") || { say "$C" "$L STOP $(date -u +%FT%TZ): after the arm, $MREV: read $LOG"; return 1; }
  RUN=$(cat "$AC/results/.current_run" 2>/dev/null); OUT=
  if [ -n "$RP" ] && [ "$RUN" != "$RP" ]; then
    say "$C" "$L STOP $(date -u +%FT%TZ): the server ran in results/${RUN:-?}, not in $RP: read $LOG"
    return 1
  fi
  [ -n "$RUN" ] && OUT=$(ls -d "$AC/results/$RUN"/programs_*_"$L" 2>/dev/null | tail -1)
  if [ -n "$OUT" ] && grep -q '"kind":"summary"' "$OUT/client.jsonl" 2>/dev/null; then
    SUM=$(grep -a '"kind":"summary"' "$OUT/client.jsonl" | tail -1)
    ERR=$(grep -o '"errors":[0-9]*' <<< "$SUM" | cut -d: -f2); REQ=$(grep -o '"profile":[0-9]*' <<< "$SUM" | cut -d: -f2)
    if [ -z "$ERR" ] || [ -z "$REQ" ] || [ $((ERR * 100)) -gt "$REQ" ]; then
      say "$C" "$L STOP $(date -u +%FT%TZ), ${ERR:-?} client errors in ${REQ:-?} requests: read $LOG"
      return 1
    fi
    echo "$L $RUN $(basename "$OUT")" >> "$CD/manifest.txt"
    say "$C" "$L DONE $(date -u +%FT%TZ) requests $REQ errors $ERR, $(grep -a '^ssd used' "$LOG" | tail -1), run $RUN/$(basename "$OUT")"
  else
    say "$C" "$L STOP $(date -u +%FT%TZ), no summary line: read $LOG"
    return 1
  fi
}

while :; do
  next=""; where=""
  for C in "$@"; do
    CD=$(cell_dir "$C")
    while read -r L rest || [ -n "${L:-}" ]; do
      case "${L:-}" in ''|'#'*) continue ;; esac
      grep -q "^$L " "$CD/manifest.txt" || { next="$L $rest"; where=$C; break; }
    done < "$CD/queue.txt"
    [ -n "$next" ] && break
  done
  [ -n "$next" ] || { for C in "$@"; do say "$C" "ALL DONE $(date -u +%FT%TZ)"; done; exit 0; }
  # shellcheck disable=SC2086
  run_arm "$where" $next || exit 1
done
