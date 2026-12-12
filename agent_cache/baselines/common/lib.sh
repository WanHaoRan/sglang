# Shared by every baseline's start_server.sh and by stop_server.sh; source it, do not run it. Host side.
# The baseline servers run on the host from their own uv environments (each upstream's install path); our SGLang
# servers keep running in the sglang_hicache container. Both write under agent_cache/results/, one directory per boot,
# and results/.current_run names the latest boot whichever side made it.

BL_AC=/home/wanhr/sglang/agent_cache
BL_RESULTS=$BL_AC/results
BL_PORT=${PORT:-30000}
BL_MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
# Another model needs its own KV bytes per token and pool: a model profile (evaluations/models/*.env) sets both with MODEL.
if [ "$BL_MODEL" != Qwen/Qwen3-30B-A3B-Instruct-2507 ] && { [ -z "${KV_BYTES_PER_TOKEN:-}" ] || [ -z "${GPU_KV_TOKENS:-}" ]; }; then
  echo "STOP: MODEL=$BL_MODEL needs KV_BYTES_PER_TOKEN and GPU_KV_TOKENS (source its profile, evaluations/models/)" >&2
  exit 1
fi
# Qwen3-30B-A3B in bf16: 48 layers x 2 x 4 KV heads x 128 x 2 bytes.
BL_KV_BYTES_PER_TOKEN=${KV_BYTES_PER_TOKEN:-98304}
# The GPU KV pool our SGLang arms profile on this H200 (campaigns 28 and 29); every system gets the same bytes.
BL_GPU_KV_TOKENS=${GPU_KV_TOKENS:-668096}
# ATTN_BACKEND (env, or a model profile): the attention kernel of the vLLM-family baselines. FLASH_ATTN (default) is
# FlashAttention 3, the frozen H200 kernel (FROZEN.md); FLASHINFER is FlashInfer's FA2 template with the TRT-LLM route
# off, for a platform no FA3 build runs on (the 70B's row on RTX PRO 6000, evaluations/EVAL_PLAN.md 3.7).
# Continuum's start script reads CONTINUUM_ATTN_BACKEND first (continuum/start_server.sh).
BL_ATTN=${ATTN_BACKEND:-FLASH_ATTN}
case "$BL_ATTN" in
  FLASH_ATTN) BL_ATTN_CONFIG='{"backend":"FLASH_ATTN","flash_attn_version":3}'; BL_ATTN_LABEL="FLASH_ATTN fa3"
              BL_ATTN_WANT="FLASH_ATTN, version 3" ;;
  FLASHINFER) BL_ATTN_CONFIG='{"backend":"FLASHINFER","use_trtllm_attention":false}'; BL_ATTN_LABEL="FLASHINFER fa2"
              BL_ATTN_WANT="FLASHINFER" ;;
  *) echo "STOP: ATTN_BACKEND is FLASH_ATTN or FLASHINFER (got $BL_ATTN)" >&2; exit 1 ;;
esac

# vLLM and LMCache report usage to their projects' servers unless told not to; nothing leaves this box.
export DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 LMCACHE_TRACK_USAGE=false

bl_port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$BL_PORT") 2>/dev/null; }

# bl_new_run NAME: make results/<UTC>_NAME, point .current_run at it, print its path. Refuses a busy port.
# RUN_PATH (env, relative to results/) names the directory instead: run_baselines.sh sets it for an evaluation point.
bl_new_run() {
  if bl_port_busy; then
    echo "STOP: something is already listening on port $BL_PORT; stop it first (bash $BL_AC/baselines/common/stop_server.sh)" >&2
    return 1
  fi
  local name=${RUN_PATH:-$(date -u +%Y%m%d_%H%M%S)_$1}
  mkdir -p "$BL_RESULTS/$name" && echo "$name" > "$BL_RESULTS/.current_run" && echo "$BL_RESULTS/$name"
}

# bl_launch RUN [VAR=VALUE ...] -- COMMAND...: start the server detached, its output in RUN/server.log, pid in
# RUN/server.pid. With MEM_CAP_GB set it runs in a systemd user scope capped at that much RAM, page cache included,
# so a disk tier cannot be served from memory the system was not given.
bl_launch() {
  local run=$1; shift
  local envv=()
  while [ "$1" != "--" ]; do envv+=("$1"); shift; done
  shift
  local wrap=()
  if [ -n "${MEM_CAP_GB:-}" ]; then
    wrap=(systemd-run --user --scope -q -p "MemoryMax=${MEM_CAP_GB}G" -p MemorySwapMax=0 --)
  fi
  printf '%q ' env "${envv[@]}" "$@" > "$run/command.txt"; echo >> "$run/command.txt"
  env "${envv[@]}" setsid nohup "${wrap[@]}" "$@" > "$run/server.log" 2>&1 < /dev/null &
  echo $! > "$run/server.pid"
}

bl_alive() { kill -0 "$1" 2>/dev/null; }

# bl_launch_aux RUN NAME [VAR=VALUE ...] -- COMMAND...: a helper process the server needs (LMCache's cache server),
# detached, output in RUN/NAME.log; its pid joins RUN/aux.pids, which bl_stop stops after the server.
bl_launch_aux() {
  local run=$1 name=$2; shift 2
  local envv=()
  while [ "$1" != "--" ]; do envv+=("$1"); shift; done
  shift
  printf '%q ' env "${envv[@]}" "$@" > "$run/$name.command.txt"; echo >> "$run/$name.command.txt"
  env "${envv[@]}" setsid nohup "$@" > "$run/$name.log" 2>&1 < /dev/null &
  echo "$! $name" >> "$run/aux.pids"
}

# bl_wait_port PORT SECONDS PID: until something listens on PORT; fails when PID dies first.
bl_wait_port() {
  local port=$1 limit=$2 pid=$3 i
  for i in $(seq 1 "$limit"); do
    (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && { echo "port $port open after ${i}s"; return 0; }
    bl_alive "$pid" || { echo "STOP: pid $pid died before port $port opened"; return 1; }
    sleep 1
  done
  echo "STOP: port $port not open after ${limit}s"; return 1
}

# bl_stop_group PID LABEL: TERM the process group a setsid launch made, then KILL after 90 s.
bl_stop_group() {
  local pid=$1 label=$2 i
  bl_alive "$pid" || return 0
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  for i in $(seq 1 90); do bl_alive "$pid" || return 0; sleep 1; done
  echo "$label pid $pid still alive after 90 s, SIGKILL"; kill -KILL -- "-$pid" 2>/dev/null; sleep 3
}

# bl_wait_ready RUN SECONDS: until /health answers and /v1/models lists a model; fails when the server dies first.
bl_wait_ready() {
  local run=$1 limit=$2 pid i
  pid=$(cat "$run/server.pid")
  for i in $(seq 1 "$limit"); do
    if curl -sf -o /dev/null --max-time 3 "http://127.0.0.1:$BL_PORT/health" \
       && curl -sf --max-time 3 "http://127.0.0.1:$BL_PORT/v1/models" | grep -q '"id"'; then
      echo "READY after ${i}s"; return 0
    fi
    if ! bl_alive "$pid"; then
      echo "STOP: the server died during startup; last lines of $run/server.log:"; tail -25 "$run/server.log"; return 1
    fi
    sleep 1
  done
  echo "STOP: not ready after ${limit}s; last lines of $run/server.log:"; tail -25 "$run/server.log"; return 1
}

# bl_stop: stop the server of the current run when it is one of ours (a host pid), wait for the port and the GPU.
bl_stop() {
  [ -s "$BL_RESULTS/.current_run" ] || { echo "nothing to stop: no .current_run"; return 0; }
  local run="$BL_RESULTS/$(cat "$BL_RESULTS/.current_run")" pid i
  [ -f "$run/server.pid" ] && [ -f "$run/command.txt" ] || { echo "nothing to stop here: $(basename "$run") is not a host-side baseline boot"; return 0; }
  pid=$(cat "$run/server.pid")
  # setsid made the server a session leader: signal its whole group, engine core and workers included
  bl_stop_group "$pid" server
  if [ -f "$run/aux.pids" ]; then
    while read -r apid aname; do bl_stop_group "$apid" "$aname"; done < "$run/aux.pids"
  fi
  for i in $(seq 1 30); do bl_port_busy || break; sleep 1; done
  for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && break; sleep 1
  done
  echo "stopped: $(basename "$run") (pid $pid); port $BL_PORT $(bl_port_busy && echo STILL BUSY || echo free); GPU used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1)"
}
