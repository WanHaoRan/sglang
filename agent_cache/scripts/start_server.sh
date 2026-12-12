#!/usr/bin/env bash
# Boot one SGLang server for the agent KV-tiering study (RUNBOOK 5.2) and wait until it is ready.
#
#   host:      docker exec -it sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/start_server.sh [ARM] [LEVEL]
#   container: bash /sgl-workspace/sglang/agent_cache/scripts/start_server.sh [ARM] [LEVEL]
#
#   ARM    hbm_lru (default; single tier, arm a) | hbm_host (L1+L2, arm b)
#          three_tier_to (L1+L2+L3 nixl on /mnt/ssd, prefetch policy `timeout`; `three_tier` is an alias, it is what C18 ran)
#          three_tier_wc (same, prefetch policy `wait_complete`)
#          three_tier_wc_norq (three_tier_wc with the admission-time SSD re-query of upstream #39283 disabled:
#          --hicache-storage-prefetch-retry-max-attempts 0; isolates #39283 on the same engine, campaign 11)
#          three_tier_wc_ntpobs / three_tier_wc_oracle (three_tier_wc + --hicache-storage-next-turn-prefetch observe / on,
#          the oracle of agent_cache/ORACLE_PLAN.md; retry flags pinned to 8 / 8; the client needs hints, ORACLE_HINTS=1 or HINTS=dist) and their
#          _norq variants (re-query off, as three_tier_wc_norq). They need an engine with the prefetcher (step 5 on).
#          three_tier_to_ntpobs / three_tier_to_oracle (+ _norq): the same on three_tier_to (`timeout` policy; plan decision 3:
#          a staged or re-fetched read's timeout budget runs from the read's start, so admission can cut it).
#          three_tier_wc_dl | three_tier_wc_oracle_v2 | three_tier_wc_oracle_v2_nu | three_tier_wc_wb: the Oracle v2 arms of
#          agent_cache/ORACLE_V2_PLAN.md section 5 (dl: deadline read order + pinned staging, oracle off; oracle_v2: + the
#          next-turn prefetcher on; oracle_v2_nu: + next-use eviction; wb: write_back instead of write_through, v2 levers off).
#          Retry flags pinned to 8 / 8 on dl and wb; the two oracle_v2 arms pass poll interval 0 (paced miss retries off, the
#          value the engine resolves for the deadline order with the prefetcher on, ORACLE_V2_PLAN.md 3.1) and keep 8 attempts
#          for the admission re-query. The client needs ORACLE_HINTS=1 (or HINTS=dist) on every arm; the engine needs storage_read_scheduler.py.
#          three_tier_wc_poll0 | three_tier_wc_dl_poll0: the hint-free steps between three_tier_wc and the oracle arms (campaign 22): three_tier_wc and
#          three_tier_wc_dl with paced miss retries off (poll interval 0) and 8 attempts for the admission re-query. Hints the client sends are ignored.
#          three_tier_wc_oracle_v2_nu_table: three_tier_wc_oracle_v2_nu reading the v2 gap table's replay_reply_key at commit (needs HINTS=dist; DIST_HINT_DESIGN.md).
#          three_tier_wc_oracle_v2_nu_jit: the same with just-in-time reads. Exact hints (version 1) work on it too. The last two need an engine with those flags.
#          three_tier_wc_oracle_v2_nu_owned: the jit arm with the prefetcher as the one owner of reads: arrival gate and arrival hold on (DIST_HINT_DESIGN.md; needs engine_owned_20261101 or newer).
#   LEVEL  P0 (default: L1 262144 tok, host 64 GB) | PH (131072 / 48) | PL (131072 / 18)          (RUNBOOK 5.3)
#          NAT64 / NAT160: NO --max-total-tokens (the profiled device pool), host 64 / 160 GB   (campaigns 6-7, "natural")
#   Overrides (env): L1_TOKENS=<tokens> and/or HOST_GB=<GB> replace the level's pools; the run dir is then named custom_L1<tokens>_H<GB>.
#   Keep the host pool >= L1 (host tokens = int(GB*1e9/131072)//64*64; 12 GB = 91,520 tokens): a smaller host pool is an untraced path.
#   MODEL (default Qwen/Qwen3-32B-FP8), CTX (--context-length, default 32768), KV_DTYPE (default fp8_e5m2; auto = bf16),
#   TEMPLATE (the replay chat template; default the Qwen3 nothink one), L3_CLEANER_PCT (default 30,20; "" keeps nixl's 80/70)
#
# Every boot gets its own directory  agent_cache/results/<UTC yyyymmdd_HHMMSS>_<ARM>_<LEVEL>/  holding server.log, server.pid,
# server_args.txt, run.txt (+ l3_extra.json); agent_cache/results/.current_run names the latest one (start_client.sh writes into it).
# RUN_PATH (env, relative to agent_cache/results/, e.g. ../evaluations/headline/<cell>/<method>/<point>) names it instead;
# run_baselines.sh sets it from an evaluation point's RUNS and POINT.
# Stop the server with:  bash stop_server.sh
set -uo pipefail

AC=/sgl-workspace/sglang/agent_cache
ARM=${1:-hbm_lru}
LEVEL=${2:-P0}
MODEL=${MODEL:-Qwen/Qwen3-32B-FP8}
CTX=${CTX:-32768}
KV_DTYPE=${KV_DTYPE:-fp8_e5m2}        # every campaign so far; `auto` = bf16, doubles bytes/token (RUNBOOK 5.1)
TEMPLATE=${TEMPLATE-$AC/templates/qwen3_replay_nothink.jinja}   # TEMPLATE="" = the model's stock template (models without a think block need no replay template)
L3_CLEANER_PCT=${L3_CLEANER_PCT-30,20}
PORT=30000

[ -d "$AC" ] || { echo "STOP: $AC not found; run inside the container (docker exec -it sglang_hicache bash $0)"; exit 1; }
RESULTS="$AC/results"; mkdir -p "$RESULTS"

case "$LEVEL" in
  P0)    L1=262144; HSIZE=64 ;;
  PH)    L1=131072; HSIZE=48 ;;
  PL)    L1=131072; HSIZE=18 ;;
  NAT64)  L1="";    HSIZE=64 ;;    # empty L1 = no pin: the server profiles its own pool (705,856 for the FP8 32B, RUNBOOK 5.4)
  NAT160) L1="";    HSIZE=160 ;;   # natural pool + all the host memory this box can pin (196 GB, server guard ~182 GB)
  *)  echo "STOP: unknown LEVEL '$LEVEL' (P0 | PH | PL | NAT64 | NAT160)"; exit 1 ;;
esac
if [ -n "${L1_TOKENS:-}" ] || [ -n "${HOST_GB:-}" ]; then
  L1=${L1_TOKENS:-$L1}; HSIZE=${HOST_GB:-$HSIZE}; LEVEL="custom_L1${L1:-nat}_H${HSIZE}"
fi
case "$ARM" in three_tier) ARM=three_tier_to ;; esac
RUN="$RESULTS/${RUN_PATH:-$(date -u +%Y%m%d_%H%M%S)_${ARM}_${LEVEL}}"

# A pid counts as running unless it is gone or a zombie: the container's PID 1 (a bare /bin/zsh, no init) does not
# reap orphans, so an exited server stays a zombie that kill -0 still reports alive.
alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' '); [ -n "$s" ] && [ "${s#Z}" = "$s" ]; }
# refuse to double-boot: the port must be free (raw TCP probe: anything listening counts, not only a server with /health) and no previous pid of this arm alive
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  echo "STOP: something is already listening on port $PORT; stop it first (bash stop_server.sh)"; exit 1
fi
if [ -s "$RESULTS/.current_run" ] && [ -f "$RESULTS/$(cat "$RESULTS/.current_run")/server.pid" ] \
   && alive "$(cat "$RESULTS/$(cat "$RESULTS/.current_run")/server.pid")"; then
  echo "STOP: a server is already running: $(cat "$RESULTS/.current_run") (bash stop_server.sh first)"; exit 1
fi
mkdir -p "$RUN"; echo "${RUN_PATH:-$(basename "$RUN")}" > "$RESULTS/.current_run"

COMMON=(
  # no --reasoning-parser: under ignore_eos the reply tail can contain <think>, and a parser would move the rest of the
  # text into reasoning_content, which the client does not re-feed (RUNBOOK 4.5; deviation from the measured launch line
  # of the A100 campaign, which passed --reasoning-parser qwen3)
  --model-path "$MODEL" --host 0.0.0.0 --port "$PORT" --context-length "$CTX"
  # (replay template appended below when TEMPLATE is non-empty, RUNBOOK 4.5)
  # KV dtype + attention backend: the combination every prior number was taken with. On SM90 the default is fa3, which
  # the fp8_e5m2 rule rewrites to triton anyway, so this pin agrees with the automatic resolution (RUNBOOK 5.1)
  --kv-cache-dtype "$KV_DTYPE" --attention-backend triton
  # pools and paging: identical L1 on every arm of a level, 0.85 = measured mem fraction, 64 in-flight requests
  --page-size 64 --chunked-prefill-size 8192 --mem-fraction-static 0.85
  --max-running-requests 64 --radix-eviction-policy lru
  # metrics (6.1) + per-response cached-token details (the client reads them)
  --enable-metrics --enable-cache-report
  # one "queue_duration=..., forward_duration=..." line per finished request (added 2026-09-23, campaign 8 arm 4 onward;
  # logging only: it separates the queue wait from the forward time for the delay decomposition)
  --enable-request-time-stats-logging
)
[ -n "$L1" ] && COMMON+=(--max-total-tokens "$L1")
# replay template (RUNBOOK 4.5): history renders like the generation prompt, so a re-fed reply is a cache hit. Qwen3 thinking
# models need it; the 2507 Instruct models have no think block and their stock template already re-renders history identically.
[ -n "$TEMPLATE" ] && COMMON+=(--chat-template "$TEMPLATE")
HOST=(
  # L2: host pool of HSIZE GB, write-through, kernel io + page_first layout (5.1)
  --enable-hierarchical-cache --hicache-size "$HSIZE"
  --hicache-write-policy write_through --hicache-io-backend kernel --hicache-mem-layout page_first
)
# L3: nixl store on the attached SSD /mnt/ssd; live-path timeout defaults + cleaner watermarks spelled out in l3_extra.json (5.1, 5.3)
L3_TO=(--hicache-storage-backend nixl --hicache-storage-prefetch-policy timeout       --hicache-storage-backend-extra-config "@$RUN/l3_extra.json")
L3_WC=(--hicache-storage-backend nixl --hicache-storage-prefetch-policy wait_complete --hicache-storage-backend-extra-config "@$RUN/l3_extra.json")
L3ENV=(SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR=/mnt/ssd/hicache_l3 SGLANG_HICACHE_NIXL_BACKEND_PLUGIN=POSIX)
# Oracle v2 levers (ORACLE_V2_PLAN.md 4.1): storage hits park without host memory and are dispatched by deadline into a
# 512-page read window; a landed span stays pinned until its request admits, up to 30 % of the host pool
V2=(--hicache-storage-read-order deadline --hicache-storage-read-window-pages 512 --hicache-storage-prefetch-pin-fraction 0.3)
# next-use eviction (ORACLE_V2_PLAN.md 4.5): ended sessions first, then sessions returning after 300 s, then LRU
NU=(--radix-eviction-policy next_use --radix-eviction-policy-config '{"horizon_s": 300}')
HOST_WB=(
  # L2 mirror ablation (ORACLE_V2_PLAN.md 1.4): write_back copies a device page to the host only when it is evicted
  --enable-hierarchical-cache --hicache-size "$HSIZE"
  --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first
)
# COMMON without "--radix-eviction-policy lru": the _nu arm passes its own policy, so the resolved line is unambiguous
COMMON_NU=(); skip=0
for a in "${COMMON[@]}"; do
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  if [ "$a" = --radix-eviction-policy ]; then skip=1; continue; fi
  COMMON_NU+=("$a")
done

l3_prep() {
  # L3_DEVICE (env): the device /mnt/ssd must be mounted from. /dev/vdc is the H200 box's volume; another box sets it
  # on its container (docker run -e L3_DEVICE=...), so every docker exec sees it.
  local dev=${L3_DEVICE:-/dev/vdc}
  [ "$(findmnt -n -o SOURCE -T /mnt/ssd/hicache_l3 2>/dev/null)" = "$dev" ] \
    || { echo "STOP: /mnt/ssd/hicache_l3 is not on $dev: the SSD is not mounted (RUNBOOK 2.2); every L3 write would land on the root disk"; exit 1; }
  # cleaner watermarks are a % of the FILESYSTEM: the 80/70 default is 1.82/1.59 TiB on this 2.27 TiB disk (RUNBOOK 5.3)
  if [ -n "$L3_CLEANER_PCT" ]; then
    printf '{"prefetch_threshold": 256, "prefetch_timeout_base": 1.0, "prefetch_timeout_per_ki_token": 0.25, "l3_cleaner_high_watermark": %s, "l3_cleaner_low_watermark": %s}\n' \
      "${L3_CLEANER_PCT%%,*}" "${L3_CLEANER_PCT##*,}" > "$RUN/l3_extra.json"
  else
    printf '{"prefetch_threshold": 256, "prefetch_timeout_base": 1.0, "prefetch_timeout_per_ki_token": 0.25}\n' > "$RUN/l3_extra.json"
  fi
}
POLICY=none; NTP=off
case "$ARM" in
  hbm_lru)       ARGS=("${COMMON[@]}"); ENVV=() ;;
  hbm_host)      ARGS=("${COMMON[@]}" "${HOST[@]}"); ENVV=() ;;
  three_tier_to) l3_prep; POLICY=timeout;       ARGS=("${COMMON[@]}" "${HOST[@]}" "${L3_TO[@]}"); ENVV=("${L3ENV[@]}") ;;
  three_tier_wc) l3_prep; POLICY=wait_complete; ARGS=("${COMMON[@]}" "${HOST[@]}" "${L3_WC[@]}"); ENVV=("${L3ENV[@]}") ;;
  three_tier_wc_poll0) l3_prep; POLICY=wait_complete
    ARGS=("${COMMON[@]}" "${HOST[@]}" "${L3_WC[@]}" --hicache-storage-prefetch-retry-poll-interval 0 --hicache-storage-prefetch-retry-max-attempts 8); ENVV=("${L3ENV[@]}") ;;
  three_tier_wc_norq) l3_prep; POLICY=wait_complete
    ARGS=("${COMMON[@]}" "${HOST[@]}" "${L3_WC[@]}" --hicache-storage-prefetch-retry-max-attempts 0); ENVV=("${L3ENV[@]}") ;;
  three_tier_wc_ntpobs|three_tier_wc_oracle|three_tier_wc_ntpobs_norq|three_tier_wc_oracle_norq|\
  three_tier_to_ntpobs|three_tier_to_oracle|three_tier_to_ntpobs_norq|three_tier_to_oracle_norq)
    l3_prep
    case "$ARM" in three_tier_to_*) POLICY=timeout; L3=("${L3_TO[@]}") ;; *) POLICY=wait_complete; L3=("${L3_WC[@]}") ;; esac
    case "$ARM" in *_ntpobs*) NTP=observe ;; *) NTP=on ;; esac
    case "$ARM" in
      *_norq) RQ=(--hicache-storage-prefetch-retry-max-attempts 0) ;;
      *)      RQ=(--hicache-storage-prefetch-retry-poll-interval 8 --hicache-storage-prefetch-retry-max-attempts 8) ;;
    esac
    ARGS=("${COMMON[@]}" "${HOST[@]}" "${L3[@]}" "${RQ[@]}" --hicache-storage-next-turn-prefetch "$NTP"); ENVV=("${L3ENV[@]}") ;;
  three_tier_wc_dl|three_tier_wc_dl_poll0|three_tier_wc_oracle_v2|three_tier_wc_oracle_v2_nu|three_tier_wc_oracle_v2_nu_table|three_tier_wc_oracle_v2_nu_jit|three_tier_wc_oracle_v2_nu_owned|three_tier_wc_wb)
    l3_prep; POLICY=wait_complete
    case "$ARM" in
      # deadline order + prefetcher on: paced miss retries off, the prefetcher's refetch re-issues for queued turns
      three_tier_wc_oracle_v2*|three_tier_wc_dl_poll0) RQ=(--hicache-storage-prefetch-retry-poll-interval 0 --hicache-storage-prefetch-retry-max-attempts 8) ;;
      *)                        RQ=(--hicache-storage-prefetch-retry-poll-interval 8 --hicache-storage-prefetch-retry-max-attempts 8) ;;
    esac
    case "$ARM" in
      three_tier_wc_wb)           ARGS=("${COMMON[@]}" "${HOST_WB[@]}" "${L3_WC[@]}" "${RQ[@]}") ;;
      three_tier_wc_dl|three_tier_wc_dl_poll0) ARGS=("${COMMON[@]}" "${HOST[@]}" "${L3_WC[@]}" "${RQ[@]}" "${V2[@]}") ;;
      three_tier_wc_oracle_v2)    NTP=on
                                  ARGS=("${COMMON[@]}" "${HOST[@]}" "${L3_WC[@]}" "${RQ[@]}" "${V2[@]}" --hicache-storage-next-turn-prefetch on) ;;
      three_tier_wc_oracle_v2_nu_owned) NTP=on
                                  ARGS=("${COMMON_NU[@]}" "${HOST[@]}" "${L3_WC[@]}" "${RQ[@]}" "${V2[@]}" "${NU[@]}" --hicache-storage-next-turn-prefetch on --hicache-storage-next-turn-reply-key-source hint --hicache-storage-next-turn-read-timing just_in_time --hicache-storage-next-turn-arrival-gate on --hicache-storage-next-turn-arrival-hold on) ;;
      three_tier_wc_oracle_v2_nu_jit) NTP=on
                                  ARGS=("${COMMON_NU[@]}" "${HOST[@]}" "${L3_WC[@]}" "${RQ[@]}" "${V2[@]}" "${NU[@]}" --hicache-storage-next-turn-prefetch on --hicache-storage-next-turn-reply-key-source hint --hicache-storage-next-turn-read-timing just_in_time) ;;
      three_tier_wc_oracle_v2_nu_table) NTP=on
                                  ARGS=("${COMMON_NU[@]}" "${HOST[@]}" "${L3_WC[@]}" "${RQ[@]}" "${V2[@]}" "${NU[@]}" --hicache-storage-next-turn-prefetch on --hicache-storage-next-turn-reply-key-source hint) ;;
      three_tier_wc_oracle_v2_nu) NTP=on
                                  ARGS=("${COMMON_NU[@]}" "${HOST[@]}" "${L3_WC[@]}" "${RQ[@]}" "${V2[@]}" "${NU[@]}" --hicache-storage-next-turn-prefetch on) ;;
    esac
    ENVV=("${L3ENV[@]}") ;;
  *) echo "STOP: unknown ARM '$ARM' (hbm_lru | hbm_host | three_tier_to | three_tier_wc | three_tier_wc_norq |" \
          "three_tier_{wc,to}_ntpobs | three_tier_{wc,to}_oracle | three_tier_{wc,to}_ntpobs_norq | three_tier_{wc,to}_oracle_norq |" \
          "three_tier_wc_dl | three_tier_wc_oracle_v2 | three_tier_wc_oracle_v2_nu | three_tier_wc_wb | three_tier_wc_poll0 | three_tier_wc_dl_poll0 | three_tier_wc_oracle_v2_nu_table | three_tier_wc_oracle_v2_nu_jit | three_tier_wc_oracle_v2_nu_owned)"; exit 1 ;;
esac
# SERVER_EXTRA (optional): server flags appended after the arm's own, split on spaces, so a later flag overrides the arm's
# (argparse keeps the last). It lets a campaign's queue define variants of an arm without editing this file while it runs.
read -r -a EXTRA <<< "${SERVER_EXTRA:-}"
ARGS+=("${EXTRA[@]}")

echo "arm: $ARM  level: $LEVEL (L1=${L1:-natural} tokens, host=$HSIZE GB)  model: $MODEL  ctx: $CTX  run dir: $RUN  extra: ${SERVER_EXTRA:-none}"
# ENGINE_PYTHONPATH (optional): import sglang from a frozen copy of python/ instead of the working tree, so edits made
# while a campaign runs do not reach its later arms (campaign 12: agent_cache/frozen/engine_<commit>/python)
ENGINE=$(env ${ENGINE_PYTHONPATH:+PYTHONPATH=$ENGINE_PYTHONPATH} python3 -c 'import os, sglang; print(os.path.dirname(sglang.__file__))')
[ -n "${ENGINE_PYTHONPATH:-}" ] && ENVV+=("PYTHONPATH=$ENGINE_PYTHONPATH")
echo "engine: $ENGINE"
# an engine without the prefetcher (e.g. the frozen 2abe005bb2 copy) accepts the flag and ignores it
if [ "$NTP" != off ] && [ ! -f "$ENGINE/srt/mem_cache/next_turn_prefetch.py" ]; then
  echo "STOP: $ARM needs the next-turn prefetcher, which $ENGINE lacks (unset ENGINE_PYTHONPATH or freeze a newer copy)"
  rm -rf -- "$RUN"; exit 1
fi
case "$ARM" in three_tier_wc_dl|three_tier_wc_dl_poll0|three_tier_wc_oracle_v2*)
  if [ ! -f "$ENGINE/srt/mem_cache/storage_read_scheduler.py" ]; then
    echo "STOP: $ARM needs the storage read scheduler (ORACLE_V2_PLAN.md 4.2), which $ENGINE lacks (unset ENGINE_PYTHONPATH or freeze a newer copy)"
    rm -rf -- "$RUN"; exit 1
  fi ;;
esac
# setsid + nohup: the server survives the end of this docker exec session; SGLANG_LOG_MS=1 -> millisecond log timestamps
env SGLANG_LOG_MS=1 "${ENVV[@]}" setsid nohup python3 -m sglang.launch_server "${ARGS[@]}" > "$RUN/server.log" 2>&1 < /dev/null &
echo $! > "$RUN/server.pid"
printf 'arm=%s\nlevel=%s\nL1=%s\nhost_gb=%s\nmodel=%s\nctx=%s\nkv_dtype=%s\ntemplate=%s\nprefetch_policy=%s\nnext_turn_prefetch=%s\nl3_cleaner_pct=%s\nengine=%s\nstarted_utc=%s\nserver_extra=%s\n' \
  "$ARM" "$LEVEL" "${L1:-natural}" "$HSIZE" "$MODEL" "$CTX" "$KV_DTYPE" "$TEMPLATE" "$POLICY" "$NTP" "${L3_CLEANER_PCT:-default}" "$ENGINE" "$(date -u +%FT%TZ)" "${SERVER_EXTRA:-}" > "$RUN/run.txt"
echo "launched $ARM: pid $(cat "$RUN/server.pid")   (watch: tail -f $RUN/server.log)"

# wait up to 2400 s (JIT-cold boot ~633 s, warm 278-285 s, RUNBOOK 2.6): /health AND the 'fired up' log line
for i in $(seq 1 2400); do
  if curl -sf -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/health" \
     && grep -q 'fired up and ready to roll' "$RUN/server.log"; then
    echo "READY: $ARM after ${i}s"; break
  fi
  if ! alive "$(cat "$RUN/server.pid")"; then
    echo "STOP: $ARM died during startup; last lines:"; tail -20 "$RUN/server.log"; exit 1
  fi
  sleep 1
done

# startup facts (each value labelled; RUNBOOK 5.2 assert block has the full list)
grep -a 'server_args=' "$RUN/server.log" | head -1 > "$RUN/server_args.txt"
echo "template loaded:  $(grep -c 'Detected user specified Jinja chat template' "$RUN/server.log")   (want $([ -n "$TEMPLATE" ] && echo 1 || echo '0: stock template'))"
echo "device pool:      $(grep -aoE 'max_total_num_tokens=[0-9]+' "$RUN/server.log" | head -1)   (want ${L1:-the profiled pool; record it})"
echo "weight kernel:    $(grep -a -m1 'Load weight end' "$RUN/server.log" | grep -oE 'quant=[a-z0-9]+|mem usage=[0-9.]+ GB' | paste -sd' ')   marlin lines: $(grep -aci 'Weight-only FP8 .* Marlin' "$RUN/server.log") (want 0 on SM90)"
echo "profiled warning: $(grep -c 'larger than the profiled value' "$RUN/server.log")   (want 0)"
if [ "$ARM" != hbm_lru ]; then
  echo "host pool:        $(grep -aoE 'host pool: [0-9]+ tokens, [0-9.]+ GB' "$RUN/server.log" | head -1)   (want $HSIZE GB)"
fi
case "$ARM" in three_tier_*)
  echo "nixl backend:     $(grep -c 'Backend POSIX was instantiated' "$RUN/server.log")   (want 1)"
  echo "prefetch policy:  $(grep -ao "'hicache_storage_prefetch_policy': '[a-z_]*'" "$RUN/server.log" | head -1)   (want $POLICY)"
  echo "L3 cleaner dir:   $(grep -aoE "HiCacheL3Cleaner started: dirs=\[[^]]*\]" "$RUN/server.log" | head -1)   (want /mnt/ssd/hicache_l3)"
  echo "L3 cleaner marks: $(grep -aoE 'high=[0-9.]+% low=[0-9.]+%' "$RUN/server.log" | head -1)   (want ${L3_CLEANER_PCT:-80,70})"
  echo "re-query cap:     $(grep -aoE "'hicache_storage_prefetch_retry_max_attempts': [0-9]+" "$RUN/server.log" | head -1)   (want $(case "$ARM" in *_norq) echo 0 ;; *) echo 8 ;; esac))"
  echo "next-turn mode:   $(grep -aoE "'hicache_storage_next_turn_prefetch': '[a-z]+'" "$RUN/server.log" | head -1), prefetcher banner $(grep -ac 'HiCache next-turn prefetch: mode=' "$RUN/server.log")   (want $NTP, banner $([ "$NTP" = off ] && echo 0 || echo 1))"
  echo "retry interval:   $(grep -aoE "'hicache_storage_prefetch_retry_poll_interval': [0-9]+" "$RUN/server.log" | head -1)   (want $(case "$ARM" in *_poll0|three_tier_wc_oracle_v2*) echo 0 ;; *) echo 8 ;; esac))"
  case "$ARM" in three_tier_wc_dl|three_tier_wc_dl_poll0|three_tier_wc_oracle_v2*|three_tier_wc_wb)
    echo "read order:       $(grep -aoE "'hicache_storage_read_order': '[a-z]+'" "$RUN/server.log" | head -1), $(grep -aoE "'hicache_storage_prefetch_pin_fraction': [0-9.]+" "$RUN/server.log" | head -1), srs banner $(grep -ac 'HiCache storage reads: order=deadline' "$RUN/server.log") $(grep -aoE 'retry_poll_interval=[0-9]+' "$RUN/server.log" | head -1)   (want $(case "$ARM" in three_tier_wc_wb) echo "fifo, pin 0.0, banner 0" ;; three_tier_wc_dl) echo "deadline, pin 0.3, banner 1 retry_poll_interval=8" ;; *) echo "deadline, pin 0.3, banner 1 retry_poll_interval=0" ;; esac))"
    echo "write policy:     $(grep -aoE "'hicache_write_policy': '[a-z_]+'" "$RUN/server.log" | head -1)   (want $(case "$ARM" in three_tier_wc_wb) echo write_back ;; *) echo write_through ;; esac))"
    echo "eviction policy:  $(grep -aoE "'radix_eviction_policy': '[a-z_]+'" "$RUN/server.log" | head -1)   (want $(case "$ARM" in *_nu|*_nu_table|*_nu_jit|*_nu_owned) echo next_use ;; *) echo lru ;; esac))" ;;
  esac ;;
esac
