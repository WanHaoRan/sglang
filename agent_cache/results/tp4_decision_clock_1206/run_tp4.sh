#!/usr/bin/env bash
# One verification run of our arm (three_tier_wc_oracle_v2_nu_owned + evaluations/systems/unified.env + campaign 46's
# unified_load flags) at tensor parallel TP with SGLang's rank consensus checker on, under the replay client with
# hints, then a verdict. README.md in this folder lists the runs and what each showed.
#
#   host: bash /home/wanhr/sglang/agent_cache/results/tp4_decision_clock_1206/run_tp4.sh <name> <model> <engine> [negative]
#     <name>    run folder under runs/
#     <model>   e.g. meta-llama/Llama-3.3-70B-Instruct (the weights must be in the HF cache: the container is offline)
#     <engine>  the engine's python/ folder as the container sees it, e.g. /sgl-workspace/sglang/python
#     negative  load negative_control/sitecustomize.py first: every rank decides on its own clock again
#   env: TP (4), L1 GPU pool tokens (60000), HOST_GB per rank (4), RATE sessions/s (0.2), CAP most sessions at once
#        (24), DURATION client seconds (1200), TREES (0 = all), TRACE (data/eval/freeinference_swebench...),
#        GPUS (0,1,2,3: the GPUs the server sees), PROBE (1: load measure_ticks/sitecustomize.py, the tick timer)
#   Touches: /mnt/ssd/hicache_l3 (wiped first), port 30000, GPUs 0 to TP-1; writes runs/<name>/ (server run dir with
#   server.log, the client's programs_* folder, verdict.txt).
set -uo pipefail
AC=/home/wanhr/sglang/agent_cache
CAC=/sgl-workspace/sglang/agent_cache
HERE=$AC/results/tp4_decision_clock_1206
CHERE=$CAC/results/tp4_decision_clock_1206
BOX=sglang_hicache
[ $# -ge 3 ] || { echo "usage: run_tp4.sh <name> <model> <engine> [negative]"; exit 1; }
NAME=$1; MODEL=$2; ENGINE=$3; CONTROL=${4:-}
TP=${TP:-4}; L1=${L1:-60000}; HOST_GB=${HOST_GB:-4}; RATE=${RATE:-0.2}; CAP=${CAP:-24}; DURATION=${DURATION:-1200}
TREES=${TREES:-0}; GPUS=${GPUS:-0,1,2,3}; PROBE=${PROBE:-0}
TRACE=${TRACE:-$CAC/data/eval/freeinference_swebench.programs.jsonl.gz}
RUN=$HERE/runs/$NAME
[ -e "$RUN" ] && { echo "STOP: $RUN exists"; exit 1; }
if (exec 3<>/dev/tcp/127.0.0.1/30000) 2>/dev/null; then echo "STOP: port 30000 is busy"; exit 1; fi
pgrep -f "[r]un_baselines.sh|[c]heck_model.sh" > /dev/null && { echo "STOP: a launcher is running"; exit 1; }

OURS_FLAGS=$(awk '$1 == "unified_load" { for (i = 6; i <= NF; i++) printf "%s ", $i }' "$AC/results/campaign46/queue.txt" \
  | sed -E "s/--max-total-tokens [0-9]+/--max-total-tokens $L1/")
SW=(); while IFS= read -r kv; do case "$kv" in ''|'#'*) ;; *) SW+=(-e "$kv") ;; esac; done < "$AC/evaluations/systems/unified.env"
EP=$ENGINE; [ "$CONTROL" = negative ] && EP="$CHERE/negative_control:$ENGINE"
[ "$PROBE" = 1 ] && [ "$CONTROL" != negative ] && EP="$CHERE/measure_ticks:$ENGINE"

sudo docker exec "$BOX" bash -c 'find /mnt/ssd/hicache_l3 -mindepth 1 -delete'
sudo docker exec -e HOST_GB="$HOST_GB" -e L1_TOKENS="$L1" -e MODEL="$MODEL" -e CTX=65536 -e KV_DTYPE=auto -e TEMPLATE= \
  -e L3_CLEANER_PCT=90,80 -e SGLANG_TIMEOUT_KEEP_ALIVE=3600 "${SW[@]}" -e SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1 \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  -e RUN_PATH="tp4_decision_clock_1206/runs/$NAME" -e ENGINE_PYTHONPATH="$EP" \
  -e SERVER_EXTRA="$OURS_FLAGS --tp-size $TP --attention-backend flashinfer" \
  "$BOX" bash "$CAC/scripts/start_server.sh" three_tier_wc_oracle_v2_nu_owned NAT160 | tail -25
BOOT=${PIPESTATUS[0]}
if [ "$BOOT" != 0 ]; then
  sudo docker exec "$BOX" bash "$CAC/scripts/stop_server.sh" > /dev/null 2>&1
  sudo chown -R "$(id -u):$(id -g)" "$RUN"
  echo "STOP: the server did not boot (start_server.sh rc=$BOOT); $RUN/server.log"; exit 1
fi
CF=(--gap-scale 1 --gap-cap 1200 --hint-no-call); [ "$TREES" != 0 ] && CF+=(--trees "$TREES")
timeout $((DURATION + 900)) sudo docker exec -e TRACE="$TRACE" -e RECIPE=none -e RATE="$RATE" -e MAX_ACTIVE="$CAP" \
  -e DURATION="$DURATION" -e HINTS=dist -e MAX_CONTEXT=65536 -e SEED=0 -e TAG="$NAME" \
  "$BOX" bash "$CAC/scripts/start_programs.sh" "${CF[@]}" 2>&1 | tail -30
echo "client rc=${PIPESTATUS[0]}"
PID=$(cat "$RUN/server.pid" 2>/dev/null)
ALIVE=$(sudo docker exec "$BOX" bash -c "s=\$(ps -o stat= -p $PID 2>/dev/null | tr -d ' '); [ -n \"\$s\" ] && [ \"\${s#Z}\" = \"\$s\" ] && echo yes || echo no")
sudo docker exec "$BOX" bash "$CAC/scripts/stop_server.sh" > /dev/null 2>&1
# the container writes the run folder as root
sudo chown -R "$(id -u):$(id -g)" "$RUN"
bash "$HERE/verdict.sh" "$RUN" "$TP" "$ALIVE" | tee "$RUN/verdict.txt"
