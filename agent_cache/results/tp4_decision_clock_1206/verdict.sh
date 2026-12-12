#!/usr/bin/env bash
# The verdict of one run_tp4.sh run: boot facts, divergence, the client's end, the design parts it exercised, and every
# event kind of every rank compared with rank 0's (compare_ranks.py, whose full table goes to compare_ranks.txt).
#   host: bash /home/wanhr/sglang/agent_cache/results/tp4_decision_clock_1206/verdict.sh <run dir> <tp> [alive]
set -uo pipefail
RUN=$1; TP=$2; ALIVE=${3:-unknown}
LOG=$RUN/server.log
echo "run: $RUN"
echo "tp_size: $(grep -aoE "'tp_size': [0-9]+" "$LOG" | head -1); attention: $(grep -aoE "'attention_backend': '[a-z0-9_]+'" "$LOG" | head -1); pools: $(grep -aoE 'max_total_num_tokens=[0-9]+' "$LOG" | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
echo "decision clock agreed: $(grep -ac "HiCache decision clock: agreed=1 tp=$TP" "$LOG") lines (want $TP, one a rank)"
echo "consensus checker on: $(grep -ac 'Rank consensus checker is enabled' "$LOG") lines (want $TP)"
echo "negative control loaded: $(grep -ac 'negative control: rank-local decision clock' "$LOG") processes"
echo "rank divergence: $(grep -ac 'Found rank divergence' "$LOG") lines"
echo "server alive at the end: $ALIVE"
echo "tracebacks: $(grep -ac 'Traceback' "$LOG")"
echo "client: $(grep -ah '^summary:' "$RUN"/programs_*/client.log 2>/dev/null | grep -oE '"(elapsed_s|profile|errors|plays)": [0-9.]+' | tr '\n' ' ')"
# the design parts exercised (rank 0's lines)
for e in ntp_plan ntp_arrive ntp_stage ntp_refetch ntp_admit ntp_end srs_park srs_dispatch srs_pin srs_unpin \
         load_hold load_back_init evict_device evict_host pass_over prefetch_start; do
  printf '%s=%s ' "$e" "$(grep -a ' TP0\]' "$LOG" | grep -ac "HICACHE_EVT $e ")"
done; echo
python3 -B "$(dirname "$0")/compare_ranks.py" "$LOG" "$TP" > "$RUN/compare_ranks.txt"
echo "event kinds identical on every rank: $(grep -c ' identical$' "$RUN/compare_ranks.txt")"
grep -vE ' identical$' "$RUN/compare_ranks.txt"
