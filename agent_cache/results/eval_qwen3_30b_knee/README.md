# The 30B's knee on FreeInference SWE-bench: pilot

The author asked on 2026-12-05 (about 19:45 UTC, 2:45 PM ET) for the rate sweep of `evaluations/rate/` (0.025 to
0.125 sessions a second, five methods) on Qwen3-30B-A3B-Instruct-2507 as campaign 30 ran it, once the 14B sweep ends,
with the cap derived again: the 14B's cap of 48 is 1.85 times its knee of about 26 sessions
(`evaluations/headline/14B_FreeInference/KNEE.md`), so the 30B's cap is 1.85 times the 30B's knee on the same column.
The author's rule for where results go: test runs under `results/` (this folder), the sweep under `evaluations/rate/`.

No run has measured the 30B on this column: every 30B campaign replayed FreeInference's 16-week mix at 64K, whose
knee (about 69 sessions) comes mostly from its long think times (KNEE.md §5).

## 1. The runs

**Status:** written 2026-12-05 19:55 UTC; launched by the waiter at 22:33:55 UTC (§2), cap 24 first
**Goal:** the window rows KNEE.md §2 has for the 14B, for `unified` on the 30B, at caps that bracket its knee.
**Runs on:** the H200, one run at a time (`baselines/common/run_baselines.sh`, container `sglang_hicache`)
**Touches:** this folder; `/mnt/ssd` (wiped before each run)
**Takes:** four runs of about 43 min (estimate: 40 min wall cap plus boot), about 2.9 GPU-hours

The 14B cap sweep's setting (`evaluations/headline/14B_FreeInference/README.md`) with three changes:
- the model: `evaluations/models/qwen3_30b_a3b.env` (GPU pool 668,096 tokens, native context 262,144; campaign 30's
  values); the trace and its 128K limit (`MAX_CONTEXT=131072`) are the 14B's;
- `unified` alone: KNEE.md derives the knee from `unified`'s runs only;
- a 40 min wall cap (`DURATION=2400`) instead of 3 h. `closed_loop.py`'s window starts 4 min after the slots fill and
  ends at most 10 min before the wall cap, so it spans about minutes 6 to 30, as the 14B's cap-48 window (360-1860 s)
  did.

Kept: sessions arriving at 0.65 a second, K = 3N sessions, seed 0, a 160 GB host tier, recorded gaps x1 capped at
1,200 s, campaign 46's `unified` line (engine `frozen/engine_main1f68_20261201`, switches
`evaluations/systems/unified.env`). Caps 24, 32, 48 and 64: 24 and 48 as the 14B's, 32 between them (KNEE.md §3: a cap
between 24 and 48 would locate the knee), 64 in case the 30B's knee is higher.

The points were written by `evaluations/scripts/make_cell.py` (its `--study` names a folder under `evaluations/`, so
`../results/...`, then `RUNS` cleaned of `evaluations/../`):

```bash
# host: the four points (CPU only, seconds)
cd /home/wanhr/sglang/agent_cache
for n in 24 32 48 64; do
  python3 -B evaluations/scripts/make_cell.py --model qwen3_30b_a3b --column swe-bench --cap $n --seed 0 \
    --study ../results/eval_qwen3_30b_knee --systems unified --wall-s 2400 || break
done
sed -i 's#evaluations/\.\./results/#results/#g' results/eval_qwen3_30b_knee/30B_FreeInference/points/n*_s0/settings.env
```
-> four lines `... 1 methods (unified), K = <3N>, wall cap 2400 s`. Each `settings.env` reads
`MODEL_PROFILE=evaluations/models/qwen3_30b_a3b.env`, `RATE=0.65`, `CAP=<N>`, `DURATION=2400`, `MAX_CONTEXT=131072`,
`SEED=0`, `RUNS=results/eval_qwen3_30b_knee/30B_FreeInference`; each queue line is the 14B's `unified` line with
`--trees <3N>` and `--max-total-tokens 668096`.

| Cap | K | Status |
|---|---|---|
| 24 | 72 | done 23:18 UTC, 4,219 requests, 0 errors, `trace_fidelity.py` PASS (72 of 72 started, 70 full, 2 cut by the wall cap; 2 dropped over the 128K limit as on the 14B); server ready 22:38:24 UTC (weights 57.0 GB, pool 668,096 tokens). All 24 slots in use from about minute 1 to 13 only: the 72 sessions were all started by then, and in service fell to 13 in minutes 15-20 and 2 to 6 after. Window 300-780 s (`closed_loop.py`): 3.69 requests a second, TTFT 0.09 s, decode 4.12 s, think 2.17 s, cycle 6.38 s (Little's law's TTFT 0.22 s), 23.4 ms an output token, prompt 26,460 tokens at k 39.8. The 14B's cap 24 (KNEE.md §2): 2.59 a second, TTFT 0.38 s, cycle 9.09 s, 35.7 ms a token, window 300-1080 s. Far below the knee |
| 32 | 96 | launched 23:18 UTC |
| 48 | 144 | queued |
| 64 | 192 | queued |

**Expected result:** every run 0 errors and `trace_fidelity.py` PASS; `unified`'s window throughput rises with the
cap up to its knee, then levels, as the 14B's did from cap 24 to 48 (2.59 to 2.85 requests a second). Estimate: a knee
of 30 to 40 sessions. The 30B prefills a token in about half the 14B's time (32 against about 70 us, `EVAL_PLAN.md`
§3.3), while decode at these contexts reads weights and KV at similar cost on both (61 GB of weights against 29.5 GB,
98,304 against 163,840 bytes of KV a token). That would put the cap near 55 to 75.
**If it differs:** the throughput still rises at cap 64: add caps 96 and 128 (a point each, same block) before deriving.
**Expected lessons:** whether the 30B's knee on SWE-bench sits near the 14B's, as the plan's interactive-request
count (about 23 against 20, §3.3) suggests, or moves with the cheaper prefill.

## 2. The chain

**Status:** waiter started 2026-12-05 19:56 UTC (pid 813937); the 14B runner ended with `ALL DONE` at 22:33:48 UTC and the
waiter launched the pilot at 22:33:55 UTC (pid 813937 is now the runner, in `results/.run_baselines.pid`)
**Goal:** start the pilot as soon as the 14B sweep's runner (pid 776601) ends, and only if it ended with `ALL DONE`.
**Runs on:** host, detached
**Touches:** `runner.log` in this folder
**Takes:** until about 22:35 UTC (the 14B sweep), then the four runs, about 01:25 UTC (estimate)

```bash
# host: the waiter as run
R=/home/wanhr/sglang/agent_cache; setsid nohup bash -c 'R=/home/wanhr/sglang/agent_cache
P=$R/results/eval_qwen3_30b_knee/30B_FreeInference/points
while kill -0 776601 2>/dev/null; do sleep 15; done
if tail -n 1 $R/evaluations/rate/r100/14B_FreeInference/points/n48_s0/launcher.log | grep -q "^ALL DONE 2026-12-0[56]"; then
  echo "30B knee pilot chain: pid 776601 ended with ALL DONE; launching the pilot at $(date -u +%FT%TZ)"
  exec bash $R/baselines/common/run_baselines.sh $P/n24_s0 $P/n32_s0 $P/n48_s0 $P/n64_s0
fi
echo "30B knee pilot chain: pid 776601 ended without ALL DONE at $(date -u +%FT%TZ); pilot not launched"' >> $R/results/eval_qwen3_30b_knee/runner.log 2>&1 < /dev/null &
```
-> prints nothing; `runner.log` gets the `30B knee pilot chain:` line, then the runner's lines.

After a preemption: delete the interrupted cap's run folder (`30B_FreeInference/unified/n<N>_s0`), its driver log and
its `launcher.log` lines, note it here, then relaunch the runner on the points not yet done:

```bash
# host: relaunch the pilot (finished points are skipped: their manifest lists unified)
P=/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/points
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh $P/n24_s0 $P/n32_s0 $P/n48_s0 \
  $P/n64_s0 >> /home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/runner.log 2>&1 < /dev/null &
```

## 3. The knee and the cap

**Status:** not started (after §1)
**Goal:** the 30B's knee by KNEE.md §1 and §3, and the sweep's cap.
**Runs on:** host, CPU only
**Touches:** `30B_FreeInference/closed_loop_s0.csv`, `30B_FreeInference/trace_fidelity_s0.csv`
**Takes:** minutes

```bash
# host: the window rows (KNEE.md §2's table) and the trace check
cd /home/wanhr/sglang/agent_cache
nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py results/eval_qwen3_30b_knee/30B_FreeInference --seed 0 --settle 240 --csv
nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py results/eval_qwen3_30b_knee/30B_FreeInference --seed 0 --csv
```
-> one row a cap (X, TTFT, decode, think, cycle, Little's law's TTFT) and `PASS` on every fidelity row.

The derivation, as KNEE.md §3: the ceiling X_max is `unified`'s highest window throughput among the caps where it
stopped rising; the cycle is TTFT + decode + think at the largest cap below the knee (sub-second TTFT, throughput
still rising); the knee is N* = X_max x cycle. Cross-check: the plan's 1 s rule, the smallest cap whose 5-minute mean
TTFT passes 1 s. The sweep's cap is 1.85 x N* (the 14B's 48 / 26), rounded to the nearest session.

Every system serves at most 64 requests at once (`--max-running-requests 64` in `scripts/start_server.sh`, `--max-num-seqs
64` in the vLLM-based baselines' `start_server.sh`; frozen), on the 30B as on the 14B. A cap above 64 therefore adds
requests waiting in the server's queue, not requests running, as the 14B's caps 96 and 128 did.

**Expected lessons:** none beyond §1's.
