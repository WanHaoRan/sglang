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
| 32 | 96 | done 00:02 UTC (2026-12-06), 5,551 requests, 0 errors, `trace_fidelity.py` PASS (96 of 96 started, 94 full, 2 cut by the wall cap). All 32 slots in use from about minute 1 to 15. Window 300-900 s: 3.87 requests a second (4.8% above cap 24), TTFT 0.67 s, decode 4.80 s, think 2.58 s, cycle 8.06 s (Little's law's TTFT 0.89 s), 26.9 ms an output token, prompt 26,728 tokens at k 42.1. Throughput still rising, TTFT still under 1 s |
| 48 | 144 | done 00:46 UTC, 7,913 requests, 0 errors, `trace_fidelity.py` PASS (144 of 144 started, 141 full, 3 cut by the wall cap); 0 of 16 SSD read dispatches refused host room. All 48 slots in use from about minute 2 to 20. Window 360-1140 s: 4.14 requests a second (7.1% above cap 32), TTFT 3.61 s, decode 5.06 s, think 2.82 s, cycle 11.49 s (Little's law's TTFT 3.71 s), 27.3 ms an output token, prompt 24,962 tokens at k 40.1. Five-minute rates 3.95, 3.49, 5.51 and 3.42 in minutes 5-25, moving with the mean prompt (21.6 to 31.0 thousand tokens). Past the 1 s rule: every five-minute TTFT from minute 5 is 1.8 to 5.1 s (cap 32's: 0.53 and 0.82) |
| 64 | 192 | done 01:31 UTC, 10,272 requests, 0 errors, `trace_fidelity.py` PASS (192 of 192 started, 162 full, 30 cut by the wall cap); 0 of 180 SSD read dispatches refused host room. All 64 slots in use from about minute 2 to the window's end. Window 360-1740 s: 4.37 requests a second (5.5% above cap 48), TTFT 6.74 s, decode 5.14 s, think 2.78 s, cycle 14.67 s (Little's law's TTFT 6.72 s), 27.6 ms an output token, prompt 24,345 tokens at k 39.7. At most 50 requests running in the server at once (its limit is 64: the GPU pool binds first) and up to 45 waiting there. Throughput still rising, so caps 96 and 128 were added (below) |
| 96 | 288 | done 02:17 UTC, 11,636 requests, 0 errors, `trace_fidelity.py` PASS (271 of 288 started, 175 full, 96 cut by the wall cap, 17 never started); 0 of 1,826 SSD read dispatches refused host room. Window 420-1800 s: 4.48 requests a second (2.6% above cap 64), TTFT 13.74 s, decode 5.28 s, think 2.46 s, cycle 21.48 s (Little's law's TTFT 13.68 s), 27.9 ms an output token, prompt 23,623 tokens at k 38.3. Up to 62 requests running in the server and 77 waiting there. Five-minute rates 4.09 to 4.53 in minutes 10-30, then 3.61 and 3.40 in minutes 30-40 at the same prompt size |
| 128 | 384 | done 03:02 UTC, 12,041 requests, 0 errors, `trace_fidelity.py` PASS (299 of 384 started, 172 full, 127 cut by the wall cap, 85 never started); 0 of 2,237 SSD read dispatches refused host room. Window 480-1800 s: 4.48 requests a second (equal to cap 96's), TTFT 21.19 s, decode 5.51 s, think 2.15 s, cycle 28.84 s (Little's law's TTFT 20.90 s), prompt 22,511 tokens at k 35.7. Up to 60 requests running in the server and 109 waiting |

**Expected result:** every run 0 errors and `trace_fidelity.py` PASS; `unified`'s window throughput rises with the
cap up to its knee, then levels, as the 14B's did from cap 24 to 48 (2.59 to 2.85 requests a second). Estimate: a knee
of 30 to 40 sessions. The 30B prefills a token in about half the 14B's time (32 against about 70 us, `EVAL_PLAN.md`
§3.3), while decode at these contexts reads weights and KV at similar cost on both (61 GB of weights against 29.5 GB,
98,304 against 163,840 bytes of KV a token). That would put the cap near 55 to 75.
**If it differs:** the throughput still rises at cap 64: add caps 96 and 128 (a point each, same block) before deriving.
Applied 2026-12-06 01:33 UTC: `unified`'s window throughput rose 4.8%, 7.1% and 5.5% from cap to cap up to 64
(3.69, 3.87, 4.14, 4.37 requests a second), so the ceiling is not known yet. Points `n96_s0` and `n128_s0` were
written by the same block (`for n in 96 128`), checked by diff against `n64_s0` (only `CAP`, `POINT` and
`--trees` differ), and launched as one runner at 01:33 UTC (pid 865267; about 1.5 h, done about 03:05 UTC).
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
  $P/n64_s0 $P/n96_s0 $P/n128_s0 >> /home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/runner.log 2>&1 < /dev/null &
```

## 3. The knee and the cap

**Status:** done 2026-12-06 03:03 UTC (10:03 PM ET): knee 36 sessions, derived cap 67; the author set the cap to 64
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

**Result** (`30B_FreeInference/closed_loop_s0.csv`, measured 2026-12-06; every run PASS in `trace_fidelity_s0.csv`):

| Cap | Window s | Requests/s | TTFT s | Decode s | Think s | Cycle s |
|---|---|---|---|---|---|---|
| 24 | 300-780 | 3.689 | 0.09 | 4.12 | 2.17 | 6.38 |
| 32 | 300-900 | 3.867 | 0.67 | 4.80 | 2.58 | 8.06 |
| 48 | 360-1140 | 4.142 | 3.61 | 5.06 | 2.82 | 11.49 |
| 64 | 360-1740 | 4.368 | 6.74 | 5.14 | 2.78 | 14.67 |
| 96 | 420-1800 | 4.482 | 13.74 | 5.28 | 2.46 | 21.48 |
| 128 | 480-1800 | 4.482 | 21.19 | 5.51 | 2.15 | 28.84 |

- **Ceiling:** X_max = 4.482 requests a second (measured): caps 96 and 128 tie, after rises of 4.8%, 7.1%, 5.5% and
  2.6% from cap to cap.
- **Below the knee:** cap 32, the largest cap with sub-second TTFT and throughput still rising: cycle 8.06 s.
- **Knee:** N* = 4.482 x 8.06 = 36.1 sessions (derived). The 1 s rule agrees: cap 32's five-minute TTFTs in
  minutes 5-15 are 0.82 and 0.53 s, cap 48's 3.82 and 5.09 s, so the knee lies between 32 and 48.
- **Cap:** 67 = 36.1 x 1.855, the 14B's ratio 48 / (2.847 x 9.09) (derived; 1.85 x N* = 66.8 and 48/26 x N* = 66.7
  also round to 67).
- **The cap used: 64**, the author's choice (about 03:28 UTC): 1.77 x N*, the servers' 64-request limit, and the
  pilot's cap 64 (window: 4.37 requests a second, TTFT 6.74 s, cycle 14.67 s).
- Against the 14B (KNEE.md): a ceiling 1.57 times higher (4.48 against 2.85 requests a second) and a cycle below
  the knee 0.89 times as long (8.06 against 9.09 s), so a knee 1.40 times larger (36 against 26).
- The server ran at most 50 to 62 requests at once at caps 64 to 128: the GPU pool binds before its 64-request
  limit, so at cap 67 the few requests it cannot run wait in its queue.

**Expected lessons:** the 30B saturates at a higher ceiling but a knee not far above the 14B's (36 against 26
sessions): it answers more requests a second, and a session cycles faster below the knee.
