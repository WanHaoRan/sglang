# Arrival-rate sweep at a cap of 48 (EVAL_PLAN.md §4.15)

Qwen3-14B, FreeInference SWE-bench at its 128K limit, seed 0, at most 48 sessions in service, a 1 h wall cap
(`DURATION=3600`). Each rate's point, `r<rate>/14B_FreeInference/points/n48_s0`, holds every setting of the pilot cell's
cap-48 point (`evaluations/headline/14B_FreeInference/points/n48_s0`) except the rate, the wall cap, K and the folder
(checked by diff at each launch). K is the count of the client's seeded arrival times before 3,600 s, so arrivals
never stop early: 99, 186, 276 and 461 at 0.025, 0.050, 0.075 and 0.125 (recounted 2026-12-04 and 2026-12-05 with
`replay_programs.py`'s rule, `run_arrivals`; the plan's values).

GPU unit: `GPU-dfe98332-eaaa-89ef-7c02-f98ece56f758` (2026-12-04, before the first launch). Every run of the sweep
should run on it; the pilot cell's runs ran on this box without a host restart since 2026-12-02.

Refused SSD reads: each "N of M SSD read dispatches refused host room" below is the pair of `srs_dispatch` and
`srs_dispatch launched=0` counts that `python3 -B scripts/srs_summary.py --run <unified run dir>` prints for the whole
run (`evaluations/README.md` §2.6). Its `--window` counts seconds from the server log's first `HICACHE_EVT` line, not
from the client's start, so its 10-minute counts can differ by a few dispatches from those given here.

## Pilot of 2026-12-04: `unified` and `continuum_lmcache` at 0.125 and 0.025

The author asked for this subset first ("see how things go"). The points were written with `make_cell.py --systems
... --order fixed`: at 0.125 `unified` runs first, since it answers the plan's main open question (does `unified` keep
its cap-48 ceiling with all slots in use for about 50 minutes, §4.15.2); at 0.025 `continuum_lmcache` runs first.

```bash
# host: the launch (four runs, about 4 h 20 min; GPU busy)
R=/home/wanhr/sglang/agent_cache/evaluations/rate
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r125/14B_FreeInference/points/n48_s0 $R/r025/14B_FreeInference/points/n48_s0 >> $R/runner.log 2>&1 < /dev/null &
```

To add the other three methods to a point, wait until the pilot's runner has exited (`ALL DONE` in r025's
`launcher.log`, and `pgrep -af '[r]un_baselines.sh'` prints nothing): a running launcher re-reads every `queue.txt`
after each run (`baselines/common/run_baselines.sh:35, 236-247`), so lines appended earlier would run inside the
pilot. Then make their method folders on the host, append their lines (from `make_cell.py` with `--systems` naming
them, written to a scratch study) to that point's `queue.txt`, and launch the point again; the launcher skips the
methods in `manifest.txt` and runs the rest.

| Rate | Method | Status |
|---|---|---|
| 0.125 | `unified` | done 20:12 UTC, 10,175 requests, 0 errors; all 48 slots in use from 540 s; window 900-3000 s: 2.68 requests a second (model 2.71; pilot cap 48, 2.85), mean TTFT 8.11 s (p50 4.50, p99 37.3); 5 of 1,575 SSD read dispatches refused (0.3%, all in minutes 10-20); 205 sessions started (`trace_fidelity.py`), 256 waiting at the wall cap |
| 0.125 | `continuum_lmcache` | done 21:16 UTC, 7,093 requests, 0 errors; all 48 slots in use from 540 s; window 900-3000 s: 1.68 requests a second (model 1.64, 1.65 with the pin-expiry fix; pilot cap 48, 1.61), mean TTFT 13.28 s (p50 1.45, p99 242.0); first requests in the window: median 230 s; 159 sessions started, 302 waiting at the wall cap |
| 0.025 | `continuum_lmcache` | done 22:20 UTC, 5,103 requests, 0 errors; at most 19 sessions in service (mean 10.6), so the slots never filled; window 900-3000 s: 1.52 requests a second (model 1.52), mean TTFT 0.111 s (model 0.09), p50 0.086 (0.07), p99 0.45 (0.44); first requests in the window: median 0.125 s; all 99 sessions started, 84 finished in the hour, 0 waiting at the wall cap; 1 request retried by the client and finished once by the server, as in every Continuum run of the pilot cell (1-3 a run) |
| 0.025 | `unified` | done 23:23 UTC, 5,145 requests, 0 errors; at most 18 sessions in service (mean 9.6), so the slots never filled; window 900-3000 s: 1.52 requests a second (model 1.52), mean TTFT 0.097 s (model 0.09), p50 0.070 (0.06), p99 0.43 (0.41); first requests in the window: median 0.108 s; all 99 sessions started, 84 finished in the hour, 0 waiting at the wall cap |

### Result of the pilot

The runner printed `ALL DONE` at 23:22:54 UTC and exited. All four runs had 0 errors and pass `trace_fidelity.py`
(r025: both started all 99 sessions; r125: 205 and 159 of 461). Window 900-3000 s unless stated.

- 0.025: neither method fills the slots, so both answer the requests the arrivals bring (1.52 a second) and TTFT ties:
  mean 0.097 s for `unified` and 0.111 s for Continuum, p99 0.43 and 0.45 s. The model's values (1.52 a second, 0.09
  s; p99 0.41 and 0.44 s) hold for both. Sessions finish sooner with `unified` (median 235-242 s from arrival vs
  272-279 s, `session_summary.py`; ranges since its median fix of 2026-12-05, the 15 unfinished sessions bounding
  each median), which matches its faster decoding (18.5 vs 22.4 ms an output token, `closed_loop.py`); this run
  does not separate the engine's share of that from the cache's.
- 0.125: both keep all 48 slots in use from 540 s, so this point is the cap-48 closed loop (requests a second within 6%
  of the pilot cell's cap-48 point). `unified` answers 1.59 times Continuum's requests and finishes 157 sessions to
  111. Continuum's median TTFT is lower (1.45 vs 4.50 s), but a new session's first request waits a median 230 s
  (5.4 s with `unified`) and its p99 is 242 s (37 s).
- The model (`evaluations/profiles/rate_sweep_estimate_14B_FreeInference.txt`) is within 3% on requests a second at
  both rates. At 0.125 its `unified` mean is 7.75 s (measured 8.11) but its p99 is about half the measured one (19.9
  vs 37.3 s), as in its cap-48 check (18.8 vs 34.7); its Continuum mean and p99 (16.2 and 377 s; 14.6 and 276 s with
  the pin-expiry fix) are above the measured 13.3 and 242 s.

Figures (drawn 2026-12-04 with the pilot cell's scripts, in the sglang_hicache container): in
`r<rate>/14B_FreeInference/figures/`, `n48_s0_ttft_over_time.png` (`.pdf`, `.csv`), `n48_s0_timeline_<method>.png`
and `n48_s0_compare.png` (`.csv`). For these points `plot_ttft_over_time.py` now shades "last sessions start" only
when the last session to start waited for a slot (at 0.025 none waited, and the old footnote said the slots stayed
full), and its shorter title says "48 session slots" rather than "48 sessions at once". The shading of every headline
point is unchanged (checked 2026-12-04).

## The rest of the sweep, launched 2026-12-05 00:35 UTC

The author asked on 2026-12-05 to finish the sweep for all five methods. One runner does it: §4.15.2's two points
(0.050, then 0.075, five methods each), then the three methods the pilot left at 0.125 and at 0.025 (16 runs, about
17 h at 1 h 4 min a run; `ALL DONE` expected near 17:40 UTC). The plan's stop between its stages is not used: a run
that misses §4.15.2's table is a result to report, and the runner stops only on an error.

What was written and checked before the launch (host, CPU only):
- `r050` and `r075` by §4.15.1's block (`make_cell.py ... --study rate/r<tag> --sessions K --wall-s 3600`, then
  `RATE` set). Their method orders are `make_cell.py`'s seeded ones, as §4.15.2 lists them.
- At 0.125 and 0.025, the three remaining methods' lines appended to `queue.txt` in each point's seeded order (0.125:
  `vllm_lmcache`, `tokencake`, `sglang_hicache`; 0.025: `vllm_lmcache`, `sglang_hicache`, `tokencake`), from
  `make_cell.method_lines` with that point's K. The same call reproduces the pilot's two lines of each point byte for
  byte. Their method folders were made on the host, as `make_cell.py` makes them.
- §4.15.1's check block: each point `RATE` = its tag, `CAP=48`, `DURATION=3600`, `SEED=0`, one `--trees` value
  (99, 186, 276, 461) and 5 methods. Against the pilot cell's cap-48 point, `settings.env` differs only in `RATE`,
  `DURATION` and `RUNS`, and every queue line only in `--trees`.
- The pilot points' `inputs.sha256` still verify, and the two new points' files, written at this launch, equal
  `r025`'s: all 20 runs use the same trace and scripts. GPU unit unchanged (`GPU-dfe98332-...`), no other runner.

```bash
# host: the launch (16 runs; GPU busy until about 17:40 UTC 2026-12-05). After a preemption: delete the interrupted
# method's run folder, its driver log and its launcher.log lines, note it below, and run the same command again.
R=/home/wanhr/sglang/agent_cache/evaluations/rate
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r050/14B_FreeInference/points/n48_s0 $R/r075/14B_FreeInference/points/n48_s0 \
  $R/r125/14B_FreeInference/points/n48_s0 $R/r025/14B_FreeInference/points/n48_s0 >> $R/runner.log 2>&1 < /dev/null &
```

| # | Rate | Method | Status |
|---|---|---|---|
| 1 | 0.050 | `unified` | done 01:38 UTC, 9,245 requests, 0 errors, `trace_fidelity.py` PASS (186 started, 145 full, 41 cut by the wall cap); window 900-3000 s: 2.77 requests a second (model 2.77; offered 2.80), mean TTFT 1.13 s (model 1.35), p50 0.31, p95 4.66, p99 6.71 (model 8.9), 508 output tokens a second; 23 to 39 sessions in service from minute 15 (the plan: about 23 to 40), never 48, and no session waited for a slot. Passes §4.15.2's "`unified` at 0.050 keeps up" |
| 2 | 0.050 | `tokencake` | done 02:41 UTC, 5,848 requests, 0 errors, `trace_fidelity.py` PASS (141 of 186 started, 93 full, 48 cut by the wall cap; the server's 5,848 requests = the client's); window 900-3000 s: 1.63 requests a second (offered 2.80), mean TTFT 8.69 s, p50 2.65, p95 34.2, p99 61.0, 288 output tokens a second; all 48 slots in use from 1,680 s; of the 107 sessions arriving in the window 15 never started, median wait for a slot at least 339 s; 33 sessions waiting at 3,000 s. Minutes 30-50, slots full: 1.31 requests a second, mean TTFT 14.0 s (its cap-48 closed loop: 1.09, 21.5 s). Does not keep up at 0.050 (the model covers only `unified` and Continuum) |
| 3 | 0.050 | `vllm_lmcache` | done 03:44 UTC, 8,240 requests, 0 errors, `trace_fidelity.py` PASS (178 of 186 started, 130 full, 48 cut by the wall cap; the server's 8,240 requests = the client's); window 900-3000 s: 2.51 requests a second (offered 2.80), mean TTFT 4.91 s, p50 2.39, p95 19.0, p99 27.4, 451 output tokens a second; no session in the window waited for a slot, but the sessions in service climb from 28 at 900 s to 45 at 3,000 s; all 48 slots in use from 3,120 s to the wall cap, and the last 8 sessions to arrive never started. Minutes 30-50: 2.46 requests a second, mean TTFT 6.82 s. Keeps up through the window and saturates at its end |
| 4 | 0.050 | `sglang_hicache` | done 04:47 UTC, 9,109 requests, 0 errors, `trace_fidelity.py` PASS (186 started, 144 full, 42 cut by the wall cap); window 900-3000 s: 2.70 requests a second (offered 2.80), mean TTFT 1.51 s, p50 0.71, p95 5.43, p99 8.53, 493 output tokens a second; 23 to 41 sessions in service from minute 15, never 48, and no session waited for a slot. Minutes 30-50: 2.70 requests a second, mean TTFT 1.77 s. Keeps up (its cap-48 closed loop: 0.89 requests a second, 29.9 s) |
| 5 | 0.050 | `continuum_lmcache` | done 05:50 UTC, 6,960 requests, 0 errors, `trace_fidelity.py` PASS (159 of 186 started, 111 full, 48 cut by the wall cap; the server's 6,960 requests = the client's); window 900-3000 s: 1.99 requests a second (model 1.65; offered 2.80), mean TTFT 9.23 s (model 12.9), p50 0.67, p95 41.4, p99 167 (model 296), 358 output tokens a second; all 48 slots in use from 1,740 s to the wall cap (the model: 1,680 s); the 107 sessions arriving in the window all started, median wait for a slot 49 s; 13 sessions waiting at 3,000 s. Minutes 30-50, slots full: 2.00 requests a second, mean TTFT 11.2 s (its cap-48 closed loop: 1.61, 13.6 s). Saturated from minute 29 |
| 6 | 0.075 | `continuum_lmcache` | done 06:52 UTC, 7,017 requests, 0 errors, `trace_fidelity.py` PASS (158 of 276 started, 112 full, 46 cut by the wall cap; the server's 7,017 requests = the client's); window 900-3000 s: 1.77 requests a second (model 1.61; offered 4.19), mean TTFT 12.8 s (model 16.3), p50 1.05, p95 52.1, p99 276 (model 298), 321 output tokens a second; all 48 slots in use from 1,080 s to the wall cap (the model: 960 s); of the 161 sessions arriving in the window 71 never started, median wait for a slot at least 999 s; 89 sessions waiting at 3,000 s. Minutes 30-50, slots full: 1.67 requests a second, mean TTFT 10.8 s, within 4% of its cap-48 closed loop (1.61, 13.6 s): repeats cap 48 |
| 7 | 0.075 | `unified` | done 07:55 UTC, 10,004 requests, 0 errors, `trace_fidelity.py` PASS (204 of 276 started, 157 full, 47 cut by the wall cap); window 900-3000 s: 2.89 requests a second (model 2.89; offered 4.19), mean TTFT 6.72 s (model 6.58), p50 4.22, p95 24.3, p99 34.8 (model 17.8), 533 output tokens a second; all 48 slots in use from 1,140 s to the wall cap (the model: 1,140 s); of the 161 sessions arriving in the window 25 never started, median wait for a slot at least 305 s; 50 sessions waiting at 3,000 s. §4.15.4's plateau block (`closed_loop.py`, live 48 in both rows): minutes 30-40 3.05 requests a second (TTFT 6.15 s), minutes 40-50 2.73 (7.70 s), so the second is 0.896 of the first, 0.4 points past the plan's 10%; 0 of 1,279 SSD read dispatches refused host room. Five-minute windows swing as much with the mean prompt (20.5 to 25.9 thousand tokens a request here, from 1,200 s: 2.31 to 3.06 requests a second, minutes 50-55 the lowest), as in `unified`'s 0.125 run, slots full from minute 9 (minutes 30-40 2.79, 40-50 2.41, 50-60 2.58), and in the closed loop. Keeps its ceiling by the plan's first and third tests (at least 2.6; under 5% refused), misses the second by 0.4 points |
| 8 | 0.075 | `sglang_hicache` | done 08:58 UTC, 5,504 requests, 0 errors, `trace_fidelity.py` PASS (134 of 276 started, 86 full, 48 cut by the wall cap); window 900-3000 s: 1.15 requests a second (offered 4.19), mean TTFT 20.7 s, p50 18.3, p95 49.2, p99 57.4, 214 output tokens a second; all 48 slots in use from 1,140 s to the wall cap; of the 161 sessions arriving in the window 95 never started, median wait for a slot at least 1,190 s; 104 sessions waiting at 3,000 s. A cliff when the slots fill: five-minute rates 3.21 (minutes 10-15), 2.51, then 0.94 and 0.58, as the uncached prompt tokens a request (`closed_loop.py`) jump from about 640 to 12,700 and 17,800 (`unified` here: 550 to 600 throughout). Minutes 30-50, slots full: 1.01 requests a second, mean TTFT 24.5 s (its cap-48 closed loop: 0.89, 29.9 s): repeats cap 48, 14% above |
| 9 | 0.075 | `tokencake` | done 10:01 UTC, 5,741 requests, 0 errors, `trace_fidelity.py` PASS (138 of 276 started, 90 full, 48 cut by the wall cap; the server's 5,741 requests = the client's); window 900-3000 s: 1.32 requests a second (offered 4.19), mean TTFT 16.0 s, p50 8.79, p95 46.4, p99 87.6, 238 output tokens a second; all 48 slots in use from 1,080 s to the wall cap; of the 161 sessions arriving in the window 91 never started, median wait for a slot at least 1,175 s; 107 sessions waiting at 3,000 s. Five-minute rates fall from 2.74 (minutes 10-15) to 1.0-1.25 by minute 25 and stay there, as the uncached prompt tokens a request climb from about 1,300 to 7,000-9,600. Minutes 30-50, slots full: 1.05 requests a second, mean TTFT 22.3 s (its cap-48 closed loop: 1.09, 21.5 s): repeats cap 48 |
| 10 | 0.075 | `vllm_lmcache` | done 11:04 UTC, 6,898 requests, 0 errors, `trace_fidelity.py` PASS (154 of 276 started, 108 full, 46 cut by the wall cap; the server's 6,898 requests = the client's); window 900-3000 s: 1.78 requests a second (offered 4.19), mean TTFT 19.1 s, p50 15.2, p95 49.4, p99 56.2, 318 output tokens a second; all 48 slots in use from 1,080 s to the wall cap; of the 161 sessions arriving in the window 75 never started, median wait for a slot at least 892 s; 88 sessions waiting at 3,000 s. Uncached prompt tokens stay at 590 to 760 a request (TTFT about 20 s, decode about 4 s). Minutes 30-50, slots full: 1.73 requests a second, mean TTFT 20.7 s (its cap-48 closed loop: 1.48, 25.1 s), 17% above; minutes 50-60 1.21 to 1.26, as the mean prompt grows to 25.6 to 25.8 thousand tokens |
| 11 | 0.125 | `vllm_lmcache` | done 12:05 UTC, 6,532 requests, 0 errors, `trace_fidelity.py` PASS (147 of 461 started, 100 full, 47 cut by the wall cap; the server's 6,532 requests = the client's); window 900-3000 s: 1.42 requests a second (offered 7.34), mean TTFT 26.9 s, p50 26.9, p95 56.6, p99 62.2, 259 output tokens a second; all 48 slots in use from 540 s to the wall cap; of the 256 sessions arriving in the window 234 never started, median wait for a slot at least 1,653 s; 245 sessions waiting at 3,000 s. Uncached prompt tokens stay at 560 to 910 a request (five-minute TTFT 23 to 30 s, decode 3.3 to 5.0 s). Minutes 30-50, slots full: 1.43 requests a second, mean TTFT 26.8 s (its cap-48 closed loop: 1.48, 25.1 s), 3% below. The same minutes at 0.075 gave 1.73: there they were 12 to 32 minutes after the slots filled, here 21 to 41, so this run is nearer its closed loop |
| 12 | 0.125 | `tokencake` | done 13:08 UTC, 5,280 requests, 0 errors, `trace_fidelity.py` PASS (131 of 461 started, 83 full, 48 cut by the wall cap; the server's 5,280 requests = the client's); window 900-3000 s: 1.11 requests a second (offered 7.34), mean TTFT 21.0 s, p50 16.9, p95 51.5, p99 84.5, 210 output tokens a second; all 48 slots in use from 540 s to the wall cap; of the 256 sessions arriving in the window 250 never started, median wait for a slot at least 1,653 s; 268 sessions waiting at 3,000 s. Five-minute rates fall from 3.41 (minutes 5-10) to 1.04 by minutes 20-25 and stay at 0.92 to 1.21, as the uncached prompt tokens a request climb from about 1,400 to 5,500-10,000 (five-minute TTFT 14 to 27 s, decode 15 to 21 s). Minutes 30-50, slots full: 0.99 requests a second, mean TTFT 24.3 s (its cap-48 closed loop: 1.09, 21.5 s), 9% below; the same minutes at 0.075, sooner after its slots filled, gave 1.05 |
| 13 | 0.125 | `sglang_hicache` | done 14:11 UTC, 4,870 requests, 0 errors, `trace_fidelity.py` PASS (120 of 461 started, 73 full, 47 cut by the wall cap); window 900-3000 s: 0.78 requests a second (offered 7.34), mean TTFT 34.0 s, p50 31.1, p95 57.0, p99 65.9, 156 output tokens a second; all 48 slots in use from 540 s to the wall cap; none of the 256 sessions arriving in the window started, median wait for a slot at least 1,653 s; 275 sessions waiting at 3,000 s. The cliff of 0.075 again: five-minute rates fall from 4.15 (minutes 5-10) to 1.78, then 0.88 (minutes 15-20), and stay at 0.61 to 1.01 to minute 50, as the uncached prompt tokens a request climb from about 690 to 10,700-16,400; minutes 50-60 recover to 0.97 and 1.14 as they fall to 9,400 and 7,800. Minutes 30-50, slots full: 0.72 requests a second, mean TTFT 37.1 s (its cap-48 closed loop: 0.89, 29.9 s), 20% below; the same minutes at 0.075, sooner after its slots filled, gave 1.01 |
| 14 | 0.025 | `vllm_lmcache` | done 15:13 UTC, 5,143 requests, 0 errors, `trace_fidelity.py` PASS (99 started, 84 full, 15 cut by the wall cap; the server's 5,143 requests = the client's); window 900-3000 s: 1.52 requests a second (offered 1.51), mean TTFT 0.148 s, p50 0.125, p95 0.282, p99 0.499, 282 output tokens a second; 6 to 17 sessions in service from minute 15 (five-minute means), never 48, and no session waited for a slot. Minutes 30-50: 1.39 requests a second, mean TTFT 0.144 s. Keeps up, as `unified` (mean 0.097 s, p99 0.43) and `continuum_lmcache` (0.111 s, 0.45) did at this rate: 0.05 s slower on the mean (its cap-48 closed loop: 1.48 requests a second, 25.1 s) |
| 15 | 0.025 | `sglang_hicache` | done 16:15 UTC, 5,147 requests, 0 errors, `trace_fidelity.py` PASS (99 started, 84 full, 15 cut by the wall cap); window 900-3000 s: 1.52 requests a second (offered 1.51), mean TTFT 0.103 s, p50 0.080, p95 0.237, p99 0.458, 282 output tokens a second; 6 to 17 sessions in service from minute 15 (five-minute means), never 48, and no session waited for a slot. Minutes 30-50: 1.39 requests a second, mean TTFT 0.100 s. Keeps up and ties `unified` (0.097 s, p99 0.43) |
| 16 | 0.025 | `tokencake` | done 17:18 UTC, 5,126 requests, 0 errors, `trace_fidelity.py` PASS (99 started, 84 full, 15 cut by the wall cap; the server's 5,126 requests = the client's); window 900-3000 s: 1.51 requests a second (offered 1.51), mean TTFT 0.131 s, p50 0.113, p95 0.258, p99 0.410, 282 output tokens a second; 6 to 17 sessions in service from minute 15 (five-minute means), never 48, and no session waited for a slot. Minutes 30-50: 1.39 requests a second, mean TTFT 0.132 s. Keeps up: 0.03 s above `unified` on the mean, and the lowest p99 of the five (`unified` 0.427) |

### Stage 1 (§4.15.2): all ten runs done 11:04 UTC

Every run had 0 errors and passes `trace_fidelity.py`. Window 900-3000 s (`plot_rate_sweep.py`):

| Rate | Method | Requests a second (offered) | Mean TTFT s | p99 s | All 48 slots in use from |
|---|---|---|---|---|---|
| 0.050 | `unified` | 2.77 (2.80) | 1.13 | 6.71 | never |
| 0.050 | `sglang_hicache` | 2.70 | 1.51 | 8.53 | never |
| 0.050 | `vllm_lmcache` | 2.51 | 4.91 | 27.4 | 3,120 s |
| 0.050 | `continuum_lmcache` | 1.99 | 9.23 | 167 | 1,740 s |
| 0.050 | `tokencake` | 1.63 | 8.69 | 61.0 | 1,680 s |
| 0.075 | `unified` | 2.89 (4.19) | 6.72 | 34.8 | 1,140 s |
| 0.075 | `vllm_lmcache` | 1.78 | 19.1 | 56.2 | 1,080 s |
| 0.075 | `continuum_lmcache` | 1.77 | 12.8 | 276 | 1,080 s |
| 0.075 | `tokencake` | 1.32 | 16.0 | 87.6 | 1,080 s |
| 0.075 | `sglang_hicache` | 1.15 | 20.7 | 57.4 | 1,140 s |

§4.15.2's four rows:
- **`unified` at 0.075 keeps its ceiling:** two of the three tests pass. With all slots in use (minutes 30-50) it
  answers 2.89 requests a second (at least 2.6: pass), and 0 of 1,279 SSD read dispatches were refused host room
  (under 5%: pass). Minutes 40-50 are 10.4% under minutes 30-40 (3.05 to 2.73 in `closed_loop.py`'s block; at most
  10%: missed by 0.4 points). The five-minute rate follows the mean prompt (2.31 to 3.06 from 1,200 s), and
  `unified`'s 0.125 run, slots full from minute 9, swings more between the same windows (2.79 to 2.41) and recovers
  (2.58 in minutes 50-60). In both runs the last 20 minutes average about 2.5 (2.56 and 2.49), under the closed loop's
  2.85: one seed cannot tell a swing from a slow decline; a 2 h run at 0.125 would.
- **`unified` at 0.050 keeps up:** pass (2.77 requests a second, mean 1.13 s, never all 48 slots).
- **The baselines at 0.075 repeat cap 48:** over minutes 30-50, within -4% to +17% of their closed loops:
  `sglang_hicache` 1.01 (0.89), `vllm_lmcache` 1.73 (1.48), `continuum_lmcache` 1.67 (1.61), `tokencake` 1.05 (1.09).
  Their ten-minute rates move by up to 30% within a run (`vllm_lmcache` 1.21 to 1.26 in minutes 50-60), so "near"
  holds to about that.
- **The baselines at 0.050:** `sglang_hicache` keeps up (23 to 41 sessions in service from minute 15);
  `vllm_lmcache` keeps up through the window and fills its slots at minute 52; `continuum_lmcache` (minute 29; the
  model: 28) and `tokencake` (minute 28) saturate.

So three baselines saturate at 0.050 while `unified` keeps up, §4.15.2's "the design saturates later"; the plan's way
to say by how much is a rate of 0.040 or a second seed, the author's decision (nothing queued). `sglang_hicache` keeps
up at 0.050 as `unified` does, and falls to its closed-loop rate once its slots fill at 0.075: within five minutes its
rate drops from 2.51 to 0.94 requests a second, as its uncached prompt tokens a request jump from about 640 to 12,700
(`unified`: 550 to 600 throughout).

A baseline's rate with all slots in use is higher soon after they fill: at 0.050, full from minutes 28-29,
`continuum_lmcache` and `tokencake` ran 24% and 20% above their closed loops over minutes 30-50; at 0.075, full from
minute 18, 4% above and 4% under; `continuum_lmcache` at 0.125, full from minute 9, 1% under.

Figures (drawn 11:10 UTC, as the pilot's): `r050/` and `r075/14B_FreeInference/figures/`, `n48_s0_ttft_over_time`,
five `n48_s0_timeline_<method>.png` and `n48_s0_compare` each. `plot_ttft_over_time.py` now raises the rate panel's
top when a band's label would sit on the lines (at 0.050 the rate stays near 3 a second to the end); the panels of the
headline points and of 0.025 and 0.125 are unchanged (checked without writing).


### 0.125: all five methods done 14:11 UTC

Every run had 0 errors and passes `trace_fidelity.py`. Window 900-3000 s (`plot_rate_sweep.py`; offered 7.34 requests
a second; every method's slots full from 540 s):

| Method | Requests a second | Mean TTFT s | p99 s | Minutes 30-50 (its cap-48 closed loop) |
|---|---|---|---|---|
| `unified` | 2.68 | 8.11 | 37.3 | 2.60 (2.85), 9% under |
| `continuum_lmcache` | 1.68 | 13.3 | 242 | 1.59 (1.61), 1% under |
| `vllm_lmcache` | 1.42 | 26.9 | 62.2 | 1.43 (1.48), 3% under |
| `tokencake` | 1.11 | 21.0 | 84.5 | 0.99 (1.09), 9% under |
| `sglang_hicache` | 0.78 | 34.0 | 65.9 | 0.72 (0.89), 20% under |

With the slots full from minute 9, minutes 30-50 come 21 to 41 minutes after the fill, and every method runs at or
under its closed loop there (at 0.050 and 0.075 the baselines ran up to 24% above, sooner after the fill).
`sglang_hicache` repeats its cliff of 0.075 (five-minute rates 4.15, 1.78, then 0.61 to 1.01 to minute 50). In
`n48_s0_compare.png`'s prefix bars (whole run), 25% of `sglang_hicache`'s returning turns and 15% of `tokencake`'s
found no cached prefix (6,535 and 5,151 uncached prompt tokens a returning turn), against about 1% (581 to 657) for
the other three.

Figures (drawn 14:13 UTC, as stage 1's): `r125/14B_FreeInference/figures/` redrawn with all five methods, replacing
the pilot's two-method files.

### 0.025: all five methods done 17:18 UTC

Every run had 0 errors and passes `trace_fidelity.py` (99 started, 84 full, 15 cut by the wall cap). Window 900-3000 s
(`plot_rate_sweep.py`; offered 1.51 requests a second): every method answers 1.51 to 1.52 a second, no method had all
48 slots in use, and no session waited for a slot.

| Method | Mean TTFT s | p50 s | p95 s | p99 s |
|---|---|---|---|---|
| `unified` | 0.097 | 0.070 | 0.230 | 0.427 |
| `sglang_hicache` | 0.103 | 0.080 | 0.237 | 0.458 |
| `continuum_lmcache` | 0.111 | 0.086 | 0.252 | 0.452 |
| `tokencake` | 0.131 | 0.113 | 0.258 | 0.410 |
| `vllm_lmcache` | 0.148 | 0.125 | 0.282 | 0.499 |

All five keep up, within 0.051 s of each other on the mean and 0.09 s on p99: the pilot's tie at this rate holds for
the three baselines added. In `n48_s0_compare.png`'s prefix bars (whole run) 99% of every method's returning turns
found a cached prefix (558 to 582 uncached prompt tokens a returning turn).

Figures (drawn 17:20 UTC, as stage 1's): `r025/14B_FreeInference/figures/` redrawn with all five methods, replacing
the pilot's two-method files.

§4.15.4's per-rate tables (17:21 UTC, host, CPU only) for 0.025, 0.050, 0.075 and 0.125: `cell_summary.csv` and
`session_summary.csv` in each point folder, `trace_fidelity_s0.csv` in each rate folder. All 20 runs pass: 0 errors,
no `NOT CLEAN` or `CHECK` line, `PASS` on every `trace_fidelity.py` row, and the expected `WALL CAP` line at each rate.

## 0.100, added 2026-12-05 at the author's request

The author asked at 15:30 UTC (10:30 AM ET) to add the rate 0.1 to the queue. The running runner's list of points is
fixed at its launch (it re-reads each point's `queue.txt`, not the list), so 0.100 is a fifth point whose runner a
waiter starts when the 16 runs end. EVAL_PLAN.md §4.15 still lists four rates; the merge is staged, so the fifth is
recorded here.

What was written and checked (host, CPU only, 15:31-15:32 UTC):
- `r100` by §4.15.1's block with `100:372` (`make_cell.py ... --study rate/r100 --sessions 372 --wall-s 3600`, then
  `RATE=0.100`). K = 372 is the count of the client's seeded arrivals before 3,600 s
  (`rate_sweep_estimate.arrival_times`, which gives 99, 186, 276 and 461 at the other four rates); 208 of them arrive
  in the window 900-3000 s (0.099 a second). The seeded method order: `vllm_lmcache`, `tokencake`, `unified`,
  `continuum_lmcache`, `sglang_hicache`.
- §4.15.1's check block: `RATE=0.100 CAP=48 DURATION=3600 SEED=0`, `--trees,372`, 5 methods. Against `r075`,
  `settings.env` differs only in `RATE` and `RUNS` (and its comment lines), and every queue line only in `--trees`.
- The four points' `inputs.sha256` verify at 15:32 UTC, so `r100`'s, written at its launch, lists the same trace and
  scripts. GPU unit unchanged (`GPU-dfe98332-...`).

```bash
# host: the waiter (pid 776601, started 15:32:46 UTC): when the runner of the 16 runs (pid 648146) ends with ALL DONE
# in r025's launcher.log, it becomes the runner of 0.100's five; otherwise it prints why and launches nothing
R=/home/wanhr/sglang/agent_cache/evaluations/rate; setsid nohup bash -c 'R=/home/wanhr/sglang/agent_cache/evaluations/rate
while kill -0 648146 2>/dev/null; do sleep 15; done
if tail -n 1 $R/r025/14B_FreeInference/points/n48_s0/launcher.log | grep -q "^ALL DONE 2026-12-05"; then
  echo "r100 chain: pid 648146 ended with ALL DONE; launching r100 at $(date -u +%FT%TZ)"
  exec bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh $R/r100/14B_FreeInference/points/n48_s0
fi
echo "r100 chain: pid 648146 ended without ALL DONE at $(date -u +%FT%TZ); r100 not launched"' >> $R/runner.log 2>&1 < /dev/null &
```
-> prints nothing; `runner.log` gets the `r100 chain:` line, then the runner's lines.

After a preemption: delete the interrupted method's run folder, driver log and launcher.log lines, note it below, then
relaunch. Before the 16 runs are done, that is the launch command of "The rest of the sweep" with
`$R/r100/14B_FreeInference/points/n48_s0` appended as a fifth folder (finished methods are skipped); after, this:

```bash
# host: relaunch 0.100's runner alone (r025's launcher.log already ends with ALL DONE)
R=/home/wanhr/sglang/agent_cache/evaluations/rate
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r100/14B_FreeInference/points/n48_s0 >> $R/runner.log 2>&1 < /dev/null &
```

Expected (estimate, 63 min a run): the 16 runs end near 17:20 UTC, 0.100's five near 22:40 UTC (5:40 PM ET).

The chain worked: the 16 runs ended with `ALL DONE` at 17:18:18 UTC, the waiter wrote `r100 chain: pid 648146 ended
with ALL DONE; launching r100 at 2026-12-05T17:18:32Z` to `runner.log` and became the runner (pid 776601, now in
`results/.run_baselines.pid`), and `r100`'s `inputs.sha256`, written at that launch, equals `r025`'s (26 lines). The
first launch line shows `RATE=0.100 CAP=48 ... DURATION=3600 ... SEED=0` and `--trees 372`.

| # | Rate | Method | Status |
|---|---|---|---|
| 17 | 0.100 | `vllm_lmcache` | done 18:21 UTC, 6,622 requests, 0 errors, `trace_fidelity.py` PASS (150 of 372 started, 102 full, 48 cut by the wall cap; the server's 6,622 requests = the client's); window 900-3000 s: 1.52 requests a second (offered 5.89), mean TTFT 24.4 s, p50 22.0, p95 54.4, p99 61.0, 277 output tokens a second; all 48 slots in use from 720 s to the wall cap; of the 208 sessions arriving in the window 157 never started, median wait for a slot at least 1,395 s; 169 sessions waiting at 3,000 s. Uncached prompt tokens stay at 580 to 770 a request. Minutes 30-50, slots full: 1.51 requests a second, mean TTFT 24.8 s (its cap-48 closed loop: 1.48, 25.1 s), 2% above. Window values fall between its 0.075 run (1.78, 19.1 s) and its 0.125 run (1.42, 26.9 s) |
| 18 | 0.100 | `tokencake` | done 19:24 UTC, 5,358 requests, 0 errors, `trace_fidelity.py` PASS (131 of 372 started, 84 full, 47 cut by the wall cap; the server's 5,358 requests = the client's, so its one retried request reached the server once); window 900-3000 s: 1.11 requests a second (offered 5.89), mean TTFT 20.7 s, p50 16.5, p95 54.3, p99 79.8, 212 output tokens a second; all 48 slots in use from 660 s to the wall cap; of the 208 sessions arriving in the window 176 never started, median wait for a slot at least 1,641 s; 194 sessions waiting at 3,000 s. Five-minute rates fall from 3.52 (minutes 5-10) to 1.55 (minutes 15-20) and stay at 0.90 to 0.99 in minutes 30-55, as the uncached prompt tokens a request climb from about 900 to 9,000-10,600. Minutes 30-50, slots full: 0.94 requests a second, mean TTFT 25.6 s (its cap-48 closed loop: 1.09, 21.5 s), 14% below. The window's 1.11 a second equals its 0.125 run's |
| 19 | 0.100 | `unified` | done 20:28 UTC, 10,097 requests, 0 errors, `trace_fidelity.py` PASS (203 of 372 started, 155 full, 48 cut by the wall cap); window 900-3000 s: 2.75 requests a second (offered 5.89), mean TTFT 7.77 s, p50 4.48, p95 28.6, p99 35.4, 516 output tokens a second; all 48 slots in use from 840 s to the wall cap; of the 208 sessions arriving in the window 104 never started, median wait for a slot at least 996 s; 126 sessions waiting at 3,000 s. Uncached prompt tokens stay at 510 to 700 a request, and 0 of 1,472 SSD read dispatches were refused host room. Minutes 30-50, slots full: 2.70 requests a second, mean TTFT 7.89 s (its cap-48 closed loop: 2.85, 7.49 s), 5% under; minutes 40-50 ran 0.888 of minutes 30-40 (2.54 against 2.86), as at 0.075 (0.896). Window values fall between its 0.075 run (2.89, 6.72 s) and its 0.125 run (2.68, 8.11 s) |
| 20 | 0.100 | `continuum_lmcache` | done 21:30 UTC, 6,981 requests, 0 errors, `trace_fidelity.py` PASS (160 of 372 started, 112 full, 48 cut by the wall cap; the server's 6,981 requests = the client's); window 900-3000 s: 1.71 requests a second (offered 5.89), mean TTFT 13.4 s, p50 1.32, p95 64.7, p99 261, 313 output tokens a second; all 48 slots in use from 660 s to the wall cap; of the 208 sessions arriving in the window 147 never started, median wait for a slot at least 1,348 s; 166 sessions waiting at 3,000 s. Five-minute rates swing between 1.21 and 2.31 a second; uncached prompt tokens stay at 570 to 740 a request. Minutes 30-50, slots full: 1.65 requests a second, mean TTFT 13.0 s (its cap-48 closed loop: 1.61, 13.6 s), 2% above. Window throughput falls between its 0.075 run (1.77) and its 0.125 run (1.68); its mean TTFT is 0.2 s above the 0.125 run's 13.3 s (0.075: 12.8 s), and its p99 between theirs (276 and 242) |
| 21 | 0.100 | `sglang_hicache` | done 22:33 UTC, 5,047 requests, 0 errors, `trace_fidelity.py` PASS (125 of 372 started, 78 full, 47 cut by the wall cap); window 900-3000 s: 0.85 requests a second (offered 5.89), mean TTFT 30.4 s, p50 28.0, p95 54.6, p99 60.5, 167 output tokens a second; all 48 slots in use from 840 s to the wall cap; of the 208 sessions arriving in the window 182 never started, median wait for a slot at least 1,641 s; 194 sessions waiting at 3,000 s. Five-minute rates fall from 1.18 (minutes 15-20) to 0.64-1.03 in minutes 20-50, as the uncached prompt tokens a request reach 8,000 to 17,900. Minutes 30-50, slots full: 0.81 requests a second, mean TTFT 32.3 s (its cap-48 closed loop: 0.89, 29.9 s), 8% under. Window values fall between its 0.075 run (1.15, 20.7 s) and its 0.125 run (0.78, 34.0 s) |

### 0.100: all five methods done 22:33 UTC

Every run had 0 errors and passes `trace_fidelity.py`. Window 900-3000 s (`plot_rate_sweep.py`; offered 5.89 requests
a second; slots full from 660 to 840 s):

| Method | Requests a second | Mean TTFT s | p99 s | Minutes 30-50 (its cap-48 closed loop) |
|---|---|---|---|---|
| `unified` | 2.75 | 7.77 | 35.4 | 2.70 (2.85), 5% under |
| `continuum_lmcache` | 1.71 | 13.4 | 261 | 1.65 (1.61), 2% above |
| `vllm_lmcache` | 1.52 | 24.4 | 61.0 | 1.51 (1.48), 2% above |
| `tokencake` | 1.11 | 20.7 | 79.8 | 0.94 (1.09), 14% under |
| `sglang_hicache` | 0.85 | 30.4 | 60.5 | 0.81 (0.89), 8% under |

Every method's requests a second lie between its 0.075 and 0.125 runs (`tokencake`'s equal its 0.125 run's), and so
does its mean TTFT, except Continuum's, 0.2 s above its 0.125 run's. In `n48_s0_compare.png`'s prefix bars (whole
run), 24% of `sglang_hicache`'s returning turns and 14% of `tokencake`'s found no cached prefix (5,985 and 4,946
uncached prompt tokens a returning turn), against about 1% (579 to 637) for the other three, as at 0.125.

Figures (drawn 22:36 UTC, as the other rates'): `r100/14B_FreeInference/figures/`. §4.15.4's per-rate tables (22:35
UTC): `cell_summary.csv` and `session_summary.csv` in the point folder, `trace_fidelity_s0.csv` in the rate folder;
no `NOT CLEAN` or `CHECK` line, and the expected `WALL CAP` line. All 25 runs of the sweep pass.

## The sweep's result (25 runs, done 2026-12-05 22:33 UTC)

Every run had 0 errors and passes `trace_fidelity.py`. Window 900-3000 s
(`figures/14B_FreeInference/14B_FreeInference_rate_sweep_s0.csv`), requests answered a second / mean TTFT in seconds:

| Method | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| Offered | 1.51 | 2.80 | 4.19 | 5.89 | 7.34 |
| `unified` | 1.52 / 0.097 | 2.77 / 1.13 | 2.89 / 6.72 | 2.75 / 7.77 | 2.68 / 8.11 |
| `continuum_lmcache` | 1.52 / 0.111 | 1.99 / 9.23 | 1.77 / 12.8 | 1.71 / 13.4 | 1.68 / 13.3 |
| `vllm_lmcache` | 1.52 / 0.148 | 2.51 / 4.91 | 1.78 / 19.1 | 1.52 / 24.4 | 1.42 / 26.9 |
| `tokencake` | 1.51 / 0.131 | 1.63 / 8.69 | 1.32 / 16.0 | 1.11 / 20.7 | 1.11 / 21.0 |
| `sglang_hicache` | 1.52 / 0.103 | 2.70 / 1.51 | 1.15 / 20.7 | 0.85 / 30.4 | 0.78 / 34.0 |

- **0.025:** all five keep up and tie within 0.051 s on the mean (0.097 to 0.148 s); the slots never fill.
- **0.050:** `unified` and `sglang_hicache` keep up (1.13 and 1.51 s), `vllm_lmcache` nearly (4.91 s, slots full
  from minute 52); Continuum and TokenCake fill their slots from minutes 29 and 28 and fall behind.
- **0.075 to 0.125:** every method's 48 slots fill (from minutes 9 to 19), so each answers what its closed loop
  allows. `unified` answers 2.68 to 2.89 requests a second, 1.6 to 3.4 times the baselines', with a mean TTFT of 6.7
  to 8.1 s against 12.8 to 34.0 s and a p99 of 35 to 37 s against 56 to 276 s. Continuum has the lowest median TTFT
  (1.05 to 1.45 s, `unified` 4.2 to 4.5 s) but a p99 of 242 to 276 s. At 0.125, 198 sessions wait for a slot at
  3,000 s with `unified`, 238 to 275 with the baselines.
- **Against the closed loops:** with the slots full, minutes 30-50 run within 9% of each method's cap-48 closed loop
  at 0.100 and 0.125, except `sglang_hicache` at 0.125 (20% under) and `tokencake` at 0.100 (14% under); at 0.050
  and 0.075 the baselines ran up to 24% above, sooner after the fill.

## The sweep's table and figures (§4.15.4)

`evaluations/scripts/plot_rate_sweep.py`, written 2026-12-05 while the sweep ran (a workflow: one author, three
reviews, a fix pass and an independent check). It reproduces every window value in the tables above, reads only the
runs in each point's `manifest.txt`, takes about 10 s on the CPU, and draws in the container (matplotlib).

```bash
# host: the sweep's table and figures, once every point has its five methods in manifest.txt
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache bash -c 'ulimit -v 4000000; nice -n 19 ionice -c3 python3 -B /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_rate_sweep.py'
```
-> prints a row per rate (K, sessions arriving a second in the window 900-3000 s, offered requests a second), a row
per run (requests answered and output tokens a second, TTFT mean and p50/p90/p95/p99, sessions in service, when all 48
slots first filled, the median wait for a slot, sessions never started and waiting at 3,000 s), then the files written
in `evaluations/rate/figures/14B_FreeInference/`, each name starting with the cell, `14B_FreeInference_` (the folder
was `figures/` until the author renamed it `figures_14B/` on 2026-12-06, and the names carried no cell until
2026-12-09: "The figures, a folder a cell" at the end):
- `rate_sweep_s0.png`, `.pdf`: two panels over the sessions arriving a second, requests answered a second and mean
  TTFT (log scale). Until 2026-12-07 it also drew the offered line, a third panel of the sessions waiting for a slot
  at 3,000 s, and the pilot's cap-48 windows as hollow markers right of a dotted line ("Two panels" below). The
  offered load and the waits stay in the printed rows and the CSV.
- `rate_sweep_tokens_s0.png`, `.pdf`: mean TTFT against output tokens a second, one marker per rate, joined in rate order.
- `rate_sweep_s0.csv`: every value drawn and the printed rows' others (rows of kind `rate` and `run`; until 2026-12-07
  also five of kind `pilot`).

No footnote, as the cross-cap figures; `--footnote` adds one with the numbers. Before the sweep ends, `--partial --out
/tmp/<dir>` draws the runs finished so far (copy them out with `docker cp sglang_hicache:/tmp/<dir> .`); a method with
no finished run at a rate leaves a gap. A point still missing a method prints `left out: ...`, and with no point
complete the script stops with `STOP: ... try --partial`. A `CHECK:` line names a run with requests sent in the window
that had no reply when the client stopped.

The offered load at 0.125 is 7.34 requests a second, the trace's own count; `rate_sweep_estimate.py` prints 6.95
because it stands in for the 157 sessions the pilot cell never finished (77 of them arrive in the window). At 0.025,
0.050 and 0.075 the two agree.

Drawn with all 25 runs at 22:37 UTC 2026-12-05 (the command above): `rate_sweep_s0.*` and `rate_sweep_tokens_s0.*`.

**Two panels (2026-12-07).** At the author's request `rate_sweep_s0` keeps only its two left panels: the panel of
sessions waiting for a slot at 3,000 s, the offered line in the requests panel and the pilot's hollow markers (with
their dotted line and "pilot slots full" tick) are gone, and the pilot's rows left the printed table and the CSV with
them (`pilot_rows` and `pilot_markers` removed from `plot_rate_sweep.py`). The figure stays 12 in wide, with
`session_time_vs_rate_s0`'s spacing between its two panels, and its title says "48 slots" as the other figures do.
Both sweeps were redrawn at 01:55 UTC: `rate_sweep_tokens_s0.png` came out byte-identical for both (the PDF but for
its creation date), the 14B CSV equal to the old one less its five `pilot` rows, the 30B CSV unchanged. An
independent review (two agents: the code and the docs; the figures, their markers read back against the CSV) found no
code defect; its doc findings are fixed here, and four in `EVAL_PLAN.md` (lines 480, 1089, 1414-1415 and 1497-1515,
which describe the figure with the wait for a slot or the offered line) wait for the author. After its small fixes
(the title wording, the blank band under the x labels, a footnote sentence) the 14B's was redrawn at 02:08 UTC, its
tokens figure identical again; the 30B's are in its section's step 5.
The author's `plot_rate_ttft.py` figures in the same folder (commit 141e1a3c6a, drawn from 17 runs: 0.025 with two
methods, no 0.100) were redrawn with all 25 the same minute; their 25 rows equal `rate_sweep_s0.csv`'s (checked):

```bash
# host: the author's TTFT-by-rate figures (mean, p95 and p99 over the rate; mean over output tokens a second)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'for a in "" "--stat p95" "--stat p99" "--x throughput"; do python3 -B evaluations/scripts/plot_rate_ttft.py $a; done'
```
-> four lines `rates 0.025, 0.050, 0.075, 0.100 and 0.125, 25 runs; wrote
.../figures/14B_FreeInference/14B_FreeInference_ttft_vs_rate_s0.png, .pdf and .csv` (then the cell's
`ttft_p95_vs_rate_s0`, `ttft_p99_vs_rate_s0`, `ttft_vs_throughput_s0`), each after its table.

**Time to finish a session** (the author asked on 2026-12-05 for the mean time to finish a session, like the TTFT
figure): `evaluations/scripts/plot_rate_session_time.py`, written 23:00-23:35 UTC, draws
`figures/14B_FreeInference/14B_FreeInference_session_time_vs_rate_s0.png` (`.pdf`, `.csv`). Its docstring has the
definitions. The runs stop at the 1 h wall
cap with sessions still arriving, so no method's true mean is measurable from 0.075 on: there every method finishes
fewer sessions an hour than arrive, and the true mean grows with the run's length. The figure therefore has two panels:
- left, the mean time from arrival (the wait for a slot included) to the last reply of the sessions arriving in
  900-3,000 s, a session unfinished at the wall cap counted until it: a lower bound, with the value if no session
  finished as a dashed line, and hollow markers where fewer than half finished;
- right, the sessions finished per hour (last reply in 900-3,000 s, any arrival) beside the sessions arriving per hour.

| Method | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| Arriving an hour; dashed line (s) | 91; 1,732 | 183; 1,664 | 276; 1,717 | 357; 1,647 | 439; 1,641 |
| `unified` | 399 s, 91/h | 567 s, 173/h | 1,037 s, 168/h | 1,337 s, 165/h | 1,540 s, 166/h |
| `continuum_lmcache` | 439 s, 89/h | 1,013 s, 129/h | 1,454 s, 111/h | 1,583 s, 111/h | 1,635 s, 108/h |
| `vllm_lmcache` | 402 s, 91/h | 721 s, 154/h | 1,378 s, 106/h | 1,575 s, 98/h | 1,637 s, 93/h |
| `tokencake` | 411 s, 89/h | 1,157 s, 94/h | 1,458 s, 81/h | 1,622 s, 62/h | 1,641 s, 63/h |
| `sglang_hicache` | 398 s, 91/h | 613 s, 165/h | 1,532 s, 77/h | 1,634 s, 51/h | 1,641 s, 50/h |

At 0.025 all five tie (398 to 439 s, 49 of the window's 53 sessions finished by every method; four cannot finish even
with no time in service, their recorded think gaps outlasting the time left). From 0.050 on `unified` finishes 165 to
173 sessions an hour at every rate, the baselines 50 to 165 (50 to 111 from 0.075 on); at 0.100 and 0.125 the
baselines' means lie within 4% of the dashed line (0 to 23 of 208 or 256 sessions finished), so only the right panel
separates them there.

How it was checked (a workflow, 23:05-23:21 UTC): an independent recomputation from the raw client records, sharing no
code with the script, matched all 25 rows (counts exact, times within 0.05 s); a design and code review changed the
first draft, which drew the share of the window's sessions finished and called the left panel's value a mean without
its ceiling. The review also found that a median that ranks the unfinished sessions above every finished one (the first
draft's, and `session_summary.py`'s `quantile`) is only an upper bound where an unfinished session had less time left
than that median; this script writes the median only where it is exact.

**`session_summary.py`'s medians** (fixed 2026-12-05 23:45 UTC at the author's request): a quantile over all K
sessions is now printed only where the unfinished sessions cannot move it, and otherwise as the range it lies in
(lo-hi, the unfinished put at their time before the client's stop, then above every finished one); "past stop" is
unchanged. The CSV keeps `<name>_s` (now empty unless exact) and adds `<name>_lo_s` and `<name>_hi_s`. The nine
`session_summary.csv` files were rewritten the same minute: the four of `headline/14B_FreeInference` are unchanged
(every session arrives in the first minutes of a 3 h run); across the nine, 28 of the 290 quantiles that had a value
(all in the rate sweep's five) became ranges, each old value the new upper bound, and nothing else changed (checked column by column against copies
of the old files). One value cited above changed (0.025's medians to finish, now 235-242 against 272-279 s).

```bash
# host: the time to finish a session by arrival rate, drawn in the container as the host user (about 10 s)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache python3 -B evaluations/scripts/plot_rate_session_time.py
```
-> a row per run (sessions arrived and finished, the mean and the dashed line's value, its two parts, the exact median
or "-", the mean of the finished ones, sessions finished an hour), then `rates 0.025, 0.050, 0.075, 0.100 and 0.125, 25
runs; wrote .../figures/14B_FreeInference/14B_FreeInference_session_time_vs_rate_s0.png, .pdf and .csv`.

**Prefill and decode** (the author asked on 2026-12-07 whether the logs give each system's prefill and decode
throughput, then for this figure): `evaluations/scripts/plot_rate_prefill_decode.py` draws
`figures/14B_FreeInference/14B_FreeInference_prefill_decode_vs_rate_s0.png` (`.pdf`, `.csv`) from each run's server
logs; its docstring has the sources
and definitions. Left, the prompt tokens computed a second (log scale; a token found cached, on the GPU, in host memory,
on SSD or in LMCache, is not counted); right, the output tokens generated a second; both over 900-3,000 s. They are rates
achieved, not peak speeds: below saturation they follow the offered load, and none of the five logs a batch's compute
time. SGLang logs each prefill batch's tokens computed and a decode rate every 40 steps; the vLLM family logs a prompt
and a generation rate every 10 s. Continuum's vLLM (0.10.2) counts whole prompts there, cached tokens included, unlike
vLLM + LMCache (0.33) and TokenCake (0.22), which count the tokens computed, so Continuum's tokens computed come from
its scheduler's record (`scheduler_timestamps`). Every run's two values were counted again from its client records
(the prompt minus the cached tokens the server reported, at the first token; the output tokens spread from the first
token to the last): they agree within 0.3% for prefill (Continuum's, from its scheduler's record, within 1.2%) and
0.7% for decode; a ratio past 2% prints a `CHECK:` line, past 10% stops the script. The vLLM family's 10-second lines
summed over each whole run also equal its end-of-run Prometheus counters (`metrics_end_vllm.txt`) within 0.4%
(checked once on 2026-12-07, outside the script). The vLLM family's counts leave out a prefill run again after a
preemption: Continuum's scheduler record puts it at up to 4.5% of its first prefills (the 14B at 0.075, 51 tokens a
second), 0.8% or less at 0.100 and 0.125; no SGLang run retracted a request. Drawn at 03:54 UTC 2026-12-07 with all 25
runs, and again at 04:18 UTC after a review (two agents: the code and docs against the logs' sources; an independent
recount of every run, which matched the CSVs within 0.1%, and the figures read back against them), whose fixes changed
only text and the rule for the vLLM family's gaps between lines (none in the window), so the 14B CSV is unchanged.

| Prompt tokens computed · output tokens a second | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `unified` | 923 · 282 | 1,632 · 508 | 1,694 · 527 | 1,562 · 513 | 1,521 · 506 |
| `continuum_lmcache` | 882 · 280 | 1,255 · 357 | 1,131 · 323 | 1,096 · 312 | 1,088 · 312 |
| `vllm_lmcache` | 886 · 282 | 1,594 · 448 | 1,199 · 320 | 973 · 279 | 987 · 260 |
| `tokencake` | 890 · 282 | 5,398 · 288 | 7,820 · 240 | 8,180 · 215 | 8,084 · 213 |
| `sglang_hicache` | 923 · 282 | 1,578 · 492 | 9,121 · 215 | 10,260 · 169 | 10,273 · 159 |

At 0.025 the five tie: they compute what is offered. A method that keeps its cache finds 97-98% of the prompt tokens
there and computes 0.9-1.7 thousand tokens a second of the 36-68 thousand it takes in. HiCache from 0.075 and
TokenCake from 0.050 lose cache hits (cached share 0.48-0.84), compute 3 to 7 times as much as `unified` (up to 10.5
times vLLM + LMCache's) and decode the least
(159-288 tokens a second against `unified`'s 506-527). vLLM + LMCache keeps its hits but, from 0.075 on, runs 6.0-7.8
requests at once with 34-38 waiting and its GPU KV cache 30-36% used (the other four: 18-23 running, 93-97% used), so
it decodes 260-320 tokens a second in all, though each of its requests decodes fastest (23-26 ms a token, from the
client records).

```bash
# host: prefill and decode tokens a second by arrival rate, drawn in the container as the host user (about 15 s)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'ulimit -v 4000000; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_prefill_decode.py'
```
-> a row per run (the two values drawn, prompt tokens a second with the cached ones, the cached share, the means of the
requests running and waiting and of the KV cache in use, the two log-to-client ratios) and no `CHECK:` line, then
`rates 0.025, 0.050, 0.075, 0.100 and 0.125, 25 runs; wrote
.../figures/14B_FreeInference/14B_FreeInference_prefill_decode_vs_rate_s0.png, .pdf and .csv`.

## Qwen3-30B-A3B, requested 2026-12-05

The author asked at about 19:45 UTC (2:45 PM ET) for the same sweep on Qwen3-30B-A3B-Instruct-2507 as campaign 30 ran
it (`evaluations/models/qwen3_30b_a3b.env`), after the 14B runs: the five rates of the 14B (0.025 to 0.125, 0.100
included), all five methods, with the cap derived again so that it sits at the same multiple of the 30B's knee as 48
does of the 14B's (1.85, `evaluations/headline/14B_FreeInference/KNEE.md`). Test runs go under `results/`, the sweep
here (the author).

All 25 runs were done at 06:25 UTC 2026-12-07 (1:25 AM ET), each with 0 errors and `trace_fidelity.py` PASS; the
result is "The 30B sweep's result" at the end of this section.

The plan:
1. **The knee pilot** (`results/eval_qwen3_30b_knee/README.md`): `unified` alone at caps 24, 32, 48 and 64, in the 14B
   cap sweep's setting with a 40 min wall cap. A waiter (pid 813937, started 19:56 UTC) starts it when this sweep's
   runner (pid 776601) ends with `ALL DONE`. It did: `ALL DONE` at 22:33:48 UTC, the pilot launched at 22:33:55 UTC
   (pid 813937 is now its runner); `ALL DONE` 01:31 UTC 2026-12-06. Throughput still rose at cap 64 (3.69, 3.87, 4.14
   and 4.37 requests a second at caps 24, 32, 48 and 64), so caps 96 and 128 were added at 01:33 UTC, as the pilot's
   plan says (done about 03:05 UTC, 10:05 PM ET).
2. **The knee and the cap:** N* = X_max x cycle (KNEE.md §3); the cap is 1.85 N*, rounded. Done 03:03 UTC: the
   ceiling is 4.482 requests a second (caps 96 and 128 tie), the cycle at cap 32 (the largest below the knee) 8.06 s,
   so N* = 36.1 sessions and the derived cap is 67 (`results/eval_qwen3_30b_knee/README.md` §3). The author set the
   cap to 64 instead (about 03:28 UTC, 10:28 PM ET): 1.77 N*, the servers' 64-request limit, and one of the pilot's
   caps (`unified`'s closed loop there: 4.37 requests a second, TTFT 6.74 s).
3. **The check first** (the author, 2026-12-05 about 23:40 UTC: "do a min arrival rate unified vs continuum and max
   arrival rate unified vs continuum as the first run to check if our method stands out. If so, then start the
   sweep"): `unified` and `continuum_lmcache` at 0.125 and at 0.025, as the 14B's pilot of 2026-12-04. The two points
   `r125` and `r025` are written by §4.15.1's block with `--systems ... --order fixed` (at 0.125 `unified` first, at
   0.025 `continuum_lmcache` first) and launched as one runner: 4 runs, about 4 h 20 min (estimate: 65 min a run on
   the 30B, whose runs boot about 2 min slower than the 14B's). The gate, set before the runs, over the window
   900-3000 s: the sweep goes on when at 0.125 `unified` answers at least 1.10 times Continuum's requests a second
   and its mean TTFT is at most 0.90 times Continuum's, and at 0.025 its mean TTFT is at most 1.10 times
   Continuum's (both should keep up there). Otherwise the sweep waits for the author.
   The author dropped the 0.025 half at about 07:42 UTC 2026-12-06, with the 0.125 half met and `unified`'s 0.025 run
   still going: "no need to be this strict, the 0.125 results are already good, so just start the sweep". The 0.025
   run is kept (a result, not a gate) and the sweep follows it (step 4).
   First written at cap 67 and launched at 03:03:42 UTC; stopped at 03:29:30 UTC when the author chose cap 64
   (the runner's documented stop: the runner, the client, then both stop scripts), 26 minutes into `unified` at
   0.125. The cap-67 points, that run's folder and `runner_30B.log` were deleted. Written and checked again 03:30
   UTC: `r125/30B_FreeInference/points/n64_s0` (`unified`, `continuum_lmcache`, K = 461) and
   `r025/30B_FreeInference/points/n64_s0` (`continuum_lmcache`, `unified`, K = 99), each `RATE` its tag, `CAP=64`,
   `DURATION=3600`, `SEED=0`. Against the 14B's points `settings.env` differs only in `MODEL_PROFILE`, `CAP`, `RUNS`
   and `POINT`, and the queue lines only in `unified`'s `--max-total-tokens` (668,096). Launched 03:30:22 UTC
   (10:30 PM ET) as one runner (pid 883582, log `runner_30B.log`), GPU unit `GPU-dfe98332-...`, as the 14B's; done
   about 07:52 UTC (2:52 AM ET) (estimate).

   ```bash
   # host: the check's launch. After a preemption: delete the interrupted method's run folder, driver log and
   # launcher.log lines, note it here, and run the same command again (finished methods are skipped)
   R=/home/wanhr/sglang/agent_cache/evaluations/rate
   setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
     $R/r125/30B_FreeInference/points/n64_s0 $R/r025/30B_FreeInference/points/n64_s0 >> $R/runner_30B.log 2>&1 < /dev/null &
   ```

   | # | Rate | Method | Status |
   |---|---|---|---|
   | 1 | 0.125 | `unified` | done 04:34 UTC (64 min): 15,034 requests, 0 errors, `trace_fidelity.py` PASS. Window 900-3000 s: 3.952 requests a second, mean TTFT 7.71 s (p50 7.27, p95 13.1, p99 16.7 s), 795 output tokens a second; all 64 slots in use from 840 s, 118 sessions waiting at 3000 s (measured, `plot_rate_ttft.py --cell 30B_FreeInference --cap 64 --partial`) |
   | 2 | 0.125 | `continuum_lmcache` | done 05:40 UTC (66 min): 10,599 requests, 0 errors, `trace_fidelity.py` PASS (the server's finished requests equal the client's). Window 900-3000 s: 2.876 requests a second, mean TTFT 10.64 s (p50 0.89, p95 46.2, p99 210.6 s), 536 output tokens a second; all slots in use from 720 s, 174 sessions waiting at 3000 s (measured, as row 1). The gate at 0.125 holds: `unified` answers 1.37 times its requests a second (at least 1.10) at 0.72 times its mean TTFT (at most 0.90) (derived). As on the 14B (p50 1.45 vs 4.50 s), Continuum's median TTFT is the lower and its tail the longer. Sessions arriving in the window (256): `unified` finished 114, Continuum 47; mean from arrival to the last reply, the unfinished counted to the wall cap, 1,188 vs 1,520 s (`plot_rate_session_time.py ... --partial`) |
   | 3 | 0.025 | `continuum_lmcache` | done 06:46 UTC (66 min): 5,240 requests, 0 errors, `trace_fidelity.py` PASS (the server's finished requests equal the client's). One request (session 86's k = 20, sent at 3,343 s, outside the window) was sent a second time after the server closed a pooled keep-alive connection (`replay_programs.py`'s `_post_with_retry`); the server counted it once. Window 900-3000 s: 1.509 requests a second, mean TTFT 0.082 s (p50 0.069, p95 0.158, p99 0.280 s); never all 64 slots in use, no session waiting at 3000 s (measured, as row 1). Sessions arriving in the window (53): 49 finished, mean 340 s from arrival to the last reply. At 0.025 the gate needs `unified`'s mean TTFT at most 1.10 times this one |
   | 4 | 0.025 | `unified` | done 07:50 UTC (64 min): 5,342 requests, 0 errors, `trace_fidelity.py` PASS. Window 900-3000 s: 1.493 requests a second, mean TTFT 0.064 s (p50 0.049, p95 0.138, p99 0.243 s); never all 64 slots in use, no session waiting at 3000 s (measured, as row 1). Sessions arriving in the window (53): 49 finished, mean 295 s from arrival to the last reply (Continuum 340 s), median 154 s (199 s). The dropped 0.025 half would have held: 0.78 times Continuum's mean TTFT (derived) |

   Result of the check (`ALL DONE` 07:50:49 UTC, 2:50 AM ET; all four runs 0 errors and PASS): at 0.125 `unified`
   answers 1.37 times Continuum's requests a second at 0.72 times its mean TTFT (p95 13.1 vs 46.2 s, p99 16.7 vs
   211 s) and finishes 114 of the 256 sessions arriving in the window to 47; Continuum's median TTFT is the lower
   (0.89 vs 7.27 s), as on the 14B. At 0.025 neither fills the slots and both answer what the arrivals bring; `unified`
   has the lower TTFT at every statistic (mean 0.064 vs 0.082 s) and its sessions finish sooner (mean 295 vs 340 s
   from arrival). The 14B's check had the same shape (0.125: 1.59 times the requests a second, 8.11 vs 13.28 s;
   0.025: 0.097 vs 0.111 s).
4. **The rest of the sweep:** 21 runs in one runner, the 14B's order: 0.050 and 0.075 (five methods each), the three
   other methods at 0.125 and at 0.025 (lines appended to those points' `queue.txt` in their seeded order once the
   check's runner has exited), then 0.100 (five). K as the 14B's (99, 186, 276, 372 and 461). About 23 h
   (estimate). The author, about 07:33 UTC 2026-12-06: "start the sweep once it passes"; about 07:42 UTC: "just start
   the sweep" (step 3).
   Written and checked at 07:35 UTC, before the check's last run ended:
   `r050`, `r075` and `r100`'s `30B_FreeInference/points/n64_s0` by §4.15.1's block (`make_cell.py --model
   qwen3_30b_a3b --column swe-bench --cap 64 --seed 0 --study rate/r<tag> --sessions K --wall-s 3600`, then `RATE`
   set). Seeded orders: 0.050 `tokencake`, `vllm_lmcache`, `unified`, `continuum_lmcache`, `sglang_hicache`; 0.075
   `tokencake`, `continuum_lmcache`, `unified`, `vllm_lmcache`, `sglang_hicache`; 0.100 `continuum_lmcache`,
   `tokencake`, `vllm_lmcache`, `sglang_hicache`, `unified`. Against the 14B's points of the same rate,
   `settings.env` differs only in `MODEL_PROFILE`, `CAP`, `RUNS` and `POINT`, and each method's line only in the
   SGLang lines' `--max-total-tokens` (668,096 for `unified` and `sglang_hicache`; the vLLM lines take the pool from
   the profile). To append at 0.125 and at 0.025, in both points' seeded order: `sglang_hicache`, `vllm_lmcache`,
   `tokencake` (the same call reproduces each point's two check lines byte for byte, and the 14B's appended orders).
   A dry run of the append on copies of the two `queue.txt` (07:43 UTC) gave five lines each, the first two
   unchanged, and the new lines differ from `r050`'s only in `--trees`.

   The chain, started 07:43:30 UTC (pid 920300, output to `runner_30B.log`): it waits for the check's runner (pid
   883582) to end; if r025's `launcher.log` ends with `ALL DONE`, it appends the three lines at 0.125 and 0.025 (and
   makes their method folders), checks both points' `inputs.sha256`, and becomes the sweep's runner (exec) on the five
   points in the order r050, r075, r125, r025, r100. Otherwise it writes a `30B sweep chain:` line and launches
   nothing. Its two scripts, as run (scratch files; the chain's command line names no `run_baselines.sh` until the
   exec, so the append's runner guard does not see it):

   ```bash
   # chain_30b_sweep.sh: host, detached (setsid nohup bash chain_30b_sweep.sh >> $R/runner_30B.log 2>&1 < /dev/null &)
   AC=/home/wanhr/sglang/agent_cache
   R=$AC/evaluations/rate
   P=30B_FreeInference/points/n64_s0
   while kill -0 883582 2>/dev/null; do sleep 15; done
   sleep 5
   if ! tail -n 1 $R/r025/$P/launcher.log | grep -q "^ALL DONE 2026-12-0[67]"; then
     echo "30B sweep chain: pid 883582 ended without ALL DONE at $(date -u +%FT%TZ); sweep not launched"
     exit 1
   fi
   echo "30B sweep chain: pid 883582 ended with ALL DONE; appending at $(date -u +%FT%TZ)"
   bash stage2_30b_append.sh || { echo "30B sweep chain: the append stopped at $(date -u +%FT%TZ); sweep not launched"; exit 1; }
   echo "30B sweep chain: launching the sweep at $(date -u +%FT%TZ)"
   exec bash $AC/baselines/common/run_baselines.sh $R/r050/$P $R/r075/$P $R/r125/$P $R/r025/$P $R/r100/$P
   ```

   `stage2_30b_append.sh` stops unless no runner is alive (`pgrep -f '^bash .*[r]un_baselines.sh'`) and r025's
   `launcher.log` has `ALL DONE`; then, per point (r125 with K = 461, r025 with K = 99), it takes the seeded order
   (`random.Random("evaluations/rate/<tag>/30B_FreeInference/n64_s0").shuffle(make_cell.METHODS)`) and
   `make_cell.method_lines(profile("qwen3_30b_a3b"), "--trees,<K>,--read-timeout,14400")`, stops unless the point's
   two lines equal method_lines' and the methods to add are exactly `sglang_hicache`, `vllm_lmcache`, `tokencake`,
   makes their folders, appends their lines, and runs `sha256sum --quiet -c` on the point's `inputs.sha256`.
   Neither scratch script was kept; the chain's text is the block above. `evaluations/scripts/append_methods.py`,
   written on 2026-12-09 from the append, does the same: `python3 -B evaluations/scripts/append_methods.py --model
   qwen3_30b_a3b --cell 30B_FreeInference --cap 64`. Checked on 2026-12-14: its seeded order adds `sglang_hicache`,
   `vllm_lmcache` and `tokencake` at both points, in the order appended, and every line of both queues equals r050's
   but for `--trees`.

   ```bash
   # host: the sweep's launch by hand, if the chain did not run it (after the check's runner has exited and the
   # three lines are appended). After a preemption: delete the interrupted method's run folder, driver log and
   # launcher.log lines, note it here, and run the same command again (finished methods are skipped)
   R=/home/wanhr/sglang/agent_cache/evaluations/rate
   setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
     $R/r050/30B_FreeInference/points/n64_s0 $R/r075/30B_FreeInference/points/n64_s0 \
     $R/r125/30B_FreeInference/points/n64_s0 $R/r025/30B_FreeInference/points/n64_s0 \
     $R/r100/30B_FreeInference/points/n64_s0 >> $R/runner_30B.log 2>&1 < /dev/null &
   ```

   Expected: the check's last run ends about 07:52 UTC, then 21 runs of about 65.5 min (measured: the check's three
   finished runs took 64.3, 66.2 and 66.1 min), so `ALL DONE` about 06:50 UTC 2026-12-07 (1:50 AM ET Monday)
   (estimate). It printed `ALL DONE` at 06:25:36 UTC 2026-12-07 (1:25 AM ET): 21 runs in 22 h 34 min, 64.5 min a run
   (measured, `runner_30B.log`); the runner exited, and at 06:26 UTC the GPU had no process and 0 MiB in use.

   The chain ran as written: the check's runner printed `ALL DONE` at 07:50:49 UTC; at 07:51:05 UTC the chain
   appended the three lines at 0.125 and at 0.025 (each queue now five methods: r125 `unified`, `continuum_lmcache`,
   `sglang_hicache`, `vllm_lmcache`, `tokencake`; r025 `continuum_lmcache`, `unified`, `sglang_hicache`,
   `vllm_lmcache`, `tokencake`), both points' `inputs.sha256` verified, and it became the sweep's runner (pid 920300,
   in `results/.run_baselines.pid`); the first run launched at 07:51:06 UTC (2:51 AM ET). The new points'
   `inputs.sha256`, written at this launch, equal r025's: all 25 runs use the same trace and scripts. GPU unit
   unchanged (`GPU-dfe98332-...`), no other runner.

   | # | Rate | Method | Status |
   |---|---|---|---|
   | 1 | 0.050 | `tokencake` | done 08:54 UTC (64 min): 9,573 requests, 0 errors, `trace_fidelity.py` PASS (all 186 sessions started, 152 full, 34 cut by the wall cap; the server's 9,573 requests = the client's). Window 900-3000 s: 2.821 requests a second, mean TTFT 0.170 s (p50 0.151, p95 0.293, p99 0.592 s), 523 output tokens a second; never all 64 slots in use, no session waiting at 3000 s: it keeps up at 0.050 (the 14B's TokenCake did not: 1.63 a second, 8.69 s). Sessions arriving in the window (107): 97 finished, mean 455 s from arrival (measured, as the check's rows) |
   | 2 | 0.050 | `vllm_lmcache` | done 09:59 UTC (65 min): 10,052 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started, 168 full, 18 cut by the wall cap; the server's 10,052 requests = the client's). Window 900-3000 s: 2.890 requests a second, mean TTFT 0.133 s (p50 0.113, p95 0.233, p99 0.402 s), 546 output tokens a second; never all 64 slots in use, no session waiting at 3000 s: it keeps up (the 14B's: 2.51 a second, 4.91 s, saturating at the window's end). Sessions arriving in the window (107): 105 finished, mean 315 s from arrival (measured, as row 1) |
   | 3 | 0.050 | `unified` | done 11:04 UTC (64 min): 10,069 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started, 169 full, 17 cut by the wall cap). Window 900-3000 s: 2.895 requests a second, mean TTFT 0.071 s (p50 0.057, p95 0.153, p99 0.275 s), 547 output tokens a second; never all 64 slots in use, no session waiting at 3000 s (the 14B's: 2.77 a second, 1.13 s). Sessions arriving in the window (107): 105 finished, mean 310 s from arrival (measured, as row 1) |
   | 4 | 0.050 | `continuum_lmcache` | done 12:09 UTC (66 min): 9,652 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started, 158 full, 28 cut by the wall cap; the server's 9,652 requests = the client's). Window 900-3000 s: 2.859 requests a second, mean TTFT 0.111 s (p50 0.089, p95 0.220, p99 0.413 s), 534 output tokens a second; never all 64 slots in use, no session waiting at 3000 s. Sessions arriving in the window (107): 102 finished, mean 429 s from arrival (measured, as row 1) |
   | 5 | 0.050 | `sglang_hicache` | done 13:13 UTC (64 min): 10,070 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started, 169 full, 17 cut by the wall cap). Window 900-3000 s: 2.895 requests a second, mean TTFT 0.079 s (p50 0.064, p95 0.165, p99 0.299 s), 546.5 output tokens a second; never all 64 slots in use, no session waiting at 3000 s (the 14B's: 2.70 a second, 1.51 s). Sessions arriving in the window (107): 105 finished, mean 309 s from arrival (measured, as row 1) |
   | 6 | 0.075 | `tokencake` | done 14:17 UTC (64 min): 9,393 requests, 0 errors, `trace_fidelity.py` PASS (200 of 276 started, 137 full, 63 cut by the wall cap, 76 never started; the server's 9,393 requests = the client's). Window 900-3000 s: 2.758 requests a second (offered 4.19: the 14B point's `plot_rate_sweep.py` value, same trace, seed, K and arrivals, 0.0767 a second), mean TTFT 8.29 s (p50 4.11, p95 27.1, p99 40.0 s), 491 output tokens a second; all 64 slots in use from 1,980 s, 44 sessions waiting at 3000 s: the first 30B run that saturates (the 14B's TokenCake at 0.075: 1.32 a second, 16.0 s). Sessions arriving in the window (161): 77 finished; mean time to finish at least 1,031 s (counted to the wall cap: 279 s waiting for a slot, 752 s in service) |
   | 7 | 0.075 | `continuum_lmcache` | done 15:23 UTC (66 min): 10,304 requests, 0 errors, `trace_fidelity.py` PASS (230 of 276 started, 166 full, 64 cut by the wall cap, 46 never started; the server's 10,304 requests = the client's). Window 900-3000 s: 2.953 requests a second (offered 4.19, as row 6), mean TTFT 9.39 s (p50 0.680, p95 40.8, p99 191.7 s), 547 output tokens a second; all 64 slots in use from 2,100 s, 26 sessions waiting at 3000 s (the 14B's Continuum at 0.075: 1.77 a second, 12.8 s, p99 276 s). Sessions arriving in the window (161): 98 finished; mean time to finish at least 981 s (counted to the wall cap: 135 s waiting for a slot, 845 s in service) |
   | 8 | 0.075 | `unified` | done 16:27 UTC (64 min): 13,860 requests, 0 errors, `trace_fidelity.py` PASS (all 276 started, 229 full, 47 cut by the wall cap). Window 900-3000 s: 4.099 requests a second (offered 4.19, as row 6), mean TTFT 1.21 s (p50 0.218, p95 4.94, p99 7.55 s), 791 output tokens a second; never all 64 slots in use, no session waiting at 3000 s: it keeps up at 0.075, where TokenCake (row 6) and Continuum (row 7) saturate (the 14B's `unified` at 0.075: 2.89 a second, 6.72 s, slots full from 1,140 s). Sessions arriving in the window (161): 147 finished, mean 492 s from arrival, median 375 s (measured, as row 1) |
   | 9 | 0.075 | `vllm_lmcache` | done 17:33 UTC (65 min): 13,423 requests, 0 errors, `trace_fidelity.py` PASS (all 276 started, 218 full, 58 cut by the wall cap; the server's 13,423 requests = the client's). Window 900-3000 s: 3.957 requests a second (offered 4.19, as row 6), mean TTFT 2.18 s (p50 0.699, p95 9.10, p99 12.9 s), 755 output tokens a second; never all 64 slots in use, no session waiting at 3000 s: it keeps up, with 1.8 times `unified`'s mean TTFT (row 8: 1.21 s) (the 14B's vLLM + LMCache at 0.075: 1.78 a second, 19.1 s). Sessions arriving in the window (161): 139 finished, mean 556 s from arrival, median 409 s (measured, as row 1) |
   | 10 | 0.075 | `sglang_hicache` | done 18:37 UTC (64 min): 13,574 requests, 0 errors, `trace_fidelity.py` PASS (all 276 started, 223 full, 53 cut by the wall cap). Window 900-3000 s: 4.030 requests a second (offered 4.19, as row 6), mean TTFT 1.47 s (p50 0.215, p95 6.06, p99 8.83 s), 773 output tokens a second; never all 64 slots in use, no session waiting at 3000 s: it keeps up (the 14B's HiCache at 0.075: 1.15 a second, 20.7 s). Sessions arriving in the window (161): 143 finished, mean 522 s from arrival, median 386 s (measured, as row 1) |
   | 11 | 0.125 | `sglang_hicache` | done 19:42 UTC (64 min): 13,327 requests, 0 errors, `trace_fidelity.py` PASS (281 of 461 started, 217 full, 64 cut by the wall cap, 180 never started). Window 900-3000 s: 3.471 requests a second (offered 7.34, the 14B point's value: same arrivals, 0.1219 a second), mean TTFT 9.01 s (p50 7.53, p95 19.5, p99 29.4 s), 694 output tokens a second; all 64 slots in use from 840 s, 138 sessions waiting at 3000 s (`unified` at 0.125, step 3 row 1: 3.952 a second, 7.71 s, p99 16.7 s; the 14B's HiCache at 0.125: 0.78 a second, 34.0 s). Sessions arriving in the window (256): 93 finished (`unified` 114); mean time to finish at least 1,303 s (counted to the wall cap: 831 s waiting for a slot, 472 s in service) |
   | 12 | 0.125 | `vllm_lmcache` | done 20:47 UTC (65 min): 11,612 requests, 0 errors, `trace_fidelity.py` PASS (251 of 461 started, 187 full, 64 cut by the wall cap, 210 never started; the server's 11,612 requests = the client's). Window 900-3000 s: 2.835 requests a second (offered 7.34, as row 11), mean TTFT 14.75 s (p50 12.57, p95 33.9, p99 37.1 s), 550 output tokens a second; all 64 slots in use from 840 s, 169 sessions waiting at 3000 s (the 14B's vLLM + LMCache at 0.125: 1.42 a second, 26.9 s). Sessions arriving in the window (256): 67 finished; mean time to finish at least 1,425 s (counted to the wall cap: 992 s waiting for a slot, 433 s in service) |
   | 13 | 0.125 | `tokencake` | done 21:51 UTC (64 min): 8,944 requests, 0 errors, `trace_fidelity.py` PASS (194 of 461 started, 130 full, 64 cut by the wall cap, 267 never started; the server's 8,944 requests = the client's). Window 900-3000 s: 2.162 requests a second (offered 7.34, as row 11), mean TTFT 14.87 s (p50 12.19, p95 36.7, p99 56.4 s), 396 output tokens a second; all 64 slots in use from 720 s, 200 sessions waiting at 3000 s (the 14B's TokenCake at 0.125: 1.11 a second, 21.0 s). Sessions arriving in the window (256): 25 finished; mean time to finish at least 1,554 s (counted to the wall cap: 1,294 s waiting for a slot, 260 s in service) |
   | 14 | 0.025 | `sglang_hicache` | done 22:54 UTC (63 min): 5,343 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started, 87 full, 12 cut by the wall cap). Window 900-3000 s: 1.493 requests a second (offered 1.51), mean TTFT 0.066 s (p50 0.051, p95 0.138, p99 0.255 s), 277 output tokens a second; never all 64 slots in use, no session waiting at 3000 s. Ties `unified` (step 3 row 4: 0.064 s, p95 0.138, p99 0.243) (the 14B's HiCache at 0.025: 0.103 s). Sessions arriving in the window (53): 49 finished, mean 295 s from arrival, median 154 s (`unified` 295 and 154 s) (measured, as row 1) |
   | 15 | 0.025 | `vllm_lmcache` | done 23:59 UTC (65 min): 5,347 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started, 87 full, 12 cut by the wall cap; the server's 5,347 requests = the client's). Window 900-3000 s: 1.494 requests a second (offered 1.51), mean TTFT 0.104 s (p50 0.092, p95 0.185, p99 0.307 s), 278 output tokens a second; never all 64 slots in use, no session waiting at 3000 s. Keeps up, 0.04 s above `unified` on the mean (1.6 times its 0.064 s; p99 0.307 against 0.243) (the 14B's vLLM + LMCache at 0.025: 0.148 s). Sessions arriving in the window (53): 49 finished, mean 296 s from arrival, median 157 s (`unified` 295 and 154 s) (measured, as row 1) |
   | 16 | 0.025 | `tokencake` | done 01:02 UTC 2026-12-07 (63 min): 5,255 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started, 85 full, 14 cut by the wall cap; the server's 5,255 requests = the client's). Window 900-3000 s: 1.500 requests a second (offered 1.51), mean TTFT 0.096 s (p50 0.087, p95 0.168, p99 0.274 s), 279 output tokens a second; never all 64 slots in use, no session waiting at 3000 s. Keeps up, 0.03 s above `unified` on the mean (p99 0.274 against 0.243) (the 14B's TokenCake at 0.025: 0.131 s). Sessions arriving in the window (53): 49 finished, mean 318 s from arrival, median 171 s (`unified` 295 and 154 s) (measured, as row 1) |
   | 17 | 0.100 | `continuum_lmcache` | done 02:07 UTC 2026-12-07 (65 min; launched 01:02 UTC, the point's `inputs.sha256` equal to r025's): 10,286 requests, 0 errors, `trace_fidelity.py` PASS (229 of 372 started, 166 full, 63 cut by the wall cap, 143 never started; the server's 10,286 requests = the client's). Window 900-3000 s: 2.789 requests a second (offered 5.89, the 14B point's value: same arrivals, 0.0990 a second), mean TTFT 11.26 s (p50 0.902, p95 52.3, p99 263 s), 523 output tokens a second, 45.8 ms a decoded token; all 64 slots in use from 960 s, 102 sessions waiting at 3000 s: it saturates, as at 0.075 and 0.125 (2.953 and 2.876 a second, 9.39 and 10.64 s; the 14B's Continuum at 0.100: 1.71 a second, 13.4 s). Sessions arriving in the window (208): 67 finished; mean time to finish at least 1,325 s (counted to the wall cap: 738 s waiting for a slot, 587 s in service) |
   | 18 | 0.100 | `tokencake` | done 03:11 UTC 2026-12-07 (64 min): 9,365 requests, 0 errors, `trace_fidelity.py` PASS (201 of 372 started, 138 full, 63 cut by the wall cap, 171 never started; the server's 9,365 requests = the client's, so its one retried request reached the server once). Window 900-3000 s: 2.460 requests a second (offered 5.89), mean TTFT 12.22 s (p50 8.25, p95 33.8, p99 46.2 s), 449 output tokens a second, 58.5 ms a decoded token; all 64 slots in use from 1020 s, 123 sessions waiting at 3000 s: it saturates, as at 0.075 and 0.125 (2.758 and 2.162 a second, 8.29 and 14.87 s; the 14B's TokenCake at 0.100: 1.11 a second, 20.7 s). Sessions arriving in the window (208): 54 finished; mean time to finish at least 1,305 s (counted to the wall cap: 841 s waiting for a slot, 464 s in service) |
   | 19 | 0.100 | `vllm_lmcache` | done 04:16 UTC 2026-12-07 (65 min): 11,689 requests, 0 errors, `trace_fidelity.py` PASS (246 of 372 started, 184 full, 62 cut by the wall cap, 126 never started; the server's 11,689 requests = the client's). Window 900-3000 s: 3.213 requests a second (offered 5.89), mean TTFT 11.39 s (p50 6.68, p95 33.0, p99 39.0 s), 614 output tokens a second, 26.1 ms a decoded token; all 64 slots in use from 1560 s, 91 sessions waiting at 3000 s: it saturates, between its 0.075 (3.957 a second, 2.18 s, the slots never all in use) and its 0.125 (2.835 a second, 14.75 s); the 14B's vLLM + LMCache at 0.100: 1.52 a second, 24.4 s. Sessions arriving in the window (208): 88 finished; mean time to finish at least 1,120 s (counted to the wall cap: 523 s waiting for a slot, 597 s in service). `plot_rate_prefill_decode.py`: 2,186 prompt tokens computed and 614 output tokens a second, 97.0% of the prompt tokens cached; on average 15.6 requests running and 36.1 waiting, its GPU KV cache 65.8% used |
   | 20 | 0.100 | `sglang_hicache` | done 05:21 UTC 2026-12-07 (65 min): 12,989 requests, 0 errors, `trace_fidelity.py` PASS (277 of 372 started, 214 full, 63 cut by the wall cap, 95 never started). Window 900-3000 s: 3.792 requests a second (offered 5.89), mean TTFT 6.98 s (p50 5.84, p95 17.3, p99 26.3 s), 744 output tokens a second, 31.2 ms a decoded token; all 64 slots in use from 1740 s, 63 sessions waiting at 3000 s: it saturates, between its 0.075 (4.030 a second, 1.47 s, the slots never all in use) and its 0.125 (3.471 a second, 9.01 s); the 14B's HiCache at 0.100: 0.85 a second, 30.4 s. Of the four methods finished at 0.100 it serves the most and has the lowest mean, p95 and p99 (next, vLLM + LMCache: 3.213 a second, 11.39 s, p99 39.0 s); Continuum has the lowest median (0.902 s). Sessions arriving in the window (208): 115 finished; mean time to finish at least 982 s (counted to the wall cap: 366 s waiting for a slot, 617 s in service). `plot_rate_prefill_decode.py`: 3,712 prompt tokens computed and 738 output tokens generated a second (the 744 above counts the output of the requests sent in the window), 95.7% of the prompt tokens cached (vLLM + LMCache 97.0%); on average 23.7 requests running and 26.0 waiting, its GPU KV cache 97.2% used |
   | 21 | 0.100 | `unified` | done 06:25 UTC 2026-12-07 (64 min), the sweep's last run: 14,701 requests, 0 errors, `trace_fidelity.py` PASS (299 of 372 started, 235 full, 64 cut by the wall cap, 73 never started). Window 900-3000 s: 4.139 requests a second (offered 5.89), mean TTFT 6.16 s (p50 5.72, p95 12.6, p99 16.4 s), 815 output tokens a second, 27.7 ms a decoded token; all 64 slots in use from 1740 s, 50 sessions waiting at 3000 s: it saturates, and answers more requests a second than at 0.075 (4.099, the slots never all in use) or at 0.125 (3.952, 7.71 s); the 14B's `unified` at 0.100: 2.75 a second, 7.77 s. Sessions arriving in the window (208): 136 finished; mean time to finish at least 867 s (counted to the wall cap: 239 s waiting for a slot, 628 s in service). `plot_rate_prefill_decode.py`: 2,435 prompt tokens computed and 813 output tokens generated a second (the 815 above: the output of the requests sent in the window), 97.5% of the prompt tokens cached; on average 22.9 requests running and 24.4 waiting, its GPU KV cache 96.7% used |

   **Rate 0.050 complete, 13:13 UTC (8:13 AM ET).** Every run had 0 errors and passes `trace_fidelity.py`. All five
   keep up: none ever has all 64 slots in use and no session waits at 3000 s, so the five serve the same load (2.82 to
   2.90 requests a second) and differ in TTFT and in session time. On the 14B at this rate three of the baselines
   saturated (vLLM + LMCache, Continuum, TokenCake); on the 30B none does. Window 900-3000 s (measured,
   `plot_rate_ttft.py` and `plot_rate_session_time.py --partial`; decode time per token from each run's
   `client.jsonl`, requests sent in the window, (latency - TTFT) / (output tokens - 1)):

   | Method | Requests a second | Mean TTFT s | p50 | p95 | p99 | Sessions finished of 107 | Mean session s | Decode ms a token |
   |---|---|---|---|---|---|---|---|---|
   | `unified` | 2.895 | 0.071 | 0.057 | 0.153 | 0.275 | 105 | 310 | 14.1 |
   | `sglang_hicache` | 2.895 | 0.079 | 0.064 | 0.165 | 0.299 | 105 | 309 | 14.0 |
   | `vllm_lmcache` | 2.890 | 0.133 | 0.113 | 0.233 | 0.402 | 105 | 315 | 14.1 |
   | `continuum_lmcache` | 2.859 | 0.111 | 0.089 | 0.220 | 0.413 | 102 | 429 | 25.7 |
   | `tokencake` | 2.821 | 0.170 | 0.151 | 0.293 | 0.592 | 97 | 455 | 26.7 |

   `unified` has the lowest TTFT at every statistic; HiCache is 0.008 s behind on the mean. Session times split by
   decode speed, not by TTFT: Continuum and TokenCake take about 26 ms an output token against 14 ms for the other
   three, so a turn (189 output tokens on average) takes 4.9 to 5.1 s against 2.7 to 2.8 s, and their sessions run 120 to
   145 s longer. The baselines run their frozen default configuration (`baselines/FROZEN.md`); the decode gap is a
   property of those engines here, not tuned or examined further.

   **Rate 0.075 complete, 18:37 UTC (1:37 PM ET).** Every run had 0 errors and passes `trace_fidelity.py`. Three
   methods keep up (`unified`, HiCache, vLLM + LMCache: never all 64 slots in use, no session waiting at 3000 s) and
   two saturate (Continuum, TokenCake). On the 14B at this rate all five saturated, `unified` at 2.89 requests a second
   and the four baselines at 1.15 to 1.78. Window 900-3000 s (measured, as the 0.050 table; offered 4.19 requests a
   second; a mean session time marked "at least" counts unfinished sessions to the wall cap):

   | Method | Requests a second | Mean TTFT s | p50 | p95 | p99 | All 64 slots in use from | Sessions finished of 161 | Mean session s | Decode ms a token |
   |---|---|---|---|---|---|---|---|---|---|
   | `unified` | 4.099 | 1.21 | 0.218 | 4.94 | 7.55 | never | 147 | 492 | 26.0 |
   | `sglang_hicache` | 4.030 | 1.47 | 0.215 | 6.06 | 8.83 | never | 143 | 522 | 27.5 |
   | `vllm_lmcache` | 3.957 | 2.18 | 0.699 | 9.10 | 12.9 | never | 139 | 556 | 27.1 |
   | `continuum_lmcache` | 2.953 | 9.39 | 0.680 | 40.8 | 191.7 | 2,100 s | 98 | at least 981 | 43.6 |
   | `tokencake` | 2.758 | 8.29 | 4.11 | 27.1 | 40.0 | 1,980 s | 77 | at least 1,031 | 55.0 |

   `unified` has the most requests a second, the lowest mean, p95 and p99, and the most sessions finished; HiCache's
   median is 0.003 s under `unified`'s (a tie). Against HiCache, the nearest, `unified`'s mean is 17% lower (1.21 to
   1.47 s) and its p99 15% lower (7.55 to 8.83 s); against vLLM + LMCache 44% and 42%. Of the two that saturate,
   Continuum serves more (2.95 to 2.76 a second) and has the lower median, with the longest tail of the five (p99
   192 s). Decode slows with the larger batches (14 ms a token at 0.050 for the three that keep up, 26 to 27.5 ms
   here) and stays slowest for Continuum and TokenCake.

   **Rate 0.125 complete, 21:51 UTC (4:51 PM ET).** Every run had 0 errors and passes `trace_fidelity.py` (`unified`
   and Continuum are step 3's check runs). All five saturate: every one has all 64 slots in use from minute 12 to 14,
   with 118 to 200 sessions waiting at 3000 s, so the requests a second are each method's capacity under this load.
   Window 900-3000 s (measured, as the 0.050 table; offered 7.34 requests a second; every mean session time counts
   unfinished sessions to the wall cap, a lower bound, since under half of each method's sessions finished):

   | Method | Requests a second | Mean TTFT s | p50 | p95 | p99 | All 64 slots in use from | Sessions finished of 256 | Mean session s, at least | Decode ms a token |
   |---|---|---|---|---|---|---|---|---|---|
   | `unified` | 3.952 | 7.71 | 7.27 | 13.1 | 16.7 | 840 s | 114 | 1,188 | 27.4 |
   | `sglang_hicache` | 3.471 | 9.01 | 7.53 | 19.5 | 29.4 | 840 s | 93 | 1,303 | 31.7 |
   | `continuum_lmcache` | 2.876 | 10.64 | 0.889 | 46.2 | 210.6 | 720 s | 47 | 1,520 | 46.4 |
   | `vllm_lmcache` | 2.835 | 14.75 | 12.57 | 33.9 | 37.1 | 840 s | 67 | 1,425 | 24.8 |
   | `tokencake` | 2.162 | 14.87 | 12.19 | 36.7 | 56.4 | 720 s | 25 | 1,554 | 64.0 |

   `unified` serves the most (14% more than HiCache, 37% more than Continuum, 39% more than vLLM + LMCache, 83% more
   than TokenCake), has the lowest mean, p95 and p99, and finishes the most sessions; Continuum has the lowest median
   (0.889 s against 7.27) and the longest tail (p99 211 s). HiCache is the strongest baseline here, the weakest on the
   14B at this rate (0.78 requests a second, 34.0 s); on the 14B `unified` served 2.68 a second (8.11 s), 1.59 times
   the best baseline (Continuum, 1.68), and on the 30B 1.14 times the best (HiCache).

   **Rate 0.025 complete, 01:02 UTC 2026-12-07 (8:02 PM ET 2026-12-06).** Every run had 0 errors and passes
   `trace_fidelity.py` (`unified` and Continuum are step 3's check runs). All five keep up: none ever has all 64 slots
   in use and no session waits at 3000 s; they serve 1.49 to 1.51 requests a second against 1.51 offered. Window
   900-3000 s (measured, as the 0.050 table, in its method order):

   | Method | Requests a second | Mean TTFT s | p50 | p95 | p99 | Sessions finished of 53 | Mean session s | Decode ms a token |
   |---|---|---|---|---|---|---|---|---|
   | `unified` | 1.493 | 0.064 | 0.049 | 0.138 | 0.243 | 49 | 295 | 8.5 |
   | `sglang_hicache` | 1.493 | 0.066 | 0.051 | 0.138 | 0.255 | 49 | 295 | 8.4 |
   | `vllm_lmcache` | 1.494 | 0.104 | 0.092 | 0.185 | 0.307 | 49 | 296 | 8.2 |
   | `continuum_lmcache` | 1.509 | 0.082 | 0.069 | 0.158 | 0.280 | 49 | 340 | 12.9 |
   | `tokencake` | 1.500 | 0.096 | 0.087 | 0.168 | 0.274 | 49 | 318 | 10.4 |

   `unified` has the lowest TTFT at every statistic, and HiCache ties it (0.002 s behind on the mean, the same p95,
   0.012 s on p99); the other three are 0.018 to 0.040 s behind on the mean. Session times split by decode speed, as
   at 0.050: `unified`, HiCache and vLLM + LMCache decode at 8.2 to 8.5 ms a token and their sessions average 295 to
   296 s; TokenCake decodes at 10.4 ms (318 s) and Continuum at 12.9 ms (340 s). On the 14B at this rate the five tied
   as well, at 0.097 (`unified`) to 0.148 s (vLLM + LMCache) mean TTFT.

   **Rate 0.100 complete, 06:25 UTC 2026-12-07 (1:25 AM ET).** Every run had 0 errors and passes `trace_fidelity.py`.
   All five saturate: each has all 64 slots in use from minute 16 to 29 (Continuum 960 s, TokenCake 1,020 s, vLLM +
   LMCache 1,560 s, `unified` and HiCache 1,740 s), with 50 to 123 sessions waiting at 3000 s. Window 900-3000 s
   (measured, as the 0.050 table; offered 5.89 requests a second; every mean session time counts unfinished sessions
   to the wall cap, a lower bound):

   | Method | Requests a second | Mean TTFT s | p50 | p95 | p99 | All 64 slots in use from | Sessions finished of 208 | Mean session s, at least | Decode ms a token |
   |---|---|---|---|---|---|---|---|---|---|
   | `unified` | 4.139 | 6.16 | 5.72 | 12.6 | 16.4 | 1,740 s | 136 | 867 | 27.7 |
   | `sglang_hicache` | 3.792 | 6.98 | 5.84 | 17.3 | 26.3 | 1,740 s | 115 | 982 | 31.2 |
   | `vllm_lmcache` | 3.213 | 11.39 | 6.68 | 33.0 | 39.0 | 1,560 s | 88 | 1,120 | 26.1 |
   | `continuum_lmcache` | 2.789 | 11.26 | 0.902 | 52.3 | 263.0 | 960 s | 67 | 1,325 | 45.8 |
   | `tokencake` | 2.460 | 12.22 | 8.25 | 33.8 | 46.2 | 1,020 s | 54 | 1,305 | 58.5 |

   `unified` serves the most (9% more than HiCache, 29% more than vLLM + LMCache, 48% more than Continuum, 68% more
   than TokenCake), has the lowest mean, p95 and p99, and finishes the most sessions; Continuum has the lowest median
   (0.902 s against 5.72) and the longest tail (p99 263 s). Against HiCache, the nearest, `unified`'s mean is 12%
   lower (6.16 to 6.98 s) and its p99 38% lower (16.4 to 26.3 s). `unified`'s 4.139 a second is the most it served at
   any rate (0.075: 4.099, keeping up; 0.125: 3.952); each baseline's lies between its 0.075 and 0.125 runs but
   Continuum's, under both (2.953 and 2.876). In `n64_s0_compare.png`'s prefix bars (whole run; step 6), 8.6% of
   TokenCake's returning turns and 3.2% of HiCache's found no cached prefix (3,265 and 1,165 uncached prompt tokens a
   returning turn), against 0.9 to 1.2% (585 to 663) for the other three. On the 14B at this rate `unified` served
   2.75 a second (7.77 s), 1.61 times the best baseline (Continuum, 1.71); on the 30B 1.09 times the best (HiCache).
5. **Figures:** the 14B's eight figures, drawn for the 30B into `evaluations/rate/figures_30B/` (the file names carried
   no cell, so each sweep had its own folder; since 2026-12-09 `evaluations/rate/figures/30B_FreeInference/`, each
   name starting with the cell: "The figures, a folder a cell" at the end).

   The TTFT and session-time figures (`plot_rate_ttft.py`, `plot_rate_session_time.py`) took `--cell` and `--cap`
   already. At the author's request (about 22:10 UTC 2026-12-06) they were drawn at 22:13 UTC from the 17 runs finished
   then (0.050, 0.075 and 0.125 complete, 0.025 with `unified` and Continuum, no 0.100): `ttft_vs_rate_s0`,
   `ttft_p95_vs_rate_s0`, `ttft_p99_vs_rate_s0`, `ttft_vs_throughput_s0` and `session_time_vs_rate_s0` (`.png`, `.pdf`,
   `.csv`), titled "(interim)". The TTFT figures leave 0.100 as a gap; the session-time figure has no 0.100 on its axis
   and joins 0.075 to 0.125 directly, so its lines there are no measurement. At 0.125 the mean-TTFT markers of vLLM +
   LMCache and TokenCake overlap (14.75 and 14.87 s).

   `plot_rate_sweep.py`, generalized at the author's request (about 22:25 UTC): it takes `--cell` and `--cap` (by
   default the 14B's sweep, `14B_FreeInference` at 48). Its pilot cell, drawn right of a dotted line until the author
   had it removed on 2026-12-07 (the 14B section's "Two panels"), was `evaluations/headline/<cell>` at the sweep's cap;
   the 30B has no headline cell, so its `rate_sweep_s0` never had those markers (the knee pilot's cap-64 run,
   `results/eval_qwen3_30b_knee/`, is `unified` alone with a 40 min wall cap). All three scripts then defaulted
   `--out` to `evaluations/rate/figures_<model>` (`plot_rate_sweep.figures_dir`: the cell's part before its first
   `_`), following
   the author's rename of `figures/` to `figures_14B/`. Checked: the 20 files of the 14B's seven figures, redrawn by the
   changed scripts, equal those the unchanged scripts drew and those in `figures_14B/`, byte for byte, the PDFs but for
   their creation date. `rate_sweep_s0` (`.png`, `.pdf`, `.csv`) and `rate_sweep_tokens_s0` (`.png`, `.pdf`) were drawn
   at 22:32 UTC from the same 17 runs. All seven were redrawn at 01:03 UTC 2026-12-07 from the 20 runs then finished
   (every rate complete but 0.100, which has none yet; titles still "(interim)"). `plot_rate_session_time.py` had left
   "(interim)" off its title at that draw: it checked only the rates it draws, and 0.100 has no run to draw. It now
   checks every point (fixed and redrawn at 01:06 UTC); its 14B figure, redrawn, equals `figures_14B/`'s (the PDF but
   for its creation date). `rate_sweep_s0` went to two panels at the author's request (the 14B section's "Two
   panels"); all seven were redrawn at 02:09 UTC from the 21 runs then finished (0.100 with Continuum), and at 03:13 UTC
   from 22 (TokenCake added at 0.100). The eighth, `prefill_decode_vs_rate_s0` (the 14B section's "Prefill and
   decode"), was first drawn at 03:54 UTC from the same 22: every log-to-client ratio within 2%, no `CHECK:` line. All
   eight were redrawn at 04:19 UTC from 23 (vLLM + LMCache added at 0.100), at 05:22 UTC from 24 (HiCache added at
   0.100; no `CHECK:` line), and for the last time at 06:27 UTC from all 25 (`unified` added at 0.100), without
   `--partial`: no title says "(interim)" any more, and no `partial:` or `CHECK:` line. In the eighth figure vLLM +
   LMCache's markers at 0.125 (1,863 and 550 tokens a second) lie under Continuum's diamonds (1,784 and 537), as at
   the 14B's 0.075 decode (320 and 323); its line leads to them. Redraw all eight (about a minute):

   ```bash
   # host: the 30B's eight rate-sweep figures, drawn in the container as the host user into
   # evaluations/rate/figures/30B_FreeInference (figures_30B until 2026-12-09)
   docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'ulimit -v 4000000; X="--cell 30B_FreeInference --cap 64"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_sweep.py $X; for a in "" "--stat p95" "--stat p99" "--x throughput"; do nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_ttft.py $a $X; done; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_session_time.py $X; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_prefill_decode.py $X'
   ```
   -> seven `rates ...; wrote .../figures/30B_FreeInference/30B_FreeInference_<name>...` lines, each after its table
   (all but the first say "25 runs"), and no `partial:` or `CHECK:` line. While the sweep ran, `--partial` also drew
   the rates still missing a
   method and titled the figures "(interim)".

   **Prefill and decode on the 30B** (`prefill_decode_vs_rate_s0`, read as the 14B section's "Prefill and decode";
   window 900-3000 s; every log-to-client ratio within 0.15%):

   | Prompt tokens computed · output tokens a second | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
   |---|---|---|---|---|---|
   | `unified` | 912 · 277 | 1,719 · 547 | 2,456 · 780 | 2,435 · 813 | 2,316 · 795 |
   | `sglang_hicache` | 912 · 277 | 1,720 · 547 | 2,413 · 761 | 3,712 · 738 | 4,394 · 686 |
   | `continuum_lmcache` | 883 · 282 | 1,632 · 536 | 1,870 · 545 | 1,728 · 526 | 1,784 · 537 |
   | `vllm_lmcache` | 876 · 278 | 1,650 · 546 | 2,613 · 748 | 2,186 · 614 | 1,863 · 550 |
   | `tokencake` | 885 · 280 | 1,666 · 522 | 7,113 · 486 | 9,613 · 447 | 10,295 · 396 |

   At 0.025 and 0.050 the five compute and decode what is offered, within 6% of each other. `unified` decodes the
   most from 0.075 on (780 to 813 tokens a second), with 97.4 to 97.6% of the prompt tokens cached. TokenCake loses
   cache hits from 0.075 (cached share 0.87, 0.81 and 0.78 at 0.075, 0.100 and 0.125), computes 2.9 to 4.4 times
   `unified`'s prefill and decodes the least (396 to 486). HiCache keeps 95 to 97% of the prompt tokens cached (0.974,
   0.957 and 0.947), so it computes 1.0, 1.5 and 1.9 times `unified`'s prefill and decodes 2%, 9% and 14% less; on the
   14B its share fell to 0.66, 0.52 and 0.48 at the same rates, and it computed 5.4 to 6.8 times `unified`'s. vLLM +
   LMCache keeps its hits (97.0 to 97.2%), but at 0.100 and 0.125 it runs 15.6 and 13.7 requests at once with 36 and
   41 waiting and its GPU KV cache 66 and 60% used (the other four: 22 to 27 running, 96 to 97% used), so it decodes
   614 and 550 tokens a second in all, though each of its requests decodes fastest (26.1 and 24.8 ms a token).
   Continuum computes the least prefill once it saturates (1,728 to 1,870) and decodes 526 to 545 tokens a second, at
   43.6 to 46.4 ms a token.
6. **Per-rate tables and figures** (§4.15.4, as the 14B's; written 06:28 to 06:33 UTC 2026-12-07, after `ALL DONE`,
   CPU only): in each point folder `cell_summary.csv` and `session_summary.csv`; in each rate folder
   `trace_fidelity_s0.csv`; in each rate's `30B_FreeInference/figures/` `n64_s0_ttft_over_time` (`.png`, `.pdf`,
   `.csv`), five `n64_s0_timeline_<method>.png` and `n64_s0_compare` (`.png`, `.csv`). All 25 runs pass: 0 errors, no
   `NOT CLEAN` or `CHECK` line, `PASS` on every `trace_fidelity.py` row, and the expected `WALL CAP` line at each rate.

   `plot_ttft_over_time.py`'s two titles were too long for the 30B's model name (the second, which it drew anyway, ran
   off the figure). It now also tries "<model>, <bench>, 64 slots: TTFT over the run" (the 30B's fits), and draws
   the last at 11 and then 10 points if none fits at 12. A title that fit before is drawn as before: the 14B's 0.100
   figure, redrawn, equals `r100/14B_FreeInference/figures/`'s byte for byte (the PDF but for its creation date). The
   headline cells' figures were drawn on 2026-12-03, before the script's titles changed from "128 sessions at once" to
   "128 session slots" on 2026-12-04, so a redraw would change their titles (checked on cap 128 with the script before
   this change; that figure was then drawn again with the script of 2026-12-03, and equals the committed PNG).

   ```bash
   # host: the 30B's per-rate tables and trace checks (CPU only, about a minute)
   cd /home/wanhr/sglang/agent_cache && for r in r025 r050 r075 r100 r125; do
     P=evaluations/rate/$r/30B_FreeInference/points/n64_s0
     nice -n 19 ionice -c3 python3 -B evaluations/scripts/cell_summary.py $P --csv
     nice -n 19 ionice -c3 python3 -B evaluations/scripts/session_summary.py $P --csv
     nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py evaluations/rate/$r/30B_FreeInference --seed 0 --csv
   done
   ```
   -> per rate a `cell_summary.py` table ending in `WALL CAP: [...] finished fewer than K sessions before the wall
   cap (load, not an error)`, a `session_summary.py` table, and five `trace_fidelity.py` rows, each `PASS`, then
   `wrote .../trace_fidelity_s0.csv`. No `NOT CLEAN` or `CHECK` line.

   ```bash
   # host: the 30B's per-rate figures, drawn in the container as the host user (about 3 min)
   docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'for r in r025 r050 r075 r100 r125; do P=evaluations/rate/$r/30B_FreeInference/points/n64_s0; python3 -B evaluations/scripts/plot_ttft_over_time.py $P; python3 -B evaluations/scripts/timeline_point.py $P; python3 -B evaluations/scripts/compare_point.py $P; done'
   ```
   -> per rate `wrote .../n64_s0_ttft_over_time.png, .pdf and .csv`, five `wrote .../n64_s0_timeline_<method>.png:
   ...` lines and `cut: minute 50; common requests ...; wrote .../n64_s0_compare.png and .csv`.

### The 30B sweep's result (25 runs, done 2026-12-07 06:25 UTC)

Every run had 0 errors and passes `trace_fidelity.py`. Window 900-3000 s
(`figures/30B_FreeInference/30B_FreeInference_rate_sweep_s0.csv`), requests answered a second / mean TTFT in seconds,
the rows in the order of the 0.125 column as in the 14B's table:

| Method | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| Offered | 1.51 | 2.80 | 4.19 | 5.89 | 7.34 |
| `unified` | 1.49 / 0.064 | 2.90 / 0.071 | 4.10 / 1.21 | 4.14 / 6.16 | 3.95 / 7.71 |
| `sglang_hicache` | 1.49 / 0.066 | 2.90 / 0.079 | 4.03 / 1.47 | 3.79 / 6.98 | 3.47 / 9.01 |
| `continuum_lmcache` | 1.51 / 0.082 | 2.86 / 0.111 | 2.95 / 9.39 | 2.79 / 11.3 | 2.88 / 10.6 |
| `vllm_lmcache` | 1.49 / 0.104 | 2.89 / 0.133 | 3.96 / 2.18 | 3.21 / 11.4 | 2.84 / 14.8 |
| `tokencake` | 1.50 / 0.096 | 2.82 / 0.170 | 2.76 / 8.29 | 2.46 / 12.2 | 2.16 / 14.9 |

- **0.025 and 0.050:** all five keep up (never all 64 slots in use, no session waiting at 3,000 s) and answer what is
  offered. `unified` has the lowest TTFT at every statistic (HiCache ties its p95 at 0.025), HiCache within 0.008 s
  of it on the mean, the other three 0.018 to 0.099 s behind. On the 14B three baselines saturated at 0.050.
- **0.075:** `unified`, HiCache and vLLM + LMCache keep up (mean TTFT 1.21, 1.47 and 2.18 s); Continuum and TokenCake
  fill their slots from minutes 35 and 33 and answer 2.95 and 2.76 requests a second. On the 14B all five saturated
  here.
- **0.100 and 0.125:** all five saturate (slots full from minutes 12 to 29). `unified` answers 3.95 to 4.14 requests
  a second, 1.09 to 1.68 times the baselines' at 0.100 and 1.14 to 1.83 times at 0.125, with a mean TTFT of 6.2 to
  7.7 s against 7.0 to 14.9 s and a p99 of 16.4 to 16.7 s against 26.3 to 263 s. Continuum has the lowest median
  TTFT (0.89 to 0.90 s; `unified` 5.7 to 7.3 s) but a p99 of 211 to 263 s. At 0.125, 118 sessions wait for a slot
  at 3,000 s with `unified`, 138 to 200 with the baselines.
- **Against the 14B:** `unified` leads at every saturated rate on both models, by less on the 30B: 1.09 and 1.14
  times the best baseline at 0.100 and 0.125 (14B: 1.61 and 1.59, both over Continuum). The best baseline changes:
  HiCache, the weakest on the 14B from 0.075 on (0.78 to 1.15 requests a second), is the strongest on the 30B (3.47
  to 4.03), where it keeps 95 to 97% of its prompt tokens cached (14B: 48 to 66%; step 5's "Prefill and decode on
  the 30B").

## GAIA and Terminal-Bench (EVAL_PLAN.md §4.16), caps decided 2026-12-09

The author chose the two new columns on 2026-12-08 (D4), and on 2026-12-09 decided each cell's cap and the rates
(`EVAL_PLAN.md` §4.16, §4.16.3): `14B_GAIA` 32, `14B_TerminalBench` 48, `30B_GAIA` 40, `30B_TerminalBench` 64; the
five rates 0.025 to 0.125 in every cell, no 0.175 or 0.250; an optional 0.0375 for the two 14B cells, decided after
their stage 1. Order (the author): `14B_GAIA` first, with `unified` and `continuum_lmcache` at 0.125 and 0.025 before
the rest. The traces are `data/eval/openhands_gaia.programs.jsonl.gz` and `data/eval/terminal_bench.programs.jsonl.gz`
(built on the box 2026-12-08, identical to the laptop's, §4.16.1).

GPU unit: `GPU-2eb1bb10-d60c-8de3-8829-efc16d740cba` (2026-12-09 01:54 UTC, at `14B_GAIA`'s launch). The SWE-bench
sweeps above ran on `GPU-dfe98332`; the box was preempted twice on 2026-12-08 and came back on another H200 each time.

Before this cell: test runs of `14B_GAIA` at caps 16 and 32 (`results/eval_knee_14B_GAIA/README.md`), and a check of
`unified` at 0.125 with cap 48 that the author stopped after 22 min when choosing cap 32 (moved to
`results/eval_r125_check/14B_GAIA/`, with its runner log). The same request had written `unified`-only 0.125 points
for the two Terminal-Bench cells at caps 48 and 64; they never ran and were moved to
`results/eval_r125_check/14B_TerminalBench/` and `30B_TerminalBench/` (2026-12-09), so §4.16.4 can write those
cells' points.

The launch chains named below ran from `/home/wanhr/agent_cache_dev/gaia_tb_knee/`, outside the repository. Copies,
byte for byte, are kept as records in `launchers/`, whose README says what each one ran. They name that folder and the
runner pids of 2026-12-09, so they do not run elsewhere. A reproduction writes its own points the same way
(`make_cell.py`, as §4.15.1's and §4.16.4's blocks did, then `RATE=...`) and runs `baselines/common/run_baselines.sh`
on those; on the committed points it runs nothing, since their `manifest.txt` lists every method.

### 14B_GAIA (cap 32), stopped

Superseded at 04:06 UTC when the author tried cap 48, then chose it (about 06:20 UTC, below). The two runs at 0.125 below were moved to `results/eval_cap32_14B_GAIA/r125/14B_GAIA/` (manifest paths rewritten; `trace_fidelity.py` PASS there); the unrun cap-32 points at 0.025 to 0.100 were deleted.


**Status:** launched 2026-12-09 01:54:48 UTC (8:54 PM ET) by `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_14b_gaia.sh`
(copy: `launchers/chain_14b_gaia.sh`; output `runner_14B_GAIA.log`): the pair at 0.125 then 0.025; when r025's
`launcher.log` ends with `ALL DONE` it runs `append_methods.py` (the copy in
`/home/wanhr/agent_cache_dev/gaia_tb_knee/append_rest.py`, identical to `evaluations/scripts/append_methods.py` by
`diff` on 2026-12-14, so not copied) and execs the runner on r125, r025, r050, r075 and r100.
**Goal:** `EVAL_PLAN.md` §4.16.5 and §4.16.6 on `14B_GAIA`.
**Runs on:** the H200, one run at a time; points by §4.16.4's blocks
**Touches:** `r<rate>/14B_GAIA/` (five points), `runner_14B_GAIA.log`, `/mnt/ssd`
**Takes:** 25 runs of about 65 min: the pair about 4.3 h (done about 06:15 UTC), then 21 runs, about 22.8 h
**Expected result:** the pair meets §4.16.5's table: `unified` at 0.125 within 10% of 0.93 requests a second with all
32 slots in use, and at 0.025 both keep up; then 21 more `DONE` lines with `errors 0`, and `ALL DONE` near 05:00 UTC
2026-12-10 (estimate: 25 runs of 65 min from 01:55 UTC).
**If it differs:** §4.16.5 and §4.16.6.
**Expected lessons:** §4.16.5's.

Points, written 01:54 UTC: r125 (K 461: `unified`, `continuum_lmcache`), r025 (K 99: `continuum_lmcache`, `unified`),
r050 (K 186: `continuum_lmcache`, `tokencake`, `vllm_lmcache`, `sglang_hicache`, `unified`), r075 (K 276: `unified`,
`sglang_hicache`, `vllm_lmcache`, `tokencake`, `continuum_lmcache`), r100 (K 372: `tokencake`, `vllm_lmcache`,
`continuum_lmcache`, `sglang_hicache`, `unified`). Each `settings.env` equals the SWE-bench cell's point of the same
rate but for `TRACE`, `CAP`, `RUNS` and `POINT`, and each method's line equals that point's (diff, 01:54 UTC). The
append's dry run (01:54 UTC): r125 gets `sglang_hicache`, `tokencake`, `vllm_lmcache`; r025 `vllm_lmcache`,
`sglang_hicache`, `tokencake`; the existing two lines of each equal `make_cell.method_lines`'.

| Rate | Method | Status |
|---|---|---|
| 0.125 | `unified` | done 02:57 UTC, 3,564 requests, 0 errors, `trace_fidelity.py` PASS (194 of 461 started, 164 full, 30 cut, 267 never started); all 32 slots in use from 360 s; window 900-3000 s: 0.938 requests a second (expected 0.93, §4.16), mean TTFT 16.07 s (expected 16.0), decode 16.45 s, 40.7 ms an output token, prompt 36,603 tokens, 1,763 uncached; 1 of 866 SSD read dispatches refused host room (0.1%). Ten-minute bins 900-3300 s: 0.867, 1.060, 0.967, 0.778 requests a second at mean prompts of 37.4K, 34.8K, 35.9K and 40.2K tokens; minutes 40-50 (0.788) are 31% under minutes 30-40 (1.135), whose prompts were 26% shorter (32.6K against 41.1K): the mix, not refused reads |
| 0.125 | `continuum_lmcache` | done 04:01 UTC, 2,936 requests, 0 errors, `trace_fidelity.py` PASS (166 of 461 started, 135 full, 31 cut, 295 never started); all 32 slots in use from 360 s; window 900-3000 s: 0.850 requests a second (`unified` 0.938), mean TTFT 11.89 s (`unified` 16.07), p50 0.44 s (13.69), p90 27.4 s (29.5), p99 255.7 s (45.7); decode 22.83 s, 51.5 ms an output token (`unified` 40.7); prompt 34,306 tokens, 1,701 uncached (`unified` 1,763). Ten-minute bins 900-3300 s: 1.018, 0.727, 0.967, 0.518 requests a second |
| 0.025 | `continuum_lmcache` | not run: launched 04:01 UTC, stopped at 04:06 UTC (about minute 3 of its client) when the author asked to try cap 48 at 0.125; the attempt's run folder, driver log and `launcher.log` line were deleted |
| 0.025 | `unified` | not run |

Stop: `pkill -f '[c]hain_14b_gaia.sh'; pkill -f '[r]un_baselines.sh'; docker exec sglang_hicache pkill -f '[r]eplay_'`,
then the server's stop script (§4.15.2). The brackets keep each pattern from matching the shell that runs the line.
During the pair, the first `pkill` alone stops the chain and lets the running pair finish, so nothing is appended or
launched after it; after the append the chain has become the runner, and only the second stops it. After a preemption: delete the interrupted method's run folder, driver log
and `launcher.log` lines and note it here, then relaunch. Finished methods are skipped either way:
- before the append (`runner_14B_GAIA.log` has no `appended` line): the chain again, which reruns the pair's runner,
  then appends and goes on;
- after it: the runner on the five points.

```bash
# host: relaunch the 14B_GAIA chain after a preemption during the pair (before the append)
setsid nohup bash /home/wanhr/agent_cache_dev/gaia_tb_knee/chain_14b_gaia.sh \
  >> /home/wanhr/sglang/agent_cache/evaluations/rate/runner_14B_GAIA.log 2>&1 < /dev/null &
```
-> prints nothing; `runner_14B_GAIA.log` gets a new `the 0.125/0.025 pair launched` line. (Outside this box the chain
exists only as the record `launchers/chain_14b_gaia.sh`.)

```bash
# host: relaunch the 14B_GAIA sweep after a preemption past the append (finished methods are skipped); logs the GPU first
R=/home/wanhr/sglang/agent_cache/evaluations/rate; P=14B_GAIA/points/n32_s0
echo "14B_GAIA relaunch $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $R/runner_14B_GAIA.log
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r125/$P $R/r025/$P $R/r050/$P $R/r075/$P $R/r100/$P >> $R/runner_14B_GAIA.log 2>&1 < /dev/null &
```
-> prints nothing. `runner_14B_GAIA.log` gets the `relaunch ... GPU GPU-...` line; if the id is not
`GPU-2eb1bb10-...`, note it in the table (§4.15.3). Then the next unfinished method's `LAUNCH` line appears in its
point's `launcher.log`.

### 14B_GAIA at cap 48, rate 0.125 (the author, 2026-12-09 04:05 UTC)

**Status:** launched 04:07:15 UTC (11:07 PM ET) by `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_14b_gaia_cap48.sh`
(copy: `launchers/chain_14b_gaia_cap48.sh`; output `runner_14B_GAIA.log`), on `GPU-2eb1bb10-d60c-8de3-8829-efc16d740cba`; the cap-32 chain stopped first (above)
**Goal:** the cap-32 pair's 0.125 half at cap 48 instead: does `unified`'s lead over `continuum_lmcache` grow when the
cap sits about 3 times past the knee, as on SWE-bench (1.85 times), and does `unified` keep its throughput with 48
GAIA sessions' contexts in GPU, host and SSD?
**Runs on:** the H200, one run at a time
**Touches:** `r125/14B_GAIA/points/n48_s0` and its two run folders, `runner_14B_GAIA.log`, `/mnt/ssd`
**Takes:** 2 runs of about 65 min (done about 06:15 UTC, 1:15 AM ET)

The point equals cap 32's 0.125 point but for `CAP` and `POINT` (settings.env and queue.txt checked by diff): K 461,
`unified` first, then `continuum_lmcache`. The stopped check of 2026-12-09 01:31 UTC (`unified` alone at this cap,
22 min) is in `results/eval_r125_check/14B_GAIA/`.

| Rate | Method | Status |
|---|---|---|
| 0.125 | `unified` | done 05:10 UTC, 3,810 requests, 0 errors, `trace_fidelity.py` PASS (227 of 461 started, 179 full, 48 cut, 234 never started); all 48 slots in use from 660 s; window 900-3000 s: 0.932 requests a second (cap 32: 0.938; simulated 0.96), mean TTFT 32.82 s (cap 32: 16.07; simulated 31.7), p50 16.0, p90 75.2, p95 81.0, p99 90.7 s; decode 17.18 s, 41.1 ms an output token; prompt 35,992 tokens, 2,017 uncached (cap 32: 1,763). Ten-minute bins 900-3300 s: 0.958, 1.017, 0.873, 0.903 requests a second. 197 of 1,568 SSD read dispatches refused host room (12.6%; cap 32: 0.1%), by 10 minutes 23/81, 11/304, 4/238, 92/338, 51/297, 16/291, 0/19: past §4.16.5's 5%. TTFT is two-speed: 38.5% of the window's requests under 10 s, 29.7% at 60 s or more (their uncached tokens a request: mean 2,662 against 1,613) |
| 0.125 | `continuum_lmcache` | done 06:12 UTC, 2,986 requests, 0 errors, `trace_fidelity.py` PASS (182 of 461 started, 135 full, 47 cut, 279 never started); window 900-3000 s: 0.840 requests a second (`unified` 0.932), mean TTFT 30.1 s (32.8), p50 0.45 (16.0), p90 62.1 (75.2), p95 202.4 (81.0), p99 558.7 s (90.7); a session's first request 257 s on average (`unified` 29.2), later requests 18.1 s (33.0); send to last token mean 55.7 s (50.0), p95 241 (111), p99 681 (165); 52.7 ms an output token (41.1). Against its cap-32 run: the same throughput (0.850), the mean TTFT 2.5 times (11.9 s) and the first requests' wait 3.8 times (67.9 s) |

**Expected result:** both `DONE` with `errors 0`. Simulated for `unified` (no host-memory limit): 0.96 requests a
second, mean TTFT 31.7 s (`/home/wanhr/agent_cache_dev/gaia_tb_knee/setup_check/sim_14B_gaia_c48_d3600.txt`; copy:
`evaluations/planning/gaia_tb_knee/setup_check/sim_14B_gaia_c48_d3600.txt`).
**If it differs:** SSD reads refused host room, or the throughput falling through the hour: cap 48 loads more than the
14B holds on GAIA (§4.16.3's memory bullet).
**Expected lessons:** which of caps 32 and 48 shows the methods apart on GAIA, for the author's choice.


### 0.125 at the SWE-bench caps on the other three cells (the author, 2026-12-09 about 04:15 UTC)

**Status:** queued by `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_r125_pairs.sh` (copy: `launchers/chain_r125_pairs.sh`;
started 04:15 UTC): it waits for
the 14B_GAIA cap-48 test's runner (pid 61749) and, if that ended with `ALL DONE`, runs each point in turn, the next
only after `ALL DONE`; each cell's lines go to its `runner_<cell>.log` with the GPU unit at launch
**Goal:** `unified` then `continuum_lmcache` at 0.125 with the SWE-bench sweeps' caps, 48 on the 14B and 64 on the
30B: `14B_TerminalBench` (48), `30B_TerminalBench` (64), `30B_GAIA` (64). The author named "14b and 30b terminal
bench, and 30b terminal bench"; the second Terminal-Bench was read as `30B_GAIA`, the one cell otherwise left out.
**Runs on:** the H200, one run at a time
**Touches:** `r125/<cell>/points/n<CAP>_s0` and their run folders, the three `runner_<cell>.log`, `/mnt/ssd`
**Takes:** 6 runs of about 65 min, about 6.5 h after the cap-48 test (done about 12:45 UTC, 7:45 AM ET)

Each point equals the SWE-bench cell's 0.125 point of the same model but for `TRACE`, `RUNS` and `POINT`, and both
lines equal its (checked by diff). The Terminal-Bench caps are the decided ones (§4.16), so these are those cells'
stage-1 runs at 0.125; `30B_GAIA` at 64 tests the SWE-bench cap against the decided 40.

| Cell | Cap | Method | Status |
|---|---|---|---|
| `14B_TerminalBench` | 48 | `unified` | done 07:15 UTC, 3,927 requests, 0 errors, `trace_fidelity.py` PASS (172 of 461 started); all 48 slots in use from 660 s; window 900-3000 s: 1.012 requests a second (expected 0.99), mean TTFT 18.44 s (expected 18.9), p50 15.9, p95 39.8, p99 51.5 s; decode 20.49 s, 35.4 ms an output token, think 8.72 s; prompt 24,410 tokens, 1,120 uncached; 0 of 1,054 SSD read dispatches refused; minutes 40-50 3.2% under 30-40 (0.932 against 0.963): §4.16.5's checks pass |
| `14B_TerminalBench` | 48 | `continuum_lmcache` | done 08:17 UTC, 2,819 requests, 0 errors, `trace_fidelity.py` PASS (138 of 461 started); window 900-3000 s: 0.615 requests a second (`unified` 1.012, 1.65 times), mean TTFT 39.8 s (18.4), p50 7.0 (15.9), p95 229.7 (39.8), p99 479.3 s (51.5); a session's first request 277 s on average (15.5); send to last token mean 69.8 s (38.9), p99 658 (154); 46.2 ms an output token (35.4) |
| `30B_TerminalBench` | 64 | `unified` | done 09:22 UTC, 5,945 requests, 0 errors, `trace_fidelity.py` PASS (243 of 461 started); all 64 slots in use from 720 s; window 900-3000 s: 1.521 requests a second (expected 1.48), mean TTFT 18.02 s (expected 18.6), p50 16.5, p95 35.3, p99 43.7 s; decode 14.89 s, 25.6 ms an output token, think 9.22 s; prompt 24,932 tokens, 1,115 uncached; 0 of 352 SSD read dispatches refused. Minutes 40-50 19% under 30-40 (1.225 against 1.518) at 16% longer prompts (30.1K against 26.0K tokens) |
| `30B_TerminalBench` | 64 | `continuum_lmcache` | done 10:29 UTC, 4,441 requests, 0 errors, `trace_fidelity.py` PASS (202 of 461 started); window 900-3000 s: 1.106 requests a second (`unified` 1.521, 1.38 times), mean TTFT 26.7 s (18.0), p50 4.9 (16.5), p95 116.7 (35.3), p99 384.5 s (43.7); a session's first request 153 s on average (17.3); send to last token mean 47.7 s (32.9), p99 414 (126); 36.4 ms an output token (25.6) |
| `30B_GAIA` | 64 | `unified` | done 11:33 UTC, 6,009 requests, 0 errors, `trace_fidelity.py` PASS (349 of 461 started); all 64 slots in use from 1,320 s; window 900-3000 s: 1.670 requests a second (expected 1.63), mean TTFT 24.34 s (expected 25.3), p50 24.6, p95 35.9, p99 41.8 s; decode 11.51 s, 30.3 ms an output token; prompt 33,773 tokens, 1,799 uncached; 0 of 945 SSD read dispatches refused; minutes 40-50 0.8% under 30-40 (1.602 against 1.615): §4.16.5's checks pass |
| `30B_GAIA` | 64 | `continuum_lmcache` | done 12:38 UTC, 4,187 requests, 0 errors, `trace_fidelity.py` PASS (259 of 461 started); all 64 slots in use from 720 s; window 900-3000 s: 1.048 requests a second (`unified` 1.670, 1.59 times), mean TTFT 35.8 s (24.3), p50 0.40 (24.6), p95 296.7 (35.9), p99 619.4 s (41.8); a session's first request 427 s on average (24.2), later requests 15.2 s (24.4); send to last token mean 60.0 s (35.9), p99 706 (114); 39.7 ms an output token (30.3) |

The four Terminal-Bench rows above ran on the v1 trace, superseded and archived in `results/eval_tb_v1_20261214/` ("The Terminal-Bench trace fix and rerun" below).

**Expected result:** six `DONE` lines with `errors 0`. Simulated `unified` at these caps and 0.125 (no host-memory
limit): `14B_TerminalBench` 0.99 requests a second, 18.9 s mean TTFT; `30B_TerminalBench` 1.48, 18.6 s;
`30B_GAIA` 1.59, 26.6 s (`/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/`, `setup_check/`; copies in
`evaluations/planning/gaia_tb_knee/`).
**If it differs:** as §4.16.5.
**Expected lessons:** with the GAIA cap-48 test, whether the SWE-bench caps serve all three columns.

### The rest of the four cells at the SWE-bench caps (the author, 2026-12-09 about 06:20 UTC)

The author: "use 48 as the cap for the consistency ... start the rest of the evaluations starting with 14B + GAIA,
then 30B + GAIA, then all the rest for the terminal bench". So every cell runs at the SWE-bench sweeps' cap of its
model, 48 on the 14B and 64 on the 30B (`EVAL_PLAN.md` §4.16), in the order `14B_GAIA`, `30B_GAIA`,
`14B_TerminalBench`, `30B_TerminalBench`.

**Status:** queued 06:22 UTC by `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_rest_all.sh` (copy: `launchers/chain_rest_all.sh`): it
waits for the 0.125
pairs' chain (pid 63723) to end, then per cell runs the 0.025 pair (`continuum_lmcache`, `unified`; the 0.125 pair
has run), `evaluations/scripts/append_methods.py` (the other three methods at 0.125 and 0.025), and the runner on all
five points; a cell starts only if the one before ended with `ALL DONE`. Lines in each cell's `runner_<cell>.log`,
with the GPU unit at each launch.
**Goal:** `EVAL_PLAN.md` §4.16.5 and §4.16.6 on the four cells.
**Runs on:** the H200, one run at a time
**Touches:** `r025` to `r100` of each cell (points written 06:20 UTC; each `settings.env` equals the SWE-bench cell's
point of the same rate and model but for `TRACE`, `RUNS` and `POINT`, and each method's line equals that point's,
checked by diff), the four `runner_<cell>.log`, `/mnt/ssd`
**Takes:** 92 runs of about 65 min, about 100 h after the 0.125 pairs (estimate: from about 12:45 UTC 2026-12-09 to
about 16:30 UTC 2026-12-13, 11:30 AM ET Sunday), 23 runs a cell. Refined at 20:30 UTC 2026-12-09 from the runs so
far (62.7 min a 14B run, 65.3 a 30B run, on average): `14B_GAIA` done about 12:40 UTC 2026-12-10, `30B_GAIA` about
13:40 UTC 12-11, `14B_TerminalBench` about 13:45 UTC 12-12, `30B_TerminalBench` about 14:45 UTC 12-13; after the
preemption of 12-10 07:54 UTC each about 5 h 50 min later (below)
**Done:** the last cell, `30B_TerminalBench`, ended with `ALL DONE` at 01:08 UTC 2026-12-14; all 100 runs 0 errors and `trace_fidelity.py` PASS ("The four cells' result" below).

| Cell (cap) | 0.125 | 0.025 | 0.050, 0.075, 0.100 |
|---|---|---|---|
| `14B_GAIA` (48) | all five done 17:53 UTC | all five done 21:00 UTC | 0.050 done 02:12 UTC 12-10, 0.075 07:26 UTC, 0.100 18:29 UTC (preempted 07:54 UTC, relaunched 13:15 UTC on `GPU-225725de-...`): cell complete, `ALL DONE` 18:29 UTC 12-10 |
| `30B_GAIA` (64) | all five done 23:49 UTC 12-10 | all five done 03:01 UTC 12-11 | 0.050 done 08:21 UTC 12-11, 0.075 16:52 UTC (preempted 11:26 UTC, relaunched 13:36 UTC on `GPU-6c5e15e6-...`), 0.100 22:12 UTC: cell complete, `ALL DONE` 22:12 UTC 12-11 |
| `14B_TerminalBench` (48) | all five done 03:28 UTC 12-12 | all five done 08:48 UTC 12-12 | 0.050 done 14:01 UTC 12-12, 0.075 19:13 UTC, 0.100 00:26 UTC 12-13: cell complete, `ALL DONE` 00:26 UTC 12-13 (0.150 dropped, see above); v1 trace, superseded and archived in `results/eval_tb_v1_20261214/` ("The Terminal-Bench trace fix and rerun" below) |
| `30B_TerminalBench` (64) | all five done 05:48 UTC 12-13 | all five done 08:58 UTC 12-13 | 0.050 done 14:21 UTC 12-13, 0.075 19:44 UTC, 0.100 01:08 UTC 12-14: cell complete, `ALL DONE` 01:08 UTC 12-14 (0.150 dropped, see above); v1 trace, superseded and archived in `results/eval_tb_v1_20261214/` ("The Terminal-Bench trace fix and rerun" below) |

`14B_GAIA` at 0.025, `continuum_lmcache`: done 13:42 UTC, 2,038 requests, 0 errors; at most 15 sessions in service (the slots never filled); window 900-3000 s: 0.538 requests a second (what arrives), mean TTFT 0.28 s, p50 0.16, p95 1.06, p99 2.25 s; 24.5 ms an output token.
`14B_GAIA` at 0.025, `unified`: done 14:44 UTC, 2,058 requests, 0 errors; window 900-3000 s: 0.536 requests a second, mean TTFT 0.255 s, p50 0.135, p95 0.97, p99 2.11 s: the pair ties at the low end (Continuum 0.28 s). At 14:44:30 UTC the chain appended `vllm_lmcache`, `tokencake`, `sglang_hicache` at 0.125 and `sglang_hicache`, `vllm_lmcache`, `tokencake` at 0.025 (both `inputs.sha256` OK) and launched the cell's other 21 runs (done about 13:30 UTC 2026-12-10; at the 62.7 min a 14B run took on average, measured by 20:30 UTC, about 12:40 UTC).
`14B_GAIA` at 0.125, `vllm_lmcache`: done 15:47 UTC, 2,994 requests, 0 errors, `trace_fidelity.py` PASS (185 of 461 started); all 48 slots in use from 660 s, as `unified`; window 900-3000 s: 0.690 requests a second (`unified` 0.932, 1.35 times), mean TTFT 55.95 s (32.82), p50 62.5 (16.0), p95 92.3 (81.0), p99 100.4 s (90.7); 274 output tokens a second (376), 31.8 ms an output token (41.1); median wait for a slot 1,400 s (1,198).
`14B_GAIA` at 0.125, `tokencake`: done 16:50 UTC, 2,388 requests, 0 errors, `trace_fidelity.py` PASS (150 of 461 started); all 48 slots in use from 600 s; window 900-3000 s: 0.579 requests a second (`unified` 0.932, 1.61 times), mean TTFT 45.52 s (32.82), p50 11.9 (16.0), p95 222.7 (81.0), p99 389.3 s (90.7); 215 output tokens a second (376), 95.2 ms an output token (41.1); 11,568 of a request's 29,300 prompt tokens uncached on average (`unified` 2,017 of 35,992); median wait for a slot 1,590 s (1,198). One request sent in the window had no reply when the client stopped (a `CHECK:` line, as Continuum's).
`14B_GAIA` at 0.125, `sglang_hicache`: done 17:53 UTC, 1,941 requests, 0 errors, `trace_fidelity.py` PASS (128 of 461 started); all 48 slots in use from 660 s; window 900-3000 s: 0.384 requests a second (`unified` 0.932, 2.43 times), mean TTFT 78.05 s (32.82), p50 77.3 (16.0), p95 115.6 (81.0), p99 131.5 s (90.7); 139 output tokens a second (376), 123.4 ms an output token (41.1); 21,771 of a request's 34,117 prompt tokens uncached on average (2,017 of 35,992); median wait for a slot 1,653 s (1,198); 0 retractions in its log. `plot_rate_prefill_decode.py` prints `CHECK: ... output tokens from the log is 1.049 times the client's`: three requests had their first token before 3,000 s and were still decoding when the client stopped at the wall cap, and the client counts only answered requests. At the run's 123 ms a token they decoded about 15,300 tokens in the window, 5.3% of the client's 286,068 (in `unified`, Continuum and vLLM + LMCache no such request began before 3,000 s; in TokenCake one, 0.4%). The log's count, which the figure draws, includes them.
**0.125 complete (17:53 UTC).** Requests answered a second: `unified` 0.932, Continuum 0.840, vLLM + LMCache 0.690, TokenCake 0.579, HiCache 0.384, so `unified` serves 1.11 times the best baseline (on the 14B's SWE-bench sweep at 0.125, 1.59 times). Mean TTFT: Continuum 30.1 s, `unified` 32.8 s, TokenCake 45.5, vLLM + LMCache 56.0, HiCache 78.0; p99: `unified` 90.7 s, vLLM + LMCache 100.4, HiCache 131.5, TokenCake 389.3, Continuum 558.7. Every method had all 48 slots in use from 540-660 s on.
`14B_GAIA` at 0.025, `sglang_hicache`: done 18:55 UTC, 2,059 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.536 requests a second (`unified` 0.536), mean TTFT 0.258 s (0.255), p50 0.152 (0.135), p95 0.95 (0.97), p99 1.65 s (2.11); 19.4 ms an output token: a tie at the low end, as Continuum's.
`14B_GAIA` at 0.025, `vllm_lmcache`: done 19:57 UTC, 2,054 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.536 requests a second (`unified` 0.536), mean TTFT 0.323 s (0.255), p50 0.209 (0.135), p95 1.07 (0.97), p99 2.26 s (2.11); 20.0 ms an output token.
`14B_GAIA` at 0.025, `tokencake`: done 21:00 UTC, 2,052 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.537 requests a second (`unified` 0.536), mean TTFT 0.282 s (0.255), p50 0.179 (0.135), p95 0.91 (0.97), p99 2.03 s (2.11); 20.6 ms an output token.
**0.025 complete (21:00 UTC).** All five answer what arrives (0.536-0.538 requests a second, never all slots in use) and tie: mean TTFT 0.255 (`unified`) to 0.323 s (vLLM + LMCache), p95 0.91 to 1.07 s, p99 1.65 to 2.26 s. The chain went on to 0.050 (`unified` first) at 21:00 UTC.
`14B_GAIA` at 0.050, `unified`: done 22:02 UTC, 3,361 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started, 157 full, 29 cut by the wall cap); never all 48 slots in use (21.0 sessions in service on average in the window), no session waited for a slot; window 900-3000 s: 0.988 requests a second (1.04 offered), mean TTFT 4.39 s, p50 1.84, p95 15.67, p99 20.86 s; 39.6 ms an output token; 4 of 173 SSD read dispatches refused host room (2.3%).
`14B_GAIA` at 0.050, `continuum_lmcache`: done 23:05 UTC, 2,926 requests, 0 errors, `trace_fidelity.py` PASS (181 of 186 started, 5 never); all 48 slots in use from 3,420 s (`unified` never); window 900-3000 s: 0.898 requests a second (`unified` 0.988, 1.10 times), mean TTFT 13.77 s (4.39), p50 0.38 (1.84), p95 68.8 (15.7), p99 256.9 s (20.9); 32.4 sessions in service on average (21.0); 50.6 ms an output token (39.6). A session's first request waited 101.9 s for its first token on average (`unified` 4.42), its later requests 8.47 s (4.39): Continuum's pattern at 0.125.
`14B_GAIA` at 0.050, `vllm_lmcache`: done 00:07 UTC 2026-12-10, 3,288 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 48 slots in use (23.4 sessions in service on average; `unified` 21.0); window 900-3000 s: 0.974 requests a second (`unified` 0.988), mean TTFT 6.01 s (4.39), p50 3.24 (1.84), p95 19.8 (15.7), p99 25.3 s (20.9); 43.2 ms an output token (39.6); a session's first request 5.12 s, later ones 6.05 s.
`14B_GAIA` at 0.050, `sglang_hicache`: done 01:10 UTC, 3,077 requests (`unified` 3,361), 0 errors, `trace_fidelity.py` PASS (all 186 started, 139 full, 47 cut by the wall cap; `unified` 157 and 29); all 48 slots in use from 3,480 s, after the window (`unified` never); window 900-3000 s: 0.975 requests a second (`unified` 0.988), mean TTFT 4.33 s (4.39), p50 1.68 (1.84), p95 14.5 (15.7), p99 25.3 s (20.9); 20.9 sessions in service on average (21.0); 40.2 ms an output token (39.6). In the window it ties `unified`; past it its sessions pile up to the cap.
`14B_GAIA` at 0.050, `tokencake`: done 02:12 UTC, 2,369 requests, 0 errors, `trace_fidelity.py` PASS (149 of 186 started, 37 never); all 48 slots in use from 1,680 s; window 900-3000 s: 0.716 requests a second (`unified` 0.988, 1.38 times), mean TTFT 24.45 s (4.39), p50 5.57 (1.84), p95 99.9 (15.7), p99 292.1 s (20.9); 42.9 sessions in service on average (21.0); 102.7 ms an output token (39.6); 9,909 of a request's 26,287 prompt tokens uncached on average (`unified` 1,730 of 34,982); of the 107 sessions arriving in the window, the median waited 203 s for a slot, 7 never started and 18 were still waiting at 3,000 s. Three requests sent in the window had no reply when the client stopped (a `CHECK:` line).
**0.050 complete (02:12 UTC 2026-12-10).** Requests answered a second: `unified` 0.988, HiCache 0.975, vLLM + LMCache 0.974, Continuum 0.898, TokenCake 0.716. Mean TTFT: HiCache 4.33 s, `unified` 4.39, vLLM + LMCache 6.01, Continuum 13.77, TokenCake 24.45; p99: `unified` 20.9 s, vLLM + LMCache 25.3, HiCache 25.3, Continuum 256.9, TokenCake 292.1. All slots in use: `unified` and vLLM + LMCache never, HiCache from 3,480 s, Continuum from 3,420 s, TokenCake from 1,680 s. So at 0.050 three methods keep up through the window and `unified` leads only on the tail; on the 14B's SWE-bench sweep three baselines had saturated at this rate.
`14B_GAIA` at 0.075, `vllm_lmcache` (the point's first method): done 03:15 UTC, 3,198 requests, 0 errors, `trace_fidelity.py` PASS (194 of 276 started, 82 never); all 48 slots in use from 1,140 s; window 900-3000 s: 0.889 requests a second (1.55 offered), mean TTFT 37.76 s, p50 37.1, p95 76.2, p99 85.0 s; 46.5 sessions in service on average; 36.6 ms an output token; of the 161 sessions arriving in the window the median waited 303 s for a slot, 35 never started and 55 were still waiting at 3,000 s. It kept up at 0.050 (0.974 requests a second, 6.0 s).
`14B_GAIA` at 0.075, `sglang_hicache`: done 04:18 UTC, 2,314 requests, 0 errors, `trace_fidelity.py` PASS (152 of 276 started, 124 never); all 48 slots in use from 1,140 s; window 900-3000 s: 0.556 requests a second (vLLM + LMCache 0.889), mean TTFT 48.26 s (37.76), p50 50.4, p95 78.5, p99 88.5 s; 100.2 ms an output token (36.6); 14,470 of a request's 30,189 prompt tokens uncached on average (at 0.050, 1,945 of 35,007); of the 161 sessions arriving in the window the median waited 927 s for a slot, 77 never started and 86 were still waiting at 3,000 s. One request sent in the window had no reply when the client stopped (a `CHECK:` line). At 0.050 it had tied `unified` in the window (0.975 requests a second, 4.33 s): with every slot in use its prompts went from 6% to 48% uncached.
`14B_GAIA` at 0.075, `continuum_lmcache`: done 05:20 UTC, 2,914 requests, 0 errors, `trace_fidelity.py` PASS (179 of 276 started, 97 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.870 requests a second (vLLM + LMCache 0.889), mean TTFT 30.58 s (37.76), p50 0.46 (37.1), p95 172.6 (76.2), p99 621.8 s (85.0); 54.0 ms an output token (36.6); a session's first request waited 286.7 s for its first token on average, its later requests 16.4 s (vLLM + LMCache 20.4 and 38.8, HiCache 44.7 and 48.5); of the 161 sessions arriving in the window the median waited 687 s for a slot, 50 never started and 63 were still waiting at 3,000 s. Two requests sent in the window had no reply when the client stopped (a `CHECK:` line).
`14B_GAIA` at 0.075, `unified`: done 06:23 UTC, 3,884 requests, 0 errors, `trace_fidelity.py` PASS (228 of 276 started, 48 never); all 48 slots in use from 1,200 s; window 900-3000 s: 1.104 requests a second (vLLM + LMCache 0.889, 1.24 times; Continuum 0.870; HiCache 0.556), mean TTFT 24.57 s (Continuum 30.58, vLLM + LMCache 37.76, HiCache 48.26), p50 16.8, p95 67.7, p99 77.8 s (the lowest p95 and p99 of the four); 42.1 ms an output token; a session's first request 19.7 s, later ones 24.9 s; of the 161 sessions arriving in the window the median waited 82 s for a slot (303 to 927 s for the other three), 1 never started (35 to 77) and 33 were still waiting at 3,000 s (55 to 86); 27 of 1,230 SSD read dispatches refused host room (2.2%). Ten-minute windows: 1.068 requests a second in 1,800-2,400 s, 0.820 in 2,400-3,000 s (0.77 of the first), with the mean prompt growing from 34,954 to 36,947 tokens.
`14B_GAIA` at 0.075, `tokencake`: done 07:26 UTC, 2,379 requests, 0 errors, `trace_fidelity.py` PASS (148 of 276 started, 128 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.666 requests a second (`unified` 1.104), mean TTFT 35.13 s (24.57), p50 9.65 (16.8), p95 163.3 (67.7), p99 361.2 s (77.8); 99.3 ms an output token (42.1); 10,562 of a request's 27,591 prompt tokens uncached on average; of the 161 sessions arriving in the window the median waited 934 s for a slot, 81 never started and 84 were still waiting at 3,000 s. Three requests sent in the window had no reply when the client stopped (a `CHECK:` line).
**0.075 complete (07:26 UTC).** Requests answered a second: `unified` 1.104, vLLM + LMCache 0.889, Continuum 0.870, TokenCake 0.666, HiCache 0.556, so `unified` serves 1.24 times the best baseline (on the 14B's SWE-bench sweep at 0.075, 2.888 against 1.782, 1.62 times). Mean TTFT: `unified` 24.6 s, Continuum 30.6, TokenCake 35.1, vLLM + LMCache 37.8, HiCache 48.3; p99: `unified` 77.8 s, vLLM + LMCache 85.0, HiCache 88.5, TokenCake 361.2, Continuum 621.8. Every method had all 48 slots in use from 1,080-1,200 s. The chain went on to 0.100 (`vllm_lmcache` first) at 07:26 UTC.
**Preempted 2026-12-10 07:54 UTC.** The host shut down 28 min into `vllm_lmcache` at 0.100 (launched 07:26:23 UTC, the point's first method) and came back at 13:08 UTC with another GPU unit, `GPU-225725de-67d9-d544-6ef0-d12a9b998289` (before: `GPU-2eb1bb10-d60c-8de3-8829-efc16d740cba`). The interrupted attempt was removed: its run folder `r100/14B_GAIA/vllm_lmcache/n48_s0`, its driver log, its `launcher.log` line and its line in `runner_14B_GAIA.log`; `results/.current_run` was emptied. `chain_rest_all_resume.sh` relaunched the rest at 13:15:03 UTC (its `rest chain (resume)` line in `runner_14B_GAIA.log` names the GPU unit) and skipped the cell's 20 finished runs. The schedule moved about 5 h 50 min later: `14B_GAIA` done about 18:30 UTC 12-10, `30B_GAIA` about 19:30 UTC 12-11, `14B_TerminalBench` about 19:30 UTC 12-12, `30B_TerminalBench` about 20:40 UTC 12-13.
`14B_GAIA` at 0.100, `vllm_lmcache` (relaunched): done 14:18 UTC, 3,068 requests, 0 errors, `trace_fidelity.py` PASS (189 of 372 started, 183 never); all 48 slots in use from 840 s; window 900-3000 s: 0.730 requests a second (1.93 offered), mean TTFT 52.58 s, p50 62.0, p95 89.4, p99 100.0 s; 30.4 ms an output token; of the 208 sessions arriving in the window the median waited 1,110 s for a slot, 118 never started and 140 were still waiting at 3,000 s. Its requests a second by rate: 0.974, 0.889, 0.730, 0.690 at 0.050 to 0.125.
`14B_GAIA` at 0.100, `unified`: done 15:21 UTC, 3,972 requests, 0 errors, `trace_fidelity.py` PASS (235 of 372 started, 137 never); all 48 slots in use from 840 s; window 900-3000 s: 1.004 requests a second (vLLM + LMCache 0.730, 1.38 times), mean TTFT 29.91 s (52.58), p50 15.1 (62.0), p95 74.8 (89.4), p99 82.2 s (100.0); 39.8 ms an output token (30.4); of the 208 sessions arriving in the window the median waited 847 s for a slot (1,110), 72 never started (118) and 107 were still waiting at 3,000 s (140); 220 of 1,499 SSD read dispatches refused host room (14.7%, over §4.16.5's 5%: the GAIA cells' known limit; 12.6% at 0.125, 2.2% at 0.075). Ten-minute windows: 0.935 requests a second in 1,800-2,400 s, 0.882 in 2,400-3,000 s (0.94 of the first). Its requests a second by rate: 0.988, 1.104, 1.004, 0.932 at 0.050 to 0.125.
`14B_GAIA` at 0.100, `tokencake`: done 16:23 UTC, 2,380 requests, 0 errors, `trace_fidelity.py` PASS (149 of 372 started, 223 never); all 48 slots in use from 720 s; window 900-3000 s: 0.612 requests a second (`unified` 1.004), mean TTFT 39.91 s (29.91), p50 10.8 (15.1), p95 175.7 (74.8), p99 358.8 s (82.2); 100.0 ms an output token (39.8); 11,623 of a request's 28,536 prompt tokens uncached on average; of the 208 sessions arriving in the window the median waited 1,319 s for a slot, 158 never started and 162 were still waiting at 3,000 s. Three requests sent in the window had no reply when the client stopped (a `CHECK:` line).
`14B_GAIA` at 0.100, `sglang_hicache`: done 17:26 UTC, 2,077 requests, 0 errors, `trace_fidelity.py` PASS (136 of 372 started, 236 never); all 48 slots in use from 840 s; window 900-3000 s: 0.417 requests a second (`unified` 1.004), mean TTFT 71.99 s (29.91), p50 77.2 (15.1), p95 103.6 (74.8), p99 111.0 s (82.2); 112.6 ms an output token (39.8); 20,019 of a request's 33,367 prompt tokens uncached on average (`unified` 2,039 of 34,587); of the 208 sessions arriving in the window the median waited 1,483 s for a slot, 171 never started and 180 were still waiting at 3,000 s. One request sent in the window had no reply when the client stopped, and `plot_rate_prefill_decode.py` prints `CHECK: ... output tokens from the log is 1.022 times the client's`: as at 0.125, a request with its first token before 3,000 s was still decoding at the wall cap; at the run's 113 ms a token it decoded about 7,200 tokens in the window, 2.3% of the client's 318,339.
`14B_GAIA` at 0.100, `continuum_lmcache`: done 18:29 UTC, 2,974 requests, 0 errors, `trace_fidelity.py` PASS (182 of 372 started, 190 never); all 48 slots in use from 720 s; window 900-3000 s: 0.856 requests a second (`unified` 1.004), mean TTFT 31.27 s (29.91), p50 0.57 (15.1), p95 185.3 (74.8), p99 792.1 s (82.2); 50.6 ms an output token (39.8); a session's first request 303.3 s, later ones 17.3 s; of the 208 sessions arriving in the window the median waited 1,095 s for a slot, 125 never started and 137 were still waiting at 3,000 s. Three requests sent in the window had no reply when the client stopped (a `CHECK:` line).
**`14B_GAIA` complete (`ALL DONE` 18:29 UTC 2026-12-10).** All 25 runs 0 errors and `trace_fidelity.py` PASS; `cell_summary.py` prints no `NOT CLEAN` or `CHECK` line on any point. Window 900-3000 s, requests answered a second / mean TTFT s / p99 TTFT s (`14B_GAIA_rate_sweep_s0.csv`):

| Method | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `unified` | 0.536 / 0.26 / 2.1 | 0.988 / 4.39 / 20.9 | 1.104 / 24.57 / 77.8 | 1.004 / 29.91 / 82.2 | 0.932 / 32.82 / 90.7 |
| Continuum | 0.538 / 0.28 / 2.2 | 0.898 / 13.77 / 256.9 | 0.870 / 30.57 / 621.8 | 0.856 / 31.27 / 792.1 | 0.840 / 30.07 / 558.7 |
| vLLM + LMCache | 0.536 / 0.32 / 2.3 | 0.974 / 6.00 / 25.3 | 0.889 / 37.76 / 85.0 | 0.730 / 52.58 / 100.0 | 0.690 / 55.95 / 100.4 |
| HiCache | 0.536 / 0.26 / 1.6 | 0.975 / 4.33 / 25.3 | 0.556 / 48.26 / 88.5 | 0.417 / 71.99 / 111.0 | 0.384 / 78.05 / 131.5 |
| TokenCake | 0.537 / 0.28 / 2.0 | 0.716 / 24.45 / 292.1 | 0.666 / 35.13 / 361.2 | 0.612 / 39.91 / 358.8 | 0.579 / 45.52 / 389.3 |

`unified` over the best baseline in requests a second: 1.00 at 0.025 (Continuum), 1.01 at 0.050 (HiCache), 1.24 at 0.075 (vLLM + LMCache), 1.17 at 0.100 and 1.11 at 0.125 (Continuum); on the 14B's SWE-bench sweep 1.62 at 0.075 and 1.59 at 0.125. Lowest mean TTFT: `unified` at 0.025, 0.075 and 0.100, HiCache at 0.050 (4.33 against 4.39 s), Continuum at 0.125 (30.07 against 32.82 s); lowest p99: `unified` at every rate but 0.025 (HiCache 1.6 against 2.1 s). Continuum's means hide its new sessions' waits: a session's first request waited 102, 287, 303 s at 0.050 to 0.100 against 8.5 to 17.3 s for its later ones.
`30B_GAIA` (cap 64) began at 18:29:24 UTC 2026-12-10 (`rest chain (resume)` line in `runner_30B_GAIA.log`, GPU `GPU-225725de-...`) with the 0.025 pair.
`30B_GAIA` at 0.025, `continuum_lmcache`: done 19:35 UTC, 2,127 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 3.5 sessions in service on average; window 900-3000 s: 0.529 requests a second, mean TTFT 0.202 s, p50 0.117, p95 0.672, p99 1.637 s; 11.5 ms an output token.
`30B_GAIA` at 0.025, `unified`: done 20:38 UTC, 2,145 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 2.6 sessions in service on average (Continuum 3.5); window 900-3000 s: 0.518 requests a second (0.529), mean TTFT 0.168 s (0.202), p50 0.084 (0.117), p95 0.641 (0.672), p99 1.412 s (1.637); 7.2 ms an output token (11.5): the pair ties at the low end. At 20:38:30 UTC the chain appended `vllm_lmcache`, `tokencake`, `sglang_hicache` at 0.125 and 0.025 (both `inputs.sha256` OK) and launched the cell's other 21 runs (`vllm_lmcache` at 0.125 first, 20:38:36 UTC).
`30B_GAIA` at 0.125, `vllm_lmcache`: done 21:43 UTC, 5,486 requests, 0 errors, `trace_fidelity.py` PASS (329 of 461 started, 132 never); all 64 slots in use from 900 s (`unified` 1,320 s); window 900-3000 s: 1.470 requests a second (`unified` 1.670, 1.14 times; Continuum 1.048), mean TTFT 29.40 s (24.34), p50 30.7 (24.6), p95 48.8 (35.9), p99 58.4 s (41.8); 31.0 ms an output token; a session's first request 19.9 s, later ones 29.9 s (`unified` 24.2 and 24.4); of the 256 sessions arriving in the window the median waited 514 s for a slot (335), 52 never started (32) and 87 were still waiting at 3,000 s (61).
`30B_GAIA` at 0.125, `tokencake`: done 22:46 UTC, 3,435 requests, 0 errors, `trace_fidelity.py` PASS (212 of 461 started, 249 never); all 64 slots in use from 780 s; window 900-3000 s: 0.775 requests a second (`unified` 1.670), mean TTFT 51.72 s (24.34), p50 20.3 (24.6), p95 250.3 (35.9), p99 329.1 s (41.8); 72.1 ms an output token; 9,707 of a request's 30,588 prompt tokens uncached on average; a session's first request 1.16 s, later ones 54.3 s; of the 256 sessions arriving in the window the median waited 1,179 s for a slot, 169 never started and 187 were still waiting at 3,000 s. Two requests sent in the window had no reply when the client stopped (a `CHECK:` line).
`30B_GAIA` at 0.125, `sglang_hicache`: done 23:49 UTC, 3,865 requests, 0 errors, `trace_fidelity.py` PASS (245 of 461 started, 216 never); all 64 slots in use from 1,320 s; window 900-3000 s: 0.876 requests a second (`unified` 1.670), mean TTFT 47.52 s (24.34), p50 53.6 (24.6), p95 87.1 (35.9), p99 92.4 s (41.8); 50.6 ms an output token; 12,534 of a request's 33,405 prompt tokens uncached on average; of the 256 sessions arriving in the window the median waited 954 s for a slot, 136 never started and 157 were still waiting at 3,000 s. No `CHECK:` line.
**`30B_GAIA` 0.125 complete (23:49 UTC 12-10).** Requests answered a second: `unified` 1.670, vLLM + LMCache 1.470, Continuum 1.048, HiCache 0.876, TokenCake 0.775, so `unified` serves 1.14 times the best baseline (on the 30B's SWE-bench sweep at 0.125 also 1.14 times, 3.952 against HiCache's 3.471). Mean TTFT: `unified` 24.3 s, vLLM + LMCache 29.4, Continuum 35.8, HiCache 47.5, TokenCake 51.7; p99: `unified` 41.8 s, vLLM + LMCache 58.4, HiCache 92.4, TokenCake 329.1, Continuum 619.4. The runner went on to 0.025 (`vllm_lmcache` first) at 23:49:53 UTC.
`30B_GAIA` at 0.025, `vllm_lmcache`: done 00:55 UTC 2026-12-11, 2,145 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.519 requests a second (`unified` 0.518), mean TTFT 0.219 s (0.168), p50 0.131 (0.084), p95 0.735 (0.641), p99 1.505 s (1.412); 7.2 ms an output token (7.2): a tie at the low end.
`30B_GAIA` at 0.025, `tokencake`: done 01:58 UTC, 2,129 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.523 requests a second (`unified` 0.518), mean TTFT 0.205 s (0.168), p50 0.130 (0.084), p95 0.677 (0.641), p99 1.226 s (1.412); 8.6 ms an output token (7.2).
`30B_GAIA` at 0.025, `sglang_hicache`: done 03:01 UTC, 2,145 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.518 requests a second (`unified` 0.518), mean TTFT 0.172 s (0.168), p50 0.089 (0.084), p95 0.640 (0.641), p99 1.433 s (1.412).
**`30B_GAIA` 0.025 complete (03:01 UTC 12-11).** All five answer what arrives (0.518-0.529 requests a second) and tie: mean TTFT 0.168 (`unified`) to 0.219 s (vLLM + LMCache), p95 0.640 to 0.735 s, p99 1.226 to 1.637 s. The runner went on to 0.050 (`vllm_lmcache` first) at 03:01:09 UTC. `30B_GAIA`'s interim figures were redrawn at 03:01 UTC from its ten runs (0.025 and 0.125 complete).
`30B_GAIA` at 0.050, `vllm_lmcache` (the point's first method): done 04:06 UTC, 3,773 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (9.3 sessions in service on average); window 900-3000 s: 1.073 requests a second (1.04 offered), mean TTFT 0.269 s, p50 0.173, p95 0.783, p99 1.788 s; 15.6 ms an output token.
`30B_GAIA` at 0.050, `sglang_hicache`: done 05:10 UTC, 3,772 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (8.8 sessions in service on average); window 900-3000 s: 1.072 requests a second (vLLM + LMCache 1.073), mean TTFT 0.205 s (0.269), p50 0.110 (0.173), p95 0.709 (0.783), p99 1.482 s (1.788); 15.0 ms an output token (15.6).
`30B_GAIA` at 0.050, `tokencake`: done 06:13 UTC, 3,733 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (14.3 sessions in service on average); window 900-3000 s: 1.034 requests a second (HiCache 1.072), mean TTFT 0.716 s (0.205), p50 0.199 (0.110), p95 3.49 (0.709), p99 9.36 s (1.482); 28.9 ms an output token (15.0).
`30B_GAIA` at 0.050, `continuum_lmcache`: done 07:17 UTC, 3,710 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (14.8 sessions in service on average); window 900-3000 s: 1.025 requests a second (HiCache 1.072), mean TTFT 0.957 s (0.205), p50 0.144 (0.110), p95 3.84 (0.709), p99 17.30 s (1.482); 30.7 ms an output token (15.0); a session's first request 2.86 s, later ones 0.86 s.
`30B_GAIA` at 0.050, `unified`: done 08:21 UTC, 3,772 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (8.8 sessions in service on average); window 900-3000 s: 1.071 requests a second, mean TTFT 0.189 s, p50 0.098, p95 0.643, p99 1.566 s; 15.2 ms an output token; 0 of 28 SSD read dispatches refused host room.
**`30B_GAIA` 0.050 complete (08:21 UTC 12-11).** Requests answered a second: vLLM + LMCache 1.073, HiCache 1.072, `unified` 1.071, TokenCake 1.034, Continuum 1.025: three keep up with what arrives (1.04 offered) and tie. Mean TTFT: `unified` 0.189 s, HiCache 0.205, vLLM + LMCache 0.269, TokenCake 0.716, Continuum 0.957; p95: `unified` 0.643 s, HiCache 0.709, vLLM + LMCache 0.783, TokenCake 3.49, Continuum 3.84; p99: HiCache 1.48 s, `unified` 1.57, vLLM + LMCache 1.79, TokenCake 9.36, Continuum 17.30. No method had all 64 slots in use. The runner went on to 0.075 (`unified` first) at 08:21:34 UTC; `30B_GAIA`'s interim figures were redrawn at 08:22 UTC from its fifteen runs.
`30B_GAIA` at 0.075, `unified` (the point's first method): done 09:25 UTC, 5,232 requests, 0 errors, `trace_fidelity.py` PASS (all 276 started); never all 64 slots in use (23.1 sessions in service on average), no session waited for a slot; window 900-3000 s: 1.508 requests a second (1.55 offered), mean TTFT 3.02 s, p50 2.27, p95 9.21, p99 13.43 s; 28.1 ms an output token; 0 of 64 SSD read dispatches refused host room.
`30B_GAIA` at 0.075, `tokencake`: done 10:29 UTC, 3,708 requests, 0 errors, `trace_fidelity.py` PASS (228 of 276 started, 48 never); all 64 slots in use from 2,340 s (`unified` never); window 900-3000 s: 1.071 requests a second (`unified` 1.508, 1.41 times), mean TTFT 25.38 s (3.02), p50 5.64 (2.27), p95 106.7 (9.21), p99 226.3 s (13.43); 51.9 sessions in service on average (23.1); 63.0 ms an output token (28.1); 7,065 of a request's 28,194 prompt tokens uncached on average (`unified` 1,798 of 35,981); 25 of the window's 161 sessions were still waiting for a slot at 3,000 s and 1 never started. One request sent in the window had no reply when the client stopped (a `CHECK:` line).
**Preempted again 2026-12-11 11:26 UTC.** The host shut down 57 min into `sglang_hicache` at 0.075 (launched 10:29:32 UTC) and came back at 13:35 UTC with another GPU unit, `GPU-6c5e15e6-320e-0807-642b-f64f97098a18` (before: `GPU-225725de-...`). The interrupted attempt was removed: its run folder `r075/30B_GAIA/sglang_hicache/n64_s0`, its driver log, its `launcher.log` line and its line in `runner_30B_GAIA.log`; `results/.current_run` was emptied. `chain_rest_all_resume.sh` relaunched the rest at 13:36:40 UTC (its `rest chain (resume)` line in `runner_30B_GAIA.log` names the GPU unit) and skipped the cell's 17 finished runs. The schedule moved about 3 h 10 min later: `30B_GAIA` done about 22:10 UTC 12-11, `14B_TerminalBench` about 22:10 UTC 12-12, `30B_TerminalBench` about 23:05 UTC 12-13.
`30B_GAIA` at 0.075, `sglang_hicache` (relaunched): done 14:42 UTC, 5,200 requests, 0 errors, `trace_fidelity.py` PASS (all 276 started); never all 64 slots in use (24.3 sessions in service on average; `unified` 23.1); window 900-3000 s: 1.493 requests a second (`unified` 1.508), mean TTFT 3.68 s (3.02), p50 2.73 (2.27), p95 11.19 (9.21), p99 14.46 s (13.43); 29.2 ms an output token (28.1); 1,803 of a request's 35,682 prompt tokens uncached on average (1,798 of 35,981): on the 30B it keeps up at 0.075 and stays close behind `unified`.
`30B_GAIA` at 0.075, `continuum_lmcache`: done 15:47 UTC, 4,116 requests, 0 errors, `trace_fidelity.py` PASS (258 of 276 started, 18 never); all 64 slots in use from 2,520 s (`unified` never); window 900-3000 s: 1.070 requests a second (`unified` 1.508, 1.41 times), mean TTFT 24.35 s (3.02), p50 0.30 (2.27), p95 114.4 (9.21), p99 656.5 s (13.43); 45.7 sessions in service on average (23.1); 39.2 ms an output token (28.1); a session's first request 241.5 s, later ones 9.6 s (`unified` 2.85 and 3.03 s, HiCache 3.50 and 3.69 s, TokenCake 1.01 and 26.95 s); 18 of the window's 161 sessions were still waiting for a slot at 3,000 s.
`30B_GAIA` at 0.075, `vllm_lmcache`: done 16:52 UTC, 5,128 requests, 0 errors, `trace_fidelity.py` PASS (all 276 started); never all 64 slots in use (26.5 sessions in service on average); window 900-3000 s: 1.450 requests a second (`unified` 1.508), mean TTFT 5.18 s (3.02), p50 4.53 (2.27), p95 13.36 (9.21), p99 17.47 s (13.43); 30.5 ms an output token (28.1); a session's first request 4.39 s, later ones 5.22 s.
**`30B_GAIA` 0.075 complete (16:52 UTC 12-11).** Requests answered a second: `unified` 1.508, HiCache 1.493, vLLM + LMCache 1.450, TokenCake 1.071, Continuum 1.070: `unified` 1.01 times the best baseline (on the 30B's SWE-bench sweep at 0.075, 4.099 against HiCache's 4.030, 1.02 times). Mean TTFT: `unified` 3.02 s, HiCache 3.68, vLLM + LMCache 5.18, Continuum 24.35, TokenCake 25.38; p99: `unified` 13.4 s, HiCache 14.5, vLLM + LMCache 17.5, TokenCake 226.3, Continuum 656.5. `unified`, HiCache and vLLM + LMCache keep up (never all slots in use); Continuum and TokenCake saturate (all 64 slots from 2,520 and 2,340 s). The runner went on to 0.100 (`sglang_hicache` first) at 16:52:13 UTC; `30B_GAIA`'s interim figures were redrawn at 16:53 UTC from its twenty runs, and for the last time at 22:13 UTC from all 25, without `--partial`: nine `wrote` lines, no title says "(interim)", no `partial:` line; its only `CHECK:` lines are TokenCake's 1 and 2 requests without a reply at the client's stop at 0.075 and 0.125 (each printed once per figure).
`30B_GAIA` at 0.100, `sglang_hicache` (the point's first method): done 17:56 UTC, 4,446 requests, 0 errors, `trace_fidelity.py` PASS (277 of 372 started, 95 never); all 64 slots in use from 2,280 s; window 900-3000 s: 1.240 requests a second (1.93 offered), mean TTFT 26.31 s, p50 15.6, p95 83.1, p99 94.7 s; 52.4 sessions in service on average; 32.5 ms an output token; 5,719 of a request's 32,966 prompt tokens uncached on average (at 0.075, 1,803 of 35,682); 30 of the window's 208 sessions never started and 52 were still waiting at 3,000 s. It kept up at 0.075 (1.493 requests a second, 3.68 s).
`30B_GAIA` at 0.100, `continuum_lmcache`: done 19:01 UTC, 4,178 requests, 0 errors, `trace_fidelity.py` PASS (256 of 372 started, 116 never); all 64 slots in use from 1,080 s; window 900-3000 s: 1.069 requests a second (HiCache 1.240), mean TTFT 37.18 s (26.31), p50 0.35 (15.6), p95 261.7 (83.1), p99 710.0 s (94.7); 39.9 ms an output token (32.5); a session's first request 327.1 s, later ones 21.5 s (HiCache 25.8 and 26.3); of the window's 208 sessions the median waited 655 s for a slot, 51 never started and 93 were still waiting at 3,000 s.
`30B_GAIA` at 0.100, `unified`: done 20:05 UTC, 5,965 requests, 0 errors, `trace_fidelity.py` PASS (347 of 372 started, 25 never); all 64 slots in use from 2,460 s; window 900-3000 s: 1.706 requests a second (HiCache 1.240, 1.38 times; Continuum 1.069), mean TTFT 16.73 s (26.31; 37.18), p50 15.9, p95 31.2 (83.1; 261.7), p99 36.2 s (94.7; 710.0); 49.9 sessions in service on average; 30.4 ms an output token; a session's first request 16.6 s, later ones 16.7 s; every one of the window's 208 sessions started (HiCache 178, Continuum 157) and none was waiting at 3,000 s; 0 of 459 SSD read dispatches refused host room. Ten-minute windows: 1.673 requests a second in 1,800-2,400 s, 1.800 in 2,400-3,000 s. Its requests a second by rate: 0.518, 1.071, 1.508, 1.706, 1.670 at 0.025 to 0.125.
`30B_GAIA` at 0.100, `vllm_lmcache`: done 21:09 UTC, 5,692 requests, 0 errors, `trace_fidelity.py` PASS (338 of 372 started, 34 never); all 64 slots in use from 2,340 s; window 900-3000 s: 1.559 requests a second (`unified` 1.706), mean TTFT 21.72 s (16.73), p50 20.0 (15.9), p95 45.6 (31.2), p99 55.6 s (36.2); 54.2 sessions in service on average (49.9); 32.0 ms an output token (30.4); a session's first request 18.4 s, later ones 21.9 s; every one of the window's 208 sessions started and 11 were still waiting at 3,000 s.
`30B_GAIA` at 0.100, `tokencake`: done 22:12 UTC, 3,588 requests, 0 errors, `trace_fidelity.py` PASS (222 of 372 started, 150 never); all 64 slots in use from 1,080 s; window 900-3000 s: 0.918 requests a second (`unified` 1.706), mean TTFT 41.09 s (16.73), p50 9.93 (15.9), p95 205.6 (31.2), p99 354.6 s (36.2); 66.3 ms an output token (30.4); 8,738 of a request's 29,187 prompt tokens uncached on average; of the window's 208 sessions the median waited 792 s for a slot, 85 never started and 106 were still waiting at 3,000 s.
**`30B_GAIA` complete (`ALL DONE` 22:12 UTC 2026-12-11).** All 25 runs 0 errors and `trace_fidelity.py` PASS; `cell_summary.py` prints no `NOT CLEAN` or `CHECK` line on any point. Window 900-3000 s, requests answered a second / mean TTFT s / p99 TTFT s (`30B_GAIA_rate_sweep_s0.csv`):

| Method | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `unified` | 0.518 / 0.17 / 1.4 | 1.071 / 0.19 / 1.6 | 1.508 / 3.02 / 13.4 | 1.706 / 16.73 / 36.2 | 1.670 / 24.34 / 41.8 |
| Continuum | 0.529 / 0.20 / 1.6 | 1.025 / 0.96 / 17.3 | 1.070 / 24.35 / 656.5 | 1.069 / 37.18 / 710.0 | 1.048 / 35.75 / 619.4 |
| vLLM + LMCache | 0.519 / 0.22 / 1.5 | 1.073 / 0.27 / 1.8 | 1.450 / 5.18 / 17.5 | 1.559 / 21.72 / 55.6 | 1.470 / 29.39 / 58.4 |
| HiCache | 0.518 / 0.17 / 1.4 | 1.072 / 0.20 / 1.5 | 1.493 / 3.68 / 14.5 | 1.240 / 26.30 / 94.7 | 0.876 / 47.52 / 92.4 |
| TokenCake | 0.523 / 0.20 / 1.2 | 1.034 / 0.72 / 9.4 | 1.071 / 25.38 / 226.3 | 0.918 / 41.09 / 354.6 | 0.775 / 51.72 / 329.1 |

`unified` over the best baseline in requests a second: 0.98 at 0.025 (Continuum 0.529: every method answers what arrives), 1.00 at 0.050 (vLLM + LMCache), 1.01 at 0.075 (HiCache), 1.09 at 0.100 and 1.14 at 0.125 (vLLM + LMCache); on the 30B's SWE-bench sweep 1.02 at 0.075, 1.09 at 0.100 and 1.14 at 0.125 (HiCache). Lowest mean TTFT: `unified` at every rate; lowest p99: `unified` from 0.075 on (TokenCake 1.2 against 1.4 s at 0.025, HiCache 1.5 against 1.6 s at 0.050). The 30B keeps up longer than the 14B: `unified`, HiCache and vLLM + LMCache never had all slots in use through 0.075; Continuum and TokenCake saturate from 0.075.
**The Terminal-Bench records from here on (2026-12-11 to 12-14) are of runs on the v1 trace, superseded and archived in `results/eval_tb_v1_20261214/` ("The Terminal-Bench trace fix and rerun" below). Their paths name `evaluations/rate/`, where they ran.**
`14B_TerminalBench` (cap 48) began at 22:12:38 UTC 2026-12-11 (`rest chain (resume)` line in `runner_14B_TerminalBench.log`, GPU `GPU-6c5e15e6-...`) with the 0.025 pair.
`14B_TerminalBench` at 0.025, `continuum_lmcache`: done 23:17 UTC, 2,319 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started; 1 request retried by the client); 15.6 sessions in service on average; window 900-3000 s: 0.697 requests a second (0.70 offered), mean TTFT 0.239 s, p50 0.124, p95 0.555, p99 2.837 s; 26.6 ms an output token.
`14B_TerminalBench` at 0.025, `unified`: done 00:20 UTC 2026-12-12, 2,377 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 14.1 sessions in service on average (Continuum 15.6); window 900-3000 s: 0.710 requests a second (0.697), mean TTFT 0.181 s (0.239), p50 0.107 (0.124), p95 0.475 (0.555), p99 1.619 s (2.837); 21.3 ms an output token (26.6): the pair ties at the low end. At 00:20:17 UTC the chain appended `vllm_lmcache`, `sglang_hicache`, `tokencake` at 0.125 and `tokencake`, `vllm_lmcache`, `sglang_hicache` at 0.025 (both `inputs.sha256` OK) and launched the cell's other 21 runs (`vllm_lmcache` at 0.125 first, 00:20:23 UTC).
`14B_TerminalBench` at 0.125, `vllm_lmcache`: done 01:22 UTC, 3,617 requests, 0 errors, `trace_fidelity.py` PASS (161 of 461 started, 300 never); all 48 slots in use from 600 s (`unified` 660 s); window 900-3000 s: 0.961 requests a second (`unified` 1.012, 1.05 times; Continuum 0.615), mean TTFT 20.98 s (18.44), p50 19.6 (15.9), p95 42.9 (39.8), p99 56.4 s (51.5); 37.1 ms an output token; a session's first request 10.9 s, later ones 21.4 s (`unified` 15.5 and 18.5, Continuum 276.8 and 31.5); of the window's 256 sessions the median waited 1,486 s for a slot (`unified` 1,443), 220 never started (209) and 228 were still waiting at 3,000 s (223).
`14B_TerminalBench` at 0.125, `sglang_hicache`: done 02:25 UTC, 2,726 requests, 0 errors, `trace_fidelity.py` PASS (134 of 461 started, 327 never); all 48 slots in use from 660 s; window 900-3000 s: 0.588 requests a second (`unified` 1.012), mean TTFT 36.75 s (18.44), p50 41.1 (15.9), p95 67.5 (39.8), p99 73.2 s (51.5); 62.7 ms an output token; 12,701 of a request's 23,107 prompt tokens uncached on average; of the window's 256 sessions 247 never started and 255 were still waiting at 3,000 s. No `CHECK:` line.
`14B_TerminalBench` at 0.125, `tokencake`: done 03:28 UTC, 3,310 requests, 0 errors, `trace_fidelity.py` PASS (159 of 461 started, 302 never); all 48 slots in use from 600 s; window 900-3000 s: 0.761 requests a second (`unified` 1.012), mean TTFT 21.69 s (18.44), p50 11.2 (15.9), p95 80.2 (39.8), p99 131.5 s (51.5); 56.6 ms an output token; 7,010 of a request's 20,355 prompt tokens uncached on average; a session's first request 0.86 s, later ones 22.5 s. One request sent in the window had no reply when the client stopped (a `CHECK:` line).
**`14B_TerminalBench` 0.125 complete (03:28 UTC 12-12).** Requests answered a second: `unified` 1.012, vLLM + LMCache 0.961, TokenCake 0.761, Continuum 0.615, HiCache 0.588, so `unified` serves 1.05 times the best baseline (14B GAIA 1.11, 14B SWE-bench 1.59 at 0.125). Mean TTFT: `unified` 18.4 s, vLLM + LMCache 21.0, TokenCake 21.7, HiCache 36.8, Continuum 39.8; p99: `unified` 51.5 s, vLLM + LMCache 56.4, HiCache 73.2, TokenCake 131.5, Continuum 479.3. The runner went on to 0.025 (`tokencake` first) at 03:28:22 UTC.
**0.150 added (the author, 2026-12-12 about 04:20 UTC):** "add 0.15 arrival rate as the immediate next run and see how it goes", then "Run unified and vLLM-LMCache as the first two". The point `r150/14B_TerminalBench/points/n48_s0` was written at 04:25 UTC by §4.15.1's block (`make_cell.py --model qwen3_14b --column terminal-bench --cap 48 --seed 0 --study rate/r150 --sessions 549 --wall-s 3600 --systems unified,vllm_lmcache --order fixed`, then `RATE=0.150`): K = 549, the client's seeded arrivals before 3,600 s (`rate_sweep_estimate.arrival_times`, which gives 461 at 0.125; the trace holds 1,310 sessions). Its `settings.env` equals 0.125's but for `RATE` and `RUNS`, and its two method lines equal 0.125's but for `--trees` (checked by diff). To run it next, a hold folder (`r025/14B_TerminalBench/vllm_lmcache/n48_s0`, empty) made the running runner stop before `vllm_lmcache` at 0.025, once TokenCake there ended; `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_r150.sh` (copy: `launchers/chain_r150.sh`; started 04:26 UTC) then removes the hold and its `STOP` lines, runs the 0.150 point (its `r150 chain` lines, with the GPU unit, in `runner_14B_TerminalBench.log`) and relaunches `chain_rest_all_resume.sh`, which skips every finished run. The two runs move the rest of the schedule about 2 h 6 min later: `14B_TerminalBench` done about 00:15 UTC 12-13, `30B_TerminalBench` about 01:10 UTC 12-14.
`14B_TerminalBench` at 0.025, `tokencake`: done 04:30 UTC, 2,338 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.700 requests a second (`unified` 0.710), mean TTFT 0.287 s (0.181), p50 0.156 (0.107), p95 0.570 (0.475), p99 3.706 s (1.619). The runner then stopped at the hold, as planned (`vllm_lmcache STOP 04:30:57 ... exists`).
**0.150 on the 30B too (the author, about 04:35 UTC):** "Also queue 0.15 for the 30B Terminal-Bench, unified, vLLM-LMCache and Continuum first". The point `r150/30B_TerminalBench/points/n64_s0` was written at 04:37 UTC the same way (`make_cell.py --model qwen3_30b_a3b --column terminal-bench --cap 64 --seed 0 --study rate/r150 --sessions 549 --wall-s 3600 --systems unified,vllm_lmcache,continuum_lmcache --order fixed`, then `RATE=0.150`; K = 549). Its `settings.env` equals 30B_TerminalBench 0.125's but for `RATE` and `RUNS`; its `unified` and `continuum_lmcache` lines equal 0.125's and its `vllm_lmcache` line equals 30B_GAIA 0.125's (30B_TerminalBench's 0.125 queue holds only the pair until its append), `--trees` aside. To run it before the sweep resumes, `chain_r150.sh` (waiting on its runner) was stopped at 04:39 UTC, its runner left running, and replaced by `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_r150b.sh` (copy: `launchers/chain_r150b.sh`; started 04:40 UTC): when the 14B 0.150 runner ends with `ALL DONE` it runs the 30B 0.150 point (its `r150 chain` lines, with the GPU unit, in `runner_30B_TerminalBench.log`), then relaunches `chain_rest_all_resume.sh`. The three runs move the rest about 3 h 17 min later: `14B_TerminalBench` done about 03:30 UTC 12-13, `30B_TerminalBench` about 04:30 UTC 12-14. After a preemption: `chain_rest_all_resume.sh` does not know the 0.150 points, so relaunch their runner first (`bash baselines/common/run_baselines.sh <point>` on the unfinished one; finished runs are skipped), then the rest.
`14B_TerminalBench` at 0.150, `unified`: done 05:34 UTC 2026-12-12, 3,938 requests, 0 errors, `trace_fidelity.py` PASS (173 of 549 started, 376 never); all 48 slots in use from 480 s (at 0.125, 660 s); window 900-3000 s (0.1524 sessions arriving a second, 4.48 requests a second offered): 1.005 requests a second (at 0.125, 1.012), mean TTFT 18.84 s (18.44), p50 16.5 (15.9), p95 39.8 (39.8), p99 46.3 s (51.5); 35.4 ms an output token; a session's first request 17.1 s, later ones 18.9 s (15.5 and 18.5); of the window's 320 sessions the median waited 1,614 s for a slot (1,443), 288 never started (209 of 256) and 302 were still waiting at 3,000 s; 0 of 1,053 SSD read dispatches refused host room. Ten-minute windows: 0.960 requests a second in 1,800-2,400 s, 0.925 in 2,400-3,000 s. With every slot in use the server sees the same load as at 0.125: the extra arrivals wait for a slot, which TTFT leaves out.
`14B_TerminalBench` at 0.150, `vllm_lmcache`: done 06:36 UTC, 3,613 requests, 0 errors, `trace_fidelity.py` PASS (162 of 549 started, 387 never); all 48 slots in use from 480 s; window 900-3000 s: 0.934 requests a second (at 0.125, 0.961; `unified` 1.005), mean TTFT 22.56 s (20.98; 18.84), p50 21.5 (19.6; 16.5), p95 44.4 (42.9; 39.8), p99 54.2 s (56.4; 46.3); 36.4 ms an output token; a session's first request 11.2 s, later ones 23.0 s; 299 of the window's 320 sessions never started (`unified` 288).
**0.150 on `14B_TerminalBench` (both runs done 06:36 UTC):** `unified` serves 1.08 times vLLM + LMCache's requests a second (1.05 at 0.125), with a mean TTFT 3.7 s lower (2.5 s at 0.125) and a p99 7.9 s lower (4.9 s). Both have every slot in use from 480 s; `unified` holds its 0.125 throughput (1.005 against 1.012) while vLLM + LMCache's drops 3% (0.934 against 0.961). The chain then started the 30B 0.150 point at 06:36:35 UTC (`unified` first).
**0.150 dropped (the author, 2026-12-12 about 06:40 UTC):** "Drop the 0.15 trials and continue the original evaluations". Stopped at 06:42 UTC: `chain_r150b.sh`, the runner, the client and the server of `unified` at 0.150 on `30B_TerminalBench` (launched 06:36:35 UTC, about 6 min in). That point had no finished run; it was deleted, with its two lines in `runner_30B_TerminalBench.log`. `14B_TerminalBench`'s two finished 0.150 runs moved to `results/eval_r150_14B_TerminalBench/r150/14B_TerminalBench/` (manifest paths rewritten, as the cap-32 GAIA runs'; both still PASS `trace_fidelity.py`); their rows above stay as the record. `evaluations/rate/r150/` is gone, so no figure or table of the sweep has 0.150. `results/.current_run` was emptied and `chain_rest_all_resume.sh` relaunched the original sweep at 06:44:31 UTC (`vllm_lmcache` at 0.025 first). Schedule: `14B_TerminalBench` done about 00:30 UTC 12-13, `30B_TerminalBench` about 01:35 UTC 12-14.
`14B_TerminalBench` at 0.025, `vllm_lmcache`: done 07:46 UTC, 2,351 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.703 requests a second (`unified` 0.710), mean TTFT 0.306 s (0.181), p50 0.178 (0.107), p95 0.701 (0.475), p99 3.452 s (1.619).
`14B_TerminalBench` at 0.025, `sglang_hicache`: done 08:48 UTC, 2,376 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.709 requests a second (`unified` 0.710), mean TTFT 0.200 s (0.181), p50 0.123 (0.107), p95 0.500 (0.475), p99 1.803 s (1.619).
**`14B_TerminalBench` 0.025 complete (08:48 UTC 12-12).** All five answer what arrives (0.697-0.710 requests a second) and tie; `unified` has the lowest mean TTFT (0.181 s; the others 0.200 to 0.306) and p99 (1.62 s; 1.80 to 3.71). The runner went on to 0.050 (`sglang_hicache` first) at 08:48:36 UTC. The cell's interim figures were redrawn at 08:49 UTC from its ten runs (0.025 and 0.125 complete), and 0.025's per-rate figures with all five methods.
`14B_TerminalBench` at 0.050, `sglang_hicache` (the point's first method): done 09:51 UTC, 2,891 requests, 0 errors, `trace_fidelity.py` PASS (137 of 186 started, 49 never); all 48 slots in use from 1,860 s; window 900-3000 s: 0.949 requests a second (1.62 offered), mean TTFT 13.15 s, p50 6.63, p95 61.5, p99 76.8 s; 41.4 sessions in service on average; 36.1 ms an output token; 4,162 of a request's 21,953 prompt tokens uncached on average; of the window's 107 sessions the median waited 43 s for a slot, 19 never started and 25 were still waiting at 3,000 s.
`14B_TerminalBench` at 0.050, `tokencake`: done 10:53 UTC, 3,242 requests, 0 errors, `trace_fidelity.py` PASS (154 of 186 started, 32 never); all 48 slots in use from 1,740 s; window 900-3000 s: 0.976 requests a second (HiCache 0.949), mean TTFT 8.82 s (13.15), p50 1.65 (6.63), p95 32.5 (61.5), p99 130.0 s (76.8); 45.1 ms an output token; 3,753 of a request's 19,493 prompt tokens uncached on average; of the window's 107 sessions the median waited 171 s for a slot, 2 never started and 23 were still waiting at 3,000 s. One request sent in the window had no reply when the client stopped (a `CHECK:` line).
`14B_TerminalBench` at 0.050, `continuum_lmcache`: done 11:56 UTC, 2,700 requests, 0 errors, `trace_fidelity.py` PASS (131 of 186 started, 55 never); all 48 slots in use from 1,680 s; window 900-3000 s: 0.789 requests a second (TokenCake 0.976, HiCache 0.949), mean TTFT 25.50 s, p50 3.12, p95 100.6, p99 698.7 s; 44.4 ms an output token; a session's first request 104.9 s, later ones 22.0 s; of the window's 107 sessions the median waited 305 s for a slot, 25 never started and 37 were still waiting at 3,000 s.
`14B_TerminalBench` at 0.050, `unified`: done 12:59 UTC, 3,741 requests, 0 errors, `trace_fidelity.py` PASS (167 of 186 started, 19 never); all 48 slots in use from 1,860 s; window 900-3000 s: 1.138 requests a second (TokenCake 0.976, 1.17 times; HiCache 0.949; Continuum 0.789), mean TTFT 9.67 s (TokenCake 8.82, HiCache 13.15, Continuum 25.50), p50 7.31 (1.65; 6.63; 3.12), p95 30.7 (32.5; 61.5; 100.6), p99 41.1 s (130.0; 76.8; 698.7); 35.0 ms an output token; a session's first request 7.6 s, later ones 9.8 s; of the window's 107 sessions the median waited 15.8 s for a slot (TokenCake 171, HiCache 43, Continuum 305), none never started (2; 19; 25) and 11 were still waiting at 3,000 s; 0 of 551 SSD read dispatches refused host room. One request sent in the window had no reply when the client stopped (a `CHECK:` line, its first in this cell). TokenCake's lower mean and median TTFT come with sessions held at the slot gate (median wait 171 s against 15.8), which TTFT leaves out.
`14B_TerminalBench` at 0.050, `vllm_lmcache`: done 14:01 UTC, 3,385 requests, 0 errors, `trace_fidelity.py` PASS (154 of 186 started, 32 never); all 48 slots in use from 1,800 s; window 900-3000 s: 1.060 requests a second (`unified` 1.138), mean TTFT 11.58 s (9.67), p50 8.31 (7.31), p95 33.7 (30.7), p99 43.7 s (41.1); of the window's 107 sessions the median waited 89 s for a slot, 2 never started and 17 were still waiting at 3,000 s. One request sent in the window had no reply when the client stopped (a `CHECK:` line).
**`14B_TerminalBench` 0.050 complete (14:01 UTC 12-12).** Requests answered a second: `unified` 1.138, vLLM + LMCache 1.060, TokenCake 0.976, HiCache 0.949, Continuum 0.789, so `unified` serves 1.07 times the best baseline. Mean TTFT: TokenCake 8.82 s, `unified` 9.67, vLLM + LMCache 11.58, HiCache 13.15, Continuum 25.50; p95: `unified` 30.7 s, TokenCake 32.5, vLLM + LMCache 33.7, HiCache 61.5, Continuum 100.6; p99: `unified` 41.1 s, vLLM + LMCache 43.7, HiCache 76.8, TokenCake 130.0, Continuum 698.7. Unlike GAIA at 0.050, every method has all slots in use (from 1,680-1,860 s): Terminal-Bench offers 1.62 requests a second at 0.050 against GAIA's 1.04. Median wait for a slot: `unified` 16 s, HiCache 43, vLLM + LMCache 89, TokenCake 171, Continuum 305. The runner went on to 0.075 (`sglang_hicache` first) at 14:01 UTC. The cell's interim figures were redrawn at 14:01 UTC from its fifteen runs, and 0.050's per-rate figures.
`14B_TerminalBench` at 0.075, `sglang_hicache` (the point's first method): done 15:03 UTC, 2,652 requests, 0 errors, `trace_fidelity.py` PASS (130 of 276 started, 146 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.672 requests a second (2.45 offered; at 0.050, 0.949), mean TTFT 29.12 s, p50 18.0, p95 66.2, p99 72.8 s; 40.8 ms an output token; 10,278 of a request's 22,367 prompt tokens uncached on average (at 0.050, 4,162 of 21,953); of the window's 161 sessions the median waited 1,125 s for a slot, 99 never started and 105 were still waiting at 3,000 s.
`14B_TerminalBench` at 0.075, `vllm_lmcache`: done 16:05 UTC, 3,583 requests, 0 errors, `trace_fidelity.py` PASS (161 of 276 started, 115 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.993 requests a second (HiCache 0.672; at 0.050, 1.060), mean TTFT 18.96 s (29.12), p50 18.2, p95 40.2 (66.2), p99 49.1 s (72.8); 36.8 ms an output token; of the window's 161 sessions the median waited 886 s for a slot, 68 never started and 82 were still waiting at 3,000 s.
`14B_TerminalBench` at 0.075, `unified`: done 17:07 UTC, 3,853 requests, 0 errors, `trace_fidelity.py` PASS (169 of 276 started, 107 never); all 48 slots in use from 1,080 s; window 900-3000 s: 1.078 requests a second (vLLM + LMCache 0.993, 1.09 times; HiCache 0.672), mean TTFT 15.38 s (18.96; 29.12), p50 14.5 (18.2; 18.0), p95 30.7 (40.2; 66.2), p99 39.3 s (49.1; 72.8); 35.3 ms an output token; a session's first request 13.0 s, later ones 15.5 s; of the window's 161 sessions the median waited 790 s for a slot (886; 1,125), 60 never started (68; 99); 0 of 892 SSD read dispatches refused host room.
`14B_TerminalBench` at 0.075, `tokencake`: done 18:10 UTC, 3,330 requests, 0 errors, `trace_fidelity.py` PASS (159 of 276 started, 117 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.890 requests a second (`unified` 1.078), mean TTFT 15.39 s (15.38), p50 5.35 (14.5), p95 55.5 (30.7), p99 181.8 s (39.3); 51.9 ms an output token; 5,236 of a request's 19,358 prompt tokens uncached on average; of the window's 161 sessions the median waited 996 s for a slot, 70 never started and 89 were still waiting at 3,000 s. One request sent in the window had no reply when the client stopped (a `CHECK:` line).
`14B_TerminalBench` at 0.075, `continuum_lmcache`: done 19:13 UTC, 2,732 requests, 0 errors, `trace_fidelity.py` PASS (134 of 276 started, 142 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.665 requests a second, mean TTFT 37.45 s, p50 6.21, p95 230.2, p99 516.8 s; a session's first request 278.6 s, later ones 27.9 s; of the window's 161 sessions the median waited 1,134 s for a slot, 95 never started and 108 were still waiting at 3,000 s.
**`14B_TerminalBench` 0.075 complete (19:13 UTC 12-12).** Requests answered a second: `unified` 1.078, vLLM + LMCache 0.993, TokenCake 0.890, HiCache 0.672, Continuum 0.665, so `unified` serves 1.09 times the best baseline. Mean TTFT: `unified` 15.38 s, TokenCake 15.39, vLLM + LMCache 18.96, HiCache 29.12, Continuum 37.45; p95: `unified` 30.7 s, vLLM + LMCache 40.2, TokenCake 55.5, HiCache 66.2, Continuum 230.2; p99: `unified` 39.3 s, vLLM + LMCache 49.1, HiCache 72.8, TokenCake 181.8, Continuum 516.8. Every method had all slots in use from 1,080 s. The runner went on to 0.100 (`sglang_hicache` first) at 19:13 UTC. The cell's interim figures were redrawn at 19:14 UTC from its twenty runs, and 0.075's per-rate figures.
`14B_TerminalBench` at 0.100, `sglang_hicache` (the point's first method): done 20:16 UTC, 2,712 requests, 0 errors, `trace_fidelity.py` PASS (134 of 372 started, 238 never); all 48 slots in use from 840 s; window 900-3000 s: 0.617 requests a second (3.12 offered), mean TTFT 34.56 s, p50 38.1, p95 65.4, p99 72.1 s; 56.6 ms an output token; 11,761 of a request's 22,899 prompt tokens uncached on average; of the window's 208 sessions 173 never started and 180 were still waiting at 3,000 s.
`14B_TerminalBench` at 0.100, `unified`: done 21:18 UTC, 3,906 requests, 0 errors, `trace_fidelity.py` PASS (171 of 372 started, 201 never); all 48 slots in use from 840 s; window 900-3000 s: 1.026 requests a second (HiCache 0.617), mean TTFT 17.92 s (34.56), p50 15.8 (38.1), p95 36.1 (65.4), p99 43.9 s (72.1); 35.4 ms an output token; a session's first request 15.9 s, later ones 18.0 s; of the window's 208 sessions the median waited 1,200 s for a slot, 136 never started (HiCache 173); 0 of 993 SSD read dispatches refused host room. Ten-minute windows: 0.940 and 0.948 requests a second. Its requests a second by rate: 0.710, 1.138, 1.078, 1.026, 1.012 at 0.025 to 0.125.
`14B_TerminalBench` at 0.100, `vllm_lmcache`: done 22:21 UTC, 3,582 requests, 0 errors, `trace_fidelity.py` PASS (160 of 372 started, 212 never); all 48 slots in use from 780 s; window 900-3000 s: 0.961 requests a second (`unified` 1.026, 1.07 times), mean TTFT 20.71 s (17.92), p50 18.6 (15.8), p95 44.2 (36.1), p99 52.0 s (43.9); of the window's 208 sessions the median waited 1,221 s for a slot (1,200), 147 never started (136).
`14B_TerminalBench` at 0.100, `continuum_lmcache`: done 23:23 UTC, 2,740 requests, 0 errors, `trace_fidelity.py` PASS (136 of 372 started, 236 never); all 48 slots in use from 720 s; window 900-3000 s: 0.620 requests a second (`unified` 1.026), mean TTFT 43.38 s (17.92), p50 6.27 (15.8), p95 249.9 (36.1), p99 776.2 s (43.9); a session's first request 317.2 s, later ones 33.8 s; of the window's 208 sessions 171 never started.
`14B_TerminalBench` at 0.100, `tokencake`: done 00:26 UTC 2026-12-13, 3,287 requests, 0 errors, `trace_fidelity.py` PASS (157 of 372 started, 215 never); all 48 slots in use from 780 s; window 900-3000 s: 0.799 requests a second (`unified` 1.026), mean TTFT 19.60 s (17.92), p50 8.94 (15.8), p95 82.2 (36.1), p99 136.8 s (43.9); 55.7 ms an output token; 6,487 of a request's 20,009 prompt tokens uncached on average; of the window's 208 sessions 150 never started and 168 were still waiting at 3,000 s. One request sent in the window had no reply when the client stopped (a `CHECK:` line).
**`14B_TerminalBench` complete (`ALL DONE` 00:26 UTC 2026-12-13).** All 25 runs 0 errors and `trace_fidelity.py` PASS; `cell_summary.py` prints no `NOT CLEAN` or `CHECK` line on any point. Window 900-3000 s, requests answered a second / mean TTFT s / p99 TTFT s (`14B_TerminalBench_rate_sweep_s0.csv`):

| Method | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `unified` | 0.710 / 0.18 / 1.6 | 1.138 / 9.66 / 41.1 | 1.078 / 15.38 / 39.3 | 1.026 / 17.92 / 43.9 | 1.012 / 18.44 / 51.5 |
| Continuum | 0.697 / 0.24 / 2.8 | 0.789 / 25.50 / 698.7 | 0.665 / 37.45 / 516.8 | 0.620 / 43.38 / 776.2 | 0.615 / 39.84 / 479.3 |
| vLLM + LMCache | 0.703 / 0.31 / 3.5 | 1.060 / 11.58 / 43.7 | 0.993 / 18.96 / 49.1 | 0.961 / 20.71 / 52.0 | 0.961 / 20.98 / 56.4 |
| HiCache | 0.709 / 0.20 / 1.8 | 0.949 / 13.15 / 76.8 | 0.672 / 29.12 / 72.8 | 0.617 / 34.56 / 72.1 | 0.588 / 36.75 / 73.2 |
| TokenCake | 0.700 / 0.29 / 3.7 | 0.976 / 8.82 / 130.0 | 0.890 / 15.39 / 181.8 | 0.799 / 19.60 / 136.8 | 0.761 / 21.70 / 131.5 |

`unified` over the best baseline in requests a second: 1.00 at 0.025 (HiCache), 1.07 at 0.050, 1.09 at 0.075, 1.07 at 0.100 and 1.05 at 0.125 (vLLM + LMCache each time); on the 14B's GAIA sweep 1.24, 1.17 and 1.11 at 0.075 to 0.125, on its SWE-bench sweep 1.62, 1.61 and 1.59. Lowest mean TTFT: `unified` at every rate but 0.050 (TokenCake 8.82 against 9.66 s); lowest p99: `unified` at every rate. Every method has all 48 slots in use from 0.050 on (Terminal-Bench offers 1.62 requests a second at 0.050). Final figures drawn at 00:26 UTC without `--partial`: nine `wrote` lines, no "(interim)", no `partial:` line; their `CHECK:` lines are six runs with one request without a reply at the client's stop (TokenCake at 0.050 to 0.125, `unified` and vLLM + LMCache at 0.050). 0.100's per-rate figures drawn the same minute.
`30B_TerminalBench` (cap 64) began at 00:26:15 UTC 2026-12-13 (`rest chain (resume)` line in `runner_30B_TerminalBench.log`, GPU `GPU-6c5e15e6-...`) with the 0.025 pair.
`30B_TerminalBench` at 0.025, `continuum_lmcache`: done 01:32 UTC 2026-12-13, 2,478 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 11.1 sessions in service on average; window 900-3000 s: 0.715 requests a second (0.70 offered), mean TTFT 0.120 s, p50 0.093, p95 0.297, p99 0.482 s; 13.4 ms an output token.
`30B_TerminalBench` at 0.025, `unified`: done 02:36 UTC, 2,556 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 9.2 sessions in service on average (Continuum 11.1); window 900-3000 s: 0.716 requests a second (0.715), mean TTFT 0.093 s (0.120), p50 0.062 (0.093), p95 0.249 (0.297), p99 0.437 s (0.482); 8.7 ms an output token (13.4): the pair ties at the low end. At 02:36:04 UTC the chain appended `vllm_lmcache`, `tokencake`, `sglang_hicache` at 0.125 and 0.025 (both `inputs.sha256` OK) and launched the cell's other 21 runs (`vllm_lmcache` at 0.125 first, 02:36:10 UTC).
`30B_TerminalBench` at 0.125, `vllm_lmcache`: done 03:40 UTC, 5,604 requests, 0 errors, `trace_fidelity.py` PASS (238 of 461 started, 223 never); all 64 slots in use from 720 s; window 900-3000 s: 1.456 requests a second (`unified` 1.521, 1.04 times; Continuum 1.106), mean TTFT 19.41 s (18.02), p50 17.2 (16.5), p95 36.2 (35.3), p99 46.5 s (43.7); 27.1 ms an output token; a session's first request 15.6 s, later ones 19.5 s (`unified` 17.3 and 18.0, Continuum 153.3 and 22.2); of the window's 256 sessions the median waited 1,086 s for a slot (1,077), 143 never started (138).
`30B_TerminalBench` at 0.125, `tokencake`: done 04:44 UTC, 4,860 requests, 0 errors, `trace_fidelity.py` PASS (214 of 461 started, 247 never); all 64 slots in use from 720 s; window 900-3000 s: 1.305 requests a second (`unified` 1.521), mean TTFT 18.61 s (18.02), p50 6.78 (16.5), p95 82.8 (35.3), p99 158.7 s (43.7); 37.4 ms an output token; 4,806 of a request's 19,313 prompt tokens uncached on average; of the window's 256 sessions 167 never started (138). One request sent in the window had no reply when the client stopped (a `CHECK:` line).
`30B_TerminalBench` at 0.125, `sglang_hicache`: done 05:48 UTC, 4,692 requests, 0 errors, `trace_fidelity.py` PASS (209 of 461 started, 252 never); all 64 slots in use from 720 s; window 900-3000 s: 1.272 requests a second (`unified` 1.521), mean TTFT 23.88 s (18.02), p50 15.9 (16.5), p95 79.9 (35.3), p99 98.0 s (43.7); 26.3 ms an output token; 4,653 of a request's 24,008 prompt tokens uncached on average; of the window's 256 sessions 172 never started (138).
**`30B_TerminalBench` 0.125 complete (05:48 UTC 12-13).** Requests answered a second: `unified` 1.521, vLLM + LMCache 1.456, TokenCake 1.305, HiCache 1.272, Continuum 1.106, so `unified` serves 1.04 times the best baseline (30B GAIA 1.14, 30B SWE-bench 1.14 at 0.125). Mean TTFT: `unified` 18.0 s, TokenCake 18.6, vLLM + LMCache 19.4, HiCache 23.9, Continuum 26.7; p99: `unified` 43.7 s, vLLM + LMCache 46.5, HiCache 98.0, TokenCake 158.7, Continuum 384.5. The runner went on to 0.025 (`vllm_lmcache` first) at 05:48:41 UTC. The cell's interim figures were redrawn at 05:49 UTC from its seven runs, and 0.125's per-rate figures with all five methods.
`30B_TerminalBench` at 0.025, `vllm_lmcache`: done 06:52 UTC, 2,557 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.716 requests a second (`unified` 0.716), mean TTFT 0.142 s (0.093), p50 0.110 (0.062), p95 0.318 (0.249), p99 0.557 s (0.437).
`30B_TerminalBench` at 0.025, `tokencake`: done 07:56 UTC, 2,485 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.711 requests a second (`unified` 0.716), mean TTFT 0.142 s (0.093), p50 0.115 (0.062), p95 0.315 (0.249), p99 0.538 s (0.437).
`30B_TerminalBench` at 0.025, `sglang_hicache`: done 08:58 UTC, 2,556 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); window 900-3000 s: 0.716 requests a second (`unified` 0.716), mean TTFT 0.100 s (0.093), p50 0.070 (0.062), p95 0.269 (0.249), p99 0.453 s (0.437).
**`30B_TerminalBench` 0.025 complete (08:58 UTC 12-13).** All five answer what arrives (0.711-0.716 requests a second) and tie; `unified` has the lowest mean TTFT (0.093 s; the others 0.100 to 0.142) and p99 (0.437 s; 0.453 to 0.557). The runner went on to 0.050 (`continuum_lmcache` first) at 08:58:57 UTC. The cell's interim figures were redrawn at 08:59 UTC from its ten runs (0.025 and 0.125 complete), and 0.025's per-rate figures with all five methods.
`30B_TerminalBench` at 0.050, `continuum_lmcache` (the point's first method): done 10:05 UTC, 4,149 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started; 2 requests retried by the client); never all 64 slots in use (37.5 sessions in service on average); window 900-3000 s: 1.291 requests a second (1.62 offered), mean TTFT 3.66 s, p50 0.19, p95 17.8, p99 61.6 s; 32.9 ms an output token; a session's first request 7.0 s, later ones 3.5 s.
`30B_TerminalBench` at 0.050, `sglang_hicache`: done 11:09 UTC, 4,850 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (28.1 sessions in service on average; Continuum 37.5); window 900-3000 s: 1.444 requests a second (Continuum 1.291), mean TTFT 0.197 s (3.66), p50 0.099 (0.19), p95 0.432 (17.8), p99 2.636 s (61.6); 19.4 ms an output token (32.9).
`30B_TerminalBench` at 0.050, `vllm_lmcache`: done 12:14 UTC, 4,806 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (29.1 sessions in service on average); window 900-3000 s: 1.424 requests a second (HiCache 1.444), mean TTFT 0.361 s (0.197), p50 0.172 (0.099), p95 1.027 (0.432), p99 4.343 s (2.636).
`30B_TerminalBench` at 0.050, `tokencake`: done 13:18 UTC, 4,504 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (34.2 sessions in service on average); window 900-3000 s: 1.355 requests a second (HiCache 1.444), mean TTFT 0.924 s (0.197), p50 0.223 (0.099), p95 4.07 (0.432), p99 10.33 s (2.636).
`30B_TerminalBench` at 0.050, `unified`: done 14:21 UTC, 4,858 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); never all 64 slots in use (28.0 sessions in service on average); window 900-3000 s: 1.444 requests a second (HiCache 1.444), mean TTFT 0.199 s (0.197), p50 0.086 (0.099), p95 0.496 (0.432), p99 2.820 s (2.636); 0 of 21 SSD read dispatches refused host room.
**`30B_TerminalBench` 0.050 complete (14:21 UTC 12-13).** Requests answered a second: `unified` 1.444, HiCache 1.444, vLLM + LMCache 1.424, TokenCake 1.355, Continuum 1.291: `unified` and HiCache tie (1.00 times). Mean TTFT: HiCache 0.197 s, `unified` 0.199, vLLM + LMCache 0.361, TokenCake 0.924, Continuum 3.659; p95: HiCache 0.432 s, `unified` 0.496, vLLM + LMCache 1.027, TokenCake 4.07, Continuum 17.8; p99: HiCache 2.64 s, `unified` 2.82, vLLM + LMCache 4.34, TokenCake 10.33, Continuum 61.59. No method had all slots in use. The runner went on to 0.075 (`vllm_lmcache` first) at 14:21:42 UTC. The cell's interim figures were redrawn at 14:22 UTC from its fifteen runs, and 0.050's per-rate figures.
`30B_TerminalBench` at 0.075, `vllm_lmcache` (the point's first method): done 15:27 UTC, 5,485 requests, 0 errors, `trace_fidelity.py` PASS (235 of 276 started, 41 never); all 64 slots in use from 2,100 s; window 900-3000 s: 1.638 requests a second (2.45 offered), mean TTFT 10.25 s, p50 8.65, p95 27.8, p99 34.5 s; 56.1 sessions in service on average; none of the window's 161 sessions failed to start and 19 were still waiting at 3,000 s.
`30B_TerminalBench` at 0.075, `continuum_lmcache`: done 16:32 UTC, 4,283 requests, 0 errors, `trace_fidelity.py` PASS (196 of 276 started, 80 never); all 64 slots in use from 1,440 s; window 900-3000 s: 1.212 requests a second (vLLM + LMCache 1.638), mean TTFT 21.41 s (10.25), p50 3.12 (8.65), p95 108.6 (27.8), p99 400.6 s (34.5); a session's first request 97.7 s, later ones 17.9 s; of the window's 161 sessions the median waited 400 s for a slot, 33 never started and 50 were still waiting at 3,000 s.
`30B_TerminalBench` at 0.075, `unified`: done 17:37 UTC, 5,770 requests, 0 errors, `trace_fidelity.py` PASS (240 of 276 started, 36 never); all 64 slots in use from 2,460 s; window 900-3000 s: 1.711 requests a second (vLLM + LMCache 1.638, 1.04 times; Continuum 1.212), mean TTFT 8.74 s (10.25), p50 7.00 (8.65), p95 24.1 (27.8), p99 34.3 s (34.5); 25.4 ms an output token; none of the window's 161 sessions failed to start and 15 were still waiting at 3,000 s (19); 0 of 189 SSD read dispatches refused host room.
`30B_TerminalBench` at 0.075, `tokencake`: done 18:41 UTC, 4,464 requests, 0 errors, `trace_fidelity.py` PASS (202 of 276 started, 74 never); all 64 slots in use from 1,440 s; window 900-3000 s: 1.367 requests a second (`unified` 1.711), mean TTFT 13.60 s (8.74), p50 3.42 (7.00), p95 59.3 (24.1), p99 158.8 s (34.3); of the window's 161 sessions the median waited 195 s for a slot, 27 never started and 43 were still waiting at 3,000 s.
`30B_TerminalBench` at 0.075, `sglang_hicache`: done 19:44 UTC, 5,201 requests, 0 errors, `trace_fidelity.py` PASS (225 of 276 started, 51 never); all 64 slots in use from 2,460 s; window 900-3000 s: 1.640 requests a second (`unified` 1.711), mean TTFT 9.75 s (8.74), p50 6.59 (7.00), p95 33.0 (24.1), p99 67.5 s (34.3); 1,916 of a request's 22,297 prompt tokens uncached on average; 4 of the window's 161 sessions never started.
**`30B_TerminalBench` 0.075 complete (19:44 UTC 12-13).** Requests answered a second: `unified` 1.711, HiCache 1.640, vLLM + LMCache 1.638, TokenCake 1.367, Continuum 1.212, so `unified` serves 1.04 times the best baseline. Mean TTFT: `unified` 8.74 s, HiCache 9.75, vLLM + LMCache 10.25, TokenCake 13.60, Continuum 21.41; p95: `unified` 24.1 s, vLLM + LMCache 27.8, HiCache 33.0, TokenCake 59.3, Continuum 108.6; p99: `unified` 34.3 s, vLLM + LMCache 34.5, HiCache 67.5, TokenCake 158.8, Continuum 400.6. The runner went on to 0.100 (`sglang_hicache` first) at 19:44:33 UTC. The cell's interim figures were redrawn at 19:45 UTC from its twenty runs, and 0.075's per-rate figures.
`30B_TerminalBench` at 0.100, `sglang_hicache` (the point's first method): done 20:48 UTC, 4,752 requests, 0 errors, `trace_fidelity.py` PASS (212 of 372 started, 160 never); all 64 slots in use from 1,080 s; window 900-3000 s: 1.394 requests a second (3.12 offered), mean TTFT 19.93 s, p50 14.4, p95 71.6, p99 94.5 s; of the window's 208 sessions the median waited 723 s for a slot, 95 never started and 106 were still waiting at 3,000 s.
`30B_TerminalBench` at 0.100, `tokencake`: done 21:52 UTC, 4,608 requests, 0 errors, `trace_fidelity.py` PASS (205 of 372 started, 167 never); all 64 slots in use from 960 s; window 900-3000 s: 1.312 requests a second (HiCache 1.394), mean TTFT 17.66 s (19.93), p50 6.03 (14.4), p95 77.0 (71.6), p99 163.8 s (94.5); of the window's 208 sessions the median waited 851 s for a slot, 102 never started and 113 were still waiting at 3,000 s.
`30B_TerminalBench` at 0.100, `unified`: done 22:55 UTC, 5,890 requests, 0 errors, `trace_fidelity.py` PASS (242 of 372 started, 130 never); all 64 slots in use from 1,080 s; window 900-3000 s: 1.614 requests a second (HiCache 1.394, 1.16 times; TokenCake 1.312), mean TTFT 15.80 s (19.93; 17.66), p50 15.3 (14.4; 6.03), p95 30.8 (71.6; 77.0), p99 37.5 s (94.5; 163.8); 25.6 ms an output token; of the window's 208 sessions the median waited 676 s for a slot, 65 never started (95; 102); 0 of 311 SSD read dispatches refused host room.
`30B_TerminalBench` at 0.100, `continuum_lmcache`: done 00:02 UTC 2026-12-14, 4,264 requests, 0 errors, `trace_fidelity.py` PASS (195 of 372 started, 177 never); all 64 slots in use from 960 s; window 900-3000 s: 1.106 requests a second (`unified` 1.614), mean TTFT 26.74 s (15.80), p50 3.96 (15.3), p95 153.6 (30.8), p99 297.6 s (37.5); a session's first request 167.8 s, later ones 21.8 s; of the window's 208 sessions the median waited 1,029 s for a slot, 112 never started.
`30B_TerminalBench` at 0.100, `vllm_lmcache` (the cell's last run): done 01:08 UTC 2026-12-14, 5,570 requests, 0 errors, `trace_fidelity.py` PASS (236 of 372 started, 136 never); all 64 slots in use from 1,020 s; window 900-3000 s: 1.524 requests a second (`unified` 1.614, 1.06 times), mean TTFT 17.35 s (15.80), p50 15.9 (15.3), p95 38.9 (30.8), p99 51.5 s (37.5); 27.4 ms an output token (25.6); a session's first request 13.6 s, later ones 17.5 s (`unified` 15.2 and 15.8, Continuum 167.8 and 21.8); of the window's 208 sessions the median waited 699 s for a slot (676), 71 never started (65) and 99 were still waiting at 3,000 s (90).
**`30B_TerminalBench` 0.100 complete (01:08 UTC 12-14).** Requests answered a second: `unified` 1.614, vLLM + LMCache 1.524, HiCache 1.394, TokenCake 1.312, Continuum 1.106, so `unified` serves 1.06 times the best baseline. Mean TTFT: `unified` 15.80 s, vLLM + LMCache 17.35, TokenCake 17.66, HiCache 19.93, Continuum 26.74; p95: `unified` 30.8 s, vLLM + LMCache 38.9, HiCache 71.6, TokenCake 77.0, Continuum 153.6; p99: `unified` 37.5 s, vLLM + LMCache 51.5, HiCache 94.5, TokenCake 163.8, Continuum 297.6.
**`30B_TerminalBench` complete (`ALL DONE` 01:08 UTC 2026-12-14).** All 25 runs 0 errors and `trace_fidelity.py` PASS (2 requests retried by the client in Continuum's 0.050 run); `cell_summary.py` prints no `NOT CLEAN` or `CHECK` line on any point. Window 900-3000 s, requests answered a second / mean TTFT s / p99 TTFT s (`30B_TerminalBench_rate_sweep_s0.csv`):

| Method | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `unified` | 0.716 / 0.09 / 0.4 | 1.444 / 0.20 / 2.8 | 1.711 / 8.74 / 34.3 | 1.614 / 15.80 / 37.5 | 1.521 / 18.02 / 43.7 |
| Continuum | 0.715 / 0.12 / 0.5 | 1.291 / 3.66 / 61.6 | 1.212 / 21.41 / 400.6 | 1.106 / 26.74 / 297.6 | 1.106 / 26.73 / 384.5 |
| vLLM + LMCache | 0.716 / 0.14 / 0.6 | 1.424 / 0.36 / 4.3 | 1.638 / 10.25 / 34.5 | 1.524 / 17.35 / 51.5 | 1.456 / 19.41 / 46.5 |
| HiCache | 0.716 / 0.10 / 0.5 | 1.444 / 0.20 / 2.6 | 1.640 / 9.75 / 67.5 | 1.394 / 19.93 / 94.5 | 1.272 / 23.88 / 98.0 |
| TokenCake | 0.711 / 0.14 / 0.5 | 1.355 / 0.92 / 10.3 | 1.367 / 13.60 / 158.8 | 1.312 / 17.66 / 163.8 | 1.305 / 18.61 / 158.7 |

`unified` over the best baseline in requests a second: 1.00 at 0.025 (vLLM + LMCache), 1.00 at 0.050 (HiCache), 1.04 at 0.075 (HiCache), 1.06 at 0.100 (vLLM + LMCache), 1.04 at 0.125 (vLLM + LMCache); on the 30B's GAIA sweep 1.01, 1.09 and 1.14 at 0.075 to 0.125, on its SWE-bench sweep 1.02, 1.09 and 1.14. Lowest mean TTFT: `unified` at every rate but 0.050 (HiCache 0.197 against 0.199 s); lowest p99: `unified` at every rate but 0.050 (HiCache 2.6 against 2.8 s). No method had all 64 slots in use at 0.025 or 0.050; every method did from 0.075 on. Final figures drawn at 01:08 UTC without `--partial`: nine `wrote` lines, no "(interim)", no `partial:` line; their `CHECK:` lines are one run with one request without a reply at the client's stop (TokenCake at 0.125). 0.100's per-rate figures drawn the same minute.

**Per-rate figures (the author asked on 2026-12-12 for the timeline figures).** As the SWE-bench sweeps' (`plot_ttft_over_time.py`, `timeline_point.py`, `compare_point.py`), in each `r<rate>/<cell>/figures/`: `n<cap>_s0_ttft_over_time` (`.png`, `.pdf`, `.csv`; mean, median and p99 TTFT and requests sent a second in 5-minute bins, one line per method), a `n<cap>_s0_timeline_<method>.png` per method (request lanes over the server's pool, queue and tier panels) and `n<cap>_s0_compare` (`.png`, `.csv`; the requests all methods answered). Drawn by 04:19 UTC 2026-12-12 for every point with finished runs: the ten GAIA points (complete) and three Terminal-Bench points, `14B_TerminalBench` at 0.125 (complete) and 0.025 (the pair; TokenCake was running) and `30B_TerminalBench` at 0.125 (the pair): 13 points, 59 timelines, no error. The Terminal-Bench points are redrawn as their rates complete:

```bash
# host: one cell's per-rate figures, every point with a finished run (about 4 min a complete cell)
CELL=14B_TerminalBench
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -e CELL=$CELL -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'for P in evaluations/rate/r*/$CELL/points/n*_s0; do grep -q . $P/manifest.txt || continue; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_ttft_over_time.py $P; nice -n 19 ionice -c3 python3 -B evaluations/scripts/timeline_point.py $P; nice -n 19 ionice -c3 python3 -B evaluations/scripts/compare_point.py $P; done'
```
-> per point `wrote .../n<cap>_s0_ttft_over_time.png, .pdf and .csv`, a `wrote .../n<cap>_s0_timeline_<method>.png: <N> requests, <S> streams` line per method and `cut: minute <M>; common requests ...; wrote .../n<cap>_s0_compare.png and .csv`.
The same as a script, for any cells (by default the four GAIA and Terminal-Bench cells; `--out <dir>` draws into a container folder instead, to compare): `bash evaluations/scripts/draw_timelines.sh [--out <dir>] [<cell> ...]`. Redrawn so into a scratch folder on 2026-12-14, the 30 rate points' 60 CSVs and 210 PNGs equal the committed ones byte for byte.

**Expected result:** per cell 23 `DONE` lines with `errors 0` and `ALL DONE`; `unified` at 0.125 near §4.16's
expected values (0.96, 1.63, 0.99 and 1.48 requests a second).
**If it differs:** as `EVAL_PLAN.md` §4.16.5; the GAIA cells' refused reads above 5% are known (§4.16's limits).
**Expected lessons:** §4.16's.

Stop: `pkill -f '[c]hain_rest_all.sh'` first (stops the queue; the running runner finishes its points), then, to stop
the run too, `pkill -f '[r]un_baselines.sh'; docker exec sglang_hicache pkill -f '[r]eplay_'` and the servers' stop
scripts (§4.15.2). After a preemption: delete the interrupted method's run folder, driver log and `launcher.log`
lines and note it here; if the 0.125 pairs were not all done, relaunch `chain_r125_pairs.sh`'s remaining points
first; then relaunch the rest with the resumable copy, which skips finished cells, runs a cell's pair and append only
if its 0.125 queue still holds two methods, and logs the GPU unit:

```bash
# host: relaunch the rest of the four cells after a preemption (finished cells and methods are skipped)
setsid nohup bash /home/wanhr/agent_cache_dev/gaia_tb_knee/chain_rest_all_resume.sh > /dev/null 2>&1 < /dev/null &
```
-> prints nothing; the cell it resumes gets a `rest chain (resume): <cell> launched ..., GPU GPU-...` line in its runner
log. If the id is not `GPU-2eb1bb10-...`, note it in the table (§4.15.3). (The chain's copy, kept as a record, is
`launchers/chain_rest_all_resume.sh`; elsewhere, run `baselines/common/run_baselines.sh` on a cell's five points.)

### The four cells' result (100 runs, done 2026-12-14 01:08 UTC)

The Terminal-Bench rows of this section come from runs on the v1 trace, superseded and archived in `results/eval_tb_v1_20261214/` ("The Terminal-Bench trace fix and rerun" below): they stay as the record of those runs. Their numbers were checked against the CSVs before the runs moved; `check_readme_csv.py` finds those CSVs only in the archive now.

All 100 runs of the four cells (five methods at five rates each) ended with 0 errors and `trace_fidelity.py` PASS, and `cell_summary.py` prints no `NOT CLEAN` or `CHECK` line on any point. Every number this README gives for the four cells' runs (970: per-run lines, rate summaries, cell tables) matches the CSVs, checked about 01:15 UTC 2026-12-14 with `/home/wanhr/agent_cache_dev/gaia_tb_knee/check_readme_csv.py <cell>`, kept as `python3 -B evaluations/scripts/check_readme_csv.py <cell>` (host, CPU only; 190, 250, 255 and 275 numbers for `14B_GAIA`, `30B_GAIA`, `14B_TerminalBench` and `30B_TerminalBench`, checked again 2026-12-14). It checks requests answered a second and TTFT mean, p50, p95 and p99; it skips ratios. The two tables below, the best baselines and the lowest-TTFT exceptions are what `python3 -B evaluations/scripts/rate_tables.py` prints from the six cells' CSVs (host, CPU only; every line equal, checked 2026-12-14). `unified` over the best baseline in requests answered a second, window 900-3000 s, with the two SWE-bench sweeps (§4.15) for comparison (each cell's `figures/<cell>/<cell>_rate_sweep_s0.csv`):

| Cell (cap) | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `14B_FreeInference` (48) | 1.00 | 1.03 | 1.62 | 1.61 | 1.59 |
| `30B_FreeInference` (64) | 0.99 | 1.00 | 1.02 | 1.09 | 1.14 |
| `14B_GAIA` (48) | 1.00 | 1.01 | 1.24 | 1.17 | 1.11 |
| `30B_GAIA` (64) | 0.98 | 1.00 | 1.01 | 1.09 | 1.14 |
| `14B_TerminalBench` (48) | 1.00 | 1.07 | 1.09 | 1.07 | 1.05 |
| `30B_TerminalBench` (64) | 1.00 | 1.00 | 1.04 | 1.06 | 1.04 |

The best baseline at 0.075, 0.100 and 0.125: `14B_FreeInference` vLLM + LMCache, Continuum, Continuum; `30B_FreeInference` HiCache, HiCache, HiCache; `14B_GAIA` vLLM + LMCache, Continuum, Continuum; `30B_GAIA` HiCache, vLLM + LMCache, vLLM + LMCache; `14B_TerminalBench` vLLM + LMCache, vLLM + LMCache, vLLM + LMCache; `30B_TerminalBench` HiCache, vLLM + LMCache, vLLM + LMCache.

p99 TTFT in seconds, `unified` / the lowest baseline:

| Cell (cap) | 0.075 | 0.100 | 0.125 |
|---|---|---|---|
| `14B_FreeInference` (48) | 34.8 / 56.2 | 35.4 / 60.5 | 37.3 / 62.2 |
| `30B_FreeInference` (64) | 7.5 / 8.8 | 16.4 / 26.3 | 16.7 / 29.4 |
| `14B_GAIA` (48) | 77.8 / 85.0 | 82.2 / 100.0 | 90.7 / 100.4 |
| `30B_GAIA` (64) | 13.4 / 14.5 | 36.2 / 55.6 | 41.8 / 58.4 |
| `14B_TerminalBench` (48) | 39.3 / 49.1 | 43.9 / 52.0 | 51.5 / 56.4 |
| `30B_TerminalBench` (64) | 34.3 / 34.5 | 37.5 / 51.5 | 43.7 / 46.5 |

Lowest mean TTFT on the four new cells: `unified` everywhere except `14B_GAIA` at 0.050 (HiCache 4.33 against 4.39 s); `14B_GAIA` at 0.125 (Continuum 30.07 against 32.82 s); `14B_TerminalBench` at 0.050 (TokenCake 8.82 against 9.66 s); `30B_TerminalBench` at 0.050 (HiCache 0.197 against 0.199 s). Lowest p99: `unified` everywhere except `14B_GAIA` at 0.025 (HiCache 1.6 against 2.1 s); `30B_GAIA` at 0.025 (TokenCake 1.2 against 1.4 s); `30B_GAIA` at 0.050 (HiCache 1.5 against 1.6 s); `30B_TerminalBench` at 0.050 (HiCache 2.6 against 2.8 s).

## The Terminal-Bench trace fix and rerun (2026-12-14)

**What was wrong.** `scripts/convert_terminal_bench.py` read each Terminus-2 step's timestamp as the time its reply
arrived, and built `data/eval/terminal_bench.programs.jsonl.gz` that way on 2026-12-08 (the "v1 trace"). Terminus-2
stamps a step after its commands have run. So the wait that v1 put before request k was the run time of request k's
own commands, which really ran after request k's reply: every command's run time was played one request early.
- In the replay, each pause followed the reply before the one whose command caused it.
- The first reply's run time was missing, and the last reply's was played.

The read-only audit of 2026-12-13 found it. The GAIA and SWE-bench traces are aligned (checks below).

**Whom it affected.**
- **Every method** replayed the misplaced pauses.
- **The three methods that learn a gap per tool** learned each tool with the next command's run time: unified (its
  hints), Continuum (its per-tool average) and TokenCake (its per-kind history and our estimate).

On the raw trials, the typical error of a per-tool median gap estimate is a factor of 2.5 with the true pairing, 3.3 with
v1's and 3.8 knowing no tool: v1 kept 36 % of what the tool tells a predictor (37,471 waits,
`python3 -B evaluations/scripts/tb_raw_pairing.py 100000 data/raw/terminal_bench_2/submissions/terminal-bench/2.0/Terminus2__*`).

**The fix.** The converter now takes each step's command run time (its timestamp, minus its call's latency, minus the
previous step's timestamp, or the task prompt's for the first step) and plays it before the next call; the last step's
is dropped. Its tests (`scripts/test_convert_terminal_bench.py`) follow Terminus-2's clock: 13 pass, and 4 of them
fail on the old converter. The fix drops no trial: all 1,330 trials carry the task prompt's timestamp, and no first run
time is below the converter's -0.5 s noise floor.

**The v2 trace,** `data/eval/terminal_bench_v2.programs.jsonl.gz`, was built at 03:38 UTC by §4.16.1's command with
only the output name changed (log `data/eval/convert_terminal_bench_v2.log`).
- Hashes: out_sha256 `faadb62a0edd2739...`, trees_sha256 `9ed5200aea632a36...`.
- Contents: 1,310 sessions and 36,695 requests, as before, read from the same raw files (each run's files_sha256 is
  unchanged), with 0 token mismatches and 0 unchained ids.
- `evaluations/scripts/compare_trace_waits.py` on the two builds: only `wait` and `t` differ, and all 34,075 waits from
  request 2 on equal v1's wait one request earlier. The new wait before request 1 has a median of 1.01 s.
- `evaluations/scripts/check_wait_alignment.py`: v1 reads SHIFTED (previous reply's key ×3.12, own key ×2.53), v2 reads
  aligned (×2.53, ×3.02). GAIA reads aligned (×1.61, ×2.26), and so does SWE-bench (×2.29, ×2.39).
- `evaluations/scripts/make_cell.py`'s Terminal-Bench column now names v2. v1 stays as the record of the 50 runs made
  with it.

**The rerun.**
- **The old runs:** all 50 runs on v1, with their figures and runner logs, moved to `results/eval_tb_v1_20261214/`.
- **The new points:** written at the same paths by `make_cell.py`, with every setting as before except the trace
  and the method order of the two 0.125 points and the 14B's 0.025 point ("The order", below).
- **CPU priority:** the baselines that start on the host run at nice 5 as before. That is the author's decision of
  2026-12-14, for consistency with the other cells; see `evaluations/host_activity/README.md`.
- **The order** (the author, 2026-12-14): `unified`, `continuum_lmcache` and `vllm_lmcache` at 0.125 on the 14B, then
  on the 30B (the two 0.125 points were written with those three), then a report; then `append_methods.py --points
  r125:461 --add tokencake,sglang_hicache --after r125` adds the other two at 0.125, and the other four rates follow,
  the 14B before the 30B. The 0.025 to 0.100 points keep `make_cell.py`'s seeded method order, so the 14B's 0.025 point
  runs its methods in another order than v1's (which ran its pair first); the runs do not depend on the order.
- **The smoke test** (`results/eval_tb_v2_smoke/`, 2026-12-14 04:41 to 05:09 UTC): `unified` and `vllm_lmcache` on the
  30B at 0.125 on v2, 600 s each. Both DONE with 0 errors and `trace_fidelity.py` PASS; every new `LAUNCH` field
  recorded (the vLLM server at nice 5, the SGLang server at 0, as the driver logs' `server nice:` lines show); the
  model revisions unchanged after the vLLM boot. `unified`'s hints in the first 600 s: the next pause inside the
  entry's [p10, p90] for 72 % of requests on v2 and on v1, the typical p50 miss x2.05 on v2 and x2.30 on v1
  (`/home/wanhr/agent_cache_dev/tbfix_20261214/smoke_hints.py`).
- **Launched** 05:17:31 UTC 2026-12-14 by `launchers/chain_tb_v2.sh` from zsh with `&` (its lines in
  `runner_TerminalBench_v2.log`), on `GPU-6c5e15e6-320e-0807-642b-f64f97098a18`, the unit of the v1 runs since
  2026-12-11. The first `LAUNCH` line: `engine_tree=ce2c4b15...`, `model_rev=40c06982...` (the 14B), `nice=5`.
- **Done** 10:33:10 UTC 2026-12-16 (`ALL DONE`): 50 runs, all 0 errors, in one boot on the same GPU unit (no
  preemption); the result is "The rerun's result" below.

### The rerun's runs

One line a run, as each ends, written `` `<cell>` (v2) at <rate>, `<method>` `` so that `check_readme_csv.py --tag v2`
reads them; each compares with the same method's v1 run at that rate (archived) in parentheses.

`14B_TerminalBench` (v2) at 0.125, `unified`: done 06:21 UTC 2026-12-14, 3,928 requests, 0 errors, `trace_fidelity.py` PASS (171 of 461 started, 290 never); all 48 slots in use from 600 s; window 900-3000 s: 1.015 requests a second (v1 1.012), mean TTFT 18.41 s (18.44), p50 16.65 (15.87), p95 36.9 (39.8), p99 43.4 s (51.5); 35.1 ms an output token; of the window's 256 sessions the median waited 1,446 s for a slot, 210 never started (209) and 223 were still waiting at 3,000 s; 0 of 1,039 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 72 % of requests (v1 73 %), the typical p50 miss x2.17 (v1 x2.57).
`14B_TerminalBench` (v2) at 0.125, `continuum_lmcache`: done 07:26 UTC, 2,804 requests, 0 errors, `trace_fidelity.py` PASS (136 of 461 started, 325 never; 1 request retried by the client); all 48 slots in use from 540 s; window 900-3000 s: 0.591 requests a second (v1 0.615; `unified` 1.015, 1.72 times), mean TTFT 42.71 s (39.84), p50 6.77 (6.98), p95 243.9 (229.7), p99 585.2 s (479.3); 45.8 ms an output token; a session's first request 339.8 s, later ones 32.3 s (v1 276.8 and 31.5); of the window's 256 sessions the median waited 1,653 s for a slot, 245 never started (243) and 260 were still waiting at 3,000 s.
`14B_TerminalBench` (v2) at 0.125, `vllm_lmcache`: done 08:29 UTC, 3,625 requests, 0 errors, `trace_fidelity.py` PASS (161 of 461 started, 300 never); all 48 slots in use from 600 s; window 900-3000 s: 0.945 requests a second (v1 0.961; `unified` 1.015, 1.07 times), mean TTFT 21.46 s (20.98), p50 19.63 (19.59), p95 43.6 (42.9), p99 54.5 s (56.4); 37.0 ms an output token; of the window's 256 sessions the median waited 1,500 s for a slot, 220 never started (220) and 229 were still waiting at 3,000 s. The 14B's three at 0.125 are done; the 30B's `unified` launched 08:29:14 UTC.
`30B_TerminalBench` (v2) at 0.125, `unified`: done 09:34 UTC, 5,950 requests, 0 errors, `trace_fidelity.py` PASS (245 of 461 started, 216 never); all 64 slots in use from 720 s; window 900-3000 s: 1.516 requests a second (v1 1.521), mean TTFT 18.16 s (18.02), p50 16.87 (16.47), p95 31.9 (35.3), p99 41.8 s (43.7); 25.6 ms an output token; of the window's 256 sessions the median waited 1,079 s for a slot, 136 never started (138) and 164 were still waiting at 3,000 s; 0 of 319 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 73 % of requests (v1 73 %), the typical p50 miss x2.14 (v1 x2.57).
`30B_TerminalBench` (v2) at 0.125, `continuum_lmcache`: done 10:42 UTC, 4,399 requests, 0 errors, `trace_fidelity.py` PASS (196 of 461 started, 265 never); all 64 slots in use from 720 s; window 900-3000 s: 1.125 requests a second (v1 1.106; `unified` 1.516, 1.35 times), mean TTFT 26.06 s (26.73), p50 5.05 (4.91), p95 135.3 (116.7), p99 337.0 s (384.5); 36.1 ms an output token; a session's first request 142.0 s, later ones 21.9 s (v1 153.3 and 22.2); of the window's 256 sessions the median waited 1,316 s for a slot, 185 never started (179) and 199 were still waiting at 3,000 s.
`30B_TerminalBench` (v2) at 0.125, `vllm_lmcache`: done 11:45 UTC, 5,557 requests, 0 errors, `trace_fidelity.py` PASS (239 of 461 started, 222 never); all 64 slots in use from 720 s; window 900-3000 s: 1.438 requests a second (v1 1.456; `unified` 1.516, 1.05 times), mean TTFT 19.99 s (19.41), p50 17.48 (17.23), p95 41.0 (36.2), p99 49.2 s (46.5); 27.0 ms an output token; of the window's 256 sessions the median waited 1,099 s for a slot, 142 never started (143) and 172 were still waiting at 3,000 s.

**The first six (0.125: `unified`, `continuum_lmcache`, `vllm_lmcache` on both models) done 11:45:58 UTC.** Window 900-3000 s, requests answered a second / mean TTFT s / p95 / p99 TTFT s, v2 against v1:

| Cell | Method | v2 | v1 |
|---|---|---|---|
| `14B_TerminalBench` | `unified` | 1.015 / 18.41 / 36.9 / 43.4 | 1.012 / 18.44 / 39.8 / 51.5 |
| `14B_TerminalBench` | `vllm_lmcache` | 0.945 / 21.46 / 43.6 / 54.5 | 0.961 / 20.98 / 42.9 / 56.4 |
| `14B_TerminalBench` | `continuum_lmcache` | 0.591 / 42.71 / 243.9 / 585.2 | 0.615 / 39.84 / 229.7 / 479.3 |
| `30B_TerminalBench` | `unified` | 1.516 / 18.16 / 31.9 / 41.8 | 1.521 / 18.02 / 35.3 / 43.7 |
| `30B_TerminalBench` | `vllm_lmcache` | 1.438 / 19.99 / 41.0 / 49.2 | 1.456 / 19.41 / 36.2 / 46.5 |
| `30B_TerminalBench` | `continuum_lmcache` | 1.125 / 26.06 / 135.3 / 337.0 | 1.106 / 26.73 / 116.7 / 384.5 |

`unified` over the better of the two baselines (vLLM + LMCache both times): 1.07 on the 14B and 1.05 on the 30B (v1: 1.05 and 1.04). Every method's throughput is within 4 % of its v1 run. `unified`'s tail is lighter on v2 (p99 43.4 against 51.5 s on the 14B, 41.8 against 43.7 s on the 30B) and its hints' p50 misses less (x2.17 and x2.14, from x2.57), while vLLM + LMCache's p95 and p99 on the 30B rose; Continuum moved both ways. No repeat has measured run-to-run spread, so changes of a few percent may be noise. The chain appended `sglang_hicache` and `tokencake` at 0.125 (11:46:03 UTC; both `inputs.sha256` OK) and launched the other 44 runs at 11:46:04 UTC, `sglang_hicache` on the 14B first.

`14B_TerminalBench` (v2) at 0.125, `sglang_hicache`: done 12:50 UTC, 2,705 requests, 0 errors, `trace_fidelity.py` PASS (135 of 461 started, 326 never); all 48 slots in use from 600 s; window 900-3000 s: 0.579 requests a second (v1 0.588; `unified` 1.015), mean TTFT 36.96 s (36.75), p50 39.71 (41.12), p95 64.9 (67.5), p99 71.3 s (73.2); 68.4 ms an output token; 13,432 of a request's 22,939 prompt tokens uncached on average; of the window's 256 sessions 246 never started (247) and 255 were still waiting at 3,000 s.
`14B_TerminalBench` (v2) at 0.125, `tokencake`: done 13:54 UTC, 3,174 requests, 0 errors, `trace_fidelity.py` PASS (155 of 461 started, 306 never); all 48 slots in use from 540 s; window 900-3000 s: 0.721 requests a second (v1 0.761; `unified` 1.015), mean TTFT 23.09 s (21.70), p50 11.17 (11.20), p95 76.3 (80.2), p99 141.6 s (131.5); 60.3 ms an output token; 6,503 of a request's 20,323 prompt tokens uncached on average; of the window's 256 sessions 226 never started (222) and 250 were still waiting at 3,000 s.
**`14B_TerminalBench` (v2) 0.125 complete (13:54 UTC 12-14).** Requests answered a second: `unified` 1.015, vLLM + LMCache 0.945, TokenCake 0.721, Continuum 0.591, HiCache 0.579, so `unified` serves 1.07 times the best baseline (v1: 1.05). Mean TTFT: `unified` 18.41 s, vLLM + LMCache 21.46, TokenCake 23.09, HiCache 36.96, Continuum 42.71; p95: `unified` 36.9 s, vLLM + LMCache 43.6, HiCache 64.9, TokenCake 76.3, Continuum 243.9; p99: `unified` 43.4 s, vLLM + LMCache 54.5, HiCache 71.3, TokenCake 141.6, Continuum 585.2. The runner went on to 0.025 (`tokencake` first) at 13:54:07 UTC.
`14B_TerminalBench` (v2) at 0.025, `tokencake`: done 14:58 UTC, 2,338 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 15.1 sessions in service on average; window 900-3000 s: 0.702 requests a second (v1 0.700), mean TTFT 0.244 s (0.287), p50 0.157 (0.156), p95 0.528 (0.570), p99 1.563 s (3.706); 24.0 ms an output token.
`14B_TerminalBench` (v2) at 0.025, `continuum_lmcache`: done 16:01 UTC, 2,325 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started; 1 request retried by the client); 15.6 sessions in service on average; window 900-3000 s: 0.700 requests a second (v1 0.697), mean TTFT 0.276 s (0.239), p50 0.121 (0.124), p95 0.534 (0.555), p99 4.208 s (2.837); 26.6 ms an output token.
`14B_TerminalBench` (v2) at 0.025, `vllm_lmcache`: done 17:04 UTC, 2,357 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 14.7 sessions in service on average; window 900-3000 s: 0.706 requests a second (v1 0.703), mean TTFT 0.291 s (0.306), p50 0.181 (0.178), p95 0.585 (0.701), p99 3.152 s (3.452); 22.3 ms an output token.
`14B_TerminalBench` (v2) at 0.025, `unified`: done 18:07 UTC, 2,385 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 14.1 sessions in service on average; window 900-3000 s: 0.712 requests a second (v1 0.710), mean TTFT 0.174 s (0.181), p50 0.106 (0.107), p95 0.494 (0.475), p99 0.965 s (1.619); 21.1 ms an output token; 0 of 4 SSD read dispatches refused host room.
`14B_TerminalBench` (v2) at 0.025, `sglang_hicache`: done 19:09 UTC, 2,384 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 14.1 sessions in service on average; window 900-3000 s: 0.712 requests a second (v1 0.709), mean TTFT 0.186 s (0.200), p50 0.125 (0.125), p95 0.491 (0.500), p99 1.241 s (1.803); 21.2 ms an output token.
**`14B_TerminalBench` (v2) 0.025 complete (19:09 UTC 12-14).** All five answer what arrives (0.700 to 0.712 requests a second, 0.70 offered) and tie on throughput. Mean TTFT: `unified` 0.174 s, HiCache 0.186, TokenCake 0.244, Continuum 0.276, vLLM + LMCache 0.291; p99: `unified` 0.965 s, HiCache 1.241, TokenCake 1.563, vLLM + LMCache 3.152, Continuum 4.208 (on v1, unified's were 0.181 and 1.619 s, the lowest too). The runner went on to 0.050 (`sglang_hicache` first) at 19:09:38 UTC.
`14B_TerminalBench` (v2) at 0.050, `sglang_hicache`: done 20:12 UTC, 2,852 requests, 0 errors, `trace_fidelity.py` PASS (136 of 186 started, 50 never); all 48 slots in use from 1,860 s; window 900-3000 s: 0.923 requests a second (v1 0.949), mean TTFT 13.54 s (13.15), p50 5.87 (6.63), p95 55.7 (61.5), p99 67.4 s (76.8); 36.2 ms an output token; 4,708 of a request's 21,756 prompt tokens uncached on average; of the window's 107 sessions 20 never started (19) and 28 were still waiting at 3,000 s.
`14B_TerminalBench` (v2) at 0.050, `tokencake`: done 21:15 UTC, 3,196 requests, 0 errors, `trace_fidelity.py` PASS (151 of 186 started, 35 never); all 48 slots in use from 1,740 s; window 900-3000 s: 0.962 requests a second (v1 0.976), mean TTFT 9.68 s (8.82), p50 1.69 (1.65), p95 44.6 (32.5), p99 111.7 s (130.0); 46.2 ms an output token; 3,862 of a request's 19,232 prompt tokens uncached on average; of the window's 107 sessions the median waited 183 s for a slot, 5 never started (2) and 25 were still waiting at 3,000 s.
`14B_TerminalBench` (v2) at 0.050, `continuum_lmcache`: done 22:18 UTC, 2,815 requests, 0 errors, `trace_fidelity.py` PASS (138 of 186 started, 48 never; 1 request retried by the client); all 48 slots in use from 1,680 s; window 900-3000 s: 0.799 requests a second (v1 0.789), mean TTFT 23.18 s (25.50), p50 2.87 (3.12), p95 92.2 (100.6), p99 514.1 s (698.7); 44.1 ms an output token; a session's first request 107.8 s, later ones 19.4 s (v1 104.9 and 22.0); of the window's 107 sessions the median waited 354 s for a slot, 18 never started (25) and 36 were still waiting at 3,000 s.
`14B_TerminalBench` (v2) at 0.050, `unified`: done 23:20 UTC, 3,738 requests, 0 errors, `trace_fidelity.py` PASS (167 of 186 started, 19 never); all 48 slots in use from 1,800 s; window 900-3000 s: 1.132 requests a second (v1 1.138), mean TTFT 9.62 s (9.67), p50 7.18 (7.31), p95 28.3 (30.7), p99 36.7 s (41.1); 35.1 ms an output token; none of the window's 107 sessions failed to start (0) and 11 were still waiting at 3,000 s; 0 of 627 SSD read dispatches refused host room; one request sent in the window had no reply when the client stopped (a `CHECK:` line). Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 72 % of requests (v1 73 %), the typical p50 miss x2.15 (v1 x2.54).
`14B_TerminalBench` (v2) at 0.050, `vllm_lmcache`: done 00:23 UTC 2026-12-15, 3,421 requests, 0 errors, `trace_fidelity.py` PASS (159 of 186 started, 27 never); all 48 slots in use from 1,800 s; window 900-3000 s: 1.067 requests a second (v1 1.060; `unified` 1.132, 1.06 times), mean TTFT 11.40 s (11.58), p50 8.89 (8.89), p95 32.7 (33.7), p99 42.9 s (43.7); 37.2 ms an output token; of the window's 107 sessions the median waited 116 s for a slot, none failed to start (2) and 15 were still waiting at 3,000 s; one request sent in the window had no reply when the client stopped (a `CHECK:` line).
**`14B_TerminalBench` (v2) 0.050 complete (00:23 UTC 12-15).** Requests answered a second: `unified` 1.132, vLLM + LMCache 1.067, TokenCake 0.962, HiCache 0.923, Continuum 0.799, so `unified` serves 1.06 times the best baseline (v1: 1.07). Mean TTFT: `unified` 9.62 s, TokenCake 9.68, vLLM + LMCache 11.40, HiCache 13.54, Continuum 23.18; p95: `unified` 28.3 s, vLLM + LMCache 32.7, TokenCake 44.6, HiCache 55.7, Continuum 92.2; p99: `unified` 36.7 s, vLLM + LMCache 42.9, HiCache 67.4, TokenCake 111.7, Continuum 514.1. The runner went on to 0.075 at 00:23 UTC.
`14B_TerminalBench` (v2) at 0.075, `sglang_hicache`: done 01:25 UTC, 2,686 requests, 0 errors, `trace_fidelity.py` PASS (131 of 276 started, 145 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.688 requests a second (v1 0.672), mean TTFT 28.66 s (29.12), p50 15.49 (17.99), p95 68.4 (66.2), p99 74.2 s (72.8); 40.1 ms an output token; 9,754 of a request's 22,363 prompt tokens uncached on average; of the window's 161 sessions the median waited 1,127 s for a slot, 98 never started (99) and 103 were still waiting at 3,000 s (105).
`14B_TerminalBench` (v2) at 0.075, `vllm_lmcache`: done 02:27 UTC, 3,523 requests, 0 errors, `trace_fidelity.py` PASS (161 of 276 started, 115 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.981 requests a second (v1 0.993), mean TTFT 19.87 s (18.96), p50 18.53 (18.22), p95 44.2 (40.2), p99 54.7 s (49.1); 37.0 ms an output token; of the window's 161 sessions the median waited 903 s for a slot, 68 never started (68) and 82 were still waiting at 3,000 s (82).
`14B_TerminalBench` (v2) at 0.075, `unified`: done 03:30 UTC, 3,856 requests, 0 errors, `trace_fidelity.py` PASS (168 of 276 started, 108 never); all 48 slots in use from 1,080 s; window 900-3000 s: 1.070 requests a second (v1 1.078), mean TTFT 15.61 s (15.38), p50 13.37 (14.51), p95 32.7 (30.7), p99 38.2 s (39.3); 35.4 ms an output token; of the window's 161 sessions the median waited 787 s for a slot, 61 never started (60) and 76 were still waiting at 3,000 s (76); 0 of 894 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 72 % of requests (v1 73 %), the typical p50 miss x2.15 (v1 x2.58).
`14B_TerminalBench` (v2) at 0.075, `tokencake`: done 04:33 UTC, 3,205 requests, 0 errors, `trace_fidelity.py` PASS (156 of 276 started, 120 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.830 requests a second (v1 0.890), mean TTFT 17.21 s (15.39), p50 6.89 (5.35), p95 70.1 (55.5), p99 143.9 s (181.8); 55.0 ms an output token; 5,387 of a request's 19,478 prompt tokens uncached on average; of the window's 161 sessions the median waited 1,109 s for a slot (996), 73 never started (70) and 97 were still waiting at 3,000 s (89); one request sent in the window had no reply when the client stopped (a `CHECK:` line).
`14B_TerminalBench` (v2) at 0.075, `continuum_lmcache`: done 05:36 UTC, 2,725 requests, 0 errors, `trace_fidelity.py` PASS (133 of 276 started, 143 never); all 48 slots in use from 1,080 s; window 900-3000 s: 0.665 requests a second (v1 0.665), mean TTFT 34.55 s (37.45), p50 5.90 (6.21), p95 207.9 (230.2), p99 468.7 s (516.8); 45.8 ms an output token; a session's first request 171.9 s, later ones 29.2 s (v1 278.6 and 27.9); of the window's 161 sessions the median waited 1,134 s for a slot (1,134), 96 never started (95) and 109 were still waiting at 3,000 s (108).
**`14B_TerminalBench` (v2) 0.075 complete (05:36 UTC 12-15).** Requests answered a second: `unified` 1.070, vLLM + LMCache 0.981, TokenCake 0.830, HiCache 0.688, Continuum 0.665, so `unified` serves 1.09 times the best baseline (v1: 1.09). Mean TTFT: `unified` 15.61 s, TokenCake 17.21, vLLM + LMCache 19.87, HiCache 28.66, Continuum 34.55; p95: `unified` 32.7 s, vLLM + LMCache 44.2, HiCache 68.4, TokenCake 70.1, Continuum 207.9; p99: `unified` 38.2 s, vLLM + LMCache 54.7, HiCache 74.2, TokenCake 143.9, Continuum 468.7. TokenCake answered 7 % fewer requests a second than on v1 (0.830 against 0.890); the other four moved by 2.4 % or less. The runner went on to 0.100 at 05:36 UTC.
`14B_TerminalBench` (v2) at 0.100, `sglang_hicache`: done 06:39 UTC, 2,683 requests, 0 errors, `trace_fidelity.py` PASS (133 of 372 started, 239 never); all 48 slots in use from 780 s; window 900-3000 s: 0.605 requests a second (v1 0.617), mean TTFT 35.08 s (34.56), p50 37.39 (38.10), p95 64.6 (65.4), p99 78.2 s (72.1); 62.5 ms an output token (v1 56.6); 12,324 of a request's 22,915 prompt tokens uncached on average (v1 11,761); of the window's 208 sessions the median waited 1,483 s for a slot (1,483), 174 never started (173) and 182 were still waiting at 3,000 s (180).
`14B_TerminalBench` (v2) at 0.100, `unified`: done 07:42 UTC, 3,903 requests, 0 errors, `trace_fidelity.py` PASS (169 of 372 started, 203 never); all 48 slots in use from 780 s; window 900-3000 s: 1.020 requests a second (v1 1.026), mean TTFT 18.09 s (17.92), p50 15.72 (15.81), p95 38.2 (36.1), p99 47.1 s (43.9); 35.4 ms an output token; of the window's 208 sessions the median waited 1,201 s for a slot (1,200), 138 never started (136) and 152 were still waiting at 3,000 s (151); 0 of 979 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 72 % of requests (v1 73 %), the typical p50 miss x2.16 (v1 x2.55).
`14B_TerminalBench` (v2) at 0.100, `vllm_lmcache`: done 08:44 UTC, 3,587 requests, 0 errors, `trace_fidelity.py` PASS (161 of 372 started, 211 never); all 48 slots in use from 780 s; window 900-3000 s: 0.959 requests a second (v1 0.961; `unified` 1.020, 1.06 times), mean TTFT 21.16 s (20.71), p50 18.78 (18.62), p95 45.5 (44.2), p99 52.8 s (52.0); 36.9 ms an output token; of the window's 208 sessions the median waited 1,246 s for a slot (1,221), 146 never started (147) and 155 were still waiting at 3,000 s (156).
`14B_TerminalBench` (v2) at 0.100, `continuum_lmcache`: done 09:47 UTC, 2,853 requests, 0 errors, `trace_fidelity.py` PASS (137 of 372 started, 235 never); all 48 slots in use from 720 s; window 900-3000 s: 0.610 requests a second (v1 0.620), mean TTFT 38.66 s (43.38), p50 6.26 (6.27), p95 261.7 (249.9), p99 582.7 s (776.2); 45.5 ms an output token; a session's first request 260.8 s, later ones 30.8 s (v1 317.2 and 33.8); of the window's 208 sessions the median waited 1,489 s for a slot (1,493), 170 never started (171) and 185 were still waiting at 3,000 s (185).
`14B_TerminalBench` (v2) at 0.100, `tokencake`: done 10:50 UTC, 3,323 requests, 0 errors, `trace_fidelity.py` PASS (157 of 372 started, 215 never); all 48 slots in use from 780 s; window 900-3000 s: 0.799 requests a second (v1 0.799), mean TTFT 19.83 s (19.60), p50 9.67 (8.94), p95 82.4 (82.2), p99 140.4 s (136.8); 56.0 ms an output token; 6,395 of a request's 20,081 prompt tokens uncached on average; of the window's 208 sessions the median waited 1,377 s for a slot (1,361), 150 never started (150) and 169 were still waiting at 3,000 s (168); one request sent in the window had no reply when the client stopped (a `CHECK:` line).
**`14B_TerminalBench` (v2) 0.100 complete (10:50 UTC 12-15).** Requests answered a second: `unified` 1.020, vLLM + LMCache 0.959, TokenCake 0.799, Continuum 0.610, HiCache 0.605, so `unified` serves 1.06 times the best baseline (v1: 1.07). Mean TTFT: `unified` 18.09 s, TokenCake 19.83, vLLM + LMCache 21.16, HiCache 35.08, Continuum 38.66; p95: `unified` 38.2 s, vLLM + LMCache 45.5, HiCache 64.6, TokenCake 82.4, Continuum 261.7; p99: `unified` 47.1 s, vLLM + LMCache 52.8, HiCache 78.2, TokenCake 140.4, Continuum 582.7. The 14B's 25 runs are done; the runner went on to the 30B's 0.125 (`tokencake`) at 10:50 UTC.
**`14B_TerminalBench` (v2) complete (10:50 UTC 12-15).** 25 runs, 0 errors, every point `trace_fidelity.py` PASS; the cell's final figures (no "(interim)") and the per-rate timelines are drawn, and `check_readme_csv.py 14B_TerminalBench --tag v2` matches 215 of 215 numbers. `unified` over the best baseline in requests answered a second, by rate from 0.025 to 0.125: 1.00 (HiCache ties), 1.06, 1.09, 1.06, 1.07 (v1: 1.00, 1.07, 1.09, 1.07, 1.05). `unified` has the lowest mean, p95 and p99 TTFT at every rate but one: at 0.025 HiCache's p95 is 3 ms lower (0.491 against 0.494 s). On v1 TokenCake had the lowest mean at 0.050 (8.82 against 9.67 s); on v2 `unified` has it (9.62 against TokenCake's 9.68 s).
`30B_TerminalBench` (v2) at 0.125, `tokencake`: done 11:55 UTC, 4,685 requests, 0 errors, `trace_fidelity.py` PASS (208 of 461 started, 253 never); all 64 slots in use from 720 s; window 900-3000 s: 1.273 requests a second (v1 1.305), mean TTFT 19.28 s (18.61), p50 8.30 (6.78), p95 72.8 (82.8), p99 158.4 s (158.7); 40.1 ms an output token; 4,372 of a request's 19,303 prompt tokens uncached on average; of the window's 256 sessions the median waited 1,190 s for a slot (1,165), 173 never started (167) and 188 were still waiting at 3,000 s (182); one request sent in the window had no reply when the client stopped (a `CHECK:` line).
`30B_TerminalBench` (v2) at 0.125, `sglang_hicache`: done 12:58 UTC, 4,688 requests, 0 errors, `trace_fidelity.py` PASS (210 of 461 started, 251 never); all 64 slots in use from 720 s; window 900-3000 s: 1.267 requests a second (v1 1.272), mean TTFT 23.63 s (23.88), p50 15.96 (15.85), p95 79.6 (79.9), p99 95.4 s (98.0); 26.4 ms an output token; 4,695 of a request's 24,000 prompt tokens uncached on average (v1 4,653); of the window's 256 sessions the median waited 1,115 s for a slot (1,111), 171 never started (172) and 180 were still waiting at 3,000 s (182).
**`30B_TerminalBench` (v2) 0.125 complete (12:58 UTC 12-15).** Requests answered a second: `unified` 1.516, vLLM + LMCache 1.438, TokenCake 1.273, HiCache 1.267, Continuum 1.125, so `unified` serves 1.05 times the best baseline (v1: 1.04). Mean TTFT: `unified` 18.16 s, TokenCake 19.28, vLLM + LMCache 19.99, HiCache 23.63, Continuum 26.05; p95: `unified` 31.9 s, vLLM + LMCache 41.0, TokenCake 72.8, HiCache 79.6, Continuum 135.3; p99: `unified` 41.8 s, vLLM + LMCache 49.2, HiCache 95.4, TokenCake 158.4, Continuum 337.0. The runner went on to 0.025 (`continuum_lmcache`) at 12:58 UTC.
`30B_TerminalBench` (v2) at 0.025, `continuum_lmcache`: done 14:04 UTC, 2,484 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 11.3 sessions in service on average; window 900-3000 s: 0.716 requests a second (v1 0.715), mean TTFT 0.123 s (0.120), p50 0.098 (0.093), p95 0.292 (0.297), p99 0.470 s (0.482); 14.0 ms an output token.
`30B_TerminalBench` (v2) at 0.025, `unified`: done 15:08 UTC, 2,561 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 9.2 sessions in service on average; window 900-3000 s: 0.717 requests a second (v1 0.716), mean TTFT 0.097 s (0.093), p50 0.067 (0.062), p95 0.254 (0.250), p99 0.440 s (0.437); 9.0 ms an output token; 0 of 3 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 74 % of requests (v1 74 %), the typical p50 miss x1.94 (v1 x2.34).
`30B_TerminalBench` (v2) at 0.025, `vllm_lmcache`: done 16:13 UTC, 2,562 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 9.2 sessions in service on average; window 900-3000 s: 0.716 requests a second (v1 0.716), mean TTFT 0.146 s (0.142), p50 0.116 (0.110), p95 0.324 (0.318), p99 0.526 s (0.557); 8.5 ms an output token.
`30B_TerminalBench` (v2) at 0.025, `tokencake`: done 17:17 UTC, 2,442 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 11.3 sessions in service on average; window 900-3000 s: 0.705 requests a second (v1 0.711), mean TTFT 0.157 s (0.142), p50 0.132 (0.115), p95 0.323 (0.315), p99 0.491 s (0.538); 14.2 ms an output token.
`30B_TerminalBench` (v2) at 0.025, `sglang_hicache`: done 18:21 UTC, 2,561 requests, 0 errors, `trace_fidelity.py` PASS (all 99 started); 9.2 sessions in service on average; window 900-3000 s: 0.717 requests a second (v1 0.716), mean TTFT 0.099 s (0.100), p50 0.070 (0.070), p95 0.264 (0.269), p99 0.437 s (0.453); 8.9 ms an output token.
**`30B_TerminalBench` (v2) 0.025 complete (18:21 UTC 12-15).** All five answer what arrives (0.705 to 0.717 requests a second; no session waited for a slot) and tie on throughput. Mean TTFT: `unified` 0.097 s, HiCache 0.099, Continuum 0.123, vLLM + LMCache 0.146, TokenCake 0.157; p95: `unified` 0.254 s, HiCache 0.264, Continuum 0.292, TokenCake 0.323, vLLM + LMCache 0.324; p99: HiCache 0.437 s, `unified` 0.440, Continuum 0.470, TokenCake 0.491, vLLM + LMCache 0.526 (on v1, unified's mean and p99 were 0.093 and 0.437 s, both the lowest). HiCache's p99 is 3 ms under unified's: a tie at this load. The runner went on to 0.050 (`continuum_lmcache` first) at 18:21:01 UTC.
`30B_TerminalBench` (v2) at 0.050, `continuum_lmcache`: done 19:27 UTC, 4,197 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started; 2 requests retried by the client); 37.6 sessions in service on average, the 64 slots never all in use; window 900-3000 s: 1.293 requests a second (v1 1.291), mean TTFT 3.50 s (3.66), p50 0.182 (0.190), p95 18.1 (17.8), p99 53.3 s (61.6); 32.4 ms an output token; a session's first request 10.04 s, later ones 3.23 s (v1 6.98 and 3.52).
`30B_TerminalBench` (v2) at 0.050, `sglang_hicache`: done 20:32 UTC, 4,862 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); 28.2 sessions in service on average; window 900-3000 s: 1.448 requests a second (v1 1.444), mean TTFT 0.180 s (0.197), p50 0.100 (0.099), p95 0.398 (0.432), p99 2.187 s (2.636); 19.4 ms an output token.
`30B_TerminalBench` (v2) at 0.050, `vllm_lmcache`: done 21:37 UTC, 4,803 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); 29.2 sessions in service on average; window 900-3000 s: 1.434 requests a second (v1 1.424), mean TTFT 0.298 s (0.361), p50 0.171 (0.172), p95 0.754 (1.027), p99 3.030 s (4.344); 20.8 ms an output token.
`30B_TerminalBench` (v2) at 0.050, `tokencake`: done 22:41 UTC, 4,489 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); 35.3 sessions in service on average; window 900-3000 s: 1.346 requests a second (v1 1.355), mean TTFT 1.199 s (0.924), p50 0.251 (0.223), p95 5.043 (4.072), p99 13.100 s (10.326); 30.7 ms an output token.
`30B_TerminalBench` (v2) at 0.050, `unified`: done 23:45 UTC, 4,870 requests, 0 errors, `trace_fidelity.py` PASS (all 186 started); 28.2 sessions in service on average; window 900-3000 s: 1.449 requests a second (v1 1.444), mean TTFT 0.199 s (0.199), p50 0.085 (0.086), p95 0.484 (0.496), p99 2.876 s (2.820); 19.4 ms an output token; 0 of 21 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 72 % of requests (v1 74 %), the typical p50 miss x2.06 (v1 x2.47).
**`30B_TerminalBench` (v2) 0.050 complete (23:45 UTC 12-15).** The 64 slots never all fill and every session starts. Requests answered a second: `unified` 1.449, HiCache 1.448, vLLM + LMCache 1.434, TokenCake 1.346, Continuum 1.293, so `unified` and HiCache tie (v1: 1.444 each). HiCache has the lowest mean, p95 and p99 TTFT here: mean HiCache 0.180 s, `unified` 0.199, vLLM + LMCache 0.298, TokenCake 1.199, Continuum 3.496; p95 HiCache 0.398 s, `unified` 0.484, vLLM + LMCache 0.754, TokenCake 5.043, Continuum 18.098; p99 HiCache 2.187 s, `unified` 2.876, vLLM + LMCache 3.030, TokenCake 13.100, Continuum 53.312. `unified` has the lowest p50 (0.085 against HiCache's 0.100 s). On v1 HiCache's p95 and p99 were lower as well (0.432 and 2.636 s against unified's 0.496 and 2.820). The slow requests are returning ones that hit the cache (unified's 56 requests over 2 s have a median of 596 prompt tokens uncached, HiCache's 37 a median of 544), bunched in minutes 30 to 50: queueing in bursts, not cache misses. The runner went on to 0.075 (`vllm_lmcache` first) at 23:45:14 UTC.
`30B_TerminalBench` (v2) at 0.075, `vllm_lmcache`: done 00:51 UTC 2026-12-16, 5,466 requests, 0 errors, `trace_fidelity.py` PASS (233 of 276 started, 43 never); all 64 slots in use from 2,100 s; window 900-3000 s: 1.641 requests a second (v1 1.638), mean TTFT 10.31 s (10.25), p50 8.13 (8.65), p95 27.2 (27.8), p99 35.0 s (34.5); 27.3 ms an output token; of the window's 161 sessions none failed to start (0) and 19 were still waiting at 3,000 s (19).
`30B_TerminalBench` (v2) at 0.075, `continuum_lmcache`: done 01:57 UTC, 4,328 requests, 0 errors, `trace_fidelity.py` PASS (197 of 276 started, 79 never); all 64 slots in use from 1,440 s; window 900-3000 s: 1.250 requests a second (v1 1.212), mean TTFT 22.36 s (21.41), p50 3.20 (3.12), p95 83.3 (108.6), p99 477.6 s (400.6); 35.9 ms an output token; a session's first request 149.9 s, later ones 16.7 s (v1 97.7 and 17.9); of the window's 161 sessions the median waited 366 s for a slot (400), 32 never started (33) and 49 were still waiting at 3,000 s (50).
`30B_TerminalBench` (v2) at 0.075, `unified`: done 03:02 UTC, 5,781 requests, 0 errors, `trace_fidelity.py` PASS (239 of 276 started, 37 never); all 64 slots in use from 2,460 s; window 900-3000 s: 1.710 requests a second (v1 1.711), mean TTFT 8.69 s (8.74), p50 6.90 (7.00), p95 24.3 (24.1), p99 34.6 s (34.3); 25.4 ms an output token; of the window's 161 sessions none failed to start (0) and 15 were still waiting at 3,000 s (15); 0 of 176 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 73 % of requests (v1 74 %), the typical p50 miss x2.12 (v1 x2.58).
`30B_TerminalBench` (v2) at 0.075, `tokencake`: done 04:06 UTC, 4,503 requests, 0 errors, `trace_fidelity.py` PASS (203 of 276 started, 73 never); all 64 slots in use from 1,440 s; window 900-3000 s: 1.373 requests a second (v1 1.367), mean TTFT 13.22 s (13.60), p50 3.45 (3.42), p95 52.8 (59.3), p99 150.5 s (158.8); 41.0 ms an output token; 3,102 of a request's 18,000 prompt tokens uncached on average; of the window's 161 sessions the median waited 138 s for a slot (195), 26 never started (27) and 41 were still waiting at 3,000 s (43).
`30B_TerminalBench` (v2) at 0.075, `sglang_hicache`: done 05:09 UTC, 5,125 requests, 0 errors, `trace_fidelity.py` PASS (223 of 276 started, 53 never); all 64 slots in use from 2,400 s; window 900-3000 s: 1.640 requests a second (v1 1.640), mean TTFT 9.51 s (9.75), p50 6.20 (6.58), p95 31.3 (33.0), p99 67.2 s (67.5); 25.8 ms an output token; 1,859 of a request's 22,286 prompt tokens uncached on average; of the window's 161 sessions 6 never started (4) and 18 were still waiting at 3,000 s (18).
**`30B_TerminalBench` (v2) 0.075 complete (05:09 UTC 12-16).** Requests answered a second: `unified` 1.710, vLLM + LMCache 1.641, HiCache 1.640, TokenCake 1.373, Continuum 1.250, so `unified` serves 1.04 times the best baseline (v1: 1.04). Mean TTFT: `unified` 8.69 s, HiCache 9.51, vLLM + LMCache 10.31, TokenCake 13.22, Continuum 22.36; p95: `unified` 24.3 s, vLLM + LMCache 27.2, HiCache 31.3, TokenCake 52.8, Continuum 83.3; p99: `unified` 34.6 s, vLLM + LMCache 35.0, HiCache 67.2, TokenCake 150.5, Continuum 477.6. The p50 is lower for Continuum (3.20 s), TokenCake (3.45) and HiCache (6.20) than for `unified` (6.90). The runner went on to 0.100 (`sglang_hicache` first) at 05:09:36 UTC.
`30B_TerminalBench` (v2) at 0.100, `sglang_hicache`: done 06:13 UTC, 4,664 requests, 0 errors, `trace_fidelity.py` PASS (211 of 372 started, 161 never); all 64 slots in use from 1,020 s; window 900-3000 s: 1.353 requests a second (v1 1.394), mean TTFT 20.92 s (19.93), p50 14.25 (14.38), p95 70.2 (71.6), p99 90.9 s (94.5); 26.5 ms an output token; 4,430 of a request's 22,967 prompt tokens uncached on average; of the window's 208 sessions the median waited 777 s for a slot (723), 96 never started (95) and 109 were still waiting at 3,000 s (106).
`30B_TerminalBench` (v2) at 0.100, `tokencake`: done 07:17 UTC, 4,218 requests, 0 errors, `trace_fidelity.py` PASS (194 of 372 started, 178 never); all 64 slots in use from 900 s; window 900-3000 s: 1.191 requests a second (v1 1.312), mean TTFT 19.20 s (17.66), p50 7.67 (6.03), p95 68.6 (77.0), p99 177.7 s (163.8); 47.3 ms an output token; 3,664 of a request's 18,025 prompt tokens uncached on average; of the window's 208 sessions the median waited 952 s for a slot (851), 113 never started (102) and 129 were still waiting at 3,000 s (113).
`30B_TerminalBench` (v2) at 0.100, `unified`: done 08:21 UTC, 5,896 requests, 0 errors, `trace_fidelity.py` PASS (244 of 372 started, 128 never); all 64 slots in use from 1,020 s; window 900-3000 s: 1.615 requests a second (v1 1.614), mean TTFT 15.73 s (15.80), p50 15.54 (15.31), p95 28.3 (30.8), p99 34.0 s (37.5); 25.6 ms an output token; of the window's 208 sessions the median waited 676 s for a slot (676), 63 never started (65) and 90 were still waiting at 3,000 s (90); 0 of 296 SSD read dispatches refused host room. Its hints over the hour: the next pause inside the picked entry's [p10, p90] for 73 % of requests (v1 74 %), the typical p50 miss x2.15 (v1 x2.57).
`30B_TerminalBench` (v2) at 0.100, `continuum_lmcache`: done 09:28 UTC, 4,314 requests, 0 errors, `trace_fidelity.py` PASS (196 of 372 started, 176 never; 1 request retried by the client); all 64 slots in use from 960 s; window 900-3000 s: 1.114 requests a second (v1 1.106), mean TTFT 26.65 s (26.74), p50 4.59 (3.96), p95 139.1 (153.6), p99 360.4 s (297.6); 36.5 ms an output token; a session's first request 135.3 s, later ones 22.9 s (v1 167.8 and 21.8); of the window's 208 sessions the median waited 1,033 s for a slot (1,029), 111 never started (112) and 129 were still waiting at 3,000 s (129).
`30B_TerminalBench` (v2) at 0.100, `vllm_lmcache`: done 10:33 UTC, 5,499 requests, 0 errors, `trace_fidelity.py` PASS (234 of 372 started, 138 never); all 64 slots in use from 1,020 s; window 900-3000 s: 1.525 requests a second (v1 1.524), mean TTFT 17.16 s (17.35), p50 15.77 (15.87), p95 34.5 (38.9), p99 45.9 s (51.5); 27.4 ms an output token; of the window's 208 sessions the median waited 746 s for a slot (699), 73 never started (71) and 98 were still waiting at 3,000 s (99).
**`30B_TerminalBench` (v2) 0.100 complete (10:33 UTC 12-16).** Requests answered a second: `unified` 1.615, vLLM + LMCache 1.525, HiCache 1.353, TokenCake 1.191, Continuum 1.114, so `unified` serves 1.06 times the best baseline (v1: 1.06). Mean TTFT: `unified` 15.73 s, vLLM + LMCache 17.16, TokenCake 19.20, HiCache 20.92, Continuum 26.65; p95: `unified` 28.3 s, vLLM + LMCache 34.5, TokenCake 68.6, HiCache 70.2, Continuum 139.1; p99: `unified` 34.0 s, vLLM + LMCache 45.9, HiCache 90.9, TokenCake 177.7, Continuum 360.4. The p50 is lower for Continuum (4.59 s), TokenCake (7.67) and HiCache (14.25) than for `unified` (15.54). The chain ended with `ALL DONE` at 10:33:10 UTC: the rerun's 50 runs are done.

### The rerun's result (50 runs, done 2026-12-16 10:33 UTC)

**Checks (2026-12-16 about 10:40 UTC).** All 50 runs ended with 0 errors and `trace_fidelity.py` PASS on every one of
the ten points. `python3 -B evaluations/scripts/check_readme_csv.py <cell> --tag v2` matches every v2 number above
with the final CSVs: 215 of 215 for `14B_TerminalBench`, 205 of 205 for `30B_TerminalBench`. Both cells' final figures
(no "(interim)") are in `figures/<cell>/`, and each point's timelines in `r*/<cell>/figures/`
(`evaluations/scripts/draw_cell_figures.sh`, `draw_timelines.sh`). `unified` refused host room to none of its 4,358
SSD read dispatches over the ten points. Its hints over each hour: the next pause inside the picked entry's
[p10, p90] for 72 to 74 % of requests on v2 (73 to 74 % on v1), and the typical p50 miss x1.94 to x2.17 on v2
(x2.34 to x2.58 on v1), at all ten points (`/home/wanhr/agent_cache_dev/tbfix_20261214/smoke_hints.py`).

**`unified` over the best baseline in requests answered a second**, v1 then v2:

| Cell (cap) | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `14B_TerminalBench` (48) | 1.00, 1.00 | 1.07, 1.06 | 1.09, 1.09 | 1.07, 1.06 | 1.05, 1.07 |
| `30B_TerminalBench` (64) | 1.00, 1.00 | 1.00, 1.00 | 1.04, 1.04 | 1.06, 1.06 | 1.04, 1.05 |

The best baseline at 0.075 to 0.125 is vLLM + LMCache in both cells on v2 (on v1 HiCache at the 30B's 0.075, by
0.002 requests a second).

**Lowest TTFT on v2.** `unified` has the lowest mean, p95 and p99 TTFT at every Terminal-Bench point except:
- `14B_TerminalBench` at 0.025: HiCache's p95 is 0.491 s against `unified`'s 0.494 s (a tie).
- `30B_TerminalBench` at 0.025: HiCache's p99 is 0.437 s against `unified`'s 0.440 s (a tie).
- `30B_TerminalBench` at 0.050, where the 64 slots never fill: HiCache has the lowest mean (0.180 against 0.199 s),
  p95 (0.398 against 0.484 s) and p99 (2.19 against 2.88 s); `unified` has the lowest p50 (0.085 against 0.100 s),
  and the two tie on throughput. HiCache's p95 and p99 were lower on v1 too. The slow requests are returning ones
  that hit the cache, bunched in minutes 30 to 50 (the 0.050 paragraph above).

On v1 the exceptions were TokenCake's mean at the 14B's 0.050 (8.82 against 9.66 s; on v2 `unified` has it, 9.62
against 9.68 s) and HiCache's mean, p95 and p99 at the 30B's 0.050; the two ties at 0.025 are new on v2.

**The six cells with the v2 rows** (`python3 -B evaluations/scripts/rate_tables.py`, 2026-12-16), `unified` over the
best baseline:

| Cell (cap) | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `14B_FreeInference` (48) | 1.00 | 1.03 | 1.62 | 1.61 | 1.59 |
| `30B_FreeInference` (64) | 0.99 | 1.00 | 1.02 | 1.09 | 1.14 |
| `14B_GAIA` (48) | 1.00 | 1.01 | 1.24 | 1.17 | 1.11 |
| `30B_GAIA` (64) | 0.98 | 1.00 | 1.01 | 1.09 | 1.14 |
| `14B_TerminalBench` (48) | 1.00 | 1.06 | 1.09 | 1.06 | 1.07 |
| `30B_TerminalBench` (64) | 1.00 | 1.00 | 1.04 | 1.06 | 1.05 |

p99 TTFT in seconds, `unified` / the lowest baseline:

| Cell (cap) | 0.075 | 0.100 | 0.125 |
|---|---|---|---|
| `14B_FreeInference` (48) | 34.8 / 56.2 | 35.4 / 60.5 | 37.3 / 62.2 |
| `30B_FreeInference` (64) | 7.5 / 8.8 | 16.4 / 26.3 | 16.7 / 29.4 |
| `14B_GAIA` (48) | 77.8 / 85.0 | 82.2 / 100.0 | 90.7 / 100.4 |
| `30B_GAIA` (64) | 13.4 / 14.5 | 36.2 / 55.6 | 41.8 / 58.4 |
| `14B_TerminalBench` (48) | 38.2 / 54.7 | 47.1 / 52.8 | 43.4 / 54.5 |
| `30B_TerminalBench` (64) | 34.6 / 35.0 | 34.0 / 45.9 | 41.8 / 49.2 |

The script's notes on the four GAIA and Terminal-Bench cells: lowest mean TTFT `unified` everywhere except `14B_GAIA`
at 0.050 (HiCache 4.33 against 4.39 s), `14B_GAIA` at 0.125 (Continuum 30.07 against 32.82 s) and `30B_TerminalBench`
at 0.050 (HiCache 0.18 against 0.20 s); lowest p99 `unified` everywhere except `14B_GAIA` at 0.025 (HiCache 1.6
against 2.1 s), `30B_GAIA` at 0.025 (TokenCake 1.2 against 1.4 s), `30B_GAIA` at 0.050 (HiCache 1.5 against 1.6 s),
`30B_TerminalBench` at 0.025 (HiCache 0.437 against 0.440 s) and `30B_TerminalBench` at 0.050 (HiCache 2.2 against
2.9 s).

## The figures, a folder a cell (2026-12-09, the author's request)

At the author's request (about 15:00 UTC, while the GAIA and Terminal-Bench runs went on) the figures carry their sweep
in their names. Each cell has a folder `evaluations/rate/figures/<cell>/`, `<cell>` the rate folders'
`<model>_<benchmark>`, and every file in it starts with the cell: `figures/14B_GAIA/14B_GAIA_ttft_vs_rate_s0.png`. The
four scripts (`plot_rate_sweep.py`, `plot_rate_ttft.py`, `plot_rate_session_time.py`, `plot_rate_prefill_decode.py`)
write there by default (`plot_rate_sweep.figures_dir` and `figure_name`); `--out` still names another folder, and the
names keep the cell. Before, the default was `figures_<model>/` and the names carried no cell.

A cell's ten figures, each as `.png` and `.pdf`, nine with a `.csv` (29 files):

| Figure | Script and arguments |
|---|---|
| `<cell>_rate_sweep_s0`, `<cell>_rate_sweep_tokens_s0` (no CSV) | `plot_rate_sweep.py` |
| `<cell>_ttft_vs_rate_s0`, `<cell>_ttft_p95_vs_rate_s0`, `<cell>_ttft_p99_vs_rate_s0` | `plot_rate_ttft.py`, with `--stat p95`, `--stat p99` |
| `<cell>_ttft_vs_throughput_s0` | `plot_rate_ttft.py --x throughput` |
| `<cell>_ttft_mean_p95_vs_rate_s0`, `<cell>_ttft_mean_p95_panels_vs_rate_s0` | `plot_rate_ttft.py --tail p95`, with `--panels` |
| `<cell>_session_time_vs_rate_s0` | `plot_rate_session_time.py` |
| `<cell>_prefill_decode_vs_rate_s0` | `plot_rate_prefill_decode.py` |

**SWE-bench, moved.** `figures_14B/` became `figures/14B_FreeInference/` and `figures_30B/` became
`figures/30B_FreeInference/`: redrawn by the changed scripts from the same 25 runs each (15:15-15:17 UTC), then the
old folders deleted (git shows their CSVs and PNGs deleted and the new folders untracked; the author commits).
Checked against the committed files, for both models: all nine CSVs and seven of the ten PNGs equal byte for byte.
The other three PNGs (`ttft_mean_p95_vs_rate_s0`, `ttft_mean_p95_panels_vs_rate_s0`, `prefill_decode_vs_rate_s0`)
differ only in how their text is rendered (same size, same data): the committed scripts, run in the same container,
draw them byte-identical to the new ones, so the committed copies came from another environment. The old folders had
eight PDFs each (git ignores PDFs); the new ones have all ten.

**GAIA and Terminal-Bench, interim.** The four cells' figures were drawn at 15:17-15:19 UTC with `--partial`, titled
"(interim)": `14B_GAIA` from four runs (`unified` and Continuum at 0.025 and 0.125), the other three from two (the
pair at 0.125). `14B_GAIA`'s were redrawn at 17:54 UTC from seven runs (0.125 complete) and at 21:00 UTC from ten (0.025 complete too), at 02:14 UTC 12-10 from fifteen (0.050 complete), at 07:26 UTC from twenty (0.075 complete), and for the last time at 18:30 UTC from all 25, without `--partial`: nine `wrote` lines, no title says "(interim)", no `partial:` line. Its `CHECK:` lines: ten baseline runs (none of `unified`'s) had 1 to 3 requests sent in the window without a reply when the client stopped, so their X and TTFT leave them out and their percentiles are lower bounds (each such run prints the line once per figure); and HiCache's log counts 1.049 and 1.022 times the client's output tokens at 0.125 and 0.100, explained in its rows above. The TTFT and sweep figures keep all five rates on their axis and leave gaps; the session-time and
prefill-and-decode figures have only the rates with runs. Redraw a cell as its runs finish, and without `--partial`
once it is complete (caps 48 for the 14B cells, 64 for the 30B's):

```bash
# host: one cell's ten figures into evaluations/rate/figures/<cell>/, drawn in the container as the host user (about a
# minute); add --partial to X while the cell runs
CELL=14B_GAIA; CAP=48
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -e CELL=$CELL -e CAP=$CAP -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'ulimit -v 4000000; X="--cell $CELL --cap $CAP"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_sweep.py $X; for a in "" "--stat p95" "--stat p99" "--x throughput" "--tail p95" "--tail p95 --panels"; do nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_ttft.py $a $X; done; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_session_time.py $X; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_prefill_decode.py $X'
```
-> nine `rates ...; wrote .../figures/<cell>/<cell>_<name>...` lines, each after its table; without `--partial`, no
`partial:` or `CHECK:` line.
The same as a script: `bash evaluations/scripts/draw_cell_figures.sh <cell> <cap> [--partial] [--out <dir>]`; redrawn so into a
scratch folder on 2026-12-14, all six cells' 54 CSVs and 60 PNGs equal the committed ones byte for byte.
