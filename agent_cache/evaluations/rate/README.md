# Arrival-rate sweep at a cap of 48 (EVAL_PLAN.md §4.15)

Qwen3-14B, FreeInference SWE-bench at its 128K limit, seed 0, at most 48 sessions in service, a 1 h wall cap
(`DURATION=3600`). Each rate's point, `r<rate>/14B_FreeInference/points/n48_s0`, holds every setting of the pilot cell's
cap-48 point (`evaluations/headline/14B_FreeInference/points/n48_s0`) except the rate, the wall cap, K and the folder
(checked by diff at each launch). K is the count of the client's seeded arrival times before 3,600 s, so arrivals
never stop early: 99, 186, 276 and 461 at 0.025, 0.050, 0.075 and 0.125 (recounted 2026-12-04 and 2026-12-05 with
`replay_programs.py`'s rule, `run_arrivals`; the plan's values).

GPU unit: `GPU-dfe98332-eaaa-89ef-7c02-f98ece56f758` (2026-12-04, before the first launch). Every run of the sweep
should run on it; the pilot cell's runs ran on this box without a host restart since 2026-12-02.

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
  s; p99 0.41 and 0.44 s) hold for both. Sessions finish sooner with `unified` (median 242 s from arrival vs 279 s,
  `session_summary.py`), which matches its faster decoding (18.5 vs 22.4 ms an output token, `closed_loop.py`); this run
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

Every run had 0 errors and passes `trace_fidelity.py`. Window 900-3000 s (`figures/rate_sweep_s0.csv`), requests
answered a second / mean TTFT in seconds:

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
slots first filled, the median wait for a slot, sessions never started and waiting at 3,000 s), the pilot cell's five
cap-48 rows, then the files written in `evaluations/rate/figures/`:
- `rate_sweep_s0.png`, `.pdf`: requests answered a second beside the offered line, mean TTFT (log scale), and the
  sessions waiting for a slot at 3,000 s, over the sessions arriving a second; the pilot's cap-48 windows as hollow
  markers right of a dotted line.
- `rate_sweep_tokens_s0.png`, `.pdf`: mean TTFT against output tokens a second, one marker per rate, joined in rate order.
- `rate_sweep_s0.csv`: every value drawn (rows of kind `rate`, `run` and `pilot`).

No footnote, as the cross-cap figures; `--footnote` adds one with the numbers. Before the sweep ends, `--partial --out
/tmp/<dir>` draws the runs finished so far (copy them out with `docker cp sglang_hicache:/tmp/<dir> .`); a method with
no finished run at a rate leaves a gap. A point still missing a method prints `left out: ...`, and with no point
complete the script stops with `STOP: ... try --partial`. A `CHECK:` line names a run with requests sent in the window
that had no reply when the client stopped.

The offered load at 0.125 is 7.34 requests a second, the trace's own count; `rate_sweep_estimate.py` prints 6.95
because it stands in for the 157 sessions the pilot cell never finished (77 of them arrive in the window). At 0.025,
0.050 and 0.075 the two agree.

Drawn with all 25 runs at 22:37 UTC 2026-12-05 (the command above): `rate_sweep_s0.*` and `rate_sweep_tokens_s0.*`.
The author's `plot_rate_ttft.py` figures in the same folder (commit 141e1a3c6a, drawn from 17 runs: 0.025 with two
methods, no 0.100) were redrawn with all 25 the same minute; their 25 rows equal `rate_sweep_s0.csv`'s (checked):

```bash
# host: the author's TTFT-by-rate figures (mean, p95 and p99 over the rate; mean over output tokens a second)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'for a in "" "--stat p95" "--stat p99" "--x throughput"; do python3 -B evaluations/scripts/plot_rate_ttft.py $a; done'
```
-> four lines `rates 0.025, 0.050, 0.075, 0.100 and 0.125, 25 runs; wrote .../figures/ttft_vs_rate_s0.png, .pdf and
.csv` (then `ttft_p95_vs_rate_s0`, `ttft_p99_vs_rate_s0`, `ttft_vs_throughput_s0`), each after its table.

**Time to finish a session** (the author asked on 2026-12-05 for the mean time to finish a session, like the TTFT
figure): `evaluations/scripts/plot_rate_session_time.py`, written 23:00-23:35 UTC, draws
`figures/session_time_vs_rate_s0.png` (`.pdf`, `.csv`). Its docstring has the definitions. The runs stop at the 1 h wall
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
than that median; this script writes the median only where it is exact. `session_summary.py` is unchanged.

```bash
# host: the time to finish a session by arrival rate, drawn in the container as the host user (about 10 s)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache python3 -B evaluations/scripts/plot_rate_session_time.py
```
-> a row per run (sessions arrived and finished, the mean and the dashed line's value, its two parts, the exact median
or "-", the mean of the finished ones, sessions finished an hour), then `rates 0.025, 0.050, 0.075, 0.100 and 0.125, 25
runs; wrote .../figures/session_time_vs_rate_s0.png, .pdf and .csv`.

## Qwen3-30B-A3B, requested 2026-12-05

The author asked at about 19:45 UTC (2:45 PM ET) for the same sweep on Qwen3-30B-A3B-Instruct-2507 as campaign 30 ran
it (`evaluations/models/qwen3_30b_a3b.env`), after the 14B runs: the five rates of the 14B (0.025 to 0.125, 0.100
included), all five methods, with the cap derived again so that it sits at the same multiple of the 30B's knee as 48
does of the 14B's (1.85, `evaluations/headline/14B_FreeInference/KNEE.md`). Test runs go under `results/`, the sweep
here (the author).

The plan:
1. **The knee pilot** (`results/eval_qwen3_30b_knee/README.md`): `unified` alone at caps 24, 32, 48 and 64, in the 14B
   cap sweep's setting with a 40 min wall cap. A waiter (pid 813937, started 19:56 UTC) starts it when this sweep's
   runner (pid 776601) ends with `ALL DONE`. It did: `ALL DONE` at 22:33:48 UTC, the pilot launched at 22:33:55 UTC
   (pid 813937 is now its runner). About 2.9 GPU-hours, done about 01:25 UTC (8:25 PM ET) (estimate).
2. **The knee and the cap:** N* = X_max x cycle (KNEE.md §3); the cap is 1.85 N*, rounded.
3. **The sweep:** `r<rate>/30B_FreeInference/points/n<cap>_s0`, written by §4.15.1's block with `--model qwen3_30b_a3b`
   and the new cap; K as the 14B's (99, 186, 276, 372 and 461); the rates in the 14B's order (0.050, 0.075, 0.125, 0.025,
   0.100). 25 runs of about 63 min, about 26 GPU-hours, so about a day after the pilot (estimate).
4. **Figures:** `plot_rate_sweep.py` reads only the 14B's points (`r*/14B_FreeInference/points/n48_s0`) and the 14B
   pilot cell. It needs the model folder and the cap as arguments before it can draw the 30B's, with the 14B's outputs
   unchanged.
