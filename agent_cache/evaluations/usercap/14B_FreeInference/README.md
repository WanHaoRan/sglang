# Headline cell: Qwen3-14B on FreeInference SWE-bench (pilot)

The first headline cell, run as the pilot the author asked for on 2026-12-02: the five methods at cap 24, then
cap 128, seed 0, then stop for the author's review (`EVAL_PLAN.md` §3, §4.1). Times are UTC; ET is UTC - 5.

## Setting

- **Model:** Qwen3-14B, profile `evaluations/models/qwen3_14b.env`: YaRN x4 (context 131,072), GPU pool 593,984
  tokens for every method, one H200, FlashAttention 3.
- **Benchmark:** FreeInference SWE-bench, `data/eval/freeinference_swebench.programs.jsonl.gz`. The context limit
  is 128K (131,072), the author's choice of 2026-12-02: 1,033 of the 1,035 sessions fit (942 fit 64K).
- **Rate:** 0.65 sessions a second by `EVAL_PLAN.md` §3.1's rule, 192 / 295.78 s, the capped mean span of the 1,033
  sessions (derived 2026-12-02; the 942 sessions within 64K gave 256.16 s and 0.75). Those sessions average 58.8
  requests and a request-weighted prompt of 26,536 tokens (21,851 within 64K).
- **Load:** K = 3N sessions a run, wall cap 3 h (`DURATION=10800`: no request after it), read timeout 4 h, gaps x1
  capped at 1,200 s, 160 GB host tier, SSD stores wiped before each run.
- **Methods:** `unified` (ours: campaign 46's `unified_load` line on `frozen/engine_main1f68_20261201`, switches
  `evaluations/systems/unified.env`), `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache`, `tokencake` (frozen
  lines, `baselines/FROZEN.md`).
- **Order:** cap 24, then cap 128 (the author's order), then caps 48 and 96 (see Running); within a point the methods
  run in an order shuffled with the point's name as seed.

## Layout

- `points/n<N>_s0/`: settings.env, queue.txt, inputs.sha256 (the trace and scripts pinned at launch), manifest.txt
  (finished methods), launcher.log, one driver log per method. `n48_s0` and `n96_s0` were added later with the same
  settings but the cap (see Running).
- `<method>/n<N>_s0/`: the method's server folder (server.log, run.txt, metrics) with the client's
  `programs_<UTC>_<method>/` inside (client.jsonl, summary.txt).
- `figures/`: `<point>_ttft_over_time.png`, `.pdf` and `.csv` (`evaluations/scripts/plot_ttft_over_time.py`), and
  `<point>_timeline_<method>.png`, one run's request lanes over its server's panels as in
  `results/compare_c30_baselines/` (`evaluations/scripts/timeline_point.py`), and `<point>_compare.png` and `.csv`,
  that folder's compare.png (`evaluations/scripts/compare_point.py`); across caps, `ttft_vs_cap_s0.png`, `.pdf` and
  `.csv`, mean, median and 99th-percentile TTFT by cap, one line per method
  (`evaluations/scripts/plot_ttft_vs_cap.py`; it adds a cap once every method of that point is done), and
  `queue_vs_cap_s0.png`, `.pdf` and `.csv`, the same for each server's queuing delay
  (`evaluations/scripts/plot_queue_vs_cap.py`); `evaluations/README.md` §2.6. Also across caps:
  `ttft_vs_sessions_s0.png`, `.pdf` and `.csv`, each run's mean TTFT while all its slots were in use, by cap (its
  window, requests a second and mean TTFT equal `closed_loop_s0.csv`'s; `evaluations/scripts/plot_closed_loop.py`), and
  `time_points_s0.csv` with `time_points_sessions_s0.png` and `time_points_tokens_s0.png` (and `.pdf`), each 5-minute
  time point of every run: TTFT against the sessions in service, and against output tokens a second while all slots
  were in use (`evaluations/scripts/plot_time_points.py`). Both were first drawn on 2026-12-04 while cap 96's `unified` run was
  still going (its cap-96 rows marked running, no `unified` row), and drawn again on 2026-12-14 from all 20 runs:
  `unified`'s cap-96 rows were added (1 in `ttft_vs_sessions_s0.csv`, 34 in `time_points_s0.csv`) and the other
  cap-96 rows are now marked complete; every other value is unchanged.
- `points/<point>/session_summary.csv`: every session timed from its arrival
  (`evaluations/scripts/session_summary.py`).
- `KNEE.md`: where this cell saturates (about 26 sessions), derived from the closed loop of each run, with its table
  `closed_loop_s0.csv` (`evaluations/scripts/closed_loop.py`).
- `trace_fidelity_s0.csv`: each finished run checked against the trace (`evaluations/scripts/trace_fidelity.py`). The
  check confirms each session played at most once and each recorded request was sent once, in order, with the trace's
  prompt and output lengths, and that only the 3 h wall cap ended sessions short. All 20 runs pass (measured
  2026-12-04, rerun after cap 96 ended). One timing caveat: TokenCake's client waits for its two event calls (stall_started, stall_finished)
  inside each recorded wait. Its waits therefore ran longer than recorded, by a median of 62, 186, 270 and 284 ms at
  caps 24, 48, 96 and 128 (p99 0.5 to 1.2 s). The other systems' overhead is about 2.5 ms (measured from client.jsonl,
  2026-12-04).
- `runner.log`: the launcher's output.

## Running

Launched 2026-12-02 18:31 UTC by one runner over two points; it exited after cap 128. The author then asked for caps
48 and 96 (2026-12-03), launched 16:41 UTC the same way by a second runner. At 21:17 UTC the author asked to hold cap
96 until cap 48's results are discussed: a placeholder run folder, `sglang_hicache/n96_s0/` with a HOLD.txt, made the
runner stop after cap 48 (01:29 UTC on 2026-12-04), before cap 96's first boot, since it boots no method whose run
folder exists. The placeholder, the STOP line it caused in `points/n96_s0/launcher.log` and the same line at the end
of `runner.log` were then removed. On 2026-12-04 the author asked to run cap 96 and to decide later what to do with
it: a third runner, on `$H/points/n96_s0` alone, launched at 02:55 UTC (before it: `inputs.sha256` matched, no cap-96
run folder existed, and `.current_run` was emptied).

Launch audit of cap 96 (2026-12-04, a read-only workflow of three auditors and a critic; scripts in the session
scratchpad). This was a one-off analysis: its scripts were not kept, so the numbers of this paragraph have no tracked
command. `sglang_hicache`'s cap-96 server resolves the same 528 server arguments as at caps 48 and 128 except its
`l3_extra.json` path and the random seed drawn at each boot (inert: the client decodes greedily with `ignore_eos`);
its boot lines, tier checks and `l3_extra.json` match too. The client's arguments match except the session count and
the cap. The caps' workloads are nested: cap c replays the first 3c sessions of seed 0's order with the same arrival
times, so the first 144 sessions (7,957 requests) are common to caps 48, 96 and 128, and seed 0's arrivals average
0.668 sessions/s over 288 sessions (nominal 0.65). Its first 16 client minutes were clean: 0 errors, all 96 slots in
use from 180 s, and the server's queue between caps 48 and 128 at every minute. The HTTP API listens on 127.0.0.1
only, but the scheduler process also listens on all interfaces on a random port (`*:39093` at this boot, likely
torch's store on the NCCL port), as at every cap.

```bash
# host: the command that launched the pilot (it resumes after an interruption, see evaluations/README.md §2.5)
H=/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $H/points/n24_s0 $H/points/n128_s0 >> $H/runner.log 2>&1 < /dev/null &
```

```bash
# host: the command that launched caps 48 and 96 (it resumes after an interruption the same way)
H=/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $H/points/n48_s0 $H/points/n96_s0 >> $H/runner.log 2>&1 < /dev/null &
```

```bash
# host: the command that launched cap 96 alone on 2026-12-04 (it resumes the same way)
H=/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $H/points/n96_s0 >> $H/runner.log 2>&1 < /dev/null &
```

```bash
# host: progress (LAUNCH, DONE or STOP lines) and one point's table
cat /home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/points/n*_s0/launcher.log
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/cell_summary.py evaluations/headline/14B_FreeInference/points/n24_s0
```

## Status

| Point | Methods done | Notes |
|---|---|---|
| n24_s0 | 5 of 5 | 18:31 to 23:12 UTC, 54 to 58 min a method with its boot; every method 72/72 sessions, 4,245 requests, 0 errors (table below) |
| n128_s0 | 5 of 5 | 23:12 UTC on 2026-12-02 to 14:28 UTC on 2026-12-03, 3 h 3 min a method with its boot; every method ended at the wall cap, 0 errors (table below); the runner then exited (`ALL DONE` in `points/n128_s0/launcher.log`) |
| n48_s0 | 5 of 5 | 16:41 UTC on 2026-12-03 to 01:29 UTC on 2026-12-04 (order: `vllm_lmcache`, `continuum_lmcache`, `tokencake`, `unified`, `sglang_hicache`), 1 h 6 min (`unified`) to 2 h 26 min (`sglang_hicache`) a method with its boot; every method 144/144 sessions, 7,957 requests, 0 errors (table below); settings and method lines as caps 24 and 128 but the cap, and the same pinned trace and scripts (`inputs.sha256` equal to `n24_s0`'s) |
| n96_s0 | 5 of 5 | 02:55 to 17:44 UTC on 2026-12-04, at the author's request after the hold of 2026-12-03 (see Running); order: `sglang_hicache`, `tokencake`, `vllm_lmcache`, `continuum_lmcache`, `unified`; 3 h 3 to 3 h 4 min a method with its boot for the three that ended at the wall cap, 2 h 47 min (`continuum_lmcache`) and 2 h 53 min (`unified`) for the two that finished all 288 sessions (16,568 requests); 0 errors (table below); `inputs.sha256` equal to `n128_s0`'s and unchanged at the end; the runner then exited (`ALL DONE` in `points/n96_s0/launcher.log`) |

### Cap 24 (measured, `points/n24_s0/cell_summary.csv`)

TTFT in seconds over all 4,245 requests; the steady third is the 1,466 requests of sessions 24 to 47.

| Method | Mean | p50 | p90 | p99 | Steady third | Cached share | Slot wait, mean / max |
|---|---|---|---|---|---|---|---|
| `unified` | 0.258 | 0.113 | 0.610 | 2.086 | 0.308 | 0.978 | 325 / 969 s |
| `sglang_hicache` | 0.256 | 0.127 | 0.582 | 2.240 | 0.302 | 0.978 | 332 / 989 s |
| `tokencake` | 0.431 | 0.182 | 1.049 | 3.612 | 0.506 | 0.971 | 377 / 1,146 s |
| `vllm_lmcache` | 0.473 | 0.200 | 1.095 | 4.302 | 0.479 | 0.978 | 337 / 1,012 s |
| `continuum_lmcache` | 0.574 | 0.111 | 0.525 | 10.857 | 0.718 | 0.978 | 373 / 1,157 s |

LMCache's disk store ended at 431 GB (Continuum + LMCache) and 374 GB (vLLM + LMCache).

Figure: `figures/n24_s0_ttft_over_time.png` (drawn 2026-12-03; its numbers were recomputed from the client records
by an independent check, no mismatch). In 5-minute bins of send time:
- The 72 sessions all arrive within 2 min. The 24 slots stay full until each method's last session starts, at minute
  18.0 to 21.1. After that the run drains: by minute 40, every bin holds 49 requests or fewer.
- The methods separate while the slots are full (the bins of minutes 5 to 20). Unified and SGLang + HiCache track
  each other at 0.33 to 0.44 s mean TTFT. vLLM + LMCache, TokenCake and Continuum + LMCache sit at 0.45 to 1.06 s.
- Continuum + LMCache has the lowest median there (0.12 to 0.14 s, against 0.15 to 0.37 s for the others). Its p99
  is 8.7 to 18.5 s (23.6 s in minutes 20 to 25), against 2.1 to 7.8 s for the others.
- From minute 25 every method's mean is 0.08 to 0.24 s.

### Cap 48 (measured, `points/n48_s0/cell_summary.csv`)

TTFT in seconds over every request answered; the steady third is sessions 48 to 95 in arrival order.

| Method | Sessions finished / cut / started, of 144 | Requests | Mean | p50 | p90 | p99 | Steady third (requests) | Cached share | Slot wait, mean / max |
|---|---|---|---|---|---|---|---|---|---|
| `unified` | 144 / 0 / 144 | 7,957 | 5.48 | 3.16 | 16.76 | 32.67 | 6.76 (2,769) | 0.976 | 565 / 1,597 s |
| `continuum_lmcache` | 144 / 0 / 144 | 7,957 | 9.48 | 0.388 | 10.01 | 249.08 | 15.25 (2,769) | 0.975 | 912 / 2,813 s |
| `tokencake` | 144 / 0 / 144 | 7,957 | 17.04 | 10.17 | 44.32 | 82.78 | 21.29 (2,769) | 0.717 | 1,315 / 4,393 s |
| `vllm_lmcache` | 144 / 0 / 144 | 7,957 | 18.25 | 10.92 | 50.64 | 67.72 | 22.52 (2,769) | 0.974 | 973 / 3,122 s |
| `sglang_hicache` | 144 / 0 / 144 | 7,957 | 22.14 | 19.46 | 52.37 | 70.90 | 28.55 (2,769) | 0.630 | 1,608 / 4,857 s |

- `vllm_lmcache` (16:41 to 18:15 UTC, client 16:42:19, no error line in the vLLM or LMCache log): every session
  finished before the wall cap; its mean TTFT, 18.25 s, is 39 times its cap-24 mean (0.473 s).
- `continuum_lmcache` (18:15 to 19:46 UTC, client 18:18:48, no error line): every session finished. Its first
  requests waited 59.6 s at the median (144, at most 703 s) and its later requests 0.38 s (p99 131.2 s), the same
  pattern as at cap 128, milder.
- `tokencake` (19:46 to 21:57 UTC, client 19:49:00, 0 client errors; the 14 error lines in its server log are one
  request validation error at the client's start, an empty body at TokenCake's event endpoint, as at caps 24 and
  128): every session finished, after 128 min of client time against 93 and 88 min for the two LMCache methods. With
  no SSD tier it kept 71.7% of prompt tokens cached (they kept 97.4-97.5%). Its first requests waited 0.2 s at the
  median (at most 97 s) and its later requests 10.7 s (p99 82.8 s).
- `unified` (21:57 to 23:03 UTC, client 22:00:26, no error line): every session finished, after 62.8 min of client
  time, the shortest run of the point so far. It has the lowest mean, p90 and p99 so far; its median, 3.16 s, is above
  Continuum's 0.39 s. Its first requests waited 2.36 s at the median (at most 40 s) and its later requests 3.18 s
  (p99 32.7 s). No SSD read was refused host room: 1,157 read dispatches, all launched, against 37,017 of 46,393
  refused (80%) at cap 128 (`HICACHE_EVT srs_dispatch ... launched=` lines in server.log, counted by
  `scripts/srs_summary.py --run <run dir>`, `evaluations/README.md` §2.6).
- `sglang_hicache` (23:03 UTC on 2026-12-03 to 01:29 UTC on 2026-12-04, client 23:06:01, no error line): every session
  finished, after 143.5 min of client time, the longest run of the point. It kept 63.0% of prompt tokens cached, the
  least of the five: 2,642 of its 7,813 returning requests (34%) recomputed most of their prefix, against 65 for
  `unified` (`figures/n48_s0_compare.csv`, cold_returns). Its first requests waited 4.00 s at the median (at most 77
  s) and its later requests 19.6 s (p99 70.7 s). At cap 24 it tied with `unified` (mean 0.256 against 0.258 s).

Reading cap 48: the cap is about twice this cell's knee (about 26 sessions, 24 to 28, derived in `KNEE.md`), so every
method queues: queuing delay is 94 to 99% of each method's mean TTFT, as at cap 128 (40 to 67% at cap 24). Every
method finished every session, so all five answered the same 7,957 requests. `unified` has the lowest mean (5.48 s
against 9.48 to 22.14 s), p90, p99 and steady third, and the shortest run (62.8 min of client time against 87.5 to
143.5 min). `continuum_lmcache` has the lowest median (0.388 s) and the highest p99 (249 s), both from serving the
sessions it has admitted first, as at cap 128. `unified` and the two LMCache methods kept 97.4 to 97.6% of prompt
tokens cached and recomputed 584 to 638 tokens a returning request; `tokencake` (no SSD tier) kept 71.7% and
recomputed 7,184, and `sglang_hicache` 63.0% and 9,394 (`figures/n48_s0_compare.csv`, ret_uncached_mean). None of
`unified`'s 1,157 SSD read dispatches was refused host room.

Sessions timed from their arrival (`points/n48_s0/session_summary.csv`, measured 2026-12-04). All 144 sessions arrive
within 213 s, and every one got its first reply and finished before the client stopped:

| Method | First reply from arrival, p50 (all 144) | Same, sessions 49 to 144 | Finished from arrival, p50 (all 144) | Finished within 1 h / 2 h of arrival | Later-request TTFT p50 |
|---|---|---|---|---|---|
| `unified` | 396 s | 949 s | 1,409 s | 143 / 144 | 3.2 s |
| `continuum_lmcache` | 975 s | 1,562 s | 2,297 s | 118 / 144 | 0.4 s |
| `vllm_lmcache` | 455 s | 1,598 s | 2,520 s | 102 / 144 | 11.0 s |
| `tokencake` | 555 s | 2,075 s | 3,303 s | 83 / 138 | 10.7 s |
| `sglang_hicache` | 555 s | 2,777 s | 4,057 s | 61 / 117 | 19.6 s |

At cap 48 the two views agree on `unified`: it gives sessions their first reply soonest and finishes them soonest
(median 23 min from arrival, against 38 min for `continuum_lmcache` and 42 to 68 min for the other three).
`continuum_lmcache` finishes sessions second soonest, with the latest median first reply over all 144 sessions (975
s).

Figures (drawn 2026-12-04): `figures/n48_s0_ttft_over_time.png`, five `figures/n48_s0_timeline_<method>.png` and
`figures/n48_s0_compare.png`, whose ECDFs need no cut here since every method answered all 7,957 requests;
`figures/ttft_vs_cap_s0.png` and `figures/queue_vs_cap_s0.png` now hold caps 24, 48 and 128.

### Cap 96 (measured, `points/n96_s0/cell_summary.csv`)

TTFT in seconds over every request answered, counted as at cap 128 (next section). A cut session was between requests
when the wall cap came. A request unfinished at the stop has no record: 40 such requests had their first token (18,
20 and 2 for `sglang_hicache`, `tokencake` and `vllm_lmcache`), and counting them would move a mean by at most 0.15 s.
The steady third is sessions 96 to 191 in arrival order. Slot wait covers the finished and cut sessions only, so it
does not compare the methods that hit the wall cap.

| Method | Sessions finished / cut / started, of 288 | Requests (skipped) | Mean | p50 | p90 | p99 | Steady third (requests) | Cached share | Slot wait, mean / max |
|---|---|---|---|---|---|---|---|---|---|
| `continuum_lmcache` | 288 / 0 / 288 | 16,568 (0) | 31.53 | 1.022 | 14.77 | 1,420.78 | 41.75 (5,503) | 0.974 | 1,906 / 6,091 s |
| `unified` | 288 / 0 / 288 | 16,568 (0) | 32.16 | 2.576 | 106.17 | 129.34 | 35.71 (5,503) | 0.903 | 1,509 / 5,770 s |
| `tokencake` | 150 / 17 / 246 | 10,683 (543) | 68.63 | 50.17 | 164.31 | 231.88 | 73.87 (4,407) | 0.408 | 1,803 / 10,340 s |
| `vllm_lmcache` | 166 / 26 / 261 | 11,047 (887) | 84.36 | 95.02 | 163.12 | 186.36 | 102.25 (4,479) | 0.966 | 1,780 / 10,228 s |
| `sglang_hicache` | 119 / 18 / 215 | 8,725 (724) | 86.36 | 99.98 | 143.63 | 162.65 | 113.12 (3,513) | 0.205 | 1,058 / 8,572 s |

A session's first request against the rest, TTFT in seconds from the client records (measured 2026-12-04; medians as
the figure's footnote, `cell_summary.py`'s percentile):

| Method | First requests: n, mean, p50, max | Later requests: n, mean, p50, p99 |
|---|---|---|
| `continuum_lmcache` | 288, 1,214.8, 1,509.4, 2,224.0 | 16,280, 10.59, 0.99, 229.7 |
| `unified` | 288, 16.32, 0.87, 122.3 | 16,280, 32.44, 2.60, 129.4 |
| `tokencake` | 246, 2.99, 0.53, 248.4 | 10,437, 70.18, 52.75, 232.5 |
| `vllm_lmcache` | 261, 38.13, 33.39, 190.3 | 10,786, 85.48, 99.23, 186.5 |
| `sglang_hicache` | 215, 51.51, 14.93, 166.6 | 8,510, 87.24, 100.58, 162.7 |

Per method, in run order (times UTC on 2026-12-04):
- `sglang_hicache` (02:55 to 05:58, client 02:57:32, no error line): it ended at the wall cap with 119 sessions
  finished of 215 started. Its cached share was 0.205 (0.171 at cap 128). Of its own answered returning requests, 73%
  recomputed most of their prefix (`figures/n96_s0_compare.png`, tier panel).
- `tokencake` (05:58 to 09:02, client 06:01:15, 0 client errors): it ended at the wall cap with 150 sessions finished
  of 246 started. With no SSD tier its cached share was 0.408 (0.347 at cap 128). Its first requests have the lowest
  median, 0.53 s. Its server log's errors are the one empty `POST /v1/tokencake/events` at the client's start, as at
  every cap. The server also answered 13 of the client's event posts with HTTP 404 (`notify_error` records). No
  request failed.
- `vllm_lmcache` (09:02 to 12:04, client 09:03:50, no error line in the vLLM or LMCache log): it ended at the wall cap
  with 166 sessions finished of 261 started. As at cap 128, reading from the SSD set its pace. Of the tokens LMCache
  found, 92% were on disk (153.4 M against 12.5 M in host memory). It loaded 517,304 chunks of 256 tokens from disk:
  21.7 TB at 160 KiB a token, 2.0 GB/s over the 3 h client (derived; 516,123 chunks at cap 128). Its disk store ended
  at 977 GB (the launcher's `du`).
- `continuum_lmcache` (12:04 to 14:51, client 12:06:45, no error line): it finished all 288 sessions after 164.8 min
  of client time. Its scheduler again served admitted sessions first. The first 96 first requests were answered at a
  median 0.19 s. Every later session's first request waited 1,038 s or more (1,625 s at the median). First requests,
  1.7% of its requests, carry 67% of its TTFT (78% at cap 128). Its later requests have the lowest median, 0.99 s.
  Its disk store ended at 1.7 TB (the launcher's `du`).
- `unified` (14:51 to 17:44, client 14:54:08, no error line): it finished all 288 sessions after 170.2 min of client
  time.
  - *Where prompt tokens came from* (client summary; cap 128 in brackets): 28.0% from the GPU pool (23%), 43.7% from
    host memory (30%), 18.7% from the SSD (22%), and 9.7% recomputed (25%).
  - *SSD reads refused host room:* 10,822 of its 17,726 SSD read dispatches (61%). None were refused in the first 10
    minutes, then 59 to 73% in each 10-minute bin from minute 30 to 120 (`KNEE.md` §3). Cap 48 refused none of
    1,157; cap 128 refused 80%.
  - *SSD traffic:* it read 94.6 M tokens from the SSD (15.5 TB, 1.52 GB/s over the client) and wrote 26.3 M (4.3 TB,
    0.42 GB/s). Source: `figures/n96_s0_compare.csv` (s2h and h2s tokens), derived at 160 KiB a token.
  - *Two-speed TTFT:* 65% of its later requests took under 10 s and 31% took 60 s or more. The slow ones recomputed
    ten times as many tokens (6,366 against 638 a request) and followed longer think gaps (5.3 against 1.5 s). Why
    is not examined yet. The same split makes its 5-minute median jump in the figure, from 0.4 to 7.4 s in most bins
    to 15 to 103 s in six.

Reading cap 96: the cap is about 3.7 times this cell's knee. Every method queues: queuing delay is 97.8 to 99.8% of
each mean TTFT.
- **Only two methods finished.** `continuum_lmcache` and `unified` finished all 288 sessions before the wall cap. The
  other three ended at it with 119 to 166 finished.
- **`unified` and `continuum_lmcache` tie on mean TTFT** (32.16 and 31.53 s over the same 16,568 requests), but they
  share the wait differently. `continuum_lmcache` has the lower median (1.02 against 2.58 s) and p90 (14.8 against
  106.2 s). `unified` has the lower p99 (129 against 1,421 s) and steady third (35.7 against 41.8 s). As at caps 48
  and 128, `continuum_lmcache`'s first requests carry its wait.
- **Among the three that hit the wall cap,** `tokencake` has the lowest mean (68.6 s), then `vllm_lmcache` (84.4 s)
  and `sglang_hicache` (86.4 s).
- **Throughput fell after half an hour.** In minutes 7 to 30 `unified` served 2.81 requests a second and its mean
  TTFT followed `KNEE.md`'s ceiling line. After that it served 1.45 a second, as SSD reads began to be refused host
  room. Cap 128 fell the same way. Each baseline that ended at the wall cap answered 2 to 6% fewer requests a second
  than at cap 128, because its sessions got further and sent longer prompts; its prompt tokens a second held
  (`KNEE.md` §3, §4).

Sessions timed from their arrival (`points/n96_s0/session_summary.csv`, measured 2026-12-04). All 288 sessions arrive
within 430 s. A session with no first reply, or not finished, by the client's stop counts as later than every observed
one; "past stop" means over half of the group was.

| Method | First reply from arrival, p50 (all 288) | Same, sessions 97 to 288 | Sessions finished in 3 h | Finished from arrival, p50 (all 288) | Finished within 1 h / 2 h of arrival | Later-request TTFT p50 |
|---|---|---|---|---|---|---|
| `unified` | 613 s | 2,036 s (all 192 replied) | 288 | 4,024 s | 136 / 229 | 2.6 s |
| `continuum_lmcache` | 2,688 s | 4,208 s (all 192 replied) | 288 | 4,557 s | 116 / 226 | 1.0 s |
| `vllm_lmcache` | 1,484 s | 5,113 s (165) | 166 | 9,275 s | 74 / 116 | 99.2 s |
| `tokencake` | 1,739 s | 5,855 s (150) | 150 | 9,563 s | 71 / 111 | 52.7 s |
| `sglang_hicache` | 2,146 s | 7,453 s (119) | 119 | past stop | 63 / 93 | 101 s |

At cap 96 the two views agree on `unified`. It gives sessions their first reply soonest: median 10 min from arrival,
against 25 to 45 min for the others. It also finishes them soonest: median 67 min, against 76 min for
`continuum_lmcache` and over 2.5 h for the other three.

Figures (drawn 2026-12-04):
- `figures/n96_s0_ttft_over_time.png`. In 5-minute bins of send time from minute 10 to 150, `unified`'s mean is below
  those of the three methods that hit the wall cap in 27 of 28 bins (all but minutes 50 to 55). `continuum_lmcache`'s
  p99 is 902 to 2,149 s until minute 110 and 605 s or less after that.
- Five `figures/n96_s0_timeline_<method>.png`.
- `figures/n96_s0_compare.png`. Its ECDFs take the 7,836 requests every method answered before minute 152 (202
  first, 7,634 returning).
- `figures/ttft_vs_cap_s0.png` and `figures/queue_vs_cap_s0.png` now hold all four caps.

### Cap 128 (measured, `points/n128_s0/cell_summary.csv`)

TTFT in seconds over every request answered. Every method ended at the 3 h wall cap. A session is finished when all
its requests were answered; a cut one was between requests when the wall cap came (its later requests are the skipped
ones); the other started sessions were waiting on a reply when the client stopped. A request still unfinished when the
client stopped has no request record and counts in no statistic, even when its first token had come (62 such requests:
8, 12, 20, 1 and 21 in the table's order; counting their first tokens would move a mean by at most 0.21 s). The steady
third is sessions 128 to 255 in arrival order, with their requests up to the wall cap. Slot wait covers the finished
and cut sessions only, a different set for each method, so it does not compare methods here.

| Method | Sessions finished / cut / started, of 384 | Requests (skipped) | Mean | p50 | p90 | p99 | Steady third (requests) | Cached share | Slot wait, mean / max |
|---|---|---|---|---|---|---|---|---|---|
| `continuum_lmcache` | 302 / 74 / 384 | 18,240 (3,920) | 56.98 | 1.335 | 17.13 | 2,499.47 | 59.60 (7,392) | 0.973 | 2,488 / 8,194 s |
| `unified` | 229 / 32 / 356 | 15,774 (1,251) | 70.58 | 37.24 | 171.57 | 193.91 | 81.48 (6,404) | 0.750 | 1,660 / 9,709 s |
| `tokencake` | 152 / 14 / 280 | 11,092 (499) | 94.07 | 75.90 | 218.01 | 295.17 | 97.59 (4,962) | 0.347 | 1,637 / 10,356 s |
| `vllm_lmcache` | 162 / 21 / 289 | 11,442 (829) | 110.03 | 122.25 | 212.52 | 224.37 | 140.40 (4,758) | 0.963 | 1,309 / 10,087 s |
| `sglang_hicache` | 122 / 20 / 249 | 9,338 (666) | 114.06 | 125.50 | 196.00 | 208.66 | 155.09 (3,451) | 0.171 | 1,013 / 10,012 s |

A session's first request (its root stream's first, which every later one waits for) against the rest, TTFT in
seconds from the client records (measured 2026-12-03; the figure's footnote gives the same medians):

| Method | First requests: n, mean, p50, max | Later requests: n, mean, p50, p99 |
|---|---|---|
| `continuum_lmcache` | 383, 2,119.9, 2,451.1, 3,928.2 | 17,857, 12.74, 1.29, 264.7 |
| `unified` | 356, 30.11, 1.81, 203.3 | 15,418, 71.52, 47.70, 194.0 |
| `tokencake` | 280, 3.20, 1.01, 294.9 | 10,812, 96.42, 79.97, 295.7 |
| `vllm_lmcache` | 288, 47.73, 9.58, 260.2 | 11,154, 111.63, 124.14, 224.4 |
| `sglang_hicache` | 248, 62.39, 8.73, 207.3 | 9,090, 115.47, 126.45, 208.7 |

At cap 24 the first requests' medians are 0.14 to 0.20 s for every method; `continuum_lmcache`'s reach 34.7 s at
most, against 3.6 s for the others.

Reading cap 128: every method is past its knee. About 100 requests wait at each server on average (10 s samples of the
server logs below), so TTFT is mostly time in the server's queue. The methods share the server in two ways.
`continuum_lmcache` serves the sessions it has admitted first: the first 128 sessions had their first reply at a
median 0.35 s, and every later session's first request waited 1,735 s or more, 2,824 s (47 min) at the median. That
keeps its working set in GPU and host memory and gives the most requests and the lowest mean and median, with a p99 of
2,499 s. The other four share the server among all 128 sessions, so much of their sessions' context comes back from
the SSD or is recomputed: from 47% of prompt tokens for `unified` to 87% for `sglang_hicache` (client summaries). Of
those four, `unified` answers the most requests (38% more than `vllm_lmcache`) with the lowest mean, and its p99,
194 s, is the lowest of all five methods.

Sessions timed from their arrival (`points/n128_s0/session_summary.csv`, measured 2026-12-03). Per-request TTFT leaves
out a session's wait for one of the 128 client slots, and Continuum moves part of the wait into its first request's
TTFT, so the two views differ. All 384 sessions arrive within 9.6 min (the client's seeded arrivals, reproduced to
0.5 ms); a session with no first reply, or not finished, by the client's stop counts as later than every observed
one, and "past stop" means over half of the group was:

| Method | First reply from arrival, p50 (all 384) | Same, sessions 129 to 384 | Sessions finished in 3 h | Finished from arrival, p50 (all 384) | Later-request TTFT p50 |
|---|---|---|---|---|---|
| `continuum_lmcache` | 4,043 s | 6,972 s (all 256 replied) | 302 | 6,174 s | 1.3 s |
| `unified` | 957 s | 4,133 s (228 replied) | 229 | 8,004 s | 47.7 s |
| `tokencake` | 3,009 s | 8,381 s (152) | 152 | past stop | 80.0 s |
| `vllm_lmcache` | 2,876 s | 8,048 s (160) | 162 | past stop | 124 s |
| `sglang_hicache` | 3,954 s | past stop (120) | 122 | past stop | 126 s |

Sessions 129 to 384 waited about as long for a slot under `continuum_lmcache` as under `unified` (median 3,741 against
3,430 s over the sessions that got one); `continuum_lmcache` then held each first request about 47 min more. So it
finishes the most sessions, sooner (median 103 min from arrival against 133 min for `unified`), while `unified` gives
sessions their first reply soonest and advances each one more slowly. At cap 24 the views agree: `unified` has the
lowest median first reply (240 s; the others 244 to 269 s) and session completion (743 s; the others 766 to 895 s).

Queuing delay (`figures/queue_vs_cap_s0.png` and `.csv`, measured 2026-12-03, caps 48 and 96 added 2026-12-04): each
server's own time from a request entering its waiting queue to its first forward pass, over the requests the client
answered. At cap 128 it is 98.6 to 99.8% of every method's mean TTFT (means 56.2 s `continuum_lmcache`, 69.8 `unified`,
92.8 `tokencake`, 109.8 `vllm_lmcache`, 112.5 `sglang_hicache`); at cap 96 it is 97.8 to 99.8% (means 30.8 s
`continuum_lmcache`, 31.7 `unified`, 67.3 `tokencake`, 84.2 `vllm_lmcache`, 84.7 `sglang_hicache`); at cap 48 it is
93.9 to 98.9% (means 5.14 s `unified`,
8.90 `continuum_lmcache`, 16.05 `tokencake`, 18.05 `vllm_lmcache`, 21.03 `sglang_hicache`); at cap 24 it is 40 to 67%
(0.10 to 0.39 s). SGLang logs it per request (ReqTimeStats) and Continuum in `scheduler_timestamps`; `vllm_lmcache`
and `tokencake` have only vLLM's end-of-run histogram, exact for the mean but not for percentiles, so their medians
and p99s are drawn as ranges: at least the bucket's lower edge, at most the same percentile of TTFT (for example
`vllm_lmcache`'s cap-128 median is 120 to 122 s).

Per method, from its records and logs:

- `continuum_lmcache` (11:25 to 14:28 UTC, client 11:27:10, no error line): it answered 101.1 requests a minute, 16%
  more than `unified`, and started all 384 sessions. Its scheduler takes pinned jobs first, then jobs in the order of
  their first arrival (`baselines/continuum/README.md`, "Queue"), so a session's first request waits behind every
  request of the sessions already admitted: the first requests waited 2,451 s at the median and up to 3,928 s, the
  later ones 1.29 s (table above). An independent check (2026-12-03) joined the scheduler's own record
  (`continuum_lmcache/n128_s0/scheduler_timestamps`) to the client's: 99.8% of the first requests' TTFT passed before
  the scheduler admitted them, they were admitted in arrival order, and no younger session's request overtook one.
  First prompts are short (median 1,666 tokens), so their prefill does not explain the wait. Its server ran 18.7
  requests and held 98.7 waiting on average, with the GPU pool 94% full; by Little's law about 75 of those waiting
  were first requests (derived: 383 first requests over 10,830 s, 2,120 s each on average). The sessions it serves
  keep their context near: 97.3% of prompt tokens cached, and its LMCache log shows 10,391 retrieves of 244.0 M tokens
  (40.0 TB at 160 KiB a token), all but 1,303 of them above 5 GiB/s as LMCache prints it, i.e. from host memory; those
  1,303 moved 3.25 TB, 0.30 GB/s over the run. Its pins did little of this: the release pins a finished request's KV
  for 2 s when its tool is short (`baselines/continuum/README.md`; the paper's TTL model is not released), and its
  scheduler log has 8,758 pins, 1.76 sessions pinned at a time on average, with 41.4% of later requests arriving
  inside their session's pin (measured 2026-12-03 from `scheduler_timestamps`). Its disk store ended at 1.93 TB
  (1,800.06 GiB, matching its `LMCACHE_MAX_LOCAL_DISK_SIZE=1800`; the launcher's `du` prints 1.8T).
- `unified` (05:18 to 08:22 UTC, client 05:21:13): it answered 87.4 requests a minute, 38% more than `vllm_lmcache`,
  and finished 229 sessions. Of its prompt tokens, 23% came from the GPU pool, 30% from host memory and 22% from the
  SSD, and 25% were recomputed (client summary). It used the SSD heavily, below its limit: 1.55 GB/s of reads (102.4 M
  tokens landed, by its 9,365 "HiCache prefetch success" lines) and 0.24 GB/s of writes (15.8 M tokens; its write
  events skipped 243,675 of 491,005 pages, 49.6%, as already stored, `skip_stored_writes=True`), 1.8 GB/s together at
  160 KiB a token, about 85% of the limit (derived). It kept 19.8 requests running on average against 6.6 for
  `vllm_lmcache`, with 102.3 queued and the GPU pool 94% full (the server log's last batch line in each 10 s). The
  server log holds two errors, `AttributeError: 'NoneType' object has no attribute 'data_ptr'` in HiCache's SSD read
  and write threads, both 3 s after "Gracefully exiting" (08:21:45), so while the server shut down after the client;
  none during the run, and none at cap 24.
- `tokencake` (23:12 to 02:15 UTC, client 23:14:36, 0 errors): it has no SSD tier (CPU tier 120 GiB), so its cached
  share fell from 0.971 at cap 24 to 0.347 (the trace allows 0.965): it recomputed about two thirds of the prompt
  tokens and served 61.5 requests a minute. Its first requests have the lowest median, 1.01 s. Its server ran 26.8
  requests and held 96.5 waiting on average, with the GPU pool 94% full (10 s samples). The server log's one error is
  an empty `POST /v1/tokencake/events` at start, as at cap 24; the server also answered 11 of the client's event posts
  with HTTP 404 (the client's `notify_error` records; 7 at cap 24). No request failed.
- `vllm_lmcache` (02:15 to 05:18 UTC, client 02:17:31, no error line in the vLLM or LMCache log): it kept 96.3% of
  prompt tokens cached, but reading them back from the SSD set its pace. By LMCache's end counters, 92% of the tokens
  it found were on disk (148.9 M against 12.2 M in host memory), and it loaded 516,123 chunks of 256 tokens from disk:
  21.6 TB at 160 KiB a token, 2.0 GB/s over the 3 h client (derived). By its log's prefetch lines that rate held at
  1.97 to 2.08 GB/s in every 10-minute bin from minute 10 on; with its writes (the store ended at about 1.15 TB,
  27,536 chunks by LMCache's counter; the launcher's `du` prints 1.1T), that is the SSD's limit, about 2.1 GB/s for
  reads and writes together (`PAPER_PLAN.md`). Requests waited for those reads. Joined to the client's requests by id,
  the prefetches cover 56% of all requests' TTFT: requests whose context came partly from the SSD averaged 163.8 s,
  those served from host memory alone 59.5 s, and the 3,206 with nothing in LMCache 3.0 s (checked 2026-12-03). vLLM's
  log (1,083 samples, one every 10 s) shows 6.6 requests running and 117.2 waiting on average, with the GPU pool 26%
  full; its scheduler marks nearly all the waiting ones deferred (equal to waiting in 1,075 of the samples). It
  answered 63.4 requests a minute against TokenCake's 61.5 and finished 162 sessions against 152, yet its mean TTFT is
  higher (110.03 against 94.07 s).
- `sglang_hicache` (08:22 to 11:25 UTC, client 08:24:23, no error line): at cap 24 it tied with `unified`; here its
  cached share fell to 0.171. It recomputed 83% of the prompt tokens (client summary) and answered 51.7 requests a
  minute, the fewest. Two things show in its server log:
  - It lost most of what it read from the SSD before using it. 3,858 requests that ran had an SSD read land in host
    memory first, 38.5 M tokens, and at most 9.3 M of those tokens (24%) were still cached when the request ran; 70%
    of those requests ran with under half of what had landed. Requests waited 113 s on average in the server's queue
    (`ReqTimeStats`); for example `sglang_hicache-c49-t36` had 19,392 tokens land at 09:07:38 and ran at 09:09:33
    with 1,536 cached. `unified` holds a landed read until its request takes it (`_pin_prefetch`,
    `frozen/engine_main1f68_20261201/python/sglang/srt/mem_cache/unified_radix_cache.py:3605`): 9,015 such pins in
    its cap-128 log, 341 skipped when its pin budget was full.
  - Its SSD traffic was mostly writes: 16.4 TB written (1.51 GB/s) against 6.3 TB read (0.59 GB/s, 38.7 M tokens
    landed), 2.1 GB/s together, the SSD's limit (derived from its events at 160 KiB a token). Its engine writes every
    page it backs up (`skip_stored_writes=False`, `skipped=0` on every write event), where `unified`'s skipped half as
    already stored. Campaign 32 found that HiCache's write-through writes recomputed history to the SSD again
    (`OPEN_ITEMS.md` §7); not checked here.

  It ran 25.1 requests on average with 98.2 queued and the GPU pool 95% full (10 s samples, as for `unified`).

Figure: `figures/n128_s0_ttft_over_time.png` (drawn 2026-12-03). In 5-minute bins of send time:
- In minutes 10 to 150, `unified`'s mean is 28.0 to 145.0 s and lies below those of SGLang + HiCache, vLLM + LMCache
  and TokenCake in 26 of the 28 bins; theirs are 56.2 to 204.8 s.
- Continuum + LMCache's median stays at 0.13 to 2.9 s while its p99 is 719 to 3,828 s until minute 150. First
  requests of new sessions set that p99 in 26 of those 30 bins; in the bins at minutes 25, 75, 130 and 145, which hold
  four first requests each, a later request does. Its last session started at minute 146.2; the bins after that hold
  no first request, and its p99 falls to 66 to 354 s.
- The last bin is shaded: it misses the requests still unfinished at the wall cap (the footnote says so).

Timelines and compare figures were redrawn on 2026-12-03 after two fixes from the audit of
`results/compare_c30_baselines` (its README.txt): `scripts/timeline.py` now counts every storage read, so the SGLang
timelines' cumulative s2h line and the compare CSVs' s2h_tokens give `unified` 102,355,520 tokens at cap 128 (the old
line showed 73.5 M: a request read twice counted once) and `sglang_hicache` 38,673,600; and the Continuum timelines
plot prompt tokens computed from the client records, since its vLLM 0.10.2 counts cached tokens in its own prompt
throughput.

Figure: `figures/n128_s0_compare.png` (drawn 2026-12-03), compare_c30_baselines' compare.png for this point. Its ECDFs
take the same requests in every method: the 8,865 every method answered before minute 167, from the 246 sessions every
method let in by then (the cut is the first minute in which a method other than Continuum left a request unrecorded at
the stop: minute 167, for `sglang_hicache` and `tokencake`). On those requests, median TTFT of first requests:
`unified` 0.65 s, `tokencake` 0.76, `vllm_lmcache` 4.30, `sglang_hicache` 8.71, `continuum_lmcache` 2,124 s; of
returning requests: `continuum_lmcache` 0.84 s (mean 14.78, p99 327.1), `unified` 2.72 s (mean 46.55, p99 178.2),
`tokencake` 74.62, `vllm_lmcache` 109.05, `sglang_hicache` 120.75 s. Its tier panel counts each method's own answered
returning requests by where most of the prefix was found. `figures/n24_s0_compare.png` has no cut: every request was
answered.

`cell_summary.py` changed twice on 2026-12-03 for wall-capped runs:
- It took the steady third from the sessions with a play record, ranked among themselves, which gave `tokencake`
  48.15 s over 801 requests. It now
  ranks sessions by play id, which follows arrival order (cap slots are given first come first served; its `fifo`
  column checks this, true on all ten runs), so sessions the wall cap cut count too.
- It counted every play record as a finished session, but the client also writes one for a session the wall cap ends
  between requests (`scripts/replay_programs.py`, `_abandon` and `arrival`). It now counts a session finished only
  when all its requests were answered, taking each session's request count from the client's own `load_trees`, and
  shows the rest as cut. The finished counts first read 166, 183, 261, 142 and 376 (`tokencake`, `vllm_lmcache`,
  `unified`, `sglang_hicache`, `continuum_lmcache`); the cut sessions' unsent requests equal the client's skipped
  count for every method (checked).

The cap-24 values are unchanged by both (checked), and both points' `cell_summary.csv` were rewritten with the new
`started`, `fifo` and `cut` columns. `plot_ttft_over_time.py` also changed: its footnote gives the first and later
requests' medians and, under a wall cap, the cut sessions; under a wall cap it also shades the last bin and leaves out
the slot-wait means (the sessions that waited longest have no record); its log-axis ticks run to 10,000 s and label
the top of each axis. A second check of 2026-12-03 found a wrong unit, a double rounding and overstated SSD figures in
this section's first draft; they are corrected above.

Stopped attempt, deleted: the first launch (18:23 UTC) ran cap 24 with the 64K limit and rate 0.75. The author then
chose 128K. That attempt was stopped at 18:29 UTC during its first method (`continuum_lmcache`, client running
since 18:26). Its run folder, the four 64K point folders and its runner log were deleted, and the points rewritten.

## Next

Why cap 128 differs from campaign 40 (the unified design's timeline in `results/compare_c30_baselines`), from a
workflow of 2026-12-03 (three investigators and a skeptic, scripts in the session scratchpad). This was a one-off
analysis: its scripts were not kept, so of its numbers only the refused SSD reads can be re-derived, with
`scripts/srs_summary.py` (`evaluations/README.md` §2.6):
- The arrival rate (0.65 against 0.1 sessions/s) sets only the onset: all 128 slots were first in use at about 207 s
  here (the 128th session started at 186 s), at about 87 min in campaign 40, hence the wall of starts. At the same 128
  sessions in progress the plateaus are 102.4 s here (1.03 requests/s) and 22.1 s there (2.45/s); TTFT = N/X - (think
  gap + decode) reproduces both, and the rate is not in it. At 0.1/s this cell would also saturate within minutes.
- What deepens it: the 14B's 160 KiB a token (GPU and host hold about 1.14M distinct tokens against about 3.5M kept
  hot by 128 SWE-bench sessions; 55% of prompt tokens missed GPU and host, 31% in campaign 40); the trace's think gaps
  (2.9 s against 22.7 s over later requests on the two plateaus; near each knee a SWE-bench session asks about three
  times as often, `KNEE.md` §5); and the design's read path once host memory is full (free room 0.6%; 37,017 of 46,393
  read dispatches, 80%, refused host room, against none of 2,856 in campaign 40). Prompt lengths are the same in both
  traces (about 25.5K tokens a request).
- No per-model parameter is stuck at a 30B value: per-page and per-token costs are measured online (SSD read 4.72 ms a
  page against a 2.5 seed; prefill 95.8 us a token against 110), and the server arguments differ only in model-bound
  values. The knee of this cell is about 26 sessions (24 to 28; cap 24 sits just below it; derivation in `KNEE.md`),
  so the 30B grid puts caps 96 and 128 at about four and five times the knee; suggested caps 16, 24, 32 and 48, with
  128 kept as a labelled overload point. A design-side fix, not a parameter: retry refused reads until the turn's
  predicted admission and count only reads that land (`OPEN_ITEMS.md` §1, Fix A; estimated up to 12-22 s at cap 128).
  Unified's cap-48 run refused no read (1,157 dispatches, all launched), so this path matters at cap 128, not at cap
  48.


The author reviews caps 24 and 128 and decides the rest: caps 48 and 96, and seeds 1 and 2 at the knee and at
N = 128 (D6). Cap 128 raises three questions for that review:
- How to score `continuum_lmcache`, whose new sessions wait 41 min for a first reply: on mean TTFT and requests
  answered it is ahead of `unified` at cap 128; on p99 and on first requests it is far behind.
- Whether cap 128 is too far past the knee for the headline: every method holds about 100 requests in its queue,
  and none finishes the 384 sessions in 3 h.
- Where the knee lies between 24 and 128, which caps 48 and 96 would show.

Open with the author after cap 48 (2026-12-04): the author chose to run cap 96 (launched 02:55 UTC) and to decide
later what to do with it; still open are a change of grid (caps 16, 24, 32 and 48 suggested above, with 128 as an
overload point), seeds 1 and 2, and the refused-read fix. Caps 48 and 128 answer the review's last two questions: the
knee is near 26 sessions (24 to 28, `KNEE.md`; cap 24 sits just below it), and at caps 48 and 128 queuing delay is 94
to 99.8% of every method's mean TTFT.

Open with the author after cap 96 (it ended 17:44 UTC on 2026-12-04):
- **What to do with cap 96.** The author chose at launch to decide this once it ended. `unified` and
  `continuum_lmcache` finished all 288 sessions and tie on mean TTFT (32.2 and 31.5 s); the other three ended at the
  wall cap.
- **The refused-read fix matters at cap 96 too.** It was thought to matter only at cap 128. At cap 96, 61% of
  `unified`'s SSD read dispatches were refused host room, and its throughput halved from minute 30 (`KNEE.md` §3).
- **Still open:** the grid change, and seeds 1 and 2.
- **Not yet explained:** `unified`'s two-speed TTFT at cap 96 (65% of later requests under 10 s, 31% at 60 s or more).