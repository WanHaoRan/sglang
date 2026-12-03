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
- **Order:** cap 24, then cap 128 (the author's order); within a point the methods run in an order shuffled with the
  point's name as seed.

## Layout

- `points/n<N>_s0/`: settings.env, queue.txt, inputs.sha256 (the trace and scripts pinned at launch), manifest.txt
  (finished methods), launcher.log, one driver log per method. `n48_s0` and `n96_s0` are written with the same
  settings but not scheduled.
- `<method>/n<N>_s0/`: the method's server folder (server.log, run.txt, metrics) with the client's
  `programs_<UTC>_<method>/` inside (client.jsonl, summary.txt).
- `figures/`: `<point>_ttft_over_time.png`, `.pdf` and `.csv` (`evaluations/scripts/plot_ttft_over_time.py`), and
  `<point>_timeline_<method>.png`, one run's request lanes over its server's panels as in
  `results/compare_c30_baselines/` (`evaluations/scripts/timeline_point.py`), and `<point>_compare.png` and `.csv`,
  that folder's compare.png (`evaluations/scripts/compare_point.py`); across caps, `ttft_vs_cap_s0.png`, `.pdf` and
  `.csv`, mean, median and 99th-percentile TTFT by cap, one line per method
  (`evaluations/scripts/plot_ttft_vs_cap.py`; it adds a cap once every method of that point is done), and
  `queue_vs_cap_s0.png`, `.pdf` and `.csv`, the same for each server's queuing delay
  (`evaluations/scripts/plot_queue_vs_cap.py`); `evaluations/README.md` §2.6.
- `points/<point>/session_summary.csv`: every session timed from its arrival
  (`evaluations/scripts/session_summary.py`).
- `runner.log`: the launcher's output.

## Running

Launched 2026-12-02 18:31 UTC by one runner over two points; it exited after cap 128. The author then asked for caps
48 and 96 (2026-12-03), launched 16:41 UTC the same way by a second runner, which exits after cap 96:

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
# host: progress (LAUNCH, DONE or STOP lines) and one point's table
cat /home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/points/n*_s0/launcher.log
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/cell_summary.py evaluations/headline/14B_FreeInference/points/n24_s0
```

## Status

| Point | Methods done | Notes |
|---|---|---|
| n24_s0 | 5 of 5 | 18:31 to 23:12 UTC, 54 to 58 min a method with its boot; every method 72/72 sessions, 4,245 requests, 0 errors (table below) |
| n128_s0 | 5 of 5 | 23:12 UTC on 2026-12-02 to 14:28 UTC on 2026-12-03, 3 h 3 min a method with its boot; every method ended at the wall cap, 0 errors (table below); the runner then exited (`ALL DONE` in `points/n128_s0/launcher.log`) |
| n48_s0 | 1 of 5 | running since 16:41 UTC on 2026-12-03 (order: `vllm_lmcache`, `continuum_lmcache`, `tokencake`, `unified`, `sglang_hicache`): `vllm_lmcache` finished every session at 18:15 UTC, 1 h 34 min with its boot (table below); `continuum_lmcache` since 18:15 UTC; 144 sessions, 7,957 requests; settings and method lines as caps 24 and 128 but the cap, and the same pinned trace and scripts (`inputs.sha256` equal to `n24_s0`'s) |
| n96_s0 | 0 of 5 | queued after n48_s0 (order: `sglang_hicache`, `tokencake`, `vllm_lmcache`, `continuum_lmcache`, `unified`); 288 sessions, 16,568 requests; `inputs.sha256` equal to `n128_s0`'s |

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

### Cap 48 (measured as the methods finish)

TTFT in seconds over every request answered; the steady third is sessions 48 to 95 in arrival order.

| Method | Sessions finished / cut / started, of 144 | Requests | Mean | p50 | p90 | p99 | Steady third (requests) | Cached share | Slot wait, mean / max |
|---|---|---|---|---|---|---|---|---|---|
| `vllm_lmcache` | 144 / 0 / 144 | 7,957 | 18.25 | 10.92 | 50.64 | 67.72 | 22.52 (2,769) | 0.974 | 973 / 3,122 s |

- `vllm_lmcache` (16:41 to 18:15 UTC, client 16:42:19, no error line in the vLLM or LMCache log): every session finished
  before the wall cap; its mean TTFT, 18.25 s, is 39 times its cap-24 mean (0.473 s).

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

Queuing delay (`figures/queue_vs_cap_s0.png` and `.csv`, measured 2026-12-03): each server's own time from a request
entering its waiting queue to its first forward pass, over the requests the client answered. At cap 128 it is 98.6 to
99.8% of every method's mean TTFT (means 56.2 s `continuum_lmcache`, 69.8 `unified`, 92.8 `tokencake`, 109.8
`vllm_lmcache`, 112.5 `sglang_hicache`); at cap 24 it is 40 to 67% (0.10 to 0.39 s). SGLang logs it per request
(ReqTimeStats) and Continuum in `scheduler_timestamps`; `vllm_lmcache` and `tokencake` have only vLLM's end-of-run
histogram, exact for the mean but not for percentiles, so their medians and p99s are drawn as ranges: at least the
bucket's lower edge, at most the same percentile of TTFT (for example `vllm_lmcache`'s cap-128 median is 120 to 122
s).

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

The author reviews caps 24 and 128 and decides the rest: caps 48 and 96, and seeds 1 and 2 at the knee and at
N = 128 (D6). Cap 128 raises three questions for that review:
- How to score `continuum_lmcache`, whose new sessions wait 41 min for a first reply: on mean TTFT and requests
  answered it is ahead of `unified` at cap 128; on p99 and on first requests it is far behind.
- Whether cap 128 is too far past the knee for the headline: every method holds about 100 requests in its queue,
  and none finishes the 384 sessions in 3 h.
- Where the knee lies between 24 and 128, which caps 48 and 96 would show.
