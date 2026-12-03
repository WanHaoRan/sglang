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
- `figures/`: `<point>_ttft_over_time.png`, `.pdf` and `.csv` (`evaluations/scripts/plot_ttft_over_time.py`,
  `evaluations/README.md` §2.6).
- `runner.log`: the launcher's output.

## Running

Launched 2026-12-02 18:31 UTC by one runner over two points; it exits after cap 128:

```bash
# host: the command that launched the pilot (it resumes after an interruption, see evaluations/README.md §2.5)
H=/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $H/points/n24_s0 $H/points/n128_s0 >> $H/runner.log 2>&1 < /dev/null &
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
| n128_s0 | 1 of 5 | running since 23:12 UTC: `tokencake` ended at the wall cap 02:15 UTC (table below), `vllm_lmcache` since 02:15 UTC (client 02:17:32); if every method runs to the wall cap, the point ends near 14:29 UTC on 2026-12-03, range 14:27 to 14:33 (estimate, checked independently 02:44 UTC: client 10,830 s a method plus measured boots of 75 to 156 s; `vllm_lmcache` near 05:18, `unified` 08:22, `sglang_hicache` 11:26) |
| n48_s0, n96_s0 | not scheduled | the author decides after cap 24 and 128 |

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

### Cap 128 (measured as the methods finish)

TTFT in seconds over every request answered. The steady third is sessions 128 to 255 in arrival order, with their
requests up to the wall cap. A method that finishes fewer than 384 sessions in 3 h ended at the wall cap; its skipped
requests were due after it.

| Method | Sessions finished / started, of 384 | Requests (skipped) | Mean | p50 | p90 | p99 | Steady third (requests) | Cached share | Slot wait, mean / max |
|---|---|---|---|---|---|---|---|---|---|
| `tokencake` | 166 / 280 | 11,092 (499) | 94.07 | 75.90 | 218.01 | 295.17 | 97.59 (4,962) | 0.347 | 1,637 / 10,357 s |

- `tokencake` (23:12 to 02:15 UTC, 0 errors): it has no SSD tier (CPU tier 120 GiB), so its cached share fell from
  0.971 at cap 24 to 0.347 (the trace allows 0.965): it recomputed about two thirds of the prompt tokens, served 61.5
  requests a minute, and sessions waited 27 min on average for a slot. The server log's one error is an empty
  `POST /v1/tokencake/events` at start, as at cap 24.

`cell_summary.py` changed on 2026-12-03 for wall-capped runs: it took the steady third from finished sessions only,
which gave `tokencake` 48.15 s over 801 requests. It now ranks sessions by play id, which follows arrival order (cap
slots are given first come first served, checked on all six runs), so sessions the wall cap cut count too. The cap-24
values are unchanged (checked), and `points/n24_s0/cell_summary.csv` was rewritten with the new `started` and `fifo`
columns.

Stopped attempt, deleted: the first launch (18:23 UTC) ran cap 24 with the 64K limit and rate 0.75. The author then
chose 128K. That attempt was stopped at 18:29 UTC during its first method (`continuum_lmcache`, client running
since 18:26). Its run folder, the four 64K point folders and its runner log were deleted, and the points rewritten.

## Next

The author reviews caps 24 and 128 and decides the rest: caps 48 and 96, and seeds 1 and 2 at the knee and at
N = 128 (D6).
