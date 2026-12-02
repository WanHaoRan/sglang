# Campaign 30: the baselines at campaign 34's setting

Ordered 2026-11-23 by the author ("schedule the run for all the baselines the same evaluation as in campaign 34,
namely sglang_vanilla, vllm_vanilla, vllm_lmcache, tokencake, continumm, continumm+lmcache"). Continuum runs twice:
its README's plain command is GPU only, and LMCache is its optional "With CPU offload", to which this setup adds
LMCache's local disk tier. The question: how the baseline systems do on campaign 34's users, against campaign 34's
arms on the fixed engine.

**TokenCake rerun, 2026-12-01.** The author froze every baseline at our arms' kernels, FlashAttention 3 and Triton
fused MoE (`../../baselines/FROZEN.md`), and had TokenCake's arm rerun: it alone had run another MoE kernel, vLLM
0.22's FlashInfer CUTLASS. The rerun replaces it everywhere below. The superseded run is named in
`manifest_superseded.txt`, and its outputs stay beside the new ones (`*.superseded_1125.*`). Every other arm's records,
counts and means are unchanged; the sets every arm shares change with TokenCake's (Results).

## Setting

`settings.env` is campaign 34's without the engine's four fix switches and its host-census logging: FreeInference
sessions as users, 0.1 users/s, at most 128 in session, recorded waits x1 (capped at 1,200 s), 2 h, seed 0; users with
a request over 65,536 tokens of prompt and output are left out. The users and their requests are campaign 34's, so
requests pair by user, stream and index (`checks/vs_c34/`, which holds campaign 34's five arms and these six).

| Label | System | Tiers |
|---|---|---|
| `sglang_vanilla` | this engine (`frozen/engine_fa3fix_20261122`, campaign 34's copy), arm `hbm_lru`: the radix cache on the GPU only, FA3 | GPU |
| `vllm_vanilla` | vLLM 0.33.0, prefix caching | GPU |
| `vllm_lmcache` | vLLM 0.33.0 + LMCache 0.5.7.post1 (server mode) | GPU; CPU 149.01 GiB (= 160 GB); disk, LRU, capped at 1,800 GiB (1,933 GB) |
| `tokencake` | TokenCake (fork `1901ebf`, vLLM 0.22.0), mode `offload-agent`, Triton fused MoE (the 2026-12-01 rerun) | GPU; CPU 120 GiB (vLLM 0.22 pins the tier as one tensor, and torch rounds a pinned request up to a power of two: 149 GiB would ask for 256 GiB, more than the host's 196 GiB; left as is by the author's decision, `baselines/tokencake/README.md`); no disk tier |
| `continuum` | Continuum (fork `316a587`, vLLM 0.10.2), `--scheduling-policy continuum`, LMCache off | GPU |
| `continuum_lmcache` | the same with LMCache 0.3.6 in-process | GPU; CPU 149.01 GiB; disk, capped at 1,800 GiB |

Every server has the GPU pool of campaign 34 (668,096 tokens, from each boot log) and 64 running requests; the
vLLM-based servers batch 8,192 tokens a step (prefill and decode together), SGLang prefills in chunks of 8,192 with
decode in separate steps. Versions, patches and checks: `baselines/README.md` and each system's README. Every server runs FlashAttention 3 and
Triton fused MoE (`baselines/FROZEN.md`). Every server
bound 127.0.0.1 (queue lines; `chain.log` records the bound address of each), and every request line in the six server
logs came from 127.0.0.1.

## Run

`chain_baselines.sh` (`chain.log`) started `baselines/common/run_baselines.sh campaign30` when campaign 34 ended. The
same launcher reran `tokencake` in this folder on 2026-12-01, after its manifest line was moved to
`manifest_superseded.txt`; the shared inputs were unchanged since the first launch (`inputs.sha256`, all OK).

| arm | GPU unit | client start | done | requests | errors | LMCache disk at the end |
|---|---|---|---|---|---|---|
| `sglang_vanilla` | GPU-36746535 | 03:47:43Z | 05:48:19Z | 7,140 | 0 | |
| `vllm_vanilla` | GPU-42ffbe53 | 14:26:47Z | 16:27:19Z | 7,169 | 0 | |
| `vllm_lmcache` | GPU-42ffbe53 | 16:30:53Z | 18:31:53Z | 11,688 | 0 | 1.4 TiB (SSD 61 % used) |
| `tokencake` | GPU-dfe98332 | 22:24:15Z (12-01) | 00:25:03Z (12-02) | 8,582 | 0 | |
| `continuum` | GPU-42ffbe53 | 20:39:45Z | 22:40:18Z | 5,570 | 1 | |
| `continuum_lmcache` | GPU-42ffbe53 | 22:44:40Z | 00:45:36Z (11-25) | 10,832 | 0 | 1.7 TiB (SSD 72 % used) |

- The host was preempted twice during the campaign: in `sglang_vanilla`'s first attempt (02:45Z) and in
  `vllm_vanilla`'s (06:17Z, down until 14:14Z). Each arm restarted from its start; the interrupted attempts were
  removed at the author's request (`README.txt`).
- GPU units: campaign 34's `jit_p50`, `ec_full` and `jit_exact` ran on GPU-0f61782e; a host restart during campaign 34
  moved the box to GPU-36746535, where its `hicache` and `ec_exact` and this campaign's `sglang_vanilla` ran; the second
  restart here moved it to GPU-42ffbe53, where the five vLLM-based arms ran. On identical requests of minutes 0 to 10
  the medians agree: cold prefill and decode time per token within 0.7 % between the first two units on SGLang
  (`../campaign34/checks/gpu_unit.out`), within 0.8 % (cold prefill) and 1.4 % (decode) among the three on vLLM
  0.33.0 (`checks/gpu_unit_vllm.out`). On GPU-42ffbe53 the mean cold prefill is 13 to 16 % higher than on the other
  two, from its slowest quarter. `nvidia-smi` on it showed a 700 W cap and SM clocks of 1,965 to 1,980 MHz with
  software power-cap dips (1,575 MHz at 692 to 694 W), no thermal or hardware slowdown and 0 uncorrected ECC errors;
  with one run per unit, batching variance cannot be told from a slightly slower, power-capped card. TokenCake's
  rerun ran on another unit, GPU-dfe98332, whose speed was not compared with these (the superseded run: GPU-42ffbe53).
- The client gives up on a request after 3,600 s without data (`sock_read`, `scripts/replay_programs.py:710`) and
  retries it once unless the 7,200 s deadline has passed. In `continuum` five first requests waited that long:
  `continuum-c228-t0` (sent at 3,600 s) timed out after the deadline and is the arm's one error; `c224-t0` to `c227-t0`
  (sent at 3,530 to 3,599 s) were retried at 7,130 to 7,199 s and are recorded with the retry's send time and TTFT (0.5
  to 60 s); counted from their first send, their TTFTs are 3,600.5 to 3,660.2 s (`checks/all_sent.py`, 2026-11-30). The
  timeout also caps every recorded TTFT (the longest in `continuum` is 3,555 s).
- Two server logs hold a traceback, neither during the replay: `vllm_vanilla`'s at its stop (`EngineDeadError`, after
  the client's summary) and `tokencake`'s at boot (`start_server.sh`'s own probe of `/v1/tokencake/events`, which
  expects a 400).
- TokenCake answered 235 of the client's 16,577 stall notifications (`/v1/tokencake/events`) with HTTP 404 and the
  rest with 200; its lifecycle counter marks 235 requests "unknown" (`checks/tokencake_facts.out`; the superseded run:
  219 of 15,163). Explained 2026-12-01: TokenCake expires a stalled lifecycle at max(60 s, 4 x its predicted stall) and
  deletes it 60 s later, so a `stall_finished` after a long human wait finds no record (`../../evaluations/EVAL_PLAN.md`
  §2.1). It is TokenCake's own rule, not a client fault.
- Requests not answered when the client stops (7,200 s plus 30 s) are cancelled and leave no record: the client writes
  a request's record when the request ends. Of the requests sent before the 6,600 s cut, that drops none in any arm but
  Continuum's: 67 in `continuum` and 21 in `continuum_lmcache`, 61 and 20 of them users' first requests.
  (`checks/missing_at_cut.out` prints 1 for `hicache`, and printed 2 for the superseded `tokencake`: requests sent in the 0.1 s between 6,600 s
  and the client's in-flight count, all recorded; for `continuum` it prints 72, which adds the five timed-out first
  requests. `checks/continuum_first.out`.)
- Continuum's scheduler log (`<run>/scheduler_timestamps`) holds every request it received, so each of these can be
  placed (2026-11-30, `checks/all_sent.py`): in `continuum` 55 of the 67 were never admitted and 12 had been admitted,
  in `continuum_lmcache` all 21 had been admitted, 679 to 1,620 s after their send. A first token cannot come before
  the first admission, so each counts with its wait until the stop, or until its first admission if it had one: a
  lower bound. With these, the four retried first requests at their first send and the failed one at its 3,600 s,
  `continuum`'s mean over the requests sent before the cut rises from 65.84 s (5,278 recorded) to at least 92.81 s
  (5,350 sent), `continuum_lmcache`'s from 37.90 s (10,082) to at least 39.99 s (10,103). The estimate first given here,
  630 s for each request unanswered at the stop and 3,600 s for the five timed-out first requests (at least +10.1 s and
  +1.2 s), holds for all but two GPU-only requests admitted 0.8 and 8.1 s after their send, whose first token may have
  come before the stop.
- Every number recorded by 2026-11-25 was checked against the raw files by three independent readers
  (`checks/verify/`). The corrections of 2026-11-30 for Continuum's unanswered requests come from `checks/all_sent.py`.
  The verification read the superseded TokenCake run. The rerun's numbers come from `checks/vs_c34/compare_arms.out`,
  `checks/all_sent.out` and `checks/tokencake_facts.out` (2026-12-01).
- Figures in the campaign style, with our two designs (the four rules, and campaign 40's unified design) and HiCache
  beside the baselines: `../compare_c30_baselines/` (README there). Redrawn 2026-11-30 over every request sent, with
  every arm on the same requests in `common_requests.png`; redrawn again 2026-12-01 with the TokenCake rerun.

## Results

Each arm's own requests sent before 6,600 s (`checks/vs_c34/compare_arms.out`; users with an answered request). For
the vLLM-based systems the client sees only how many prompt tokens were cached, not from which tier, so the table gives
the recomputed share. "Recomputed" is compare_arms.py's share of all prompt tokens computed, which includes each
request's new text (about 6 % of prompt tokens); the share of the history computed again is 1 minus "history
delivered" (ours 0.4 %, the GPU-only baselines 62 to 80 %; `checks/report_review/clarity/stats.out`).

| arm | users | requests (a minute) | TTFT mean, p50, p90, p99 (s) | first request, returning (s) | recomputed | history delivered, of the ideal | wait for a slot: mean, max (s) |
|---|---|---|---|---|---|---|---|
| `ec_exact` (campaign 34) | 621 | 15,643 (142.2) | 10.66, 7.87, 22.60, 54.94 | 10.70, 10.66 | 6 % | 0.996 | 58.6, 517 |
| `ec_full` (campaign 34) | 620 | 15,562 (141.5) | 10.96, 8.34, 24.01, 53.07 | 11.04, 10.96 | 6 % | 0.996 | 63.0, 538 |
| `hicache` (campaign 34) | 448 | 9,967 (90.6) | 31.88, 5.95, 85.61, 110.46 | 31.94, 31.88 | 34 % | 0.711 | 286.3, 2,236 |
| `vllm_lmcache` | 481 | 11,103 (100.9) | 31.37, 9.02, 87.94, 114.72 | 21.52, 31.82 | 7 % | 0.995 | 254.8, 1,746 |
| `continuum_lmcache` | 435 | 10,082 (91.7) | 37.90, 1.37, 13.09, 1,298 (†) | 738.32, 6.31 (†) | 6 % | 0.997 | about 448, 2,160 (*) |
| `tokencake` | 377 | 8,233 (74.8) | 50.10, 15.99, 150.66, 235.14 | 25.28, 51.29 | 48 % | 0.557 | 562.3, 2,830 |
| `continuum` | 222 | 5,278 (48.0) | 65.84, 1.41, 5.30, 3,018 (†) | 1,480.54, 3.72 (†) | 64 % | 0.381 | about 740, 3,780 (*) |
| `sglang_vanilla` | 338 | 6,762 (61.5) | 68.61, 94.28, 114.61, 134.53 | 57.12, 69.21 | 81 % | 0.202 | 784.6, 3,306 |
| `vllm_vanilla` | 339 | 6,775 (61.6) | 68.73, 93.50, 113.79, 132.46 | 57.06, 69.35 | 82 % | 0.195 | 792.4, 3,351 |

(*) Over every user let in before the cut (455 and 288; `checks/verify/result_tables/slot_wait_all.out`).
`compare_arms.py` counts only users with an answered first request and prints 381.7, 2,023 and 200.1, 1,798; in every
other arm the two are the same. Campaign 34's `jit_exact` and `jit_p50` (10.92 and 11.47 s on 15,601 and 15,608
requests) are in the same file.

(†) The client's records only. Counting every request sent before the cut (Run), the requests Continuum had not
answered at their lower bounds: `continuum` 5,350 requests from 288 users, TTFT mean, p50, p90 and p99 at least 92.81,
1.43, 5.84 and 3,132 s, users' first requests at least 1,643.41 s and the rest at least 4.59 s; `continuum_lmcache`
10,103 from 455 users, at least 39.99, 1.38, 13.47 and 1,299 s, 750.51 and 6.48 s (`checks/all_sent.py`, with
compare_arms.py's percentile and first-request rules).

On the 4,945 requests every one of the eleven arms sent before the cut (from the 288 users GPU-only Continuum let in
by then; 82 % of them sent in the first 30 minutes by `ec_exact`'s clock, later in the slow arms), with GPU-only
Continuum's 68 unanswered at their lower bounds (`checks/all_sent.py`, output `checks/all_sent.out`; eight of these
arms, with the unified design at 1.34 s, are drawn on the same 4,945 requests in `../compare_c30_baselines/common_requests.png`):

| arm | TTFT mean, p50, p90 (s) |
|---|---|
| `ec_exact` | 1.44, 0.10, 5.38 |
| `jit_exact` | 1.45, 0.11, 5.44 |
| `ec_full` | 1.50, 0.11, 5.45 |
| `jit_p50` | 1.57, 0.11, 5.74 |
| `hicache` | 3.79, 0.11, 6.32 |
| `vllm_lmcache` | 4.11, 0.22, 11.02 |
| `tokencake` | 33.39, 3.22, 129.33 |
| `continuum_lmcache` | 34.90, 0.70, 10.47 |
| `sglang_vanilla` | 54.17, 51.40, 109.94 |
| `vllm_vanilla` | 54.58, 54.11, 109.25 |
| `continuum` | at least 100.19, 1.32, 6.27 |

With the superseded TokenCake run the set held 4,916 requests (`ec_exact` 1.41 s, `continuum_lmcache` 35.10 s,
`tokencake` 43.07 s, `continuum` at least 100.77 s), 29 fewer than with the rerun.

Until 2026-11-30 this table held the 4,844 of these requests every arm had answered and recorded (4,873 with the
TokenCake rerun) (`ec_exact` 1.29 s,
`continuum_lmcache` 16.16 s, `continuum` 71.51 s). That set left out the 72 requests GPU-only Continuum had not
answered when the client stopped or had recorded only at their re-send, 66 of them users' first requests: the other
arms took 9 to 108 s on them on average, Continuum + LMCache 1,309 s and GPU-only Continuum at least 2,069 s.

Each system against the four rules, on the requests both sent before the cut (B - A, interval over users, 95 %):

| B | requests | - `ec_full` | - `ec_exact` |
|---|---|---|---|
| `hicache` | 9,967 | +26.71 s [+23.52, +30.28] | +26.96 s [+23.52, +30.54] |
| `vllm_lmcache` | 11,103 | +25.24 s [+22.55, +27.99] | +25.52 s [+22.81, +28.41] |
| `continuum_lmcache` | 10,081 / 10,082 | +32.95 s [+28.53, +37.98] | +33.22 s [+29.01, +38.38] |
| `continuum_lmcache`, every request sent | 10,102 / 10,103 | at least +35.01 s [+30.34, +40.56] | at least +35.29 s [+30.59, +40.85] |
| `tokencake` | 8,233 | +46.57 s [+41.88, +51.27] | +46.75 s [+42.36, +51.58] |
| `continuum` | 5,278 | +64.21 s [+53.00, +78.12] | +64.29 s [+52.92, +78.68] |
| `continuum`, every request sent | 5,350 | at least +91.07 s [+75.76, +111.10] | at least +91.15 s [+75.84, +111.16] |
| `sglang_vanilla` | 6,762 | +65.56 s [+60.30, +70.87] | +65.68 s [+60.02, +70.85] |
| `vllm_vanilla` | 6,775 | +65.68 s [+60.49, +70.63] | +65.79 s [+60.51, +70.90] |

The two "every request sent" rows count the requests Continuum had not answered at their lower bounds (Run;
`checks/all_sent.py`, each pair from a new `random.Random(0)`, so their intervals are not compare_arms.py's, which
draws every pair of a folder from one stream).

The intervals of the pairs without TokenCake, here and below, are compare_arms.py's draws of 2026-11-25
(`checks/vs_c34/compare_arms.superseded_1125.out`). Re-pairing with the rerun leaves their counts and means unchanged
and moves 38 of their 45 intervals by up to 1.04 s, because compare_arms.py draws every pair of the folder from one
random stream in manifest order (`checks/vs_c34/compare_arms.out`). TokenCake's pairs come from that new output.

By send time, requests and mean TTFT (s):

| minutes | `ec_exact` | `ec_full` | `hicache` | `vllm_lmcache` | `continuum_lmcache` | `tokencake` | `continuum` | `sglang_vanilla` | `vllm_vanilla` |
|---|---|---|---|---|---|---|---|---|---|
| 0-10 | 1,027, 0.15 | 1,025, 0.14 | 1,025, 0.16 | 1,024, 0.18 | 945, 0.16 | 936, 0.24 | 868, 0.35 | 994, 0.19 | 982, 0.26 |
| 10-30 | 3,177, 0.47 | 3,173, 0.50 | 3,177, 0.50 | 3,151, 0.76 | 2,364, 14.91 | 2,527, 6.83 | 1,112, 169.28 | 1,654, 23.92 | 1,639, 24.97 |
| 30-60 | 4,644, 5.91 | 4,625, 6.18 | 2,911, 30.53 | 3,200, 31.66 | 2,758, 58.15 | 2,095, 71.85 | 1,345, 93.83 | 1,667, 93.79 | 1,688, 93.22 |
| 60-110 | 6,795, 20.27 | 6,739, 20.82 | 2,854, 79.60 | 3,728, 65.58 | 4,015, 46.40 | 2,675, 91.38 | 1,953, 16.78 | 2,447, 109.45 | 2,466, 108.32 |

The Continuum numbers above are the client's records. Counting every request sent (Run), `continuum` reads 1,350 at
106.61 s in minutes 30 to 60 and 2,020 at 81.21 s in minutes 60 to 110, and `continuum_lmcache` 4,036 at 51.59 s in
minutes 60 to 110, all lower bounds; the other cells do not change (`checks/all_sent.py`; per minute in
`../compare_c30_baselines/ttft_over_time_60s.csv`). With only the four retried first requests placed at their first
send, `continuum` had 5,282 requests at 68.53 s (`checks/verify/result_tables/retried_effect.out`).

- With the GPU pool alone, this engine's GPU-only arm (`sglang_vanilla`) and stock vLLM tie: 68.61 and 68.73 s on
  6,762 and 6,775 requests (+0.04 s [-0.20, +0.25] on the same requests, run on two different units), 81 and 82 %
  recomputed. Both fall behind in minutes 10 to 30 (24 and 25 s) and stay near 93 to 109 s after.
- vLLM + LMCache keeps the history (7 % recomputed, 0.995 of the ideal delivered, as campaign 34's rule and
  timed-read arms: 6 %, 0.995 to 0.996) and is the best baseline by mean TTFT and requests served, but its TTFT climbs
  from 0.76 s in minutes 10 to 30 to 31.66 and 65.58 s later: 25.2 s behind `ec_full` on the same requests, and 4.73 s
  ahead of `hicache` on `hicache`'s 9,967 (interval 3.49 to 6.02 s). Continuum + LMCache answers 64 % of the 9,711
  requests both sent faster (lower p50 and p90) but is 13.18 s [+8.76, +18.34] slower on average, because it starves
  first requests; counting every request sent, at least 15.29 s [+10.58, +21.14] on 9,732 (`checks/all_sent.py`).
- Continuum's queue serves streams already started before any newly started one, whether a new user's first request
  or a new subagent stream: the order its README describes (pinned jobs first, then jobs by first arrival; a job is
  one stream, `vllm/v1/core/sched/request_queue.py:240-273` in the fork), and its preemption takes the newest job
  (3,537 preemptions on the GPU only). After minute 10 a returning request (index above 0) has a mean TTFT of 3.6 to
  4.7 s (GPU only) and 3.9 to 6.6 s (with LMCache); on the client's records a first request 1,552 to 3,412 s and 209 to
  1,211 s, capped by the client's 3,600 s timeout; with LMCache, new subagent streams 985 to 1,365 s
  (`checks/continuum_first.out`, `checks/verify/claims/split.out`). Counting every request sent, a first request's
  window means are 1,552 s, at least 3,279 s and at least 2,218 s in minutes 10 to 30, 30 to 60 and 60 to 110 (GPU
  only; 61 of the last window's 68 are lower bounds, cut short by the stop, where the 7 recorded averaged 3,412 s), and
  209, 1,152 and at least 1,185 s with LMCache; GPU-only Continuum's 4 new subagent streams, all in minutes 60 to 110,
  were all unanswered (`checks/all_sent.py`). So its p50 is the lowest of all (1.41 and 1.37 s) while its mean is high: 65.84 s
  on its records, third of eleven, and at least 92.81 s counting every request sent, the highest of all (Run); 37.90 s
  with LMCache, at least 39.99 s. GPU-only Continuum answers the fewest users before the cut (222 of the 288 it let in;
  with LMCache 435 of 455), and its recorded mean in minutes 60 to 110 is only 16.78 s because just 7 of the 68 users'
  first requests sent then were answered before the end: 1 timed out, and of the 60 cancelled at the stop 51 had never
  been admitted and 9 had (with them all, at least 81.21 s).
- TokenCake (CPU 120 GiB, no disk) recomputes 48 % and serves 8,233 requests at 50.10 s, between the LMCache systems
  and the GPU-only ones by mean, though its p90 (150.66 s) is the highest of all arms. Its CPU tier served 34 % of the
  prompt tokens (67.6 M of 197.2 M). Its benefit test kept 5,531 stalled requests and declined most others (76,096
  backoff, 73,721 no waiting demand), never for lack of CPU room (0 `cpu_capacity`), and the tier turned over about 36
  times (4.68 TB written into it), so the run does not say whether a 160 GB tier would deliver more
  (`metrics_end_vllm.txt` in its run folder, `checks/tokencake_facts.out`). The superseded run, on FlashInfer CUTLASS
  MoE and another GPU unit, served 7,501 requests at 57.94 s, +54.80 s behind `ec_full` against +46.57 s now.
- Users of the baselines wait longer for a session slot: 255 to 792 s on average over every user each let in before
  the cut (GPU-only Continuum about 740 s), against 59 to 63 s for the four rules (0.0 to 0.1 s on each baseline's own
  users). The 143 sessions that ended before the cut in every arm last longer too (mean 613 to 2,193 s against 581 to
  584 s; with the superseded TokenCake run 140 sessions, 566 to 2,152 s against 541 to 543 s).

## Reading

- On the same users and GPU pool, with 160 GB of host memory and the SSD offered (TokenCake takes 120 GiB and no
  disk; three baselines use the GPU only; the baselines ran on another H200 unit, Run), the four rules on the gap
  table (`ec_full`) are 25 s ahead of the best baseline (vLLM + LMCache), at least 35 s ahead of Continuum + LMCache
  (33 s on its records), 47 s ahead of TokenCake, 66 s ahead of GPU-only SGLang and vLLM and at least 91 s ahead of
  GPU-only Continuum (64 s on its records), and serve 40 % more requests than the best baseline (15,562 against
  11,103). On exact hints (`ec_exact`), which no baseline gets, each gap is 0.1 to 0.3 s larger.
- The baselines group by tier: the two with a disk tier deliver nearly all the history (0.995, 0.997) and lead;
  TokenCake (CPU only) delivers 0.557 and comes next; the GPU-only three deliver a fifth to two fifths and trail.
  Within a group the order does not follow the history: GPU-only Continuum delivers 0.381 against about 0.20, yet is
  at least 45 s slower than the other two on the same requests counting every request sent (at least +45.17 s
  [+30.33, +64.30] against `sglang_vanilla`, +44.95 s [+30.20, +64.02] against `vllm_vanilla`; on its records +17.02 s
  [+6.22, +30.83] and +16.74 s [+5.63, +29.75]), and Continuum + LMCache is at least 15 s behind vLLM + LMCache at the
  same delivery (13 s on its records).
  The engines differ (vLLM 0.10.2, 0.22.0, 0.33.0), so tiers alone do not explain the order.
- One run per arm. The vLLM-based arms ran on a third H200 unit with the same median speed but a 13 to 16 % higher
  mean cold prefill, and TokenCake's rerun on another unit, not compared (Run). TokenCake's CPU tier is 120 GiB, not 160 GB, and it has no disk. Continuum's means over
  every request sent are lower bounds: 68 of GPU-only Continuum's requests sent before the cut and 21 of Continuum +
  LMCache's had no answer when the client stopped (Run). A mean over the client's records alone leaves such requests
  out, which flatters a system that starves new streams.

## Open after campaign 30

- Why vLLM + LMCache, which delivers 0.995 of the history, is 25 s behind the four rules (the GPU unit is one
  candidate, Run).
  A lead from its vLLM stats (`../compare_c30_baselines/`, 2026-11-30, not checked further): over minutes 35 to 110 it
  runs 9.7 requests with 74 waiting and 45 % of the GPU pool in use, against 21 to 23 running and 95 to 97 % in use
  in the other vLLM-based arms; vLLM counts a request waiting for the connector's KV as waiting.
- TokenCake's 235 stall notifications answered 404: explained 2026-12-01 as TokenCake's own lifecycle expiry (Run).
- The true TTFT of the 68 and 21 Continuum requests unanswered at the stop. Only their lower bounds are known: the
  client writes a request's record when it ends, and Continuum's scheduler log records admissions, not first tokens.
  A client that logs the first token when it arrives would settle it in a new run.
- TraceLab (campaign 31, prepared) is not run.
