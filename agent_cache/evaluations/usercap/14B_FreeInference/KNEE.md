# The knee of the 14B FreeInference SWE-bench cell

Qwen3-14B on one H200, the FreeInference SWE-bench trace at a 128K context, seed 0, caps 24, 48, 96 and 128. Written
2026-12-04 from the runs recorded in `README.md`, and checked the same day in two rounds of independent review
(numbers, method, claims, readability). Cap 96's rows, §3's test of it and §4's comparison of caps 96 and 128 were
added after cap 96 ended (17:44 UTC the same day) and have not had that review. Every number comes from
`evaluations/scripts/closed_loop.py` (§7) unless a source is named.

**Result:** the knee is about 26 sessions in service, derived from `unified`'s runs at caps 24 and 48 (seed 0 only).
The two caps put it between 24 and 28, but no cap between 24 and 48 was run, so 28 is not an upper bound. Cap 24 sits
just below the knee, cap 48 at about twice it, and caps 96 and 128 at about four and five times it. At cap 96
`unified` stayed on the ceiling's line for its first half hour (mean TTFT 24.5 s against the 24.3 to 25.0 s
predicted). After that its throughput fell to about half, as at cap 128, as SSD reads began to be refused host room
(§3).

**Terms.** The five methods are `unified` (ours), `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache` and
`tokencake` (`README.md`, Setting). A run offers K = 3N sessions and admits at most N at once (the cap). An admitted
session holds a slot until its last reply, whether it is waiting for a reply or thinking between requests, and a freed
slot goes at once to the next waiting session. *Sessions in service* are the slot holders, N while all slots are in
use. A *point* is one cap and seed. A session's *later requests* are those after its first (the figures call them
returning requests).

## 1. What the knee is

The knee is the number of sessions in service (the cap, N) at which the server's throughput reaches its ceiling. The
name comes from the shape of mean TTFT plotted against the cap: nearly flat up to that point, then bending up into a
steadily rising line.

Each session in service repeats one cycle. It waits for the first token (TTFT), receives the rest of the reply
(decode), thinks while the agent runs its tools (the trace's recorded gap), then sends its next request. With N
sessions in service and X requests answered a second, Little's law gives

    N = X * (TTFT + decode + think)

with each term a mean over requests, and think 0 for a session's first request.

- **Below the knee,** X = N / cycle grows with N and TTFT stays small. The cycle still lengthens with N, because
  decode slows as the batch grows: `unified` decoded 10.6 ms a token with about three sessions left in service and
  35.7 ms with all 24 slots in use (medians at cap 24).
- **Past the knee,** while the ceiling X_max holds, the cycle stretches through TTFT instead:
  TTFT = N / X_max - (decode + think). Each added session adds 1 / X_max seconds to the mean TTFT, as long as decode
  and think change little. How that wait is shared among requests is the scheduler's choice. `continuum_lmcache` puts
  a large share of it on new sessions' first requests, about 2% of its requests: they carry 31% of its TTFT at cap 48,
  67% at cap 96 and 78% at cap 128 (client records).
- **The knee** is where the ceiling X_max meets the throughput line X = N / cycle_24 through cap 24's point:
  N* = X_max * cycle_24, with cycle_24 the cycle at cap 24, the largest cap run below the knee.

This has the form of the saturation point of asymptotic bound analysis for closed systems (Lazowska et al.,
*Quantitative System Performance*, 1984, chapter 5: N* = (D + Z) / D_max). There D + Z is a request's cycle with no
contention, and 1 / D_max the bottleneck's throughput. On a batching server the no-contention cycle is much shorter
than the cycle near the knee. Here it is about 4.2 s (estimate): the TTFT (0.10 s) and decode speed (10.6 ms a token)
of cap 24's drain, with its full-slot window's 181 output tokens and 2.20 s think. That would put N* near 12, yet cap
24 was still sub-second. Batching absorbs load by slowing decode, so the curve bends later, and the cycle measured
just below the knee locates the bend.

The evaluation plan also uses an empirical rule, made for open-arrival runs (`EVAL_PLAN.md` §3.4): the sessions in
service in the first 5-minute bin, by send time, whose mean TTFT passes 1 s. On a cap sweep it reads: the smallest cap
whose 5-minute mean TTFT passes 1 s.

## 2. The measured cycle, by method and cap

**The window** is the stretch in which all slots were in use. All slots were first in use at about 50, 69, 140 to 142
and 200 to 207 s at caps 24, 48, 96 and 128. The window starts 4 minutes after the first once-a-minute client record
that shows them all in use: at 300, 360, 420 and 480 s. The 4 minutes skip a run's start, whose requests have shorter
prompts and run faster: in cap 24's first 5 minutes, `unified`'s prompts averaged 16.1K tokens against 26.2K in its
window, and it answered 4.08 requests a second. The window ends at the last record with all slots in use, and at the
latest 10 minutes before the 3 h wall cap, since a request sent later may be cut before its reply. At cap 96
`unified` and `continuum_lmcache` started their last sessions at minutes 103 and 109, so their windows end at 6,360
and 6,480 s; the other three methods ran to the wall cap.

**The columns,** per method and cap:
- the requests answered among those sent in the window, and X, their count over the window's length;
- the mean TTFT, decode (latency, send to last token, minus TTFT) and think, over those requests;
- the cycle, the sum of those three;
- Little's law's TTFT, N / X - (decode + think), with N the cap;
- the median decode time per output token after the first.

The script also prints the work a request brought: the mean prompt, its uncached part (prompt minus cached tokens,
what the server prefilled) and the request's position in its session, k (0 for the first); §4 uses them.

Little's law matches the measured TTFT within 2.7 s in all 20 runs. The largest gaps are `continuum_lmcache`'s at caps
96 and 48 (2.65 and 1.53 s); all the others are within 1.5 s. At cap 24, where it is the difference of two numbers of
9 to 11 s, it matches within 0.17 s.

| Method | Cap | Window (s from client start) | Requests | X (req/s) | Mean TTFT (s) | Mean decode (s) | Mean think (s) | Cycle (s) | N/X - (decode + think) (s) | Decode per token, p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| unified | 24 | 300-1080 | 2,021 | 2.591 | 0.38 | 6.51 | 2.20 | 9.09 | 0.55 | 35.7 |
| unified | 48 | 360-1860 | 4,270 | 2.847 | 7.49 | 6.75 | 2.64 | 16.88 | 7.47 | 36.7 |
| unified | 96 | 420-6360 | 10,496 | 1.767 | 41.16 | 10.94 | 2.52 | 54.62 | 40.87 | 39.4 |
| unified | 128 | 480-10200 | 12,413 | 1.277 | 83.09 | 15.16 | 2.61 | 100.86 | 82.46 | 48.9 |
| sglang_hicache | 24 | 300-1080 | 1,954 | 2.505 | 0.36 | 6.88 | 2.19 | 9.43 | 0.51 | 37.1 |
| sglang_hicache | 48 | 360-5160 | 4,255 | 0.886 | 29.86 | 21.43 | 3.26 | 54.55 | 29.46 | 103.1 |
| sglang_hicache | 96 | 420-10200 | 6,633 | 0.678 | 106.39 | 32.90 | 3.01 | 142.30 | 105.63 | 171.1 |
| sglang_hicache | 128 | 480-10200 | 7,022 | 0.722 | 142.00 | 33.63 | 2.95 | 178.59 | 140.59 | 174.7 |
| vllm_lmcache | 24 | 300-1140 | 2,060 | 2.452 | 0.68 | 6.75 | 2.30 | 9.73 | 0.74 | 36.9 |
| vllm_lmcache | 48 | 360-3300 | 4,340 | 1.476 | 25.05 | 4.52 | 3.03 | 32.60 | 24.97 | 23.6 |
| vllm_lmcache | 96 | 420-10200 | 8,617 | 0.881 | 100.60 | 5.82 | 3.07 | 109.49 | 100.06 | 30.5 |
| vllm_lmcache | 128 | 480-10200 | 8,848 | 0.910 | 132.21 | 6.41 | 2.91 | 141.54 | 131.29 | 33.3 |
| continuum_lmcache | 24 | 300-1260 | 2,053 | 2.138 | 0.88 | 8.13 | 2.35 | 11.36 | 0.75 | 40.7 |
| continuum_lmcache | 48 | 360-3000 | 4,248 | 1.609 | 13.62 | 11.51 | 3.17 | 28.30 | 15.15 | 53.0 |
| continuum_lmcache | 96 | 420-6480 | 9,634 | 1.590 | 42.11 | 12.54 | 3.09 | 57.74 | 44.76 | 55.7 |
| continuum_lmcache | 128 | 480-8760 | 13,281 | 1.604 | 63.90 | 12.92 | 2.99 | 79.81 | 63.89 | 54.7 |
| tokencake | 24 | 300-1260 | 2,013 | 2.097 | 0.69 | 8.31 | 2.35 | 11.35 | 0.78 | 42.2 |
| tokencake | 48 | 360-4620 | 4,640 | 1.089 | 21.51 | 19.18 | 3.27 | 43.95 | 21.62 | 96.5 |
| tokencake | 96 | 420-10200 | 8,437 | 0.863 | 81.78 | 26.82 | 2.91 | 111.51 | 81.55 | 135.4 |
| tokencake | 128 | 480-10200 | 8,526 | 0.877 | 115.01 | 28.84 | 2.79 | 146.64 | 114.30 | 145.0 |

These means cover only the window, so they differ from the whole-run means in each point's `cell_summary.csv`. For
example, `unified` at cap 48 has 7.49 s here and 5.48 s over the run, whose end drains with fewer sessions in service.

Four of the five cap-128 rows mix two regimes. In minutes 8 to 30, `unified`, `sglang_hicache`, `vllm_lmcache` and
`tokencake` ran 2.69, 1.19, 1.48 and 1.44 requests/s; in minutes 30 to 170 they ran 1.06, 0.65, 0.82 and 0.79.
`continuum_lmcache` held (1.54, then 1.57). `unified`'s mean TTFT went from 37.7 to 101.2 s. The plateau in
`README.md` Next (1.03 requests/s at 102.4 s) runs to minute 180, whose last 10 minutes lose requests the wall cap
cut.

The cap-96 rows mix the same two regimes. In minutes 7 to 30 the same four methods ran 2.81, 1.15, 1.45 and 1.45
requests/s; from minute 30 to the window's end they ran 1.45, 0.60, 0.79 and 0.77. `continuum_lmcache` held again
(1.55, then 1.60). For the three baselines the prompts also grew between the two parts, from 16.2K-17.9K to
22.1K-24.8K tokens a request; for `unified`, from 21.2K to 24.9K.

## 3. The derivation

`unified` is the one method whose throughput rose from cap 24 to cap 48 (2.591 to 2.847 requests/s) rather than
falling, so its cap-48 throughput is taken as the ceiling near the knee. No cap between 24 and 48 was run, so 2.847 is
the higher of two points. The ceiling did not hold further out: at caps 96 and 128 the throughput fell to 1.45 and
1.06 requests/s from minute 30 (§2). At cap 128 host memory was full by then, and 83% of SSD read dispatches were
refused host room (the 2026-12-03 analysis; 80% over the whole run, `README.md` Next); at cap 96, 59 to 73% in each
10-minute bin (below).

1. **Cycle just below the knee:** 9.09 s at cap 24 (TTFT 0.38 + decode 6.51 + think 2.20, measured). Each session in
   service sends a request about every 9 s.
2. **Ceiling:** 2.847 requests/s, `unified` at cap 48 (measured), the highest of the 20 windows. At that cap, 94 to
   99% of every method's mean TTFT was queuing (`README.md`, queuing delay). The rate moves with the prompt mix: its
   5-minute bins at cap 48 ran 2.35 to 3.48 requests/s, all saturated (mean TTFT 4.6 to 10.5 s). At cap 24 it served
   2.591, 91% of 2.847.
3. **Knee:** 2.847 * 9.09 = 25.9 sessions (derived). With cap 48's decode and think (6.75 and 2.64 s), the cycle is
   9.77 s and the knee 27.8. Cap 24, at 91% of the ceiling and sub-second, is below it. Hence about 26, between 24 and
   28; that range reflects only the choice of decode and think, and a higher ceiling at an untested cap, such as 32,
   would put the knee above 28.
4. **Consistency, not a test of the knee's position:** with the ceiling, mean TTFT at cap 48 is
   48 / 2.847 - (decode + think). That gives 8.15 s with cap 24's decode and think (8.71 s), and 7.47 s with cap
   48's own (9.39 s), against 7.49 s measured. So past the knee the added sessions went into TTFT, while decode and
   think changed little. Written as TTFT_24 + (48 - N*) / X_max with N* = X_max * cycle_24, N* cancels, so this does
   not locate the knee; a cap between 24 and 48, such as 32, would.

**Cap 96** tested whether the ceiling holds further out, though not where the knee is (for the reason in step 4). If it
held, and decode and think stayed near caps 24 and 48 (8.71 to 9.39 s), `unified`'s mean TTFT would be 96 / 2.847 -
(8.71 to 9.39) = 24.3 to 25.0 s. At cap 128 the same line gives 36.2 s. There, minutes 8 to 30 came close (37.7 s at
2.69 requests/s, §2), but the window as a whole measured 83.1 s, because the ceiling fell from minute 30. Cap 96 ran
on 2026-12-04, and its outcome was the same as at cap 128:
- **Minutes 7 to 30, on the line.** `unified` answered 2.81 requests/s at a mean TTFT of 24.53 s, with decode 8.06 s
  and think 2.04 s. The throughput was not level, though. In 5-minute bins (minutes 6 to 31) it fell through 4.01,
  3.39, 2.61, 2.09 and 2.06 requests/s. So the half hour matches the line's level on average but shows no steady
  ceiling.
- **Minutes 30 to 106, half the throughput.** It answered 1.45 requests/s at 50.89 s. Over the whole window the run
  averaged 1.77 requests/s and 41.16 s. At cap 128, minutes 30 to 170 ran at 1.06.
- **The change came with SSD reads refused host room, as at cap 128.** The server log counts each SSD read dispatch
  (`HICACHE_EVT srs_dispatch`, refused when `launched=0`). In 10-minute bins from the client's start:
  - 0 of 476 dispatches were refused in minutes 0 to 10;
  - 40 of 507 in minutes 10 to 20;
  - 773 of 1,424 (54%) in minutes 20 to 30;
  - 59 to 73% in every bin from then to minute 120.

  Over the run, 10,822 of 17,726 dispatches were refused (61%), against none of 1,157 at cap 48 and 37,017 of
  46,393 (80%) at cap 128.
- **Recompute grew while prompts stayed flat.** From minute 11 to minute 31 the mean prompt held at 21.7K to 22.2K
  tokens a request. Over the same 5-minute bins, the uncached tokens a request rose from 514 to 3,041 and the
  throughput fell from 3.39 to 2.06 requests/s. So recompute, not longer prompts, tracks the fall. The evidence is
  this coincidence: no run without the refusals tests it.

**The other four methods.** Their throughput fell from cap 24 to cap 48, so their ceilings, and an N* by this formula,
are not measured. By the plan's 1 s rule the knee lies between caps 24 and 48 for three of them. At cap 24 their
5-minute means stayed under 1 s: at most 0.41, 0.94 and 0.79 s for `sglang_hicache`, `vllm_lmcache` and `tokencake`
(`figures/n24_s0_ttft_over_time.csv`; window means 0.36 to 0.69 s). At cap 48 the four methods' window means were
13.6 to 29.9 s.

`continuum_lmcache`'s 5-minute mean already passed 1 s at cap 24, so by that rule its knee is at cap 24 or below. It
reached 1.06 s in minutes 10 to 15, with all slots in use, and 1.22 s in minutes 20 to 25, as slots began to free
from minute 21. Those bins' p99s were 18.5 and 23.6 s. The slow requests were mostly later requests of the newest
sessions: first requests were 17 of 726 and 3 of 480 of the bins' requests, and carried 10% and 1% of their TTFT
(client records).

## 4. Past the knee: level or falling throughput

From §2's windows:

| Method | Cap 24: X, mean TTFT, decode per token | Cap 48: X, mean TTFT, decode per token |
|---|---|---|
| unified | 2.59 req/s, 0.38 s, 35.7 ms | 2.85 req/s, 7.49 s, 36.7 ms |
| sglang_hicache | 2.51 req/s, 0.36 s, 37.1 ms | 0.89 req/s, 29.86 s, 103.1 ms |
| vllm_lmcache | 2.45 req/s, 0.68 s, 36.9 ms | 1.48 req/s, 25.05 s, 23.6 ms |
| continuum_lmcache | 2.14 req/s, 0.88 s, 40.7 ms | 1.61 req/s, 13.62 s, 53.0 ms |
| tokencake | 2.10 req/s, 0.69 s, 42.2 ms | 1.09 req/s, 21.51 s, 96.5 ms |

- **`unified` levels off from cap 24 to cap 48.** Twice the sessions raised its throughput by 10%, and its decode
  speed held (35.7 to 36.7 ms a token), so almost all the added load became waiting.
- **`sglang_hicache` and `tokencake` fall about as much as their extra recompute predicts.**
  - *The extra prefill.* At cap 48 they prefilled 9,394 and 7,184 uncached tokens per later request, against
    `unified`'s 584. Those are `figures/n48_s0_compare.csv`'s `ret_uncached_mean`, over the 7,813 later requests all
    five answered. Their decode slowed from 37 to 103 and from 42 to 97 ms a token as that prefill took GPU time.
  - *The cost of a token.* A prefilled token costs about 77 to 110 us on `unified`'s engine at cap 128, minutes 30
    to 180. Its online prefill model gives 95.8 us a token (its median there; `README.md` Next), plus an attention
    term of about 6 to 13 us at these prompt lengths. The GPU time outside decode, over the tokens prefilled, gives
    77 us if the GPU never idles. Both come from the 2026-12-03 analysis of `unified/n128_s0/server.log`, whose
    scripts are not in the repository, so §7 cannot reproduce them.
  - *The prediction.* The extra is (9,394 - 584) and (7,184 - 584) tokens at that cost, 0.68 to 0.97 s and 0.51 to
    0.73 s a request. That comes on top of the 0.351 s (1 / 2.847) a request costs `unified` at its ceiling, so
    X = 1 / (0.351 + extra) predicts 0.76 to 0.97 and 0.93 to 1.16 requests/s. They measured 0.886 and 1.089.
  - *Assumptions (estimate):* the GPU is fully busy at cap 48, `unified`'s per-token cost holds for both engines
    (`tokencake` runs on vLLM), and their other GPU work per request equals `unified`'s.
- **`vllm_lmcache` and `continuum_lmcache` fall for a reason not yet measured.** They dropped to 1.48 and 1.61
  requests/s, though they kept about 97% of prompt tokens cached (638 and 615 uncached tokens per later request), so
  recompute does not explain it. `vllm_lmcache`'s decode got faster (36.9 to 23.6 ms a token) while its mean TTFT rose
  to 25 s. At cap 128, reading cached KV back from the SSD set `vllm_lmcache`'s pace (`README.md`, cap-128 notes);
  whether that holds at cap 48 is open.

**Caps 96 and 128: fewer requests, not less work.** Three methods answered fewer requests a second at cap 96 than at
cap 128: `sglang_hicache`, `vllm_lmcache` and `tokencake`. The reason is that their cap-96 requests came later in
their sessions, and a SWE-bench session's prompt grows as it goes on. With 96 sessions sharing the server instead of
128, each session advanced 25 to 31% faster (X / N, derived), so in the same window the sessions reached later
requests. Over each run's window (§2):

| Method | Cap | X (req/s) | Mean k | Mean prompt (tokens) | Uncached a request | Prompt tokens a second (X * prompt) |
|---|---|---|---|---|---|---|
| sglang_hicache | 96 | 0.678 | 33.3 | 21,704 | 18,852 | 14,715 |
| sglang_hicache | 128 | 0.722 | 30.0 | 20,227 | 18,310 | 14,604 |
| vllm_lmcache | 96 | 0.881 | 36.8 | 23,227 | 682 | 20,463 |
| vllm_lmcache | 128 | 0.910 | 33.1 | 21,505 | 694 | 19,570 |
| tokencake | 96 | 0.863 | 31.9 | 20,692 | 13,185 | 17,857 |
| tokencake | 128 | 0.877 | 28.8 | 19,299 | 13,616 | 16,925 |

At cap 96 their prompts were 7 to 8% longer, and they processed 0.8 to 5.5% more prompt tokens a second (derived).
So the longer requests account for the drop in requests a second.

Counted in prefilled tokens instead, the two methods that recompute most, `sglang_hicache` and `tokencake`, prefilled
3.3 and 4.7% fewer a second at cap 96. A longer prompt makes each prefilled token attend over more context; this table
does not measure that cost.

The other two methods:
- `continuum_lmcache` held 1.59 to 1.60 requests/s at both caps, with about the same prompts (25.4K and 25.1K tokens).
- `unified` went the other way: 1.77 requests/s at cap 96 against 1.28 at cap 128. Its prompts were about the same
  (23.5K and 23.2K), but it recomputed about half as many tokens a request (3,200 against 6,222), and fewer of its SSD
  reads were refused host room (61% against 80%, §3).

This is one seed: the cap-96 and cap-128 differences are 1.6 to 6.1% for the three baselines.

## 5. Why the 30B's knee on the mix is near 70

Campaign 40 ran the unified design (its engine of 2026-11-26) on Qwen3-30B-A3B with FreeInference's 16-week trace, the
mix the earlier campaigns used. Sessions arrived at 0.1 a second for 2 h, at most 128 in service, with a 64K context
and a 160 GB host tier. Unlike a cap sweep, its sessions in service grew through the run; all 128 slots were first in
use at about minute 87 (`README.md` Next). The plan's knee for it is the 5-minute bin of minutes 25 to 30, the first
whose mean TTFT passed 1 s: 1.38 s, with 68.8 sessions in service (`EVAL_PLAN.md` §3.4).

- **Just below its knee** (minutes 20 to 25, mean TTFT 0.16 s), it had 63.0 sessions in service at 2.69 requests/s,
  and a cycle took 23.2 s (TTFT 0.16 + decode 6.08 + think 16.97). In the knee bin a cycle took 30.0 s, at 2.45
  requests/s.
- **Its throughput fell as sessions aged.** It served 2.69 to 2.90 requests/s without queuing in minutes 15 to 25,
  but 2.38 to 2.62 once saturated (minutes 30 to 120, 2.49 over all of them). So this filling run has no single
  ceiling, and §1's formula only brackets its knee.

**The comparison.** Near each knee the two setups ran at similar throughputs: 2.45 to 2.90 requests/s against 2.85 for
the 14B. Their cycles differed 2.5 to 3.3 times: 23.2 to 30.0 s against 9.09 s. Near its knee a session of the mix
thought 17 to 20 s between requests, and 21.9 s once the run was full; requests after long gaps are under-represented
while a run fills (`README.md` Next's 22.7 s counts later requests only). A SWE-bench session thought 2.2 s. Since
N = X * cycle, at a similar throughput the knee scales with the cycle: 26 sessions times 2.5 to 3.3 is 65 to 86,
around the plan's 69.

Between these two setups the knee thus differs mostly through the trace, though they also differ in model, engine
snapshot, context limit and arrival process. The plan's working-set rule (`EVAL_PLAN.md` §3.3) put the 14B's knee at
about 40 sessions on the mix; it counts host memory, not the cycle. The 24/48/96/128 grid was chosen around the 30B's
knee on the mix (`EVAL_PLAN.md` D9 and §3.4). On SWE-bench it puts caps 96 and 128 at about four and five times the
knee.

## 6. What it means for the cap grid

- **Below the knee,** mean TTFT over the run stays under a second for every method, as at cap 24: 0.26 to 0.57 s
  (each point's `cell_summary.csv`), 40 to 67% of it queuing (`README.md`, queuing delay). While all slots were in use
  it was 0.36 to 0.88 s (§2). The methods already differ there by fractions of a second, with `unified` and
  `sglang_hicache` lowest. `continuum_lmcache`'s 5-minute means passed 1 s twice at cap 24 (§3), so for it cap 24 may
  already be at the knee.
- **Just past it,** the methods separate by how well they hold their throughput, as at cap 48 (§4).
- **From cap 48 on,** queuing is 94 to 99.8% of every mean TTFT: 93.9 to 98.9% at cap 48, 97.8 to 99.8% at cap 96 and
  98.6 to 99.8% at cap 128 (`README.md`, queuing delay). So far past the knee, at caps 96 and 128, TTFT mostly
  measures how long the queue has grown.
- **On the headline figure,** N is plotted over each panel's knee (`EVAL_PLAN.md`, F1). With a knee of 26, caps 24,
  48, 96 and 128 sit at 0.92, 1.85, 3.7 and 4.9. For a knee of 24 to 28 they sit at 0.86 to 1.0, 1.7 to 2.0, 3.4 to
  4.0 and 4.6 to 5.3.

## 7. Reproduce

Each command runs on the host, CPU only. Keep `nice` and `ionice` while a GPU run is going.

```bash
# host: §2's table; writes closed_loop_s0.csv in this folder
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py \
  evaluations/headline/14B_FreeInference --seed 0 --settle 240 --csv
```

-> prints the 20 rows of §2, then the work columns §4 uses (`prompt`, `uncach`, `k`).

```bash
# host: unified at cap 24, its start, full slots and drain (§1, §2)
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py \
  --client evaluations/headline/14B_FreeInference/unified/n24_s0/programs_193252_unified/client.jsonl \
  --window 0-300 --window 300-1080 --window 2100-3200
```

-> prints X 4.077 in the first window, and 35.7 against 10.6 ms a token in the last two. In client mode N is the
window's mean live sessions. In the drain the think mean (21.6 s) reflects which sessions remain, so §1 uses only its
TTFT and decode speed.

```bash
# host: unified at cap 48 in 5-minute bins (§3)
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py \
  --client evaluations/headline/14B_FreeInference/unified/n48_s0/programs_220026_unified/client.jsonl \
  --window 360-660 --window 660-960 --window 960-1260 --window 1260-1560 --window 1560-1860
```

-> prints X 2.933, 2.350, 2.410, 3.060 and 3.480.

```bash
# host: each method's two regimes at cap 128 (§2, §3)
cd /home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference && for d in \
  unified/n128_s0/programs_052113_unified sglang_hicache/n128_s0/programs_082423_sglang_hicache \
  vllm_lmcache/n128_s0/programs_021731_vllm_lmcache continuum_lmcache/n128_s0/programs_112710_continuum_lmcache \
  tokencake/n128_s0/programs_231436_tokencake; do
  echo "$d"; nice -n 19 ionice -c3 python3 -B ../../scripts/closed_loop.py --client $d/client.jsonl \
    --window 480-1800 --window 1800-10200
done
```

-> prints, per method, X in minutes 8 to 30 and 30 to 170: 2.686 and 1.056 (`unified`, mean TTFT 37.74 and 101.21 s),
1.187 and 0.649, 1.477 and 0.821, 1.542 and 1.569, 1.436 and 0.789.

```bash
# host: each method's two regimes at cap 96 (§2); unified and continuum_lmcache's windows end at 6,360 and 6,480 s
cd /home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference && for d in \
  unified/n96_s0/programs_145407_unified:6360 sglang_hicache/n96_s0/programs_025731_sglang_hicache:10200 \
  vllm_lmcache/n96_s0/programs_090349_vllm_lmcache:10200 continuum_lmcache/n96_s0/programs_120643_continuum_lmcache:6480 \
  tokencake/n96_s0/programs_060113_tokencake:10200; do
  echo "${d%%:*}"; nice -n 19 ionice -c3 python3 -B ../../scripts/closed_loop.py --client ${d%%:*}/client.jsonl \
    --window 420-1800 --window 1800-${d##*:}
done
```

-> prints, per method, X in minutes 7 to 30 and from 30 on: 2.809 and 1.452 (`unified`, mean TTFT 24.53 and 50.89 s,
prompts 21,205 and 24,919 tokens), 1.149 and 0.601, 1.450 and 0.788, 1.546 and 1.603, 1.453 and 0.766.

```bash
# host: unified at cap 96 in 5-minute bins (§3)
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py \
  --client evaluations/headline/14B_FreeInference/unified/n96_s0/programs_145407_unified/client.jsonl \
  --window 360-660 --window 660-960 --window 960-1260 --window 1260-1560 --window 1560-1860
```

-> prints X 4.010, 3.387, 2.610, 2.093 and 2.057; prompts 18,591, 21,705, 22,159, 22,244 and 21,682 tokens; uncached
562, 514, 1,585, 2,746 and 3,041 tokens a request.

```bash
# host: unified at cap 96, SSD read dispatches and those refused host room in 10-minute bins from the client's start (§3)
cd /home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/unified/n96_s0 && python3 - <<'EOF'
import collections, datetime as dt, json
t0 = json.loads(open("programs_145407_unified/client.jsonl").readline())["t_start"]
n, r = collections.Counter(), collections.Counter()
for line in open("server.log", errors="replace"):
    if "srs_dispatch" in line:
        b = int((dt.datetime.fromisoformat(line[1:24]).replace(tzinfo=dt.timezone.utc).timestamp() - t0) // 600)
        n[b] += 1; r[b] += "launched=0" in line
for b in sorted(n):
    print(f"minutes {10 * b:3d}-{10 * b + 10:3d}: {n[b]:5d} dispatched, {r[b]:5d} refused")
print(f"total: {sum(n.values())} dispatched, {sum(r.values())} refused")
EOF
```

-> prints 476 and 0 for minutes 0 to 10, 507 and 40, 1,424 and 773, then 59 to 73% refused in each bin to minute 120,
none after; `total: 17726 dispatched, 10822 refused`. The server log's times are UTC, as is the client's `t_start`.

```bash
# host: campaign 40's windows (§5)
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py \
  --client results/20261127_044257_three_tier_wc_oracle_v2_nu_owned_custom_L1nat_H160/programs_044457_unified_load/client.jsonl \
  --window 900-1200 --window 1200-1500 --window 1500-1800 --window 1800-3600 --window 3600-5100 --window 5100-7200 \
  --window 1800-7200
```

-> prints X 2.903, 2.693, 2.447, 2.616, 2.376, 2.453 and 2.486, and the cycles 23.21 s (minutes 20 to 25) and 29.96 s
(25 to 30). Campaign 40 was still filling until minute 87, so Little's law's TTFT is off in its earlier windows.

The slot-fill times of §2, the first-request shares of §1 and §3, and cap 24's 5-minute bins in §3 come from the same
client records (`play` and `req` records), not from this script.
