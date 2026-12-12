# TP support for the agent_cache design: the decision clock (2026-12-06)

Our arm, `three_tier_wc_oracle_v2_nu_owned` with `evaluations/systems/unified.env`, did not boot at TP > 1
(`evaluations/RTX_70B_HANDOFF.md` §4, gate B): the design decides from a clock and a read rate that each TP rank saw on
its own, and from I/O completions each rank sees on its own, while the ranks must run identical batches. This folder
holds the change that makes the ranks decide on the same inputs, and its verification: unit tests, and 70B runs at
TP 4 on GPUs 0 to 3 of the RTX PRO 6000 box with SGLang's rank consensus checker on. The official check of the frozen
engine copy is in `evaluations/` (see the end).

## The change (`python/`: 10 files changed and `mem_cache/decision_clock.py` new; tests: 6 changed and 1 new)

The KV cache is sharded by heads: every rank holds its own share of every page in each tier, the radix tree is
replicated, and stock HiCache agrees per-rank facts (queue drains, storage hits, completed reads) with MIN all-reduces
on the TP gloo group. The design's own inputs were the ones left out:

| Input | Before | Now |
| --- | --- | --- |
| Time (`perf_counter`, `monotonic`) read by the prefetcher, the read scheduler, pins, the eviction strategies, touch retention, and the time stats the estimators learn from | each rank's own clock | `DecisionClock` (`mem_cache/decision_clock.py`): at TP > 1 a MAX all-reduce of [perf, mono, read rate] at two points of each pass, the start of `ingest_requests()` and after a batch result's `copy_done`; reads between ticks return the agreed values |
| Storage read rate (ms a page, the read thread's EWMA) | each rank's own | the slowest rank's, agreed at each tick: a read is in only when every rank has its share |
| Whether a held prefill's load-back copy landed (`PrefillLoadHold`) | each rank's own CUDA event | `is_load_back_landed`: MIN all-reduce of the event, then `loading_check()` on every rank together |

- `DecisionClock` with no group (TP = 1, or no design part reads the clock) reads the live clocks and the local rate,
  and `tick()` returns at once, so TP = 1 runs the same code at the same points as before.
- `UnifiedRadixCache.make_decision_clock()` builds the agreed clock only at TP > 1 with a clock-reading part on (the
  prefetcher, the deadline read order, touch retention, or `next_use`/`return_chance` eviction, which then rank by
  it through `use_clock`); the Scheduler and its batch result processor share that instance.
- Guards: the prefetcher (`next_turn_prefetch.py`), the load hold (`prefill_load_hold.py`) and the deadline read
  order (`arg_groups/hicache_hook.py`) now refuse PP > 1 and DP attention only, where no clock is agreed; they refused
  any TP > 1 before. The admission pass-over keeps its single-rank guard: our arm does not turn it on.
- Two records for the rank consensus checker (`SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1`), written only when it is on:
  `ntp_tick` (the prefetcher's time, plans, estimators and prices after each tick) and `srs_dispatch` (the read
  scheduler's time, write hold, pins and dispatched reads). The stock records (`match_prefix`, `insert`, evictions,
  `prefetch_from_storage`, `check_prefetch_progress`, ...) stay as they are.

What stays per rank, by design: the storage write thread's grouping of queued writes (`h2s_io`, `h2s_group`; the
scheduler sees only the acks, drained in an agreed count), the census's view of that thread's queue (`wq`), the I/O
durations in the event log, the NIXL touch's file mtimes, and the logging timers. None of them is read by a decision.

Known limit: a storage backend attached at run time that grants touch retention, on a cache whose other parts read no
clock, keeps the local clock: its touch stamps can then differ across ranks, which moves only file mtimes.

Expert parallelism needs nothing more. Llama-3.3-70B is dense. In SGLang, EP spreads an MoE layer's experts over the
ranks of the TP group, while attention, and so the KV cache this design manages, stays sharded by heads over the same
ranks. The cache therefore sees the TP ranks above. DP attention, which MoE deployments often pair with EP, is
refused by the guards. EP with TP is not run here.

## Unit tests (`unit/`)

`unit/run_unit_tests.sh <tag> [root]` runs, in the container, every unit test file that names a module the change
touches, one pytest a file; `unit/compare.py <a> <b>` compares two sweeps per file.

| Sweep | Engine and tests | Result |
| --- | --- | --- |
| `head` | `git archive HEAD` (before the change) | 44 files: 2,197 passed, 11 failed, 1 error |
| `final` | the working tree, before the read-order guard change | 45 files: 2,200 passed, the same 11 failed and 1 error; `compare_head_final.txt`: 0 files where `final` fails a test `head` passes |
| `head2`, `final2` | the same two after the guard change, with `hicache_hook` added to the file pattern (adds `test_server_args.py`) | `head2` 45 files: 2,477 passed, 11 failed, 1 error; `final2` 46 files: 2,480 passed, the same 11 and 1; `compare_head2_final2.txt`: 0 files where `final2` fails a test `head2` passes (`test_server_args.py` 280 passed in both) |

The 11 failures and the error are the same at HEAD: `test_hicache_pp_sync_drain` (1), `test_pp_prefetch_ticket` (2),
`test_unified_radix_lock_ref` (1), `test_unified_cache_linker` (7, Rust), `test_rust_tree_core_integration` (error)
and `test_rust_unified_radix_cache_unittest` (the Rust extension is not built in this container).

New and changed cases, each checked against mutants of the code it guards (`unit/mutate.py`, `unit/mutate_guard.py`):
- `test_decision_clock.py` (new, 2 gloo ranks with skewed clocks): one rank reads live time and its own rate; the
  ranks agree on each reading (the latest time, the slowest rate) and hold it through the pass; a held batch runs once
  every rank's copy landed, on the same pass on both ranks. Mutants caught: the old per-rank landing check, live reads
  under TP, MIN in place of MAX, and a clock frozen at one rank.
- `test_oracle_v2_flags.py::test_deadline_order_prerequisites`: PP 2 and DP attention are refused, TP 1 and TP 4
  resolve. Mutants caught: TP > 1 refused again (`tp_refused`), DP attention admitted (`dp_admitted`).
- Existing fixtures that build the Scheduler or the cache by hand now carry a `DecisionClock`.

## GPU runs (`runs/`)

`run_tp4.sh <name> <model> <engine> [negative]` boots our arm with campaign 46's `unified_load` flags (the pool
replaced by `L1`), `--tp-size 4 --attention-backend flashinfer` after them as the 70B profile does, `unified.env`, and
the rank consensus checker on; replays the SWE-bench trace with hints for `DURATION` seconds; then writes
`verdict.txt` (`verdict.sh`) and compares every event kind of every rank with rank 0's (`compare_ranks.py`).
The comparison stops at the stop's SIGTERM. On SIGTERM the stock shutdown drains each rank's storage queues on its own
(`storage_attachment.py`, `drain_storage_control_queues_local`, "without cross-rank synchronization"), and a write
thread may already have failed on the released host pool: in the cap 24 run below, rank 1 logged 4 write acks fewer,
all after the stop. `compare_ranks.txt` of r2 and r3 were regenerated with this cut; each `verdict.txt` keeps the
comparison of every line that ran with the run (r2: 36 kinds identical, 0 beyond timing).

| Run | What | Result |
| --- | --- | --- |
| `r1_70b_tp4_pos` | live tree, before the read-order guard change | refused at argument resolution: `--hicache-storage-read-order deadline is validated for TP = PP = 1 only` |
| `dry_tp4` | `dry_run/` shim: resolve the same launch's arguments and exit | `dry run: arguments resolved` |
| `r2_70b_tp4_pos` | live tree; L1 100,000 tokens, host 12 GB a rank, 0.2 sessions/s, cap 24, 1,500 s; tick probe on | **no divergence**: the checker on, 0 `Found rank divergence`, server alive, 0 tracebacks, client 1,022 requests and 0 errors. Of the 44 event kinds before the stop, 35 are identical on every rank and 9 differ only in measured durations or in a per-rank I/O thread's own state (`compare_ranks.txt`); 0 beyond. The 45th, `ntp_expire`, comes only after the stop |
| `r3_70b_tp4_neg` | as r2, with `negative_control/`: every rank on its own clock again, the two new records dropped | **divergence, caught**: within about 2.5 min of traffic the stock `match_prefix` record differed (`full_kv_hit_length` 13,056 on ranks 0 and 1, 2,240 on ranks 2 and 3, for `c5-t17`), the checker ended the server; 25 rank-and-kind pairs differ beyond timing |

What r2 exercised on rank 0 (`verdict.txt`): 990 next-turn plans, 2,687 refetches, 96 staged reads, 2,908 parked and
2,904 dispatched storage reads, 894 pins, 277 load holds, 740 load-backs, 1,187 device and 915 host evictions, 3,600
storage prefetches. Their records, prices and next-use registrations included, are identical on the four ranks line
for line, time-valued fields too, as those are computed from the agreed clock. The one exception is a measurement: a
device eviction logs how long it took (`evict_device tokens=5376 requested=4096 ms=0.8`), and only that `ms` differs.
Merged across kinds in log order, the scheduler's 37,761 decision records a rank are the same records in the same
order on every rank (`census_position.txt`; see "Longer runs at TP 4").

The kinds that differ in r2, and why that is by design (each checked in the code; `compare_ranks.py` names them):
- `d2h_done`, `h2d_done`, `evict_device`, `host_census`: only their measured durations, and the census's view of the
  write thread's queue.
- `h2s_io`, `h2s_group`: the storage write thread groups the writes queued when it wakes; the scheduler sees only the
  acks (`h2s_done`, identical), drained in a count the ranks agree on.
- `s2h_io`, `srs_rate`: the read thread's own progress and ms-a-page rate. Stock `prefetch_sync_thread_func` gives
  the scheduler the MIN of a read's completed tokens over the ranks; the decision clock agrees on the slowest rate.
- `l3_touch`: the touch thread logs per time window; its totals are equal on every rank (285,884 files, 0 gone).

r3 shows what the guards were for: rank-local time gave different prices (`ec_start price=1.18e-05` on rank 0,
`1e-05` on rank 3), a read refused host room on rank 0 but launched on ranks 2 and 3 (`srs_dispatch launched=0`
against `1`), different host evictions (1,088 tokens against 11,392), and then different trees, which the checker's
stock records caught. Without the checker the ranks would have gone on with different cached prefixes for the same
request: the handoff's "the run hangs or computes on mismatched caches".

## Longer runs at TP 4: the 70B calibration runs (`calib_rank_compare/`)

Three one-hour runs of our arm on `frozen/engine_tp_20261206` at TP 4, at caps of 12, 24 and 48 sessions, with
sessions offered at 0.125 a second so every slot stays in use. They are the handoff's §5.1 calibration with a 40 GB
host tier a rank, kept as test results in `results/rate_calib_70b_host160_1206/`: the sweep's host tier is still to be
chosen, so they are not the official calibration. The rank consensus checker was off. Every rank still logs its own
records, so `compare_ranks.py` compares them as for r2, and `census_position.py` checks every host census that
differs.

| Cap | Run | What rank 0 decided, among others | Event kinds | Beyond timing | Decision records, same order on every rank |
| --- | --- | --- | --- | --- | --- |
| 12 | 3,249 requests, 0 errors, `trace_fidelity.py` PASS | 3,177 next-turn plans, 9 storage reads dispatched (3 refused host room, on every rank alike), 2,250 device and 1,475 host evictions, 1,833 storage prefetches, 6,396 next-use registrations | 31: 24 identical, 7 timing, I/O-thread state or census timer only | 0 | 39,036 a rank: yes |
| 24 | 2,556 requests, 0 errors, `trace_fidelity.py` PASS | 2,500 next-turn plans, 1,858 refetches, 2,081 storage reads dispatched (1,175 refused host room, on every rank alike), 906 pins, 316 load holds, 652 load-backs, 2,213 device and 1,416 host evictions, 3,536 storage prefetches | 43: 35 identical, 8 timing or I/O-thread state only | 0 | 49,658: yes |
| 48 | 2,362 requests, 0 errors, `trace_fidelity.py` PASS | 2,311 next-turn plans, 6,479 refetches, 6,620 storage reads dispatched (5,036 refused host room, on every rank alike), 1,580 pins, 439 load holds, 1,031 load-backs, 2,469 device and 1,617 host evictions, 7,937 storage prefetches | 44: 36 identical, 8 timing or I/O-thread state only | 0 | 82,907: yes |

Each run's tracebacks come after the stop's SIGTERM, from the shutdown's write-thread error described under the
official check below: 0 at cap 12, 1 at cap 24, 4 at cap 48.

`census_position.py` (`n<cap>_census_position.txt`; r2's in `runs/r2_70b_tp4_pos/census_position.txt`) checks a
stronger form: every rank's scheduler logged the same decision records in the same order, merged across kinds with
measured fields masked. It leaves out the kinds logged by a rank's own I/O threads, including `s2h_query`, which the
prefetch thread logs once its lookup is TP-synced. Cap 12: 39,036 records a rank; cap 24: 49,658; cap 48: 82,907; r2:
37,761; each the same on every rank. The negative control r3 fails it: rank 2 first differs from rank 0 at their 31st
record, an `ec_price` whose `idle` (idle host room, weighted by the time between passes) is 140,621 tokens against
140,620, and the ranks end with 2,516 records on
ranks 0 and 1, 2,517 on ranks 2 and 3.

It also places each host census among those records. A census is taken when a per-rank timer fires
(`host_census.HostCensusLog` on `time.monotonic`), so a rank can sample another scheduler pass than rank 0:
- Cap 12: of 1,089 census pairs with rank 0, 1,078 have the same position and the same fields. 10 differ and sit at
  another position: logged 25 to 152 ms apart, with 1 to 6 decision records between the two samples, the same
  records on both ranks (evictions, next-use registrations, a turn's arrival or admission, plans, copies and writes
  submitted). The later sample shows their effect. In census 286, rank 0 sampled just before a device eviction and
  ranks 1 and 2 just after it: they count 128 tokens more as host-only and 128 fewer as mirrors. 1 differs at the same
  position, only in its refusal counters (`backup_refused` 35 against 36), whose window is the rank's own timer; it
  was logged 143 ms apart.
- Caps 24 and 48, and r2: every census pair has the same position and the same fields.

## The cost of the ticks

- Micro-benchmark (`unit/tick_latency.py`, gloo all-reduce of 3 float64 on this VM): 4 ranks p50 2.27 ms, p99 4.6 ms;
  8 ranks p50 6.3 ms (`unit/tick_latency.txt`).
- In r2 (`measure_ticks/` probe, `runs/r2_70b_tp4_pos/tick_probe_final.txt`): 42,998 ticks a rank in 1,510 s (28.5
  a second), p50 1.4 to 1.5 ms and p99 2.9 to 3.3 ms over each rank's last 20,000 ticks; 4.2 to 4.6 % of each
  scheduler's wall time.
- Whether that delays the GPU (`pyspy_breakdown.py`, `runs/r2_70b_tp4_pos/tp0_pyspy_breakdown.txt`: 30 s of rank 0's
  scheduler at 200 Hz in r2's busiest stretch): the thread waited for the GPU (`copy_done`) 67.2 % of the time, ticked
  6.7 %, launched batches 18.1 %. The ticks fit in the time it waits, so at 70B TP 4 they do not hold the GPU back.
  A model whose GPU steps are shorter than the scheduler's own work would feel them; that is not measured here.

## The frozen copy and the official check

- `frozen/engine_tp_20261206` (`freeze_engine.sh`, output in `freeze_engine_tp_20261206.txt`): HEAD's `python/` plus
  the change, 0 of its 11 files differing from the working tree, tree hash `9d8e40079d68cfc2`. A first attempt applied
  nothing (`git apply` inside the repository skips the paths) and was deleted before any use; the script now applies
  with `patch` and stops unless every file matches.
- Gate B (`evaluations/rtx70b/LOG.md` §4): `OURS_ENGINE=engine_tp_20261206 bash evaluations/scripts/check_model.sh
  llama3_3_70b ours` printed `ours: PASS (check and probe; run 20261206_015641_three_tier_wc_oracle_v2_nu_owned_custom_L1nat_H30)`:
  FlashInfer, TP 4, `max_total_num_tokens=99968`, nothing ignored, and a 20,000-token prompt restored from host memory
  and from the SSD with first-token logprobs equal to the warm run's (largest difference 0.0, tolerance 0.02).
- Its three tracebacks come after the stop's SIGTERM (the write thread finding the host pool released); the same
  happens on `engine_main1f68_20261201` at TP 1 (`evaluations/headline/14B_FreeInference/unified/n128_s0/server.log`).
