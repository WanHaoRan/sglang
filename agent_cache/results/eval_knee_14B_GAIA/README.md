# 14B_GAIA: test flights for the knee and the cap

The author asked on 2026-12-08 for the knee calculation, the rate decision and the caps of the four GAIA and
Terminal-Bench cells (`evaluations/EVAL_PLAN.md` §4.16), and allowed GPU test runs where needed (about 7:00 PM ET).
These are §4.16.3's knee pilot reduced to a few caps: one below the knee, the candidate cap, and here one just past
the knee.

## 1. The runs

**Status:** caps 16 and 32 launched 2026-12-09 00:04 UTC (7:04 PM ET) by
`/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_14b.sh`; at 01:20 UTC that chain was stopped before its Terminal-Bench
part (the knee estimates had moved) and `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_rest.sh` queued cap 12 here,
then the other three cells' test flights; the author stopped that queue at
01:20 UTC (below). Both chains are kept, byte for byte, as records in `evaluations/rate/launchers/`, whose
README says what each ran
**Goal:** `unified`'s window throughput and cycle below the knee (12), just past it (16) and at the candidate cap (32).
**Runs on:** the H200, one run at a time (`baselines/common/run_baselines.sh`, container `sglang_hicache`); GPU unit
`GPU-2eb1bb10-d60c-8de3-8829-efc16d740cba` (the box was preempted twice on 2026-12-08; every SWE-bench run was on
`GPU-dfe98332`)
**Touches:** this folder; `/mnt/ssd` (wiped before each run)
**Takes:** three runs of about 43 min

§4.16.3's setting: `unified` alone, Qwen3-14B (`evaluations/models/qwen3_14b.env`), the GAIA trace
(`data/eval/openhands_gaia.programs.jsonl.gz`, built on the box 2026-12-08, identical to the laptop's), arrivals at
1.5 sessions a second, K = 6N sessions, seed 0, 40 min wall cap (`DURATION=2400`), 128K limit. The points were written
by §4.16.3's first block with `CAPS="16 32"`; each `unified` line equals the SWE-bench sweep's but for `--trees`.

| Cap | K | Status |
|---|---|---|
| 16 | 96 | done 00:48 UTC, 2,089 requests, 0 errors, `trace_fidelity.py` PASS (96 of 96 started, 92 full, 4 cut by the wall cap); 0 of 10 SSD read dispatches refused host room. Window 300-1740 s (`closed_loop.py --settle 240`): 0.938 requests a second, TTFT 1.39 s, decode 14.27 s, think 1.47 s, cycle 17.13 s (Little's law's TTFT 1.31 s), 37.9 ms an output token, prompt 38,567 tokens, 1,694 uncached. Five-minute bins from minute 5: TTFT 2.90, 2.96, 0.33, 0.45, 0.54 s at mean prompts of 46.9K, 40.4K, 36.2K, 37.1K, 31.9K tokens: past the knee while prompts are long. The server's batch was bound by the GPU pool at 9 to 13 running requests (82-94% of it in use, minute 10) |
| 32 | 192 | done 01:31 UTC, 2,746 requests, 0 errors, `trace_fidelity.py` PASS (157 of 192 started, 125 full, 32 cut by the wall cap, 35 never started); 0 of 539 SSD read dispatches refused host room. Window 300-1800 s: 1.017 requests a second, TTFT 14.54 s, decode 15.71 s, think 1.53 s, cycle 31.78 s (Little's law's TTFT 14.24 s), 41.1 ms an output token, prompt 36,715 tokens, 1,631 uncached. Five-minute bins: 1.35, 0.93, 0.86, 0.91, 1.03 requests a second (TTFT 8.8, 17.0, 18.5, 18.1, 13.4 s): the first bin's sessions are young. The simulator's prediction, recorded before the run: 0.990 requests a second, TTFT 14.8 s, cycle 32.7 s |
| 12 | 72 | not run: the author stopped the remaining test flights at 01:20 UTC and asked instead for `unified` at rate 0.125 with the SWE-bench caps (48 here; `results/eval_r125_check/14B_GAIA/points/n48_s0`, moved there from `evaluations/rate/r125/14B_GAIA/` when the author chose cap 32; launched 01:31 UTC, stopped at minute 22) |

Stop: `pkill -f chain_rest.sh; pkill -f "[r]un_baselines.sh"; docker exec sglang_hicache pkill -f "[r]eplay_"`, then
`docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh`. After a preemption:
delete the interrupted cap's run folder (`14B_GAIA/unified/n<N>_s0`), its driver log and its `launcher.log` lines, note
it here, and relaunch the points not yet done.

**Expected result (calculated 2026-12-08, before the runs):** knee about 16 to 18 sessions, ceiling about 0.92 to 1.0
requests a second (decode 896 ms and prefill 189 ms of GPU time a request at a batch of about 15, the GPU pool's
limit at GAIA's contexts); sub-second TTFT at cap 16 is not certain.
