# 14B_TerminalBench: test flights for the knee and the cap

The same reduced knee pilot as `results/eval_knee_14B_GAIA/README.md` (the author's request of 2026-12-08: knees,
rates and caps of the GAIA and Terminal-Bench cells, `evaluations/EVAL_PLAN.md` §4.16, GPU test runs allowed).

## 1. The runs

**Status:** not run: the author stopped the test-flight queue at 2026-12-09 01:20 UTC before these points started, and asked for `unified` at rate 0.125 with the SWE-bench caps instead (`evaluations/rate/r125/<cell>/`); the points stay written.
The first plan here, caps 32 and 64 (written 00:03 UTC), was replaced before either ran: the two knee estimates of 00:45-01:05 UTC put the knee
at 28-29 sessions, so 32 would sit past it and 64 at 2.2 times it; those two unrun points were deleted.
**Goal:** `unified`'s window throughput and cycle below the knee (24) and at the candidate cap (48).
**Runs on:** the H200, one run at a time; GPU unit at launch in `runner.log`
**Touches:** this folder; `/mnt/ssd` (wiped before each run)
**Takes:** two runs of about 43 min

§4.16.3's setting: `unified` alone, Qwen3-14B, the Terminal-Bench trace (`data/eval/terminal_bench.programs.jsonl.gz`,
built on the box 2026-12-08, identical to the laptop's), arrivals at 0.45 sessions a second, K = 3N, seed 0, 40 min wall
cap, 128K limit; points by §4.16.3's first block with `CAPS="24 48"`.

| Cap | K | Status |
|---|---|---|
| 24 | 72 | queued |
| 48 | 144 | queued |

Stop and preemption: as `results/eval_knee_14B_GAIA/README.md`.

**Expected result (estimates of 2026-12-09, before the runs):** knee 27.6 (simulation of the server on seed 0's
sessions) to 29.3 sessions (closed form on the pilot windows' requests); ceiling 1.07 to 1.14 requests a second; mean
TTFT about 0.4 s at cap 24 and 13 s at cap 48. Seed 0's first sessions are heavier than the trace's average (prompts
11-23% longer, think 7-30% shorter), which lowers this knee against other seeds (median of eight seeds 33).
