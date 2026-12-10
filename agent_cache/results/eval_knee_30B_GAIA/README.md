# 30B_GAIA: test flights for the knee and the cap

The same reduced knee pilot as `results/eval_knee_14B_GAIA/README.md` (the author's request of 2026-12-08: knees,
rates and caps of the GAIA and Terminal-Bench cells, `evaluations/EVAL_PLAN.md` §4.16, GPU test runs allowed), on
Qwen3-30B-A3B-Instruct-2507.

## 1. The runs

**Status:** not run: the author stopped the test-flight queue at 2026-12-09 01:20 UTC before these points started, and asked for `unified` at rate 0.125 with the SWE-bench caps instead (`evaluations/rate/r125/<cell>/`); the points stay written
**Goal:** `unified`'s window throughput and cycle below the knee (16) and at the candidate cap (40).
**Runs on:** the H200, one run at a time; GPU unit at launch in `runner.log`
**Touches:** this folder; `/mnt/ssd` (wiped before each run)
**Takes:** two runs of about 43 min

§4.16.3's setting: `unified` alone, `evaluations/models/qwen3_30b_a3b.env`, the GAIA trace
(`data/eval/openhands_gaia.programs.jsonl.gz`, built on the box 2026-12-08, identical to the laptop's), arrivals at 1.5
sessions a second, K = 6N, seed 0, 40 min wall cap, 128K limit; points by §4.16.3's first block with `CAPS="16 40"`.

| Cap | K | Status |
|---|---|---|
| 16 | 96 | queued |
| 40 | 240 | queued |

Stop and preemption: as `results/eval_knee_14B_GAIA/README.md`.

**Expected result (estimates of 2026-12-09, before the runs):** the knee 20.2 (closed form) to 23.2 sessions (simulation); ceiling 1.44 to 1.5 requests a second at the caps near it; mean TTFT about 0.4 s at cap 16 and 13 s at cap 40.
