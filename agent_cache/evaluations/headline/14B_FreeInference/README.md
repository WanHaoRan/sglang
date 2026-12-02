# Headline cell: Qwen3-14B on FreeInference SWE-bench (pilot)

The first headline cell, run as the pilot the author asked for on 2026-12-02: the five methods at caps 24, 48, 96
and 128, seed 0 (`EVAL_PLAN.md` §3, §4.1). Times are UTC; ET is UTC - 5.

## Setting

- **Model:** Qwen3-14B, profile `evaluations/models/qwen3_14b.env`: YaRN x4 (context 131,072), GPU pool 593,984
  tokens for every method, one H200, FlashAttention 3.
- **Benchmark:** FreeInference SWE-bench, `data/eval/freeinference_swebench.programs.jsonl.gz` (1,035 sessions; the
  64K context limit keeps 942). Rate 0.75 sessions a second (`EVAL_PLAN.md` §3.1).
- **Load:** cap N in {24, 48, 96, 128}, K = 3N sessions a run, wall cap 3 h (`DURATION=10800`: no request after it),
  read timeout 4 h, gaps x1 capped at 1,200 s, 160 GB host tier, SSD stores wiped before each run.
- **Methods:** `unified` (ours: campaign 46's `unified_load` line on `frozen/engine_main1f68_20261201`, switches
  `evaluations/systems/unified.env`), `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache`, `tokencake` (frozen
  lines, `baselines/FROZEN.md`).
- **Order:** the points run in ascending cap order, so a broken method shows on the shortest point first. Within a
  point the methods run in an order shuffled with the point's name as seed. `EVAL_PLAN.md` §3.5 asks for one random
  order over the whole cell; with one GPU and pairing inside a point, only a drift over the days could differ.

## Layout

- `points/n<N>_s0/`: settings.env, queue.txt, inputs.sha256 (the trace and scripts pinned at launch), manifest.txt
  (finished methods), launcher.log, one driver log per method.
- `<method>/n<N>_s0/`: the method's server folder (server.log, run.txt, metrics) with the client's
  `programs_<UTC>_<method>/` inside (client.jsonl, summary.txt).
- `runner.log`: the launcher's output for the whole pilot.

## Running

Launched 2026-12-02 18:23 UTC by one runner over the four points:

```bash
# host: the command that launched the pilot (it resumes after an interruption, see evaluations/README.md §2.5)
H=/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $H/points/n24_s0 $H/points/n48_s0 $H/points/n96_s0 $H/points/n128_s0 >> $H/runner.log 2>&1 < /dev/null &
```

```bash
# host: progress (LAUNCH, DONE or STOP lines) and one point's table
cat /home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/points/n*_s0/launcher.log
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/cell_summary.py evaluations/headline/14B_FreeInference/points/n24_s0
```

## Status

| Point | Methods done | Notes |
|---|---|---|
| n24_s0 | 0 of 5 | running since 18:23 UTC |
| n48_s0 | 0 of 5 | queued |
| n96_s0 | 0 of 5 | queued |
| n128_s0 | 0 of 5 | queued |

Interrupted attempts: none.

## Next

- Seeds 1 and 2 at this model's knee and at N = 128 (D6), once the pilot shows the knee.
- The SWE-bench context limit stays 64K, the plan's setting; 128K would keep 1,033 of 1,035 sessions (open with the
  author).
