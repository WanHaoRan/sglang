# Arrival-rate sweep at a cap of 48 (EVAL_PLAN.md §4.15)

Qwen3-14B, FreeInference SWE-bench at its 128K limit, seed 0, at most 48 sessions in service, a 1 h wall cap
(`DURATION=3600`). Each rate's point, `r<rate>/14B_FreeInference/points/n48_s0`, holds every setting of the pilot cell's
cap-48 point (`evaluations/headline/14B_FreeInference/points/n48_s0`) except the rate, the wall cap, K and the folder
(checked by diff at the first launch). K is the count of the client's seeded arrival times before 3,600 s, so arrivals
never stop early: 99 at 0.025 and 461 at 0.125 (recounted 2026-12-04 with `replay_programs.py`'s rule; the plan's
values).

GPU unit: `GPU-dfe98332-eaaa-89ef-7c02-f98ece56f758` (2026-12-04, before the first launch). Every run of the sweep
should run on it; the pilot cell's runs ran on this box without a host restart since 2026-12-02.

## Pilot of 2026-12-04: `unified` and `continuum_lmcache` at 0.125 and 0.025

The author asked for this subset first ("see how things go"). The points were written with `make_cell.py --systems
... --order fixed`: at 0.125 `unified` runs first, since it answers the plan's main open question (does `unified` keep
its cap-48 ceiling with all slots in use for about 50 minutes, §4.15.2); at 0.025 `continuum_lmcache` runs first.

```bash
# host: the launch (four runs, about 4 h 20 min; GPU busy)
R=/home/wanhr/sglang/agent_cache/evaluations/rate
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r125/14B_FreeInference/points/n48_s0 $R/r025/14B_FreeInference/points/n48_s0 >> $R/runner.log 2>&1 < /dev/null &
```

To add the other three methods to a point later, make their method folders on the host and append their lines (from
`make_cell.py` with `--systems` naming them, written to a scratch study) to that point's `queue.txt`; the launcher
skips the methods in `manifest.txt` and runs the rest.

| Rate | Method | Status |
|---|---|---|
| 0.125 | `unified` | launched 2026-12-04 |
| 0.125 | `continuum_lmcache` | queued |
| 0.025 | `continuum_lmcache` | queued |
| 0.025 | `unified` | queued |
