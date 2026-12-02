Campaign 46: validation of the evaluation's engine copy (ours = the unified design), 2026-12-01 (UTC 12-02).

The author chose on 2026-12-01 to freeze main for the paper's evaluation and validate it (evaluations/EVAL_PLAN.md,
D11). The copy is frozen/engine_main1f68_20261201 (main's python/ at 1f68567e93; its README lists the unit tests).

Setting A (128 users, 0.1 a second, 160 GB host, the FreeInference mix, 2 h, seed 0): campaign 40's settings.env and
its unified_load line, with only the engine folder changed (queue.txt). It pairs with campaign 40's unified_load
(engine_unified_20261126, GPU-b1c6de25): the two should differ by less than 0.1 s, a pair's resolution, unless this
GPU unit differs (UNIFIED_DESIGN_HANDOFF.md section 5.6).

Pre-flight (preflight.log): passed 2026-12-02T03:39:51Z: unit tests, tier checks 5 of 5 twice, smokes with switches
off and on (911 requests, 0 errors, 0 tracebacks, 238 load-hold events, 18 cleaner passes).

Input pin: not copied from campaign 35. scripts/replay_programs.py changed on 2026-12-01 (a first_token record written
when the first token arrives, and a --read-timeout flag whose default keeps 3,600 s); the requests it sends are
unchanged (scripts/test_program_replay.py, 25 tests). The launcher pins the inputs at its first launch.

2026-12-02 05:44:27Z: unified_load DONE: 17,496 requests, 0 errors, 3 cleaner passes, SSD 86 % (campaign 40: 17,636,
0, 3). Paired with campaign 40's unified_load (checks/vs_c40/: pair_windows.out, mechanisms.out, gpu_speed.out):
  Before saturation (minutes 0-28) the two agree: +1.1 ms [-8.2, +10.5] on 3,906 pairs.
  Saturated, this run is slower: +0.51, +1.10, +1.49 and +0.81 s by window (28-50, 50-70, 70-88, 88-110); over the run
  +0.70 s [+0.59, +0.81] on 15,901 pairs (mean 10.15 s against 9.45 s).
  The policy did the same work in every window (mechanisms.out): recompute 0.10-0.32 % against 0.10-0.29 %, SSD reads
  and writes, skipped writes, cleaner passes (2 and 2 in minutes 90-110; the new re-check kept 0 groups), ends,
  touches and held batches all within noise.
  The GPU is slower: 146.3 requests a minute against 148.7 in [1800, 6600) s (checks/gpu_work.out of both campaigns),
  29.6 against 29.2 ms per output token, and decode steps without prefill 1-2 % slower at 14 or more running requests
  (identical at 1 to 4; checks/decode_scale.out, vs_c40/gpu_speed.out). With 128 sessions held at the cap, Little's
  law turns 1.6 % fewer requests a minute into +0.85 s a request cycle (128/146.3 - 128/148.7 minutes), the size of
  the measured gap.
  Reading: the frozen copy behaves as campaign 40's engine did; this GPU unit (GPU-dfe98332) is about 1.6 % slower at
  saturation than GPU-b1c6de25, which costs about +0.7 s of saturated TTFT at setting A. Pair new arms on this unit
  with baselines on this unit; a baseline rerun to confirm is the author's call (none queued).
