# Changes staged for after the host trial (2026-12-08; updated 2026-12-11)

The trial (`../README.md`) picks the host tier for the sweep: H = 600 or 800 GB over the four ranks. Every file below
that the trial's launcher pins (`baselines/common/run_baselines.sh`, `PINNED`, lines 47-51, plus the model profile) waits
for the trial's end; these copies keep the changes across a restart (the session's scratch folder was lost at the
power-off of 06:40 UTC). Nothing here is installed yet.

## What changes, and why

| File | Change | Why |
|---|---|---|
| `baselines/common/lib.sh` | `BL_NUMA_NODE` (unset: as before) runs a baseline's server and its helpers (LMCache's cache server) under `numactl --cpunodebind=N --membind=N`, or `--preferred=N` with `BL_NUMA_MEM=preferred`; `command.txt` records the wrapper; the setting is checked at each launch (`bl_numa_wrap`), not when the file is sourced | The author's rule of 2026-12-08: every host tier stays inside node 0, the node of GPUs 0 to 3. Our arm's tier is there by SGLang's own strict bind; without a bind, vLLM + LMCache's L1 landed on node 1 in all five recorded boots, and Continuum's and TokenCake's tiers land wherever their threads run (`host_tier_review.txt`) |
| `evaluations/models/llama3_3_70b.env` | `BL_NUMA_NODE=0`; `NUMA_IDLE_GB=20`; Continuum's decode level in its kernel comment | The bind for this row; the guard's threshold for this box (below); the second round's decode measurement (FA2 1.023x to 1.043x FlashInfer's step) |
| `baselines/common/run_baselines.sh` | With `BL_NUMA_NODE` set, wait before each boot (at most 10 min) until that node holds at most `NUMA_IDLE_GB` (default 40, the profile's 20) GB outside its page cache, and print what holds it when the wait gives up; read the weights before each boot under `numactl --preferred=<the other node>`, so their page cache lands off the tier's node; write `inputs.sha256` only when every pinned file hashed; name a failed boot's `STAGE FAILED` reason in the STOP line; pin TokenCake's patch | A strict bind meeting the last arm's tier still being freed would reclaim, then kill; the guard covers every arm, ours included. Node 0 can pin about 891.6 GB, not 921.5: 29.9 GB of it are pageblocks typed CMA, which a pinned page cannot use (`../README.md`, "Corrected 2026-12-11"). Idle, node 0 holds at most 4.6 GB (measured); our 800 GB arm holds 829 GB; a baseline about 831 to 841 GB (derived). 20 leaves a margin of 35 GB or more at H = 800 and never trips at idle. Node 0's page cache at an SGLang boot is what lets its pool spill (the same paragraph) |
| `baselines/tokencake/patches/0001-pin-the-cpu-tier-at-its-exact-size.patch` (new), `setup.sh`, `start_server.sh` | The CPU tier is pageable memory registered with CUDA at its exact size, not `torch.zeros(pin_memory=True)`; setup applies `patches/` and stops when one does not apply; the start script refuses an unpatched fork, records `fork_diff`, prints each rank's tier line against the size it should have, and STOPs unless every rank's tier is pinned | torch's pinned allocator rounds every request up to a power of two: 139.70 or 186.26 GiB a rank pins 256 GiB, 1,099.5 GB in all at either H, which no strict bind to one 921.5 GB node can hold, and which wastes 300 to 500 GB. The fork's own mmap path pins the same way (`pin_mmap_region`). On the H200 this rounding is why TokenCake was capped at 120 GiB |
| `baselines/continuum/start_server.sh` | `run.txt` gains `lmcache_import`, `lmcache_c_ops_sha256`, `cuda_home` | Owed since the review of 2026-12-08 05:14: `run.txt` could not tell the sm_120 overlay from stock LMCache 0.3.6 |

`after_trial.patch` holds all of it against the tree as it stands (it applies with `git apply` from `agent_cache/`,
checked 2026-12-08 14:58 UTC on copies; the TokenCake patch inside it is then applied to `src/TokenCake`).

## Each method's host tier at H

| Method | Line setting | Unit in its start script | At H = 600 | At H = 800 |
|---|---|---|---|---|
| `unified`, `sglang_hicache` | `--hicache-size R` (and `HOST_GB=R` in `settings.env`) | GB a rank | 150 | 200 |
| `continuum_lmcache` | `HOST_GB=R SSD_CAP_GB=450` | GB a worker (LMCache's GiB), disk GiB a worker | 150 | 200 |
| `vllm_lmcache` | `HOST_GB=H` | GB over the ranks (one L1) | 600 | 800 |
| `tokencake` | `HOST_GB=H CPU_GIB_MAX=H` | GB over the ranks, capped at `CPU_GIB_MAX` GiB | 600 | 800 |

A queue line's `KEY=VALUE` comes after `settings.env`'s `HOST_GB` in the launcher's `env` call, so it wins
(`run_baselines.sh`, the non-SGLang branch); SGLang's last `--hicache-size` wins over the one its start script makes.

## Scripts beside the patch (2026-12-11)

The sweep follows main's cells (the author, 2026-12-11: "refer to the main and make the evaluation similar to it,
such as time and numbers, with configuration changes due to hardware differences"; `evaluations/rtx70b/LOG.md`):
five rates, 0.5 c to 2.5 c; main's cap rule (`EVAL_PLAN.md` 4.16.3); main's order (4.16.5, 4.16.6). The copies of
2026-12-08 are in `before_1211/`, those before the third review's fixes (2026-12-11 about 20:00 UTC) in `before_r3/`;
`staged_tree_1211.tgz` holds the scratch `orig/` and `new/` trees the patch is cut from (`diff -ruN orig new`, the
paths made `a/` and `b/`).

- `trial_rule.py`: the trial's table (closed_loop.py's three windows, the read dispatches refused host room, each
  node's memory over the replay) and its rule, items 2 and 3. The node record is a record, not part of the rule:
  node 1's growth over the replay (from `client.jsonl`'s `t_start`; it cannot see a tier placed at registration,
  before READY), and node 1's shared memory from LAUNCH to DONE (`../numa_shmem.tsv`, from 18:50 UTC on), which is
  where the SGLang tier sits, with the span and count of its samples. Checked on the 160 GB calibration's runs linked
  under scratch `h600/` and `h800/`, and read-only on the trial's run 1.
- `chain_after_trial.sh <H> [64 [96 [128]]]`: the check, then cap 12 (below, step 3), then any further cap named. Each of the four other methods runs in its own
  point `check_h<H>/<method>/` and its own launcher call, TokenCake first (the one on a new patch); a failure stops
  only that method. Each node's memory, misses, OOM kills, migrations and long-term pins every 5 s into
  `check_h<H>/numa_memory_<method>.tsv`. A relaunch starts neither the launcher nor a sampler for a point whose
  methods are all done; to run a failed check again, move its folder `check_h<H>/<method>/` aside first.
- `check_gate.sh <H>`: the check's verdict, one line a method, "check: PASS" or "check: FAIL". Per method: a DONE with
  0 errors after its last LAUNCH; TokenCake's fork logging its CPU tensors on all 4 ranks and each tensor pinned; no
  LMCache pinning or allocation failure; `sglang_hicache`'s four host pools of H/4 GB; over the samples between that
  LAUNCH and DONE only, node 1's held memory up by under 10 GB, node 0's up by at least 0.95 H for the tiers allocated
  at boot, at most 1 GiB of node-0 foreign pages, no OOM kill. `sweep_70B.sh` refuses to start without a PASS. What it
  does not show: a tier filling or evicting (600 s at cap 48 fills none), or a method's speed.
- `calib_rule.py <H>`: main's rule over caps 12, 24 and 48 at H, and any further cap measured there. Main takes the
  ceiling where the throughput stopped rising (the 30B's pilot added caps 96 and 128); here, written before any cap-24
  result: when the highest cap's window X is 5 % or more above the next lower cap's, it prints `still rising`, a
  provisional result and no sweep line, and the next cap (64, then 96, 128) is measured first with
  `chain_after_trial.sh H 64`. CAP above 64, the servers' limit, becomes 64, as the author set the 30B's.
  X_max is the highest window throughput (900-3000 s);
  the cycle is TTFT + decode + think at the largest cap whose window TTFT is under a second; N* = X_max x cycle;
  CAP = 1.85 N* to the nearest multiple of 8 (1.77 N* printed beside it, the 30B's ratio); c = X_max / 57.5 requests
  a session. Prints the five rates (0.5 c to 2.5 c) with their tags and K, the arrivals in the window (flagged under
  25), how long CAP's slots take to fill against a session's life, the handoff's ceiling test as a diagnostic, and the
  sweep's command with X_max. Beside N*, main's other two forms: the knee with X_max's cap's decode and think
  (KNEE.md's), and the 1 s rule's bracket from 5-minute TTFTs (the 30B's). No sweep line when the ceiling does not
  hold from X_max's cap up to CAP (a measured cap there under 0.9 X_max, or 5 % or more of 25 or more read events
  refused): main's action is the next lower multiple of 8, or measuring it first. On the 160 GB runs: X_max 0.890
  (cap 12), N* 12.0, CAP 24, c 0.01548; the ceiling did not hold at cap 24 (0.480 a second, 56.5 % of 2,081 events
  refused), so no sweep line.
- `sweep_70B.sh <CAP> <H> <X_MAX> <five tags>`: the five points under `evaluations/rate/r<tag>/`, then main's chain:
  the pair at the top rate (`unified`, then `continuum_lmcache`) and at the bottom rate (`continuum_lmcache`, then
  `unified`); then the other three methods at both, in each point's seeded order (`queue_append.txt`, appended once,
  as main's `append_methods.py`, which hard-codes the 14B's points); then the middle rates ascending, five methods
  each in the seeded order. It logs the GPU units at each launch to `evaluations/rate/runner_70B.log` and each node's
  memory every 60 s to `numa_memory_70B.tsv`. A relaunch after an interruption is the same command; an end point is
  split into the pair and `queue_append.txt` on every launch until it has launched.
- `stage1_70B.py <top point> <bottom point> <CAP> <X_max>` (copied beside `sweep_70B.sh`): run by the sweep between the
  pair and the append. It prints main's stage-1 rows (`unified`'s window X against X_max, its late ratio, its refused
  read events; `continuum_lmcache` beside it; the low end's slots and mean TTFTs; first-request TTFT and p99 beside
  each mean) and exits 3 on main's one stop, `unified` slowing through its plateau with 5 % or more of 25 or more
  read events refused host room: the sweep then stops before the rest. Checked on the trial's 800 GB cap-48 run (go
  on) and the 160 GB cap-24 run (stop).
- `chain_after_trial.sh` and `sweep_70B.sh` refuse to launch unless GPUs 0 to 3 are four GPUs of NUMA node 0 (the
  boot of 2026-12-08 21:30 UTC had one of them dead and a node-1 GPU at index 3; `evaluations/rtx70b/LOG.md`), while
  another driver runs (their own ancestors left out, so a wrapper shell that names them does not count), or with a
  GPU in use.
- Tests of 2026-12-11 (third review): the chain and the sweep against the real new launcher with stubs for the GPUs,
  docker, the servers and the clients (scratch `r3h/`): the gate's span and TokenCake counts (11 cases), the chain's
  relaunch and its guard, the sweep's order, stage 1's three exits, both crash windows of the split, a power-off and
  relaunch, bad arguments, a wrapper; TokenCake's own check on the review's 10 logs; the install on a scratch repo.
- `handoff_s2_edits.py`: the handoff's section 2 edits for the installed scripts (step 2).
- `install_after_trial.sh <H>`: step 2's install, with its checks and backups.

## After the trial

1. Pick H by the trial's rule (`../README.md`): `nice -n 19 ionice -c3 python3 -B results/host_trial_70b_1208/staged_changes/trial_rule.py` from `agent_cache/`.
2. Install: `bash results/host_trial_70b_1208/staged_changes/install_after_trial.sh H` from `agent_cache/`. It checks
   that the trial is over and the patch applies, backs up every file it changes under `/home/wanhr/rtx70b_backups/`,
   then applies this patch, applies TokenCake's patch to its fork, cuts `evaluations/rtx70b/launcher.patch` again (10
   files; checked to reproduce the checkout from HEAD's files), runs `handoff_s2_edits.py`, and copies the chain and
   its gate beside the trial. Tested 2026-12-11 on a scratch copy of HEAD plus the working tree (every step passed; a
   second run stops at the patch check). Then by hand: the handoff's 0, 5.1 to 5.4, 6 and 7 for the five rates, main's
   rule and chain; TokenCake's patch in `baselines/FROZEN.md`; a record in `evaluations/rtx70b/LOG.md`.
3. `chain_after_trial.sh H` and `check_gate.sh` (copied to `..`): the check (each of the four other methods at H, 600 s
   of arrivals), its verdict, then cap 12 of our arm at H, all in this trial's folder. About 1 h 40 min, then 1 h 10 min.
4. `calib_rule.py H` over caps 12, 24 and 48 at H: the cap, c, the five rates and their K. The numbers are checked
   (each window, the cycle, the rounding, K against the seeded arrivals) before the sweep starts. Beside it, main's
   per-point analysis on the check's five methods at TP 4 (`cell_summary.py`, `session_summary.py`,
   `trace_fidelity.py`; in the container under `nice`, `plot_ttft_over_time.py`, `timeline_point.py`,
   `compare_point.py`, and `plot_rate_prefill_decode.py --partial` over a scratch layout), so a log format these
   scripts cannot read shows now and not after the sweep (the two SGLang parsers were fixed for TP 4 on 2026-12-11,
   `evaluations/rtx70b/LOG.md`); and `grep -c 'Extracted func_call'` in Continuum's log, against its finishing
   requests (main's Qwen runs: 4 of 161,548).
5. `sweep_70B.sh <CAP> H <X_MAX> <five tags>` (copied to `evaluations/rate/` with `stage1_70B.py`): the five points
   under `evaluations/rate/r<tag>/`, then the 25 runs in main's order, with `evaluations/rate/runner_70B.log`,
   `README_70B.md` and `numa_memory_70B.tsv`. About 25 x 1 h 10 min, 29 to 30 h (estimate: the trial's runs). The
   first check is main's stage-1 test, which the sweep computes after the pair: `unified` at 2.5 c with all CAP slots
   in use, its window throughput within 10 % of X_max, minutes 40-50 no more than 10 % under minutes 30-40, under 5 %
   of read dispatches refused host room.
