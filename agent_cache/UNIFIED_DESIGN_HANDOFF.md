# Hand-off: the unified design ("Four actions, three prices") and its evaluation

Written 2026-11-30 for whoever continues the three-tier KV cache work; reviewed the same day against the records, the
code and the box.

**Where it stands:**
- The design is written, with its proofs and a deck.
- It is built into the engine behind switches that are off by default, and committed on `main` as `1f68567e93`.
- Eleven campaigns (35 to 45) measured it against the current design (`ec_full`, the four rules) in four settings.
- With everything on, it is faster in every setting, by 16 to 26 % in mean time to first token (TTFT).

**What is left:**
- design fixes the runs pointed to;
- one unexplained cost;
- three decisions for the author;
- the paper draft;
- a few uncommitted files (§8).

**Paths** are under `/home/wanhr/sglang/agent_cache/` unless they start with `/`. Those starting with `python/` or
`test/` are under the repo root, `/home/wanhr/sglang/`. Short forms:
- `DESIGN.md`, `PROOFS.md`, `impl/` and `sim/` mean `results/design_unified_1126/...`;
- `campaign<nn>/` means `results/campaign<nn>/`.
In the container the tree is `/sgl-workspace/sglang/agent_cache/`.

## 0. The short version

| # | What | § | Takes | GPU |
|---|---|---|---|---|
| 1 | Read the design, the results and where they live | §1, §2, §3 | 1 h | no |
| 2 | Bring the box back (container, GPU, SSD) | §5.1 | 2 min | no |
| 3 | Run the unit tests of the new code | §5.2 | 1 min | no |
| 4 | Redraw the paired tables and figures | §5.3 | 2 min | no |
| 5 | Freeze the current code as an engine copy | §5.4 | 1 min | no |
| 6 | Pre-flight that copy before any arm | §5.5 | about 40 min (estimate) | yes |
| 7 | Run a new arm against the recorded baseline | §5.6 | 2 h 5 to 2 h 8 min an arm (measured; about 1 h 5 min at setting D) | yes |
| 8 | Pick up an open item | §6 | | |

## 1. The design in one paragraph

This section is enough to follow the rest; `DESIGN.md` §0 is the full one-page version.

**The idea.** A session's KV is next needed on the GPU at T = A + W. A is the arrival of its next request, known as a
distribution from the hint. W is its wait in the GPU queue, known to the engine. Every KV move between GPU memory, host
memory and SSD becomes a job with a due time derived from T.

**The prices.** Three resources carry these jobs, and each has a price in seconds of TTFT:
- mu per GPU-second;
- lambda per token-second of host memory;
- kappa per SSD-second.

A weight c prices a second of one turn's stall.

**The four actions** act on all three tiers:
- Fetch: when a copy moves up;
- Retain: which copies each tier keeps; the SSD write is retention one tier down;
- Preempt: who yields when a resource is full;
- Price: where the prices come from.

**What is proved.** Each action is the exact optimum of a priced single-session problem, and `PROOFS.md` holds the
proofs. Mean TTFT at saturation obeys a closed-loop identity: mean TTFT = (N - B) g - Z'. So a cache policy moves the
mean only through GPU-seconds per request (recompute and GPU idleness). Applied to the copy from host memory to the GPU,
this gives the "load hold": a prefill batch waits while its copy lands, and the running requests decode meanwhile.
Proposition 23 gives the optimal start of such a pass.

**What is not proved** (`DESIGN.md` §9):
- The index order for many sessions under a hard capacity is a heuristic. Its gap to the priced bound is 1 % at 512
  sessions and 28 % at 32 in the design's numerics; this is the open result.
- The exact weight of a stall when the loop is not closed.
- Of the 39 results sent to the referee, 33 stand as derived, 5 gained a condition and 1 stays open.

The paper must not claim more than this.

## 2. Results

All numbers are measured unless marked simulated. Campaigns 35 to 45 all ran 2026-11-26 to 2026-11-27 on
GPU-b1c6de25. Two runs cited below come from elsewhere, as noted where they appear: campaign 34's `ec_full`
(GPU-0f61782e, 2026-11-23) and campaign 30's vLLM + LMCache (GPU-42ffbe53, 2026-11-24).

**Metric:** mean TTFT on requests sent before the cut, 600 s before the end. A paired difference is B - A on the
requests both runs sent, with a 95 % interval over users. The arm columns are means over the requests the arm and the
current design both sent, not the arms' own means.

**Resolution:** two runs of the current design differ by +0.01 s [-0.09, +0.11], so 0.1 s is what a pair resolves.
That repeat pairs campaign 35 with campaign 34, which ran 2026-11-23 on another unit, GPU-0f61782e.

**Sources:** `results/campaign35/DECISIONS.md` and `results/compare_unified/<setting>/compare_arms.out`.

| Setting | Current design | Hold only | Cache rules only | Everything | Everything minus current |
|---|---|---|---|---|---|
| A: 128 users, 160 GB host, 2 h | 10.97 s | 9.36 s (-1.61) | 10.58 s (-0.38) | 9.18 s | -1.79 s [-2.00, -1.60] |
| B: A, SSD cleaner from minute 50 | 11.56 s | | 10.56 s (-0.99) | 9.07 s | -2.49 s [-2.75, -2.22] |
| C: 128 users, 112 GB host, 2 h | 12.80 s | | | 9.41 s | -3.39 s [-4.09, -2.74] |
| D: 64 users, 88 GB host, 1 h | 0.68 s | | | 0.54 s | -0.14 s [-0.20, -0.08] |

The gains are 16 % (A), 22 % (B), 26 % (C) and 20 % (D; the record's 21 % comes from the rounded 0.14 / 0.68). On its own 16,107 requests the whole design at A averages
9.52 s, the figure `BASELINES_HANDOFF.md` §1 gives (paired there with campaign 34's `ec_full`, 10.96 s).

At setting A two more arms ran with everything on:
- with the price of host room fixed at 5e-5 instead of measured (campaign 45): 9.19 s, a tie;
- with the admission pass-over (campaign 44): 9.10 s, a tie on the mean; the median falls (7.17 to 6.13 s) and p99
  rises (49.9 to 55.1 s).

What the runs established:
- **The load hold is the largest single gain:** -1.61 s at A. On the GPU's own log, a prefill pass no longer waits on
  its copy, and the GPU runs 4.8 % more decode steps a second (`campaign39/README.txt`).
- **The cache rules pay mostly once the SSD cleaner deletes:** -0.38 s alone at A and -0.99 s at B. The simulator gave
  -0.28 and -0.77 s on these users, and -0.22 and -0.93 s over five seeds (simulated).
- **The parts add slightly less than their sum:** -1.61 and -0.38 apart, -1.79 together.
- **At C the mean improves most and the median gets worse:** the median rises 0.26 to 2.99 s while p90 falls 63 to
  37 s. A reader of medians would call setting C a regression.
- **Against the baselines, same users:** vLLM + LMCache, the best one, is 26.3 s slower than the unified design
  (`BASELINES_HANDOFF.md` §1). It ran in campaign 30 on 2026-11-24, on GPU-42ffbe53, a unit with 13 to 16 % higher
  mean cold prefill.

## 3. Where everything is

This section is the map.
- "In git" means tracked on `main`. Only what git holds survives a fresh clone.
- "Not yet" means a file in this working tree that the author has still to commit (§8).
- The replay trace, `frozen/`, and files git ignores (`*.out`, `*.pdf`, `*.npz`, `inputs/`) are on this host only
  (§8).

| Path | What | In git |
|---|---|---|
| `DESIGN.md` | The design (v2): model, the four actions, prices, what is proved, logs, what is built (§11) | yes |
| `PROOFS.md` | The proofs, numbered theorems and propositions (Proposition 23: the pass meets the copy) | yes |
| `results/design_unified_1126/DESIGN_v1_draft.md` | The superseded first draft | yes |
| `results/design_unified_1126/main/`, `agents/`, `sim/` | The checkers, the agents' evidence extracts (some files as `.xz`, §8), the calibrated simulator (`sim/POLICY_RESULTS.md`) | yes, except the simulator's `*.npz` run outputs (§8) |
| `results/design_unified_1126/inputs/` | The earlier decks and paper sections the design started from (82 files), cited by `DESIGN_v1_draft.md` and `DESIGN_ITERATIONS.md` | no: `inputs/` is ignored |
| `impl/` | How the build was merged, checked and reviewed: `REVIEW_SCHED.md`, `TESTS.txt`, `merge.py`, the test records `tests_*.txt` | yes |
| Deck "Four Actions, Three Prices" (34 slides, no context needed) | https://claude.ai/artifact/8XSGoLrRLwbBsXgmu91g1o; slide sources in `results/design_unified_1126/deck/` | claude.ai; sources yes |
| `results/campaign35/DECISIONS.md` | The record of campaigns 35 to 45: settings, baselines, results, findings 1 to 10, engine copies, checks | yes |
| `campaign35/` to `campaign45/` | Per campaign: `settings.env` (the switches of its last arm; each arm's own settings are on its `LAUNCH` line in `launcher.log`), `queue.txt` (flags, engine copy), `inputs.sha256`, `manifest.txt`, `launcher.log`, `README.txt`. Campaigns 35 and 38 added the ten cache-rule switches (`campaign35/unified.env`) after their `ec_full` ran, which had only campaign 34's engine fixes and the host-census log | yes |
| `results/compare_unified/` | Paired tables and figures per setting (`A_128u_160g/`, `B_cleaner50/`, `C_112g/`, `D_64u_88g/`), `summary.png`, `update.sh`, `figs.py`, `summary.py`, `mechanisms.py` (what each rule did per window: `<setting>/mechanisms.out`) | yes, except `*.out`, `*.pdf` |
| `results/compare_c30_baselines/` | The unified design beside the four rules and the six baseline systems | yes, all but `*.pdf`, like `scripts/c30_baseline_figures.py`; the 2026-11-30 redraw over every request sent not yet (`BASELINES_HANDOFF.md` §3) |
| `DESIGN_ITERATIONS.md` | Every design iteration (oracle v2, JIT, the four rules, ..., entry 11: this design) with its main points | yes |
| `OPEN_ITEMS.md` §8 | What the runs found and is not built | yes |
| `python/sglang/srt/...`, `test/registered/unit/...` | The engine code and its tests (§4) | yes |
| `data/converted/freeinference_16w.programs.jsonl.gz` (662 MB) | The replay trace every arm reads; without it no arm starts. `scripts/convert_freeinference.py` rebuilds it from the weeks in `data/freeinference_agentic/`, which `frozen/oracle_scripts_staging/c28_users/fetch_freeinference.sh` downloads. A rebuild does not match the checksum the campaigns pinned, so keep this copy | no: `data/` is ignored |
| `frozen/engine_fa3fix_20261122/`, `engine_loadhold_20261126/`, `engine_unified_20261126/`, `engine_unified_po_20261127/` | The engine copies the arms ran on: `python/` of the tree and `changes_vs_HEAD.patch`. The two unified copies have a `README.txt`; the record's "Engine copies" describes all four | no |
| `frozen/oracle_scripts_staging/c28_users/` | The launcher `run_campaigns.sh`, `compare_arms.py`, `arm_checks.sh`, `figs.sh`, `plot_arms.py`: the only copies. The arm checks' figure step also needs `frozen/oracle_scripts_staging/c27_programs/adapt_runs.py` and `c26_ec/`, which exist only there too | no |
| `frozen/impl_unified_{A,B,base,merged}/` | The implementers' working copies, 79 MB each. `impl/merge.py` and the checks in `impl/A/` and `impl/B/` read them (§6) | no |
| `paper/icml_agent_cache_2027.zip` | The ICML paper sources; `sections/design.tex` predates this design (§6) | yes |

## 4. The code

The build is on `main` (`1f68567e93`, "new design"): 35 modified and 8 new files under `python/` and `test/`.

**Every new rule sits behind a switch that is off by default**, with one exception that touches the current design
itself:
- On `main`, the SSD cleaner re-checks a page group's file times before deleting it, and keeps a group touched since
  its scan, whenever `SGLANG_HICACHE_NIXL_SKIP_STORED_WRITES` is on. That switch is on in every arm, current design
  included.
- `engine_fa3fix_20261122` and `engine_loadhold_20261126`, on which `ec_full` and `ec_full_load` ran, have no such
  re-check.
- `engine_unified_20261126` turned it on only with the touch or retire switch.

So `ec_full`'s settings on a copy of `main` are not the recorded current design. Its switches-off smoke (§5.5) may log
`HICACHE_EVT l3_kept` lines.

**The switches-off check.** With every switch off, the prefetcher logged the same 40,628 lines and gave the same
48,226 answers as the code before the change, over 240 random scenarios. That was measured on the Fetch and Price
half before the merge (`frozen/impl_unified_A`, 2026-11-27 00:33Z, `impl/A/fix/equivalence_after_fixes.out`; the check
is `impl/A/checks/test_switches_off_equivalence.py`). `frozen/engine_unified_20261126/README.txt` lists the check
among those on that copy, but no output of a run on the merged code or on `main` is on record. `main`'s tie fix
(below) changes what a queued turn's registration logs, so a rerun there is expected to differ (derived from the code,
not run).

New modules:

| File | Action | What |
|---|---|---|
| `python/sglang/srt/managers/scheduler_components/prefill_load_hold.py` | Fetch, GPU tier | The load hold: a prefill batch waits while its host-to-GPU copy lands, up to N decode steps |
| `python/sglang/srt/managers/scheduler_components/admission_pass_over.py` | Preempt, GPU room | Behind a turn refused for room, admit up to 8 later turns that fit (built, off) |
| `python/sglang/srt/mem_cache/next_turn_meter.py` | Price | Measures the queue and the host pool for the prices; builds the prices line |
| `python/sglang/srt/mem_cache/next_turn_prices.py` | Price, Fetch | The price board (c, mu, kappa and lambda, each read off one queue), the estimators the priced decisions read, and the read-or-recompute quote |
| `python/sglang/srt/mem_cache/next_turn_switches.py` | Fetch, Price | The prefetcher's eight switches, read once per prefetcher. The hold's and the pass-over's switches are read in `scheduler.py`; the Retain switches are read in `unified_radix_cache.py` and `storage/nixl/nixl_utils.py` and resolved in `storage_retention.py` |
| `python/sglang/srt/mem_cache/storage_retention.py` | Retain, SSD | Track stored pages, skip ended sessions' writes, retire their pages |

Switches, as the arms set them (`campaign40/settings.env` and `queue.txt`):

| Set | Switches |
|---|---|
| The hold | `SGLANG_HICACHE_PREFILL_LOAD_HOLD_STEPS=16` |
| The cache rules | `SGLANG_HICACHE_NEXT_TURN_MEASURED_PRICES=1`, `..._NEXT_TURN_LATENESS_WEIGHT=1`, `..._NEXT_TURN_READ_LINE=1`, `..._NEXT_TURN_HOLD_QUANTILE=1`, `..._NEXT_TURN_FREE_EMPTY_LOOKUPS=1`, `SGLANG_HICACHE_STORAGE_TRACK_STORED=1`, `SGLANG_HICACHE_STORAGE_SKIP_ENDED_WRITES=1`, `SGLANG_HICACHE_NIXL_TOUCH_INTERVAL_S=300`, `SGLANG_HICACHE_NIXL_RETIRE_ENDED_PAGES=1`, `SGLANG_LOG_HICACHE_PRICES_INTERVAL=10`; on the queue line `--hicache-storage-next-turn-price-learning off` and `--radix-eviction-policy-config` with `"queued_order":"farthest"` |
| Pass-over (campaign 44 only) | `SGLANG_PREFILL_PASS_OVER_LOOKAHEAD=8` |
| Built, never run on the GPU | `..._NEXT_TURN_RECOMPUTE_BY_PRICE`, `..._NEXT_TURN_RECOMPUTE_WHEN_STARVED`: they lose in every simulated setting (`sim/POLICY_RESULTS.md`) |
| In every arm, current design too | campaign 34's four engine fixes (two on SSD writes, a read hold on the write backlog, a read retry): `SGLANG_HICACHE_NIXL_SKIP_STORED_WRITES=1`, `SGLANG_HICACHE_STORAGE_WRITE_COALESCE_PAGES=128`, `SGLANG_HICACHE_STORAGE_READ_HOLD_WRITE_TOKENS=50000`, `SGLANG_HICACHE_NEXT_TURN_ROOM_RETRY=1`; and the host-census log, `SGLANG_LOG_HICACHE_HOST_CENSUS_INTERVAL=10` |

**Which copy each arm ran:**
- `ec_full`, campaigns 35 to 38: `frozen/engine_fa3fix_20261122`.
- Campaign 39 (`ec_full_load`, the hold alone): `engine_loadhold_20261126`.
- The `unified` arms of campaigns 35 and 38, and campaigns 40 to 43 and 45: `engine_unified_20261126`.
- Campaign 44: `engine_unified_po_20261127`. It adds the pass-over and the fixes of the scheduler review
  (`impl/REVIEW_SCHED.md`): a false leak assert under the strict memory check, and the hold's size test, which summed a
  counter it never reset.

**`main` is not exactly the code that ran.** It also orders turns first seen in one scheduler tick by their own
arrivals under `queued_order farthest`; no arm has run that order. The review judged that its fixes do not change what
campaigns 39 to 43 measured, apart from two behaviours that are part of the design as run
(`frozen/engine_unified_20261126/README.txt`):
- 0.3 % of holds were sized by the stale counter;
- the 8 % of arrivals that share a tick in campaign 40 fell back to LRU order.

With the cleaner re-check above, that is why a new result should come from a frozen copy of `main` (§5.4, §5.5).

## 5. Steps

### 5.1 Bring the box back

**Status:** redo after every host restart
**Goal:** a running container, a free GPU, a free port and a known SSD, so the later steps can run.
**Runs on:** host, as `wanhr`
**Touches:**
- starts the container `sglang_hicache`;
- the last block empties `results/.current_run`, which git tracks. So do `results/.run_campaigns.pid` and
  `results/c35_runner.log`, which each launch rewrites, so `git status` shows them changed after any run.
**Takes:** 2 min (estimate); GPU idle

```bash
# host: start the container the launcher runs servers and clients in
docker start sglang_hicache && docker ps --filter name=sglang_hicache --format 'container: {{.Status}}'
```
-> prints `sglang_hicache` (from `docker start`), then `container: Up ...`.

```bash
# host: the GPU unit and its memory, the server port, any launcher and the SSD, each labelled (works in bash and zsh)
echo "gpu: $(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader)"
ss -Hltn 'sport = :30000' | grep -q . && echo "port 30000: in use" || echo "port 30000: free"
echo "launchers running: $(pgrep -fc '[r]un_(baselines|campaigns)\.sh')"
echo "ssd used: $(df --output=pcent /mnt/ssd | tail -1); baseline store: $(ls -A /mnt/ssd/baselines | wc -l) entries"
```
-> prints the GPU's UUID with `0 MiB`, `port 30000: free`, `launchers running: 0`, an SSD share and
`baseline store: 0 entries`.
- On 2026-11-30 the GPU was `GPU-e68a287a`, not the campaigns' `GPU-b1c6de25`.
- The SSD was 87 % used: the last arm's 1.9 TiB (2.1 TB) store in `/mnt/ssd/hicache_l3`, which the launcher wipes at
  the next arm's boot.

**If the GPU, the port or a launcher is busy:** stop it before the next block. The stop script finds its server
through `results/.current_run`, and a running launcher reads that file when its arm ends.
- Find what holds it:
  `ps -eo pid,args | grep "[r]un_campaigns\|[s]glang.launch_server\|[r]un_baselines\|[v]llm serve\|[l]mcache server"`.
- Our launcher, its client and its server run as root in the container. Stop them there, with the `Stop:` line of
  `frozen/oracle_scripts_staging/c28_users/run_campaigns.sh` run in the container:
  `docker exec sglang_hicache bash -c 'pkill -f "[r]un_campaigns.sh"; pkill -f "[r]eplay_programs.py"; pkill -f "[i]ostat -dxt vdc"; bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh'`.
- A baseline launcher or vLLM server: stop it as `BASELINES_HANDOFF.md` §4.1 says.

```bash
# host: forget the last run, but only when the GPU, the port and the launchers are free
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && ! ss -Hltn 'sport = :30000' | grep -q . && ! pgrep -f '[r]un_(baselines|campaigns)\.sh' > /dev/null && : > /home/wanhr/sglang/agent_cache/results/.current_run && echo "current run cleared" || echo "not cleared: the GPU, port 30000 or a launcher is busy"
```
-> prints `current run cleared`.

**Expected result:** container up, GPU empty, port free, no launcher, current run cleared.
**If it differs:** `not cleared`: go back to the stop lines above. A non-empty baseline store: see §5.6 before any arm.
**Expected lessons:** the host is preemptible and may come back on another H200 unit (on 2026-11-24 once on the same
unit, once on another). The arms of a comparison must share
a unit, or the difference must stand well above what a unit alone can do (§5.6).

### 5.2 Run the unit tests of the new code

**Status:** the recorded sweep ran 2026-11-27 05:31Z to 06:04Z (`impl/dir_fixes_worktree.txt`,
`impl/tests_*_fixes.txt`), before the tie fix and a formatting pass that are now on `main`; on `main`'s code only the
tie fix's own test is recorded (`impl/TESTS.txt`). Redo after any change
**Goal:** know the new components and their scheduler wiring pass before an engine copy is frozen.
**Runs on:** host, with the container running (§5.1): the block runs the tests in `sglang_hicache` through
`docker exec`, CPU only (the GPU is hidden with `CUDA_VISIBLE_DEVICES=9`)
**Touches:** read-only
**Takes:** about 1 min for these three files (measured 2026-11-27: 10 to 12 s each); the whole `test/registered/unit`
tree about an hour (estimate); GPU free for other work

```bash
# host: the hold, the pass-over and their wiring in the scheduler, in the container, with the GPU hidden
docker exec -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES=9 sglang_hicache bash -c 'cd /sgl-workspace/sglang && nice -n 12 python3 -m pytest -q -p no:cacheprovider test/registered/unit/managers/scheduler_components/test_prefill_load_hold.py test/registered/unit/managers/scheduler_components/test_admission_pass_over.py test/registered/unit/managers/test_scheduler_hicache_events.py 2>&1 | tail -2'
```
-> the last line reads `N passed` with no `failed`. On 2026-11-27 the files gave 5, 7 and 14 passed
(`impl/tests_managers_fixes.txt`).

**Expected result:** no failures.
**If it differs:** `ModuleNotFoundError` means the container's `sglang` points elsewhere. In the container, run
`python3 -c "import sglang, os; print(os.path.dirname(sglang.__file__))"`; it should print
`/sgl-workspace/sglang/python/sglang`. For whole folders, see `impl/run_tests_tree.sh` and `impl/run_dir_tree.sh`.
**Expected lessons:** with the GPU hidden, 18 of the 357 test files the records cover fail on the old tree and the new
one alike, mostly because they need a GPU. The tree's other 414 test files (`layers/`, `models/`, `multimodal/`,
`spec/` and more) have no record, so a whole-tree run cannot tell their failures from new ones.
- 11 in `mem_cache/`: `test_decode_retraction_backup.py`, `test_hicache_pp_sync_drain.py`, `test_mamba_unittest.py`,
  `test_pp_prefetch_ticket.py`, `test_radix_cache_unit.py`, `test_rust_tree_core.py`,
  `test_rust_tree_core_integration.py`, `test_swa_unittest.py`, `test_umbp_store.py`,
  `test_unified_radix_cache_unittest.py`, `test_unified_radix_lock_ref.py`.
- Seven elsewhere: `managers/test_disagg_idle_step_counters.py`, `managers/test_hisparse_unit.py`,
  `test_cuda_vmm_utils.py`, `utils/test_weight_checker.py`, `utils/test_weight_checker_comparator.py`,
  `function_call/test_kimik3_structural_tag.py`, `model_executor/runner_utils/test_graph_pool_borrow.py`.
- A failure is new only where a file's summary differs from `impl/dir_fixes_worktree.txt` or `impl/tests_*_fixes.txt`
  (`impl/tests_*_worktree.txt` where a folder has no fixes file).

### 5.3 Redraw the paired tables and figures

**Status:** done 2026-11-27; redo after a new arm (add it to `update.sh` first)
**Goal:** `results/compare_unified/<setting>/compare_arms.out`, the per-setting figures and `summary.png`.
**Runs on:** host, with the container running (§5.1): `update.sh` draws the figures in it
**Touches:** rewrites the files in `results/compare_unified/`
**Takes:** about 2 min (estimate); no GPU

```bash
# host: pair every arm of each setting with the current design and redraw the figures and the summary
bash /home/wanhr/sglang/agent_cache/results/compare_unified/update.sh 2>&1 | grep "^== "
```
-> prints `== A_128u_160g: 7 arms`, `== B_cleaner50: 3 arms`, `== C_112g: 2 arms`, `== D_64u_88g: 2 arms`. The grep hides
the figure steps, which run in the container: a stopped container or a `figs.py` traceback still gives these four
lines. Check them with
`ls -l --time-style=+%FT%T /home/wanhr/sglang/agent_cache/results/compare_unified/summary.png /home/wanhr/sglang/agent_cache/results/compare_unified/*/timeline.png`:
five files stamped with this run's time.

```bash
# host: the whole design at setting A against the current design
grep '^ec_full  *unified_load  ' /home/wanhr/sglang/agent_cache/results/compare_unified/A_128u_160g/compare_arms.out
```
-> prints one line reading `ec_full unified_load | 15560 619 | 10.97 9.18 | -1.79 [-2.00, -1.60] | 61.9%` (column
spacing aside).

**Expected result:** the four settings' means and paired differences equal §2.
- An interval end can differ by 0.01 to 0.02. `compare_arms.py` draws all the pairs of a folder from one generator
  seeded once, the first arm's pairs first, then the second arm's, and so on. So an arm appended to a setting's string
  moves the interval of every pair that does not include the folder's first arm. At A that arm is `ec_full_c34`, so
  the `ec_full` pairs of §2 move: on a copy with one more arm, `ec_full unified_load` read [-1.99, -1.59] (measured
  2026-11-30).
- The record's own tables were drawn in the campaign folders and differ the same way.
**If it differs:** a missing arm means its folder's `manifest.txt` lacks the label. `update.sh`'s `SETS` has one string
per setting: its folder, the campaign its `settings.env` comes from, then `label campaign arm` entries. An entry in
another order is skipped without a message.
**Expected lessons:** the figures are drawn in the container's Python; the host's `python3` has no matplotlib.
- **A new arm needs a new compare label:** `unified_load` is already campaign 40's label at setting A. Keep
  `unified_load` on the queue line, which the pre-flight looks up by that name, and give the new label in
  `update.sh`'s entry.
- **It needs three entries:** a `|<label> <NEW> unified_load` entry (label, campaign folder, queue label, in that
  order) at the end of its setting's string in `update.sh`'s `SETS`, not a new string: a second string for a setting
  rewrites its manifest with that arm alone. Then its label and colour in `figs.py`'s `STYLE` and `summary.py`'s
  `ARMS`. `figs.py` leaves out any label it does not style, without a message; the A figures omit `ec_full_c34`.
- **The launcher's figure check reports FAIL for these labels.** `arm_checks.sh` does so because its figure set does
  not know them.
- **At setting D, `storm_cause_<label>.out` fails too,** for the baseline as well (campaigns 36 and 43). Its default
  window, 3,600 to 6,600 s, starts at the end of the 1 h run, so it divides by zero.
- Neither is a run fault.

### 5.4 Freeze the current code as an engine copy

**Status:** not done for `main`'s code; do it before any new arm
**Goal:** an engine copy of `python/` the launcher can boot, so an arm runs on fixed code while the tree changes.
**Runs on:** host
**Touches:** creates `frozen/engine_<NAME>/` (about 110 MB, `__pycache__` included); the tree is read only
**Takes:** under 1 min (estimate); no GPU

`<NAME>` names the copy by what it holds and the date, for example `main1f68_20261201`.

```bash
# host: copy python/ of the working tree into a new engine folder, with the diff against HEAD and the untracked files beside it
cd /home/wanhr/sglang && test ! -e agent_cache/frozen/engine_<NAME> && mkdir agent_cache/frozen/engine_<NAME> && cp -a python agent_cache/frozen/engine_<NAME>/python && git diff HEAD -- python > agent_cache/frozen/engine_<NAME>/changes_vs_HEAD.patch && git ls-files --others --exclude-standard -- python > agent_cache/frozen/engine_<NAME>/untracked_vs_HEAD.txt && echo "frozen: $(du -sh agent_cache/frozen/engine_<NAME> | cut -f1); uncommitted diff lines: $(wc -l < agent_cache/frozen/engine_<NAME>/changes_vs_HEAD.patch); untracked files: $(wc -l < agent_cache/frozen/engine_<NAME>/untracked_vs_HEAD.txt)"
```
-> prints `frozen: 111M; uncommitted diff lines: 0; untracked files: 0` when the tree equals `main` (2026-11-30;
`cp -a` copies the tree's `__pycache__` folders too, 77 MB without them).

**Expected result:** `frozen/engine_<NAME>/python/sglang/` exists.
**If it differs:** nothing printed means `test ! -e` stopped it, because the name is taken. Pick another name; a
frozen copy is never overwritten.
**Expected lessons:** frozen copies are records. Fix in `python/`, freeze a new copy, and never edit a copy an arm ran
on. Write a `README.txt` in the copy saying what it holds.

### 5.5 Pre-flight the copy

**Status:** done for `engine_unified_20261126` (`campaign40/preflight.log`) and for the pass-over copy
(`campaign44/`); not done for a copy of `main`
**Goal:** before any 2 h arm, know three things: the copy's tests pass, tiers serve exact KV with every switch on, and
10 minutes under load run without error.
**Runs on:** host, GPU free, inside `tmux` or `screen`: the script holds the terminal for about 40 min. If the
terminal drops, the script dies mid-stage and leaves its server on the GPU.
**Touches:**
- creates `results/<NEW>/` with a copy of the pre-flight script and its logs;
- creates three run folders beside it in `results/` (`..._H30` for the tier check, `..._H48` for each smoke);
- boots servers on port 30000, rewrites `results/.current_run` and wipes the SSD store.
**Takes:** about 40 min (estimate: unit tests, a tier check, two 10-minute smokes with boots); GPU busy

`<NEW>` is the new campaign folder, the next free number, for example `campaign46`
(`ls -d /home/wanhr/sglang/agent_cache/results/campaign4*`). `<NAME>` is §5.4's. The folder is for setting A; for
B, C or D see §5.6 first.

```bash
# host: the new folder with campaign 40's settings (every switch of the whole design) and its arm on the new copy
cd /home/wanhr/sglang/agent_cache/results && test ! -e <NEW> && mkdir <NEW> && cp campaign40/settings.env <NEW>/ && grep '^unified_load ' campaign40/queue.txt | sed 's/engine_unified_20261126/engine_<NAME>/' > <NEW>/queue.txt && echo "queue engine: $(grep -o 'engine_[A-Za-z0-9_]*' <NEW>/queue.txt)"
```
-> prints `queue engine: engine_<NAME>`.

The pre-flight sorts `settings.env` by name. Campaign 40's eleven switches go to the switches-on smoke only, and the
script stops (`STOP: expected 11 new switches`) unless all eleven are there. Every other line, a new switch included,
goes to both smokes. So pre-flight with campaign 40's `settings.env`, and take a switch out only afterwards, for the
arm, as campaign 45 did. For a new switch, write the script copy with the next block's `sed` alone, add the switch to
the copy's list of new switches and raise its expected count to match, then run it.

```bash
# host, inside tmux or screen: campaign 40's pre-flight, pointed at the new folder so campaign 40's logs stay as recorded (about 40 min)
cd /home/wanhr/sglang/agent_cache/results && sed 's#results/campaign40#results/<NEW>#' campaign40/preflight_unified.sh > <NEW>/preflight_unified.sh && bash <NEW>/preflight_unified.sh engine_<NAME> >> <NEW>/preflight.log 2>&1; echo "pre-flight exit: $?; last line: $(tail -1 <NEW>/preflight.log)"
```
-> prints `pre-flight exit: 0; last line: ... pre-flight passed for frozen/engine_<NAME>`.
- Campaign 40's last run ended so (measured 2026-11-27). That run was the switches-on smoke alone, rerun after the full
  run had stopped on a traceback at shutdown, which the script no longer counts.
- A `STOP` line names the stage that failed. After a failed tier-check boot it also carries the boot log's last error
  lines. After a failed smoke boot it only names the boot log, `<NEW>/preflight_smoke_off_boot.log` or
  `<NEW>/preflight_smoke_on_boot.log`: read that file.

**Expected result:** every stage passes, and the smoke with every switch on logs `HICACHE_EVT load_hold` lines and no
traceback before "Gracefully exiting".
**If it differs:**
- A traceback at shutdown after the client's summary is not a run fault; only tracebacks before "Gracefully exiting"
  count.
- **A unit-test failure on the copy that also fails on `main` is not new, but the script stops there and runs no GPU
  stage.** To go on, give the copy in `<NEW>` the `PREFLIGHT_SKIP` option of `campaign44/preflight_passover.sh`
  (pytest `-k "not NAME"`). Rerun it with the test named, and say so in the folder's README.
- **If only the switches-on smoke failed,** rerun that smoke alone, from `results/`:
  `bash <NEW>/preflight_unified.sh engine_<NAME> smoke_on >> <NEW>/preflight.log 2>&1`. It takes about 13 min
  (measured in campaign 40).
**Expected lessons:** campaign 40's first boot stopped at argument checking, before any GPU hour was lost. The
pre-flight exists for that.

### 5.6 Run a new arm against the recorded baseline

**Status:** not started for `main`'s code
**Goal:** one 2 h arm of a changed design, paired with the recorded current design of the same setting.
**Runs on:** host, after §5.5 passes
**Touches:**
- `results/<NEW>/`: `manifest.txt`, `launcher.log`, `END`, `inputs.sha256`, `scripts_at_launch.tgz`,
  `driver_<label>_*.log`, `iostat_vdc.log`, `chain_multi.log`, `compare_arms.out`, `figs.log`, `checks/`;
- the shared `results/c35_runner.log`, `results/.run_campaigns.pid` and `results/.current_run`;
- one run folder `results/<date>_three_tier_wc_...`, and the arm checks' figure set `results/compare_c<nn>_designs/`
  with a copy of the run. Both `server.log` copies are 48 to 56 MB after a 2 h arm, over the 25 MB of §8, and 22 to
  23 MB at setting D (measured);
- wipes `/mnt/ssd/hicache_l3` at the boot, and only that store; the GPU and port 30000.
**Takes:** 2 h 5 to 2 h 8 min an arm (measured 2026-11-27); GPU busy
- From `LAUNCH` to `DONE` took 2 h 3.5 to 2 h 5 min.
- Up to 2.5 min of weight reading comes before the `LAUNCH` line (8 s with a warm page cache, 87 and 103 s right after a 2 h arm; 145 and 148 s on
  the first launch after a host restart, measured), and under 1 min of checks after `DONE`.
- Setting D takes about 1 h 3 min to `DONE`.

**Which baseline and folder.** The baseline is the recorded current design of the setting. Do not rerun it (the
author's standing instruction).

| Setting | Baseline | Settings and arm line from |
|---|---|---|
| A | campaign 35's `ec_full` | campaign 40 |
| B | campaign 38's `ec_full` | campaign 41 |
| C | campaign 37's `ec_full` | campaign 42 |
| D | campaign 36's `ec_full` | campaign 43 |

- For B, C or D, make a folder the same way as §5.5, from the campaign in the last column: its `settings.env` and its
  `unified_load` line. Use one folder per setting.
- Pre-flight the copy from a setting-A folder (§5.5) whatever the setting: the copy is the same. B's line ends with
  cleaner marks of 50/40 %, which override the smokes' 3/2 % on the server's command line, so a B folder's
  switches-on smoke would run no cleaner pass and still pass.
- Setting B's cleaner marks are the last flag of that queue line, not in `settings.env`, which equals campaign 40's.
  Its `run.txt` still prints `l3_cleaner_pct=90,80`; the server log's `HiCacheL3Cleaner started` line shows
  `high=50.0% low=40.0%`.
- Keep the queue line's label `unified_load`: the pre-flight finds the line by it. Give the arm its new label in
  `update.sh`'s entry when you pair it (§5.3).

**Before the launch:**
- Pin the inputs to the baseline's, so the launcher refuses an arm whose trace or scripts differ from what campaign 35
  ran: `cp /home/wanhr/sglang/agent_cache/results/campaign35/inputs.sha256 /home/wanhr/sglang/agent_cache/results/<NEW>/`.
  On 2026-11-30 all eight files still matched. The launcher checks them in the container; the trace's path in the file
  is the container's.
- The SSD cleaner's 90/80 % marks are shares of the whole `/mnt/ssd` volume, and the launcher wipes only
  `/mnt/ssd/hicache_l3`. So `ls -A /mnt/ssd/baselines` must print nothing. A baseline arm (`BASELINES_HANDOFF.md`
  §4.4) leaves its store there, 1.4 to 1.7 TiB after the LMCache arms (measured), and `chain_multi.sh` does not empty
  it. A fuller volume brings the cleaner forward: from minute 88 to minute 50 cost 0.77 s at A (campaign 38 against
  35). A leftover baseline store does more: with 1.4 to 1.7 TiB there (as `du -sh` prints it; 61 to 72 % of the volume by the
  launcher's `df`), the 90/80 % marks start the cleaner once the SGLang store holds 0.4 to 0.7 TB and cut it to 0.2 to
  0.5 TB at each pass, against 1.0 to
  1.2 TB at setting B (derived). Empty it as `campaign35/chain.sh` did, which destroys the baseline store:
  `docker exec sglang_hicache bash -c 'find /mnt/ssd/baselines -mindepth 1 -delete'`.

```bash
# host: start the launcher on the folder (weights warmed at each launch, the arm's checks after it)
setsid nohup bash /home/wanhr/sglang/agent_cache/results/campaign35/chain_multi.sh <NEW> >> /home/wanhr/sglang/agent_cache/results/<NEW>/chain_multi.log 2>&1 < /dev/null &
```
- Watch `tail -F /home/wanhr/sglang/agent_cache/results/<NEW>/launcher.log` until it shows the arm's `LAUNCH` line.
  That takes 1 to 4 min (measured 2026-11-27): the weights are read and the launcher checks its inputs first, and the
  server's 2-min boot follows the line.
- The file appears with that line, so `tail -f` would exit at once; `-F` waits. If the line never appears, a `STOP`
  line in `<NEW>/chain_multi.log` or the end of `results/c35_runner.log` says why.
- `chain_multi.sh` deletes the folder's `END` when it starts, so mark the queue complete only after the `LAUNCH` line.
  Otherwise the launcher waits for more lines after the arm.

```bash
# host: after the LAUNCH line: let the launcher exit once the folder's queue is done
touch /home/wanhr/sglang/agent_cache/results/<NEW>/END && echo "END set"
```
- Stop the launcher early, only for an error (the author's rule), with §5.1's `docker exec` line. `chain_multi.sh` then
  exits on its own.

**Expected result:** `launcher.log` ends with `C46 ALL DONE <time>`, just after
`C46 unified_load DONE ... requests ~17,600 errors 0` (17,636 in campaign 40, measured; about 8,400 at setting D,
8,363 in campaign 43; the `C46` prefix follows the
folder's number). `<NEW>/manifest.txt` has one line.
**If it differs:**
- The launcher stops an arm whose client ended with errors on over 1 % of its requests. It writes a `STOP` line naming
  the driver log (`results/<NEW>/driver_<label>_<time>.log`); read it and the run folder's `server.log`.
- `checks/arm_checks_<label>.log` exists only for an arm that reached `DONE`. `checks/arm_checks_ALL.log` ("no ALL in
  ... manifest.txt") and `chain_multi.log`'s "checks for ... ALL: 0 ok, 0 failed" come from the launcher's
  `ALL DONE` line and are harmless.
**Expected lessons:** pair the new arm with the recorded baseline: add it to `update.sh`'s `SETS` and run §5.3.
- The GPU unit has changed since the baselines ran (§5.1). On our engine the units checked so far agree: the +0.01 s
  repeat of §2 (GPU-0f61782e, then GPU-b1c6de25), and median cold prefill and decode per token within 0.7 % across
  GPU-0f61782e and GPU-36746535 (`results/campaign34/checks/gpu_unit.out`). On vLLM, GPU-42ffbe53's mean cold
  prefill was 13 to 16 % higher than on two other units, so a new unit can differ. On GPU-dfe98332 (in use since
  2026-12-01) campaign 46 measured 1.6 % fewer requests a minute than GPU-b1c6de25 at setting A, decode steps 1 to 2 %
  slower under load, and +0.70 s of saturated TTFT with the same mechanisms (`results/campaign46/README.txt`). A difference well above 0.1 s on a
  new unit can be read with that caveat; a smaller one needs one baseline arm on the new unit, which is the author's
  call.
- A change to the trace or to a pinned script in `scripts/` (`start_server.sh`, `stop_server.sh`, `start_programs.sh`,
  `replay_programs.py`, `program_trace.py`, `gap_hints.py`, `program_summary.py`) needs a new folder without the
  copied pin; the launcher then pins the new inputs at its first launch. If the change alters the requests or the
  server, the recorded baselines no longer pair like for like.

## 6. Open items

Each item says what is known and what would settle it. Sources: `OPEN_ITEMS.md` §8 and `results/campaign35/DECISIONS.md`
findings.

**The design, not built:**
- **The price of host room is too low at saturation.**
  - Measured lambda is 1e-8 to 7e-7 per token-second, against the fixed 5e-5.
  - Staged reads land 6.3 s before admission, and seven pins reached the 600 s safety release.
  - The fix in the design: price a displaced copy by K0 = min(read stall, recompute), weighted by the chance the read
    fails.
  - Campaign 45 shows the low price costs SSD reads and host room, not mean TTFT, at setting A.
- **No drop time for a staged copy.** Under a falling hazard the model needs one (`PROOFS.md`, Theorem 3 b).
- **The prefill pass could start before its copy has landed** (Proposition 23). The hold starts it at the first decode
  step after landing, about 26 ms later per held turn: 0.01 to 0.03 s of mean TTFT (derived), below what a pair
  resolves.
- **The SSD cleaner's scan runs in the scheduler's process.** Decode intervals are 17 to 39 % longer for the 11 s of a
  pass (measured).

**Measured, not explained:**
- **The cache rules cost +0.16 to +0.22 s on top of the hold in minutes 50 to 70** (campaigns 40 and 45 against 39),
  while alone they gain there.
  - It is not the measured price (campaign 45).
  - The candidates are the read line, price learning off, the order among queued turns, and the Retain switches.
  - One arm per candidate at setting A would separate them, at about 2 h 5 min each. Run them on
    `engine_unified_20261126`, with campaign 40's line and `settings.env` and one candidate changed, as campaign 45
    did. For price learning, start from campaign 45's line and `settings.env` instead and set
    `--hicache-storage-next-turn-price-learning harm` there: with `SGLANG_HICACHE_NEXT_TURN_MEASURED_PRICES=1`, any
    price learning but `off` stops the server at boot. On a copy of `main` the arms would also carry `main`'s tie order, which campaigns 39 and 40 did not run,
    and its cleaner re-check, which campaign 39 did not run (campaign 40 had it through its touch and retire
    switches; on `main` it stays on without them, through `SGLANG_HICACHE_NIXL_SKIP_STORED_WRITES`, §4).

**Decisions for the author:**
- **Keep the admission pass-over?** It ties on the mean, lowers the median and raises p99. It is off by default.
- **Delete `frozen/impl_unified_{A,B,base,merged}`** (4 x 79 MB)? `impl/merge.py`, `impl/A/REPORT.md`,
  `impl/B/REPORT.md` and §4's switches-off check (`impl/A/checks/test_switches_off_equivalence.py`) read or cite them.
  Deleting them leaves the merge and that check unrepeatable as recorded.
- **Copy the launcher and the analysis scripts from `frozen/oracle_scripts_staging/` into `scripts/`?** A fresh clone
  cannot rerun or re-pair anything without them (§3).

**Engine behaviour worth knowing, pre-existing or minor:**
- `pause_generation(mode='retract')` followed by a weight update with a flush asserts while a host-to-GPU load ack is
  pending. This happens with or without the hold.
- Prefill timing stats include a hold's decode steps. Only switches that are off read them.

**Writing:** the ICML paper draft (`paper/icml_agent_cache_2027.zip`) has not been updated for this design.
- Its `sections/design.tex` (21 KB) predates it.
- The intro, the abstract (the template's text), the evaluation, related work and the conclusion are stubs, and the
  motivation is notes.
- `DESIGN.md`, `PROOFS.md` and the deck are the sources.
- The deck's results slide said "14 to 26 %"; the right range is 16 to 26 % (§2). Its footer also described the
  means wrongly (they are over the requests each arm and the current design both sent). Its speaker notes gave 21 %
  at setting D (20 %), and set the cache rules on top of the hold against the simulator's figure for the rules alone.
  The plan slide said each pair counts the first 110 minutes, which is wrong for setting D's 1 h runs (the cut is
  600 s before the end).
- The sources, `results/design_unified_1126/deck/project/slides/results.html` and `plan.html`, are corrected and
  were republished to the deck on 2026-11-30 (version 52; each file at its served path, `project/slides/<file>`,
  root `results/design_unified_1126/deck`).
- The standings slide, `stands.html`, was updated on 2026-12-01 with campaign 30's TokenCake rerun and Continuum's
  lower bounds and republished as version 58 (`BASELINES_HANDOFF.md` §5). Versions 53 to 57 came from elsewhere and
  include a `bridge.html` slide that `results/design_unified_1126/deck/` does not hold.

## 7. Traps

- **One launcher at a time, and appending a line to a running launcher's `queue.txt` launches it.** The launcher
  re-reads every queue after each arm (§5.6).
- **An arm refuses to start once the trace or a pinned script changed** (`inputs.sha256`). The engine folder is not
  pinned, so an engine change runs in the same folder, while a client change needs a new folder (§5.6).
- **Frozen copies are never edited** (§5.4).
- **The launcher, its client and its server run as root in the container.** `pkill` from the host cannot stop them,
  and `stop_server.sh` refuses to run outside it. Use §5.1's `docker exec` line.
- **`pkill -f` with a pattern that matches your own command line kills your shell.** Use the bracket form
  (`"[r]un_campaigns.sh"`).
- **Serve on 127.0.0.1** (`--host 127.0.0.1` on every queue line). The start script binds 0.0.0.0 with no key, and an
  outside call once drained two arms.
- **Read medians with care:** at setting C the whole design raises the median while it cuts the mean and the tail
  (§2).
- **After a host restart:**
  1. Do §5.1, and empty `/mnt/ssd/baselines` if a baseline arm ran.
  2. Relaunch with §5.6's `chain_multi.sh` command. It deletes `END` again, so touch `END` again after the new
     `LAUNCH` line (§5.6); otherwise the launcher idles after the arm. The launcher skips the arms in its manifest and
     reruns the interrupted arm from its start.
  3. Delete the interrupted attempt's run folder, its driver log, and its lines in `<NEW>/launcher.log`,
     `<NEW>/chain_multi.log` and `results/c35_runner.log`. Rewrite those files in place, not with `sed -i`: the
     relaunched `chain_multi.sh` and launcher hold the last two open.
  4. Note it in the folder's README. This is the author's instruction.
- **Only some large files are `.xz` in a fresh clone:** the 72 files over 25 MB that commit `1f68567e93` added.
  Larger files added before it, up to 88 MB, are tracked as they are. Restore the `.xz` ones with
  `scripts/restore_large_files.sh` (§8).

## 8. Layout and hygiene

- **Folders:** one campaign folder per switch set and setting (`results/campaign<nn>/`), except campaigns 35 and 38,
  which hold both `ec_full` and `unified`; one run folder per arm. The
  record for all of them is `results/campaign35/DECISIONS.md`, and each folder's `README.txt` logs its events.
- **What git ignores:** `*.out`, `*.pdf`, `*.npz` and `inputs/` (root `.gitignore`), `data/` (`agent_cache/.gitignore`)
  and `frozen/` (`.git/info/exclude`). So the paired tables, the trace, the engine copies,
  `results/design_unified_1126/inputs/` and the simulator's `req.npz` run outputs under `sim/referee/runs/` live on
  this host only (§3).
- **Large files:** files over 25 MB that commit `1f68567e93` added are stored as `<file>.xz`.
  - There are 72, listed in `large_files.sha256`.
  - One already compressed file is tracked as it is:
    `results/design_unified_1126/agents/ev_fetch/extracts/trace_compact.jsonl.gz` (28 MB).
  - The originals stay on disk, ignored through `agent_cache/.gitignore`.
  - In a fresh clone, `bash agent_cache/scripts/restore_large_files.sh`, run from the repo root, restores and checks
    them.
  - New result files over 25 MB, such as an arm's two `server.log` copies (§5.6), need the same treatment before a
    push (GitHub refuses files over 100 MiB): `xz -k` the file, add `/<path under agent_cache>` to
    `agent_cache/.gitignore`, and from the repo root append `sha256sum agent_cache/<path>` to
    `agent_cache/large_files.sha256`, the form `restore_large_files.sh` reads. The author commits the `.xz`.
- **Committed on 2026-11-30** (`3648e1c6e6`): this file and `BASELINES_HANDOFF.md`, `results/compare_c30_baselines/`
  and `scripts/c30_baseline_figures.py`, 5 added lines in `results/campaign30/DECISIONS.md`, and the corrected deck
  slides `results/design_unified_1126/deck/project/slides/results.html` and `plan.html`. The same day's later
  correction for Continuum's unanswered requests is not yet committed, including this file's edits to its §3 row for
  `results/compare_c30_baselines/` and to these lines (`BASELINES_HANDOFF.md` §3).
- **Process:** the author commits; leave changes in the working tree and list them. Report times in ET; records keep
  UTC.
