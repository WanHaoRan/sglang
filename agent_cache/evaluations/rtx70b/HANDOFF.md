# The 4 x RTX PRO 6000 evaluations: Llama-3.3-70B at TP 4 (hand-off, 2026-12-12)

Written 2026-12-12 on the 8 x RTX PRO 6000 VM, after the author stopped it (2026-12-11 20:22:55 UTC, for cost; a 33 s
boot at 21:00:32 followed; `last -x -F`) and restarted it without GPUs (2026-12-12 01:39:41 UTC). It is for an agent or
a person who continues on another platform, taken to have four RTX PRO 6000 GPUs (§0 says why): where the evaluation
stands (§1), what must leave this VM (§2), what a new host changes (§3), and what is left, in order (§4, §5). The detail
stays where it is, and this file points into it:

- `evaluations/RTX_70B_HANDOFF.md`, the runbook: §3 sets a box up, §4 is the gate our arm passed, §5 is the sweep as
  written on 2026-12-05 (four rates). The staged install (§4.3 here) rewrites its §0, §1, §2, §5, §6 and §7 for main's
  five-rate design.
- `evaluations/rtx70b/LOG.md`, the record (UTC): every deviation from the runbook and every decision of the author.
- The four results folders, each with a README: `results/tp4_decision_clock_1206/`,
  `results/baselines_70b_tp4_tests_1206/`, `results/rate_calib_70b_host160_1206/`, `results/host_trial_70b_1208/` (with
  `staged_changes/`, the scripts for everything after the trial).
- `evaluations/EVAL_PLAN.md` §4.16: main's cells, which the sweep follows (the author, 2026-12-11).

Where this file and those differ, this file is the later one. Paths: the host's `/home/wanhr/sglang/agent_cache` is
the container's `/sgl-workspace/sglang/agent_cache`; commands are bash (in zsh, start `bash` first). Times are UTC; the
author reads ET (UTC-5).

## 0. The short version

Our arm runs at TP 4 (gate B, open since 2026-12-06), and so do the four baselines, Continuum on FlashAttention 2 by the
author's kernel rule. The sweep has not started. Of the host trial's four runs, the two at cap 48 finished (800 and 600
GB: 1.143 requests a second each, no SSD read refused); the stop cut the third, and the fourth never ran. The scripts
for everything after the trial are staged and reviewed four times, and not installed; the fourth review's 11 confirmed
findings are not applied, and of three more found since (§4.1, rows 12 to 14) one would stop the first baseline boot on
a new host and one would run the host-side baselines niced. Nothing is committed: the branch's commits equal
`origin/main`, and the 70B work is the working tree and its untracked folders (§2).

| # | Step | § | Runs on | Takes | GPUs | Stops for the author |
|---|---|---|---|---|---|---|
| 1 | Carry the work off this VM, then unpack it on the new host | §2.1, §2.2 | this VM, then the new host | 10 min, plus the copies (estimate) | none | how it travels: a commit or the bundle; **A**: a token, or the weights and the image kept past this VM (§2.1) |
| 2 | Set up the new host | §3.1 | new host | 3 to 6 h (estimate: a 141 GB download, three builds) | idle | only if the weights were not copied: the author types the token (runbook §3.5) |
| 3 | Re-derive the host-bound settings | §3.2 | new host | 30 min (estimate) | idle | no |
| 4 | The GPU pool and the check boots | §3.3 | new host | 2 to 5 h (estimate) | busy | a check that fails |
| 5 | Fix and adapt the staged scripts | §4.1 | anywhere | 2 to 4 h (estimate) | none | no |
| 6 | The host tier H | §4.2 | new host | 0, or about 4 h 30 min with the trial (derived, §4.2) | busy if run | **D**: run the trial again, or take 600 GB on its evidence |
| 7 | Install the staged changes | §4.3 | new host | 10 min (estimate) | idle | **F**: the baselines' NUMA binding (`--membind` staged, `--preferred` proposed; §1) |
| 8 | The check, then the calibration's caps at H | §4.4 | new host | 2 h 50 min to 5 h (estimate) | busy | a check `FAIL` |
| 9 | The calibration rule and the numbers check | §4.5 | new host | 1 h (estimate) | idle | no: **C** is a report, not a wait (the author, 2026-12-11) |
| 10 | The SWE-bench sweep: 25 runs | §4.6 | new host | about 30 h (estimate: 1 h 10 min a run) | busy | stage 1's stop |
| 11 | Tables, figures, `README_70B.md` | §4.7 | new host | 30 min (estimate) | idle | the end of SWE-bench |
| 12 | GAIA and Terminal-Bench cells | §5 | new host | about 30 h a column, about 60 h for both (estimate, as §4.6) | busy | **E**: §5's decisions |
| - | After a power-off: the cut run aside, then the same command | §4.8 | new host | 10 min (estimate), then the relaunch | idle until the relaunch | no |

Checkpoints A to C are the runbook's (`RTX_70B_HANDOFF.md` §1; A now comes before this VM goes, §2.1; B is open; C is
a report since 2026-12-11). D, E and F are new here. GPU-busy steps: 4 (2 to 5 h), 6 (0 or 4 h 30 min, derived), 8
(2 h 50 min to 5 h), 10 (about 30 h), 12 (about 30 h a column, estimate).

The new host's GPUs are inferred: the author wrote "I will switch to a different platform" and "Focusing on the
4xRTX Pro 6000 evaluations", which names the evaluation, not the new host. Confirm with the author before step 2;
§3.1's first block stops on any other GPU model.

## 1. Where it stands

This is the record a new operator needs before any step: what ran, what it measured, what the author decided. The
full record is `LOG.md`; the numbers here are its, with their sources.

**The evaluation.** One cell, `70B_FreeInference`: Llama-3.3-70B-Instruct at TP 4 on four RTX PRO 6000, replaying the
SWE-bench trace's sessions (`data/eval/`) at five arrival rates, five methods at each, laid out as main's cells
(`EVAL_PLAN.md` §4.16). The methods and their host tiers at H GB (`staged_changes/sweep_70B.sh:83-85`): `unified`
(our arm, `frozen/engine_tp_20261206`, `--hicache-size` H/4 a rank), `sglang_hicache` (SGLang's HiCache, the same
size), `continuum_lmcache` (`HOST_GB` H/4, `SSD_CAP_GB=450`), `vllm_lmcache` (`HOST_GB` H) and `tokencake` (`HOST_GB`
and `CPU_GIB_MAX` H). Main's design: the knee from unified's calibration caps (X_max, the cycle, N* = X_max x cycle,
CAP = 1.85 N* to a multiple of 8), capacity c = X_max / 57.5, the rates 0.5 c to 2.5 c, a 1 h wall, the window
900-3000 s, seed 0, the pair first and stage 1's check before the rest.

**What ran (UTC).**

| When | What | Result | Record |
|---|---|---|---|
| 2026-12-05 | The runbook, written on the laptop | Part 1 (setup), gate B, Part 2 (the sweep) | `RTX_70B_HANDOFF.md` |
| 2026-12-06 | Box setup, runbook §3.1 to §3.9 | done, with deviations: the image, two frozen engines built here, the SWE-bench trace rebuilt, the weights copied, docker through sudo, `uv` from the container, Python headers, CUDA 12.9 for Continuum | `LOG.md` 2026-12-06 |
| 2026-12-06 | The GPU pool at TP 4 | 615,808 tokens (measured, `LOG.md` §3.7) | the profile's `GPU_KV_TOKENS` |
| 2026-12-06 | TP support for our arm: the ranks agree on the time and read rate its design uses (the "decision clock") | gate B open; frozen copy `frozen/engine_tp_20261206` | `results/tp4_decision_clock_1206/README.md` |
| 2026-12-06 | Check boots and the level table (§3.8, §3.9) | PASS: sglang_hicache, vllm_lmcache, tokencake, continuum, sglang_vanilla, vllm_vanilla; continuum_lmcache failed then; an evicted 20,000-token prompt recomputed in 4.564 to 4.629 s on each engine (one level) | `LOG.md` §3.8, §3.9 |
| 2026-12-06 | Calibration at 160 GB: unified at caps 12, 24, 48 | not official: 56 % and 76 % of the SSD reads refused host room at caps 24 and 48; the tier (40 GB a rank, 488,320 tokens as the servers logged it) was under the GPU pool | `results/rate_calib_70b_host160_1206/README.md` |
| 2026-12-08 | continuum_lmcache at TP 4; kernel tests | PASS 5 of 5 on FA2 with LMCache 0.3.6's sm_120 rebuild and `PYTHONHASHSEED=0`; FA2 recomputes in 1.011 x FlashInfer's time, decodes in 1.023 to 1.043 x; the official checks of continuum, continuum_lmcache and vllm_lmcache pass on the adopted scripts | `results/baselines_70b_tp4_tests_1206/README.md` |
| 2026-12-08 to 12-11 | The host trial: unified at caps 48 and 24, 800 against 600 GB | power-offs cut its first two launches (2026-12-08 06:40 and 15:07 UTC); the third launch (12-11 17:46) finished runs 1 and 2 (below); the author's stop cut run 3 at about 20:22, 18 min into its replay; run 4 never started | `results/host_trial_70b_1208/README.md`, `chain.log` |
| 2026-12-11 | The GAIA and Terminal-Bench traces | copied from the H200 box, byte-equal to main's pins; no Llama conversion needed | `LOG.md`:732, "The GAIA and Terminal-Bench traces" (a 2026-12-11 entry under 2026-12-08) |
| 2026-12-11 | TP-4 log lines in two figure parsers | `timeline.py` and `plot_rate_prefill_decode.py` read rank 0's tagged lines; main's H200 output unchanged on 40 runs | `LOG.md`:756, "TP-4 log lines in two analysis parsers" |
| 2026-12-11 | Four reviews of the staged scripts | rounds 1 to 3 applied; round 4's 11 confirmed findings not applied; three more found 2026-12-12 | `staged_changes/README.md`, §4.1 |

**The trial's two finished runs** (measured 2026-12-11; the window columns from `closed_loop.py --window 900-3000`,
the requests and read events over the whole run, from the launcher's `DONE` line and `grep -a srs_dispatch` over
`server.log`, as the trial's rule counts them; the window itself held 2,400 and 2,401 requests and 3 and 6 read
events; a read event is four dispatch lines at TP 4):

| Run | Requests (whole run) | X /s | TTFT s | decode s | think s | live | in flight | read events, whole run (refused) |
|---|---|---|---|---|---|---|---|---|
| 800 GB, cap 48 | 4,835 | 1.143 | 21.04 | 17.87 | 3.18 | 48.0 | 44.2 | 5 (0) |
| 600 GB, cap 48 | 4,826 | 1.143 | 21.08 | 17.89 | 3.19 | 48.0 | 44.7 | 8 (0) |

The server ran about 21 requests at a time and queued about 23, with 96.7 to 96.8 % of the GPU pool in use (window
means of rank 0's decode lines in both runs, computed 2026-12-12 from their `server.log`): at cap 48 the GPU pool
limits our arm, not the host tier. By the trial's rule
(its README, items 2 and 3), item 2 can no longer pick 800 GB: it needs a window X at least 5 % above 600 GB's at both
caps, and at cap 48 the two are equal (1.143 a second). Item 3 still picks 800 GB if, at cap 24, 600 GB refuses 5 % or
more of its read dispatches where 800 GB refuses under 5 %; runs 3 and 4, which decide it, were not measured. At cap
48, the heavier load, neither size refused any read, but over only 5 and 8 read events (whole run), fewer than the 25
below which `trial_rule.py` flags a small count.

**Numbers a new 4 x RTX PRO 6000 host starts from.**

| Quantity | Value | Tag |
|---|---|---|
| KV a token, all ranks | 327,680 B: 80 layers x 8 KV heads x 128 x 2 (K, V) x 2 B | derived |
| KV a token, one rank at TP 4 | 81,920 B (the profile's `KV_BYTES_PER_TOKEN`) | derived |
| GPU pool at TP 4 | 615,808 tokens, 201.8 GB over the four ranks | measured 2026-12-06; bytes derived |
| Weights | 141.1 GB | measured (runbook §3.5) |
| A host tier that held | 600 GB (150 GB a rank: 1,831,104 tokens as the servers logged it, 2.97 x the pool): 0 of 8 read events refused at cap 48 (a small count) | measured 2026-12-11 |
| A host tier that failed | 160 GB (40 GB a rank: 488,320 tokens as logged, 0.79 x the pool): 56 % and 76 % refused at caps 24 and 48 | measured 2026-12-06 |
| One run | 3,600 s of arrivals plus a boot: 1 h 05 min to 1 h 10 min | measured (`chain.log`) |

**The author's decisions in force** (verbatim where quoted; `LOG.md`'s 2026-12-12 entry "The author's words" holds
each message whole, with its UTC time; the entries named beside it paraphrase):

| Date | Decision | Recorded in |
|---|---|---|
| standing | "No commit, no push. The author does git." | runbook §1 |
| standing | The model token: never printed, never written to a file, a log or a recorded command line | runbook §3.5 |
| 2026-12-01 | The baselines stay as released and as frozen: no tuning (on this box, superseded where 2026-12-08's decisions allow a change: each change is recorded, as a patch or a profile line) | `baselines/FROZEN.md`, runbook §1 |
| 2026-12-06 | "We don't need to keep the 160GB host memory setting ... (should be larger than the GPU memory at least) ... And we also want the SSD tier to be queried"; the 160 GB calibration moved: "Put these calibration results into the results/ directory instead of the evaluations/" | `LOG.md`, "The author's words" (2026-12-06 03:41:38); §5.1 |
| 2026-12-08 | "Let's try to keep the baselines as close as possible to the H200 scenario. If the kernel is a problem, we can try different ones such as triton." | `LOG.md`, "The author's words" (04:14:05); the kernel part is the next row |
| 2026-12-08 | "We don't need to use the FA3, we only need to keep the kernel the same level across the methods and systems" | `LOG.md`, "The author's words" (04:17:15); "Kernel follow-ups" |
| 2026-12-08 | FA2 for both Continuum arms; the sweep runs continuum_lmcache only (plain continuum: check boots and the level row) | `LOG.md`, "The author's words" (04:48:46); "The author's decisions of 2026-12-08" |
| 2026-12-08 | The host tier: "let's try 600GB or 800GB and see which one is better for our method"; no SSD read cap ("Don't cap the SSD bandwidth. No cap."); the tier inside the GPUs' NUMA node ("if it's memory, we use 600 or 800 so they are below that limit"). How the baselines are held there is the agent's: `numactl` on node 0 was proposed "for your OK" and no reply approves it; the staged patch binds with `--membind` (`BL_NUMA_MEM=bind`, its default), as SGLang binds its own ranks (`results/host_trial_70b_1208/staged_changes/host_tier_review.txt:7`), not with the `--preferred` proposed. Ask the author: checkpoint F (§4.3) | `LOG.md`, "The author's words" (05:06:31); "The author's decisions of 2026-12-08" |
| 2026-12-08 | "for this server and branch, we can change the frozen version as needed" | the same (05:06:31) |
| 2026-12-08 | "Just use the same set of GPUs" (no GPU-id check) | the same (05:06:31) |
| 2026-12-08 | "no need to be bounded by the previous main evaluation and settings on the H200 server, we can use new settings and rebuild the engines and baselines" | the same (05:06:31) |
| 2026-12-08 | The agent's values under the author's answers: TokenCake's own check waits 60 s (`--wait-s 60`, under "use whatever is reasonable"); `CHECK_LMCACHE_L1_GB=90` (the check boot's host tier only, after the author's "The GPU memory size should be higher than 60 or 90GB right? Or this is just the test."); `CHECK_LMCACHE_PROMPT_TOKENS=19969` and `LMC_GPU_WORKERS=4` (under "no need to be bounded by the previous main evaluation and settings on the H200 server") | the same (05:06:31) |
| 2026-12-08 | "the check, the verifications and trials should stay in results/"; the evaluation in `evaluations/rate/`; after the checks the sweep starts without waiting | `LOG.md`, "The author's words" (05:23:01); "Where records go"; `results/host_trial_70b_1208/README.md:3-4` |
| 2026-12-11 | "Let's do 2.5c instead of 2.4c. Let's refer to the main and make the evaluation similar to it, such as time and numbers, with configuration changes due to hardware differences. Yes, after all the numbers confirmed, run the SWE-Bench evaluation first." | `LOG.md`, "The author's words" (2026-12-11 18:34:14); "The sweep is laid out as main's cells" |
| 2026-12-11 | "No need to setup the boot-time job." (18:26 UTC): restarts after a power-off are by hand | `LOG.md` 2026-12-12 (recorded late) |
| 2026-12-11 | GAIA and Terminal-Bench cells after SWE-bench: the "Yes," of the message above, read as the answer to the schedule's "New benchmark columns for the 70B" (18:24 UTC), with "first" for the order; no message says it in full | `LOG.md`, "The author's words" (18:34:14, with the schedule's item of 18:24:30) |
| 2026-12-12 | Continue on another platform, "Focusing on the 4xRTX Pro 6000 evaluations" | `LOG.md` 2026-12-12 |

**Open for the author** (each stops the step named):

- **A:** a Hugging Face token for the gated weights, or this VM's copy of them kept past the VM (§2.1).
- **D:** H, 600 GB on the trial's evidence or the trial run again (§4.2).
- **F:** the baselines' NUMA binding: the staged `--membind`, the `--preferred` proposed, or none (§4.3).
- **E:** the GAIA and Terminal-Bench settings (§5).
- The new host's GPU model, inferred as four RTX PRO 6000 (§0, §3.1).
- Where the staged chain and sweep set `HF_HUB_OFFLINE` and `CPATH`: `LOG.md:454-458` left it to the author on
  2026-12-08 (§4.1, row 12).
- The agent's rule of 2026-12-11, by analogy with main's 30B (a derived cap of 67, which the author set to 64:
  `results/eval_qwen3_30b_knee/README.md:106`, `:147`), not confirmed by the author for the 70B: a CAP above 64, the
  servers' running-request limit, becomes 64; while X still rises 5 % or more a cap, the next cap (64, 96, 128) is
  measured first (`LOG.md`, "Two rules fixed"). §4.5's report says so when it applies.

**Working rules carried over** (`RTX_70B_HANDOFF.md` §1, still in force): steps top to bottom, a `STOP` line ends the
step; change only what a step's Touches names; never edit a frozen engine copy in place (a change gets a new folder) or
a finished run's folder; a baseline changes only as a recorded patch or profile line (2026-12-08); every boot and run of
a cell on the same four GPUs, nothing else on the box during a run, summaries only under `nice -n 19 ionice -c3`; no
`nvidia-smi` during a run; serve on 127.0.0.1; append every deviation to `LOG.md`; downloaded data in its own folder,
read by `python3 -I`.

## 2. This VM and the branch

The VM as of 2026-12-12 01:45 UTC (`hostname; nproc; free -g; nvidia-smi -L; findmnt /mnt/ssd`):
`computeinstance-e05p8venk1e40v6qbe`, 4 CPUs, 15 GB, no GPU (the driver does not load), `/mnt/ssd` not mounted (it
held only stores and caches), docker active. The root disk has 1,045 GB (974 GiB) free.

The checkout: branch `8xrtx6000pro` at `a53fbf8a3b`, equal to `origin/main` (pulled 2026-12-11 18:19 UTC by a
fast-forward, at the author's request); `origin/8xrtx6000pro` is at `bcfe420a35`, as is the local `main`. Every 70B
change is uncommitted:

| Group | What it is | Size | Travels by |
|---|---|---|---|
| `python/` (10 modified) and `python/sglang/srt/mem_cache/decision_clock.py` (new) | our arm's TP support, the same change as `frozen/engine_tp_20261206` | small | commit or bundle |
| `test/registered/unit/` (6 modified) and `test/.../mem_cache/test_decision_clock.py` (new) | its unit tests | small | commit or bundle |
| `scripts/start_server.sh`, `baselines/common/{lib,run_baselines}.sh`, the four baselines' `start_server.sh`, `evaluations/scripts/check_model.sh`; `baselines/continuum/requirements.lock`; the profile `evaluations/models/llama3_3_70b.env`; `evaluations/rtx70b/launcher.patch` | the launcher changes for TP 4 on this box (the patch reproduces the first eight from HEAD's files); FlashInfer 0.3.0 in Continuum's lock; the 70B's settings (`GPU_KV_TOKENS` 615,808 among them) | small | commit or bundle |
| `scripts/timeline.py`, `evaluations/scripts/plot_rate_prefill_decode.py` | the TP-4 log fix | small | commit or bundle |
| `evaluations/RTX_70B_HANDOFF.md`, `evaluations/EVAL_PLAN.md`, `ORACLE_V2_PLAN.md` | documents | small | commit or bundle |
| `evaluations/rtx70b/` (`LOG.md`, `setup/`, this file: 16 untracked files) and `evaluations/checks/llama3_3_70b/` (21) | the record, this box's setup scripts, the check boots' logs | under 1 MB | commit or bundle |
| `frozen/` (3 engines) | engine copies, never edited; `engine_tp_20261206`'s `python/` equals the working tree's. Tree hashes (`RTX_70B_HANDOFF.md:375`'s command): `engine_tp_20261206` `9d8e40079d68cfc2`, `engine_fa3fix_20261122` `1f0fad365c793f26`, `engine_main1f68_20261201` `d15be681b888db75` (the last recorded nowhere before) | 289 MB (201 MB without `__pycache__`) | bundle, or rebuilt: `git archive 1f68567e93 python`, then `results/tp4_decision_clock_1206/freeze_engine.sh` (HEAD plus `tp_change.patch`) for the TP copy; `git archive a7791bd20e python`; all three rebuilt with 0 differing files (the fact lens, 2026-12-12) |
| `results/` (4 folders of the 70B, 32 run folders of 2026-12-06 and 12-08) | the records of §1 and the staged scripts | 277 MB and 5.7 MB | bundle or commit |
| `data/eval/` (git-ignored) | the SWE-bench trace this box rebuilt (`f8cb5032...`, pinned by the 70B points), GAIA and Terminal-Bench | 22 MB | bundle: copied byte for byte, never rebuilt |
| `results/.current_run`, `results/.run_baselines.pid` | this VM's launcher state (the cut run, a dead runner's pid) | bytes | neither: left out of the bundle, and restored from HEAD before the author's commit |

Outside the checkout, carried in `local.tgz` (§2.1; 440.5 MB, 150.5 MB compressed, measured 2026-12-12), with their
setup scripts as the fallback: the Python headers (`~/.local/python312-dev`, 29.6 MB, `setup/python_headers.sh`,
which pins one apt version the Ubuntu index may drop: the one before it had gone by 2026-12-06, `LOG.md:166-168`),
CUDA 12.9's redistributables (`~/.local/cuda-12.9`, 356 MB, `setup/cuda129_redist.sh`), LMCache's sm_120 rebuild
(`~/.local/lmcache036_sm120_overlay`, 5.2 MB; carried, its kernels stay byte-equal, and the staged `run.txt` records
their sha256) and `uv` (`~/.local/bin/uv`, the container's, 49.5 MB). Rebuilt rather than carried: FA2's compile
cache (`~/.nv/ComputeCache`: FA2 ships PTX for sm_80 only, so the first request on a new host compiles it for sm_120,
about 74 s, measured 2026-12-08, `results/baselines_70b_tp4_tests_1206/README.md:406`) and the baselines' `.venv` and
`src/` folders (their `setup.sh`). The weights (141.1 GB,
`~/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct`; the cache's 157.2 GB also holds an 8B model,
measured 2026-12-12) are copied or downloaded: checkpoint A (§2.1).

### 2.1 Pack the work on this VM

**Status:** bundle built by the agent on 2026-12-12, after this file's last edit (`ls -l /home/wanhr/handoff_4xrtx/`
gives the time); not yet copied off this VM; checkpoint A not answered. After any later change to the tree, run the
three blocks below again in order (the first one rewrites `SHA256SUMS`).
**Goal:** every uncommitted change, the frozen engine copies, the records, the traces and the `~/.local` items leave
this VM in one form that can be checked, and checkpoint A is settled, before the VM goes.
**Runs on:** this VM's host shell, as `wanhr`
**Touches:** `/home/wanhr/handoff_4xrtx/` (new); nothing in the checkout
**Takes:** about a minute for the bundle (10 s, 19 s and a few seconds for its three archives, measured 2026-12-12),
plus the copy (about 230 MB); no GPU

```bash
# host (this VM): what is uncommitted (read-only)
cd /home/wanhr/sglang && echo "modified tracked files: $(git ls-files -m | wc -l)" \
  && echo "untracked files: $(git ls-files -o --exclude-standard | wc -l)" \
  && echo "branch and commit: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
```
-> prints `modified tracked files: 34`, `untracked files: 15961` (this file included) and
`branch and commit: 8xrtx6000pro a53fbf8a3b` (measured 2026-12-12). More files: something changed since; read
`git status` before going on.

The bundle leaves out `results/.current_run` and `results/.run_baselines.pid`. They are this VM's runtime state:
`.current_run` names the cut trial run, and before its first boot the runner calls `scripts/stop_server.sh`
(`baselines/common/run_baselines.sh:165`), which kills whatever live process in the container holds that run's
`server.pid` (6983). A new checkout keeps HEAD's two files, as any clone of main does; HEAD's `.current_run` is
stale as well (one of main's runs, whose tracked `server.pid` is 44488), so §3.3 empties it before the first boot.

Git's ignore rules would also drop 22 files the work needs, which the bundle lists by name: 7 in each frozen engine
(`python/sglang/.../trtllm_lora_temp/data/`, ignored by `agent_cache/.gitignore`'s `data/`) and
`evaluations/rtx70b/setup/build_baseline_envs.out` (ignored as `*.out`; `LOG.md` cites it). The traces are
git-ignored too, and are copied byte for byte: a rebuilt trace has another gzip time and `created` stamp, and the 70B
points pin the file's sha256 by its absolute path.

```bash
# host (this VM): one bundle of the uncommitted work, the ignored files it needs and the traces (without the two state
# files), its file list, the tracked changes as a diff, and their hashes; writes only under /home/wanhr/handoff_4xrtx/
bash -c 'cd /home/wanhr/sglang && B=/home/wanhr/handoff_4xrtx && mkdir -p "$B" \
  && { git ls-files -m -o --exclude-standard -z \
         | grep -zv -e "^agent_cache/results/\.current_run\$" -e "^agent_cache/results/\.run_baselines\.pid\$"; \
       git ls-files -o -i --exclude-standard -z -- agent_cache/frozen agent_cache/evaluations \
         | grep -zv -e "/__pycache__/" -e "\.pyc\$"; \
       printf "%s\0" agent_cache/data/eval; } > "$B/files.list0" \
  && git diff --binary HEAD -- . ":(exclude)agent_cache/results/.current_run" ":(exclude)agent_cache/results/.run_baselines.pid" > "$B/tracked.diff" \
  && nice -n 19 ionice -c3 tar --null -T "$B/files.list0" -czf "$B/work.tgz" \
  && (cd "$B" && sha256sum work.tgz tracked.diff files.list0 > SHA256SUMS) \
  && echo "entries: $(tr -cd "\0" < "$B/files.list0" | wc -c)" \
  && echo "files in the diff: $(grep -c "^diff --git" "$B/tracked.diff")" && ls -la "$B"'
```
-> prints `entries: 16016` and `files in the diff: 32`, then four files: `work.tgz` (76 MB), `tracked.diff`,
`files.list0`, `SHA256SUMS` (measured 2026-12-12 in a test run into a scratch folder: 10 s). A
`tar: ... Permission denied` line: a root-owned file the account cannot read; none was found on 2026-12-12 (the test
read every entry without an error, the root-owned cut run included).

```bash
# host (this VM): the agent's notes, outside the checkout: its memory and the workflow journals this file cites
# (wf_553d1837-c67's findings, wf_19ffb53a-cea's evidence); journals only, not the agents' transcripts
bash -c 'P=/home/wanhr/.claude/projects/-home-wanhr-sglang && cd /home/wanhr/handoff_4xrtx \
  && tar -C "$P" --exclude="agent-*" -czf notes.tgz memory 7e68a8df-f4a3-4b79-b1ad-e9037e631e0e/subagents/workflows \
  && sha256sum notes.tgz >> SHA256SUMS && echo "notes entries: $(tar -tzf notes.tgz | grep -c "journal.jsonl$") journals"'
```
-> `notes entries: 15 journals` or more (16 on 2026-12-12, measured). On the new host, `memory/` can seed the agent's
memory at the same path if that folder is empty; the journals are evidence only.

```bash
# host (this VM): the four ~/.local items the host-side baselines use (the Python headers, CUDA 12.9, LMCache's
# sm_120 c_ops, uv), hashed with the rest; writes only under /home/wanhr/handoff_4xrtx/
bash -c 'cd /home/wanhr/handoff_4xrtx && nice -n 19 ionice -c3 tar -C /home/wanhr -czf local.tgz .local/python312-dev \
  .local/cuda-12.9 .local/lmcache036_sm120_overlay .local/bin/uv && sha256sum local.tgz >> SHA256SUMS \
  && echo "local.tgz: $(stat -c %s local.tgz) B"'
```
-> `local.tgz: 150490474 B` or near it (measured 2026-12-12 through a pipe, 19 s); a `tar:` line names an item that
is missing.

Then copy `/home/wanhr/handoff_4xrtx/` to the new host by any route that reaches both (for example `scp -r` through
the author's laptop), and keep a second copy until the new host's checkout passes §2.2's check. The image is not in
the bundle: the new host pulls it by digest (§3's container row); only if that fails while this VM still exists,
carry this VM's copy with `docker save` (35.9 GB).

**Before this VM goes (checkpoint A, moved here from step 2):** ask the author whether a Hugging Face token exists
for an account that accepted Llama 3.3's licence; this box never used one (`LOG.md` §3.5: its weights were copied
from another account's cache). If not, copy `~/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct`
alone (141.1 GB; its snapshot files are symlinks into its own `blobs/`, so `rsync -a` of that folder keeps them) to
the new host or to storage that outlives this VM, and check the copy (on the new host, §3.1's weights block: 30
shards, `size: 132G`). Keep this VM until the new host has pulled
`lmsysorg/sglang@sha256:eb090e39434085f713d39421cb2e5b6d342424aa95c3d9ecdfe8cadd4289e99b`, or carry `docker save`
(35.9 GB) to that storage first.

**Expected result:** `/home/wanhr/handoff_4xrtx/` holds `work.tgz`, `tracked.diff`, `files.list0`, `notes.tgz`,
`local.tgz` and `SHA256SUMS` (five lines), and a second copy of it is off this VM; the author has answered A.
**If it differs:** the author commits instead: everything in §2's table except `results/.current_run` and
`results/.run_baselines.pid` (restored with
`git checkout HEAD -- agent_cache/results/.current_run agent_cache/results/.run_baselines.pid`), with `frozen/` and
`data/eval/` carried apart (main keeps neither in git). Before committing, replace the address at `LOG.md:733` (inside
the author's quoted words) with `[the H200 box's address]`: it is in no commit yet, and a push would publish it.
**Expected lessons:** git carries only the branch's commits, which are main's. Everything that made this evaluation
lives in the working tree, untracked folders and git-ignored ones; a VM deleted before this step loses it all.

### 2.2 Unpack on the new host

**Status:** not started
**Goal:** the new host's checkout at the branch's commit with this VM's work on it, checked against the bundle's
hashes and diff, and the `~/.local` items in place, before §3.1.
**Runs on:** the new host's shell, as the same account (`wanhr`: the scripts and the points name its paths)
**Touches:** `/home/wanhr/sglang` (a fresh clone: branch `8xrtx6000pro` set to `a53fbf8a3b`, 32 tracked files
overwritten, 15,961 untracked and 22 ignored files and `data/eval/` added), `~/.local` (the four items of `local.tgz`)
**Takes:** the clone, then about a minute (estimate); no GPU

```bash
# host (new host): a fresh clone of the repository that holds the branch's commit; <REPO_URL> is the URL this VM's
# `git -C /home/wanhr/sglang remote get-url origin` prints
git clone <REPO_URL> /home/wanhr/sglang && echo "a53fbf8a3b is a $(git -C /home/wanhr/sglang cat-file -t a53fbf8a3b)"
```
-> `a53fbf8a3b is a commit`. A `fatal:` line instead: the remote does not hold it (it was `origin/main` on
2026-12-11); ask the author.

```bash
# host (new host): check the hashes, put the clean checkout on the commit, unpack over it; stops if it has changes
bash -c 'cd /home/wanhr/sglang && (cd /home/wanhr/handoff_4xrtx && sha256sum -c SHA256SUMS) \
  && { [ -z "$(git status --porcelain)" ] || { echo "STOP: the checkout has changes; unpack into a fresh clone"; false; }; } \
  && git checkout -B 8xrtx6000pro a53fbf8a3b && tar -xzf /home/wanhr/handoff_4xrtx/work.tgz \
  && echo "modified tracked files: $(git ls-files -m | wc -l)" \
  && echo "untracked files: $(git ls-files -o --exclude-standard | wc -l)" \
  && { git diff --binary HEAD -- . ":(exclude)agent_cache/results/.current_run" ":(exclude)agent_cache/results/.run_baselines.pid" \
         | cmp -s - /home/wanhr/handoff_4xrtx/tracked.diff && echo "tracked diff: equal" || echo "tracked diff: DIFFERS"; }'
```
-> `OK` for each file in `SHA256SUMS`, then `modified tracked files: 32`, `untracked files: 15961` (this VM's
count, §2.1's first block) and `tracked diff: equal` (tested 2026-12-12 on a scratch clone at `a53fbf8a3b`).
`DIFFERS`: the unpack is not this VM's tree; do not go on.

```bash
# host (new host): the ~/.local items; stops if any of them is already there (compare it before replacing it)
bash -c 'cd /home/wanhr && e=$(ls -d .local/python312-dev .local/cuda-12.9 .local/lmcache036_sm120_overlay .local/bin/uv 2> /dev/null); \
  [ -z "$e" ] || { echo "STOP: already here: $e"; false; } && tar -xzf /home/wanhr/handoff_4xrtx/local.tgz \
  && echo "local items: $(ls -d .local/python312-dev .local/cuda-12.9 .local/lmcache036_sm120_overlay .local/bin/uv | wc -l) of 4"'
```
-> `local items: 4 of 4`.

**Expected result:** the hashes `OK`; the checkout shows the 32 modified files (34 on this VM, less the two state
files) and the untracked folders of §2's table; the four `~/.local` items in place.
**If it differs:** `STOP: the checkout has changes`: clone again into an empty folder. Another count: compare
`git status` with the bundle's `files.list0`.
**Expected lessons:** the unpacked tree is this VM's working tree byte for byte; the clone gives only main's history,
and the branch's own work exists only in the bundle (or the author's commit).

## 3. A new 4 x RTX PRO 6000 host

The GPU model fixes the kernels and the builds; the host fixes memory, NUMA, the SSD, docker and the paths. With the
same GPUs, the first carry over and the second are measured again. Main's rule is one platform per model
(`EVAL_PLAN.md:634`: "Never mix platforms within a cell or a model's row"): no 70B number from this VM enters the new
host's cell; the pool, the checks, the level table and the calibration are measured there again. The model's cookbook
page (`docs/cookbook/autoregressive/Meta/Llama3.3-70B.mdx`) covers AMD and Intel GPUs only; this row serves BF16 at TP
4 with FlashInfer on sm_120, since the weights do not fit one GPU (`LOG.md` §3.8, its cookbook line).

| Item | Here | Bound to | On a new 4 x RTX PRO 6000 host |
|---|---|---|---|
| Attention kernels | FlashInfer for SGLang (the profile's `SGLANG_MODEL_FLAGS` come after the queue lines' `fa3` and win: no FA3 runs on sm_120), vLLM 0.33 and TokenCake (FlashInfer's FA2 template); FA2 in both Continuum arms; one level (`LOG.md`) | GPU type (sm_120) | carry; check the level again (§3.3) |
| LMCache 0.3.6's `c_ops` for sm_120 | `~/.local/lmcache036_sm120_overlay` | GPU type, LMCache, CUDA | carry (`local.tgz`, §2.2); else rebuild with its build script (`results/baselines_70b_tp4_tests_1206/`) |
| CUDA 12.9 for Continuum's launches | `~/.local/cuda-12.9`, `CONTINUUM_CUDA_HOME` | Continuum's vLLM 0.10.2 on sm_120 | carry (`local.tgz`, §2.2); else `setup/cuda129_redist.sh` |
| `PYTHONHASHSEED=0` for LMCache at TP > 1 | the profile | TP | carry |
| The GPU pool | 615,808 tokens | GPU model, driver, image, memory fraction | measure again (§3.3); expect the same |
| The four GPUs and their NUMA node | GPUs 0 to 3 on node 0; the profile's `CUDA_VISIBLE_DEVICES=0,1,2,3` reaches the host engines only: the container's SGLang arms see every GPU (`--gpus all`) and TP 4 takes indices 0 to 3 (`baselines/common/run_baselines.sh:183-186`); the chain and sweep check the node at launch | the host | re-derive (§3.2); on a host with more than four GPUs, indices 0 to 3 must be the four chosen, and the others stay idle during a run (runbook §1; the author's "Got it." of 2026-12-11 to keeping GPUs 4 to 7 idle) |
| The GPUs' edition, driver and links | NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, driver 580.196.07; PCIe only, `NODE` between GPUs 0 to 3; SGLang logs `CustomAllReduceV2 is disabled because it's not supported on more than two PCIe-only GPUs` and uses NCCL (`LOG.md` §3.1, §3.7) | the host | record (§3.2): another edition, power limit or link changes every method's speed, which the calibration then measures again |
| CPUs | 192 (2 sockets x 48 cores x 2 threads), 96 on node 0 (`LOG.md` §3.1) | the host | record; main's plan asks 12 to 16 cores on the GPUs' node for a run (`EVAL_PLAN.md:551-552`, an estimate) |
| Host software | Ubuntu 24.04.5; `/usr/bin/python3.12` (3.12.3, no headers), which the baselines' venvs link; `/usr/local/cuda` = 13.4, which FlashInfer's run-time builds in the vLLM 0.33 and TokenCake venvs use (no venv has its own `nvcc`); numactl 2.0.18, g++ 13.3; no `fio` (the fact lens, 2026-12-12) | the host | the venvs do not move: rebuild them (`setup/build_baseline_envs.sh`); a 13.x toolkit at `/usr/local/cuda` (only 13.4 was tested; main's plan asks 12.9 or newer with `lib64`, `EVAL_PLAN.md:2529-2530`); install `fio` for the SSD's rate (§3.2) |
| `BL_NUMA_NODE`, `NUMA_IDLE_GB` | 0 and 20 GB (staged) | the host | re-derive (§3.2, §4.1) |
| The host tier H | 600 or 800 GB in all; node 0 had 921.5 GB, 891.6 GB of it pinnable (29.9 GB CMA) | host RAM per node | §4.2 |
| The SSD | `/dev/vdc`, 2,161 GB (`staged_changes/host_tier_review.txt`; `LOG.md` §3.1 says 2 TB; not attached to this VM now), ext4 at `/mnt/ssd`, the container's `L3_DEVICE`; no read cap. Every method with a disk tier (all but TokenCake) gets about 1.93 to 1.95 TB: SGLang's cleaner starts at 90 % of the volume and stops at 80 % (`L3_CLEANER_PCT=90,80`, `baselines/common/run_baselines.sh:184`; 1,945 GB here, derived), Continuum's `SSD_CAP_GB=450` a worker and vLLM + LMCache's `SSD_CAP_GB=1800`, both read by LMCache as GiB (1,932.7 GB in all, `staged_changes/host_tier_review.txt`). A cap-48 trial run ended with the disk 60 % full (`chain.log`), under the cleaner's marks | the host | a dedicated SSD of at least 2 TB at `/mnt/ssd` (§3.2); on another size, set the cleaner's marks to the same bytes (1,945 and 1,729 GB), as main's plan says (`EVAL_PLAN.md` §6, "SSD budgets by percent"); a disk under the LMCache caps: ask the author |
| docker | the account is not in the docker group: `setup/docker_shim` runs `sudo -n /usr/bin/docker`, and six scripts put it first on `PATH` | the account | keep the shim only where docker needs sudo; it fails without passwordless sudo or where docker is not `/usr/bin/docker`; with the account in the docker group, drop it from the scripts (§4.1) |
| Paths | `/home/wanhr/sglang` in the scripts and the container's mount (`/sgl-workspace/sglang`), the container name `sglang_hicache`, `/home/wanhr/.cache/huggingface` and `/home/wanhr/.local/...` in the profile; the 70B points pin the trace by its absolute path | the account | keep the same paths and names |
| Launch-shell settings | `HF_HUB_OFFLINE=1` (gated repo, no token) and `CPATH` for the Python headers (Triton's launcher build) for every host vLLM; set by the test chains, not by the staged chain and sweep (§4.1, row 12) | the host | carry; where the host Python lacks headers, `~/.local/python312-dev` from `local.tgz` (§2.2), or `setup/python_headers.sh` (it pins `libpython3.12-dev=3.12.3-1ubuntu0.18`; set its `VER` to the index's version if that one is gone) |
| The container | `sglang_hicache` from `lmsysorg/sglang:nightly-dev-20260901-07c8f729` (the runbook's tag is gone from the registry, `LOG.md` §3.4); this VM's copy is `lmsysorg/sglang@sha256:eb090e39434085f713d39421cb2e5b6d342424aa95c3d9ecdfe8cadd4289e99b`, 35.9 GB, and the tag still resolved on 2026-12-12 (`docker manifest inspect`) | the image registry | create it again (runbook §3.4: `--privileged`, without which SGLang's NUMA bind falls back silently; `-e L3_DEVICE=<the SSD's device>`, since `scripts/start_server.sh:131-136` refuses an L3 folder on another device) from that digest; if the registry drops it before the new host pulls it, carry this VM's copy (`docker save`, 35.9 GB) before the VM goes |

### 3.1 Set up the host

**Status:** not started
**Goal:** the new host as this VM was on 2026-12-08: the checkout with the bundle (§2.2), the SSD, the container,
the engines, traces and weights, the baselines' environments.
**Runs on:** the new host's shell
**Touches:** the checkout, `/mnt/ssd` (runbook §3.3 formats the chosen disk as ext4, destroying its contents; it runs
only on an empty disk), the container, `~/.cache/huggingface`, the baselines' `.venv` and `src/`,
`evaluations/rtx70b/setup/build_baseline_envs.sh` (its log folder, below)
**Takes:** 3 to 6 h (estimate: a 141 GB download, three environment builds); GPUs idle

```bash
# host (new host): the GPUs' model (read-only)
nvidia-smi -L
```
-> four `GPU <i>: NVIDIA RTX PRO 6000 Blackwell ...` lines (this box: `Server Edition`; another edition: record it,
§3.2). Any other model: STOP and ask the author: the sm_120 builds, the kernel rule's evidence, the pool and H are
re-derived, and none of this VM's numbers carry.

Follow `RTX_70B_HANDOFF.md` §3.1 to §3.6 with `LOG.md`'s deviations (2026-12-06 and 2026-12-08; `LOG.md` names its
entries by the runbook's sections), which became this box's setup: the image tag and `nixl` 1.4.0 (runbook §3.4); the
frozen engines and the traces from the bundle (this file's §2.1 and §2.2) instead of the H200 copies (runbook §3.5);
`uv` from the container, the Python headers, CUDA 12.9 for Continuum and LMCache's sm_120 rebuild (all three from
`local.tgz`, §2.2), the host vLLMs offline (`HF_HUB_OFFLINE=1`), FlashInfer 0.3.0 in Continuum's environment (runbook
§3.6); the docker shim (`LOG.md`, runbook §4's entry). The launcher patch is already in the bundle's files: skip the
runbook's §3.2 apply block; its first check block prints `changed files before the patch: 32` here (the unpacked work),
not 0. Before runbook §3.6, point `setup/build_baseline_envs.sh`'s log folder (`LOGS`, its line 13, written out in the
file) at a new `setup/baseline_envs_<HOST_TAG>/` and record the edit in `LOG.md`: as written it overwrites this VM's
build logs, which `LOG.md` cites. `<HOST_TAG>`: a short name for the new host and the day, for example
`newhost_20261214`, used again in §3.3.

```bash
# host (new host): the weights, if this VM's snapshot is copied instead of downloaded (no token needed); the profile
# names the snapshot folder (read-only check)
bash -c 'S=$(grep -E "^MODEL_SNAPSHOTS=" /home/wanhr/sglang/agent_cache/evaluations/models/llama3_3_70b.env | cut -d= -f2); \
  echo "snapshots: $(ls "$S" 2>/dev/null | tr "\n" " ")"; echo "size: $(du -shL "$S" 2>/dev/null | cut -f1)"'
```
-> `snapshots: 6f6073b423013f6a7d4d9f39144961bfbfbc386b` and `size: 132G` (du counts GiB: 141.1 GB; measured on this
VM 2026-12-12). None: download it in the container as runbook §3.5 says (checkpoint A). A copy from this VM takes
`models--meta-llama--Llama-3.3-70B-Instruct` alone: its blobs are hard-linked to a second folder of the hub here
(`LOG.md` §3.5), and a copy of the whole hub that breaks the links holds the 141 GB twice.

**Expected result:** runbook §3.1 to §3.6's pass lines on the new host; `docker exec sglang_hicache nvidia-smi -L`
lists the GPUs; the three frozen engines and the three traces in place.
**If it differs:** a step of runbook §3 that `LOG.md` records as a deviation: take the deviation, and record any new
one in `LOG.md`.
**Expected lessons:** most of this box's setup is deviations from the runbook, recorded in `LOG.md`; reading them
first saves the day this box spent finding them.

### 3.2 Re-derive the host-bound settings

**Status:** not started
**Goal:** the four GPUs, their NUMA node, its memory and the SSD, recorded before any boot, so the profile and the
staged scripts (§4.1) can be set for this host.
**Runs on:** the new host's shell (read-only)
**Touches:** `LOG.md` (the record)
**Takes:** 30 min (estimate); GPUs idle

```bash
# host (new host): each GPU's index, bus id, model, memory and NUMA node (read-only; the staged scripts' sysfs lookup)
bash -c 'nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total --format=csv,noheader | while IFS=", " read -r i b rest; do
  b=${b,,}; echo "gpu $i: bus $b, $rest, node $(cat "/sys/bus/pci/devices/${b#0000}/numa_node" 2>/dev/null)"; done'
```
-> one line a GPU. Four RTX PRO 6000 on one node: use them and that node. Split across nodes: ask the author (the
tiers and the baselines' pinning were sized for one node).

```bash
# host (new host): the driver, each GPU's power limit, and the links between the GPUs (read-only)
nvidia-smi --query-gpu=index,driver_version,power.limit --format=csv; nvidia-smi topo -m | head -5
```
-> a table with a header row, then the link matrix. Pass: one driver version on every GPU and a power limit on
each; record both in `LOG.md`. This box: driver 580.196.07 on every GPU (its power limit was not recorded), `NODE`
between GPUs 0 to 3 (PCIe across the host bridges of one NUMA node, no NVLink). Another edition, power limit or link:
record it and tell the author (§3's GPU row).

```bash
# host (new host): each node's memory, and each zone's CMA pages, which the kernel will not pin (read-only; on this
# box /proc/meminfo's CmaTotal read 0 kB while node 0 had 29.9 GB of CMA pages, so read /proc/zoneinfo)
numactl -H | grep -E 'size|free'
awk '/^Node/ {n = $2; sub(",", "", n); z = $4} $1 == "cma" {printf "node %s %s: cma %.2f GB\n", n, z, $2 * 4096 / 1e9}' /proc/zoneinfo
```
-> `node N size:` and `node N free:` lines, then a `cma` line a zone. The GPUs' node must hold H plus 26.6 to 29.4 GB
more (derived: 626.6 - 600 and 829.4 - 800, below), all of it pinnable, its CMA pages left out (this box's node 0 held
626.6 GB at H = 600 and 829.4 GB at H = 800, of it 601.9 and 801.9 GB the tiers' shared memory: `n0_held` and `n0_shmem`
in `results/host_trial_70b_1208/numa_shmem.tsv`, measured 2026-12-11; 29.9 GB of its 921.5 GB were CMA pageblocks the
kernel would not pin). The weights' 141 GB of page cache went to the other node here (node 1 rose from 37.8 to 151.8 GB
as they loaded, `results/host_trial_70b_1208/README.md`); the runner reads them before each boot, so on a host with one
node they compete with the tier.

```bash
# host (new host): the disks, to choose the SSD for /mnt/ssd (read-only)
lsblk -d -o NAME,SIZE,ROTA,MODEL; echo "/mnt/ssd: $(findmnt -n -o SOURCE,FSTYPE,SIZE /mnt/ssd 2> /dev/null || echo not mounted)"
```
-> a table with a header row, then the `/mnt/ssd:` line. A local SSD (`ROTA` 0) of about 2 TB or more that is not the
root disk is the one for `/mnt/ssd` (ext4: runbook §3.3, which makes a filesystem only on an empty disk). Another
size: §3's SSD row. Then measure its read and write rates with runbook §3.3's `fio` block and record them: this box
has no record of them (no `fio` is installed; only LMCache's disk reads were seen, about 1.35 GB/s, `LOG.md`
2026-12-08), and no read cap is applied (the author, 2026-12-08).

**Expected result:** `LOG.md` records the four GPUs (edition, driver, power limit, links), their node, the node's
memory, the SSD device and its size.
**If it differs:** under about 650 GB pinnable on the GPUs' node (estimate: 600 GB plus 29.4 GB, with a margin):
H = 600 GB does not fit; ask the author (checkpoint D, §4.2). GPUs 0 to 3 are not four GPUs on one node: STOP and ask
the author, as for a split. Moving the run to other GPUs needs all of: the container created again with
`--gpus '"device=<a,b,c,d>"'`; the profile's `CUDA_VISIBLE_DEVICES` set to the same four, after §4.3's install or with
the patch re-cut (§4.1); `BL_NUMA_NODE` set to their node; `bl_stop`'s GPU-0 wait changed
(`baselines/common/lib.sh:129`); the chain's and the sweep's GPU guards and GPU-unit stamps changed
(`chain_after_trial.sh:45-49` and `:155`, `sweep_70B.sh:49-53` and `:167`, which read the first four GPUs); and the
change recorded in `LOG.md`. Another GPU model: STOP (§3.1).
**Expected lessons:** this box's GPUs 0 to 3 were all on node 0 except on 2026-12-08 21:30, when a dead GPU made a
node-1 GPU index 3 (`LOG.md`); the scripts check it at every launch for that reason.

### 3.3 The GPU pool and the check boots

**Status:** not started
**Goal:** the pool our arm gets on the new GPUs, and every system's check boot passing there, before any measurement.
**Runs on:** the new host's shell and the container
**Touches:** `results/.current_run` (emptied once, below; rewritten at every boot), the profile's `GPU_KV_TOKENS`
(only if it differs), one run folder a boot under `results/`, `results/checks_70b_<HOST_TAG>/` (new),
`/mnt/ssd/hicache_l3` and `/mnt/ssd/baselines` (emptied before every boot, `evaluations/scripts/check_model.sh:91`),
the container's and the host's servers
**Takes:** 2 to 5 h (estimate); GPUs busy

First the launch environment every host-side boot had on this box
(`results/baselines_70b_tp4_tests_1206/chains/ chain_decode.sh:18-21`), in the shell that runs the checks:

```bash
# host (new host): the docker shim (only where docker needs sudo), offline Hugging Face, and the Python headers
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH HF_HUB_OFFLINE=1 \
  CPATH=/home/wanhr/.local/python312-dev/usr/include/python3.12:/home/wanhr/.local/python312-dev/usr/include
echo "docker: $(command -v docker)"; echo "HF_HUB_OFFLINE: $HF_HUB_OFFLINE"
echo "Python.h: $(ls /home/wanhr/.local/python312-dev/usr/include/python3.12/Python.h /usr/include/python3.12/Python.h 2> /dev/null | head -1)"
```
-> `docker: .../setup/docker_shim/docker`, `HF_HUB_OFFLINE: 1`, and a `Python.h` path; an empty `Python.h:` means
`setup/python_headers.sh` has not run (a host Python with its own headers needs no `CPATH`).

```bash
# host (new host): before the first boot, empty the launcher's current-run pointer. HEAD's names main's run
# ../evaluations/rate/r075/30B_GAIA/vllm_lmcache/n64_s0, whose tracked server.pid (44488) the first stop of
# check_model.sh or run_baselines.sh would signal if a process of this account (host) or the container has that pid;
# the runner empties the file itself after its first stop
cd /home/wanhr/sglang/agent_cache && echo "before: $(cat results/.current_run)" \
  && { [ "$(cat results/.current_run)" = "../evaluations/rate/r075/30B_GAIA/vllm_lmcache/n64_s0" ] \
       || { echo "STOP: the pointer is empty or names another run; leave it"; false; }; } \
  && : > results/.current_run && echo "after: [$(cat results/.current_run)]"
```
-> `before: ../evaluations/rate/r075/30B_GAIA/vllm_lmcache/n64_s0` and `after: []`.
`STOP: the pointer is empty or names another run`: a run has booted on this checkout already (or this block ran before);
the file is left as it is. Before a commit, restore it from HEAD (§7).

```bash
# host (new host): where this host's check boots write: check_model.sh reads CHECK_OUT (its line 29) and refuses a
# folder outside agent_cache/ (line 30); <HOST_TAG> as in §3.1
export CHECK_OUT=/home/wanhr/sglang/agent_cache/results/checks_70b_<HOST_TAG> && mkdir -p "$CHECK_OUT" \
  && echo "CHECK_OUT: $CHECK_OUT"
```
-> `CHECK_OUT: /home/wanhr/sglang/agent_cache/results/checks_70b_<HOST_TAG>`. `evaluations/checks/llama3_3_70b/` and
`results/baselines_70b_tp4_tests_1206/official_checks_1208/` are this VM's records: never write into them.

Then run `RTX_70B_HANDOFF.md` §3.7 to §3.9 and §4 (our arm with `OURS_ENGINE=engine_tp_20261206`: `check_model.sh`
defaults to `engine_main1f68_20261201`, which refuses TP 4; TokenCake's own check with `--wait-s 60`, the agent's
value of 2026-12-08), reading every `evaluations/checks/llama3_3_70b/` in their commands as `$CHECK_OUT/`: §3.8's
mkdir and launch log (runbook lines 534-536), its watch line (538) and its verdict block (543-546); §3.9's launch log
(603) and level table (610); §4's `summary.txt` grep (664) and `ours.log` (669). Left as written, §4's grep reads this
VM's `ours: PASS` line, which looks like gate B passing on the new host. Then the official checks of continuum,
continuum_lmcache and vllm_lmcache on the adopted scripts (`LOG.md`, 2026-12-08, "The author's decisions"; the commands
in `results/baselines_70b_tp4_tests_1206/README.md`), with `CHECK_OUT=$CHECK_OUT/official`; into its `rope/` copy the
new host's probes of the five engines they do not rerun, from `$CHECK_OUT/rope/`, never the 2026-12-06 ones.

**Expected result:** the pool 615,808 tokens (measured on this box 2026-12-06); every check `PASS`; the level table's
recompute times within 1.3 x of each other (the runbook's §3.9 rule, an estimate; this box: 4.564 to 4.629 s,
measured 2026-12-06).
**If it differs:** another pool: write it into the profile (runbook §3.7's block) and record it; every cap and K
downstream follows from the new runs anyway. A failed check: runbook §3.8's "If it differs", then `LOG.md`.
**Expected lessons:** the same GPU model should give the same pool; a different one means the driver, the image or
the memory fraction changed, and the record must say which.

## 4. The rest of the evaluation

The staged scripts (`results/host_trial_70b_1208/staged_changes/`, its README) carry the plan from the trial to the
sweep: the install, the check of the four other methods at H, cap 12, main's calibration rule, the sweep in main's
order with stage 1 checked by script. They were written for this box and this trial folder; §4.1 says what to change.

### 4.1 Fix and adapt the staged scripts

**Status:** not started; the fourth review (workflow `wf_553d1837-c67`, 2026-12-11 19:46 to 20:20 UTC) confirmed 11
findings, none applied when the VM stopped at 20:22; rows 12 to 14 found 2026-12-12
**Goal:** the staged scripts free of the review's findings and set for the new host, then reviewed again.
**Runs on:** any shell; no GPU
**Touches:** `results/host_trial_70b_1208/staged_changes/` (copy the current set into `before_r4/` first, as
`before_r3/` was kept)
**Takes:** 2 to 4 h with a review (estimate)

The fourth review's findings: its 11 confirmed verdicts in rows 1 to 10 (a row may hold several, and one defect was
reported three times), its refuted B1 in row 11, and three found since (rows 12 to 14). The review's journal is
`~/.claude/projects/-home-wanhr-sglang/7e68a8df-f4a3-4b79-b1ad-e9037e631e0e/subagents/workflows/wf_553d1837-c67/journal.jsonl`
on this VM, and in `notes.tgz` (§2.1) on a new host; its verdicts are on lines 11 to 13. Section numbers and "the
handoff" in rows 1 to 11 are `RTX_70B_HANDOFF.md`'s, as `handoff_s2_edits.py` and `handoff_s5_edits.py` leave it:

| # | Journal id | File | Defect | Fix agreed by the skeptic |
|---|---|---|---|---|
| 1 (minor) | rules-1 | `stage1_70B.py` | "all slots in use" reads the 900-3000 s mean of `live`; main reads both late rows (EVAL_PLAN.md 2298-2299), so a healthy run filling near 900 s prints False | `full` = `live` at the cap in 1800-2400 and in 2400-3000; print both |
| 2 (minor) | rules-2 | `calib_rule.py` | the 1 s bracket's upper end needs every 5-minute TTFT over 1 s; main's is the smallest cap with any (KNEE.md 57-58) | `over` = caps whose largest 5-minute TTFT is at least 1 s; the upper end `min(over)` |
| 3 (minor) | PH-1, and the rules skeptic's missed item | `calib_rule.py`, `chain_after_trial.sh`, `handoff_s5_edits.py` | the ceiling check's `STOP` has no way forward: CAP is always recomputed, and the chain refuses caps other than 64, 96, 128 | an optional chosen cap, `calib_rule.py H [CAP]`, checking caps up to it and printing its sweep line; the chain takes any multiple of 8 from 8 to 128; the handoff's "run the rule again" replaced |
| 4 (nit) | rules-3, and PH's missed item 1 | `calib_rule.py` | the ceiling check fires on refused reads alone (an OR); main's stop needs a slowdown with them (EVAL_PLAN.md 2226), as `stage1_70B.py` does; its advice `CAP - 8` can name the cap it flagged | AND (X under 0.9 X_max or the late ratio under 0.9, with 5 % or more of 25 or more events refused); advise `8 * ((lowest flagged - 1) // 8)` |
| 5 (nit) | rules-4 = B3 = PH-4 (a) | `handoff_s5_edits.py` 188 | "the four `stage 1, ...` lines": the script prints five, then the verdict | "the five `stage 1, ...` lines and the `stage 1:` verdict" |
| 6 (nit) | PH-4 (b) | `handoff_s5_edits.py` 95 | "0 of 5 read dispatches": 5 is events | "0 of 5 read events (20 dispatch lines)" |
| 7 (nit) | PH-4 (c) | `handoff_s5_edits.py` | §5.3's Touches and §7's layout row omit `stage1_70B.py` (and §5.3's, `sweep_70B.sh`) | add them |
| 8 (nit) | PH-2, PH-3, PH's missed items 2 to 4 | `handoff_s5_edits.py`, `handoff_s2_edits.py` | after the install the handoff's power-off pointers lead nowhere, and §5.1 gives no way to stop the chain; finding 15 says 40 GB where the profile sets `NUMA_IDLE_GB=20`; stale pointers (§2's K bullet, finding 13 on `plot_rate_sweep.py`, §5.1's `README_70B.md`) | an "after a power-off" paragraph in §5.3 (mount, `docker start`, the GPU-node check, the cut run aside, the same command); a stop block for the chain (adapted from PH-2's `kill -- -"$(pgrep -f '[c]hain_after_trial.sh' \| head -1)"`: match the driver with the anchored `'^bash /[^ ]*chain_after_trial\.sh'`, since an agent's shell that holds the pasted text also matches the bracketed pattern; then the replay and the two `stop_server.sh`, as §4.4's block); the texts corrected |
| 9 (nit) | PH-5 | `staged_changes/README.md` | step 2 says the handoff's §0, §5, §6, §7 are edited by hand; the install already runs `handoff_s5_edits.py`; line 15 describes TokenCake's old check | say so; list `handoff_s5_edits.py`; reword line 15 |
| 10 (nit) | B2 | `sweep_70B.sh` | `stage1_70B.py`'s path is resolved after the `cd`, so a relative launch from its own folder stops | resolve it before the `cd` |
| 11 (refuted; optional, not counted) | B1 | `handoff_s5_edits.py` | (finding B1 was refuted: stage 1's stop is main's written rule; main kept 14B_GAIA past it once, by the author's choice) | one sentence in §5.3: keeping CAP after a stage-1 stop is the author's call |
| 12 (major) | none: the gap was recorded 2026-12-08 (`LOG.md:454-458`, which leaves where the sweep sets these settings to the author), and the staged scripts did not take it up; found again 2026-12-12 | `chain_after_trial.sh:24`, `sweep_70B.sh:24` | both export only the docker shim; the test chains also export `HF_HUB_OFFLINE=1` and the Python headers' `CPATH` (`results/baselines_70b_tp4_tests_1206/chains/chain_decode.sh:18-21`, `results/baselines_70b_tp4_tests_1206/run_tests.sh:25`), which every host vLLM boot needs: without the first the gated repo refuses `tokenizer.model` (`LOG.md`, "the host vLLMs run offline"), without the second Triton cannot build its launcher (`LOG.md` §3.8) | with the author's OK (`LOG.md:458`), in both scripts replace line 24's shim-only export with one that also sets `HF_HUB_OFFLINE=1` and `CPATH`, the paths written out as §3.3's block writes them; do not copy `chain_decode.sh:18`'s `H=` line: both scripts use `H` for the host tier (`chain_after_trial.sh:26`, `sweep_70B.sh:27`). Until then, §3.3's export in the shell that launches them |
| 13 (major) | none: the hand-off's review, 2026-12-12 | every `&` launch line: §4.4 and §4.6 here (fixed), `handoff_s5_edits.py:55` and `:168`, the `sweep:` line `calib_rule.py:200` prints, the header lines `chain_after_trial.sh:17-18` and `sweep_70B.sh:11-12` | zsh runs every `&` job at nice 5 (its `BG_NICE` option, on by default), through `setsid` as well; the trial's chain was launched that way from the agent's zsh at nice 0 and ran at nice 5, so the host-side baselines ran niced and the container's servers did not (measured 2026-12-11; `zsh -fc 'sleep 1 & ps -o ni= -p $!'` prints 5 and `bash -c` the same line 0, 2026-12-12) | wrap each launch line, unchanged, in `bash -c '...'`, and check the driver's niceness after the launch with an anchored pattern (§4.4, §4.6) |
| 14 (minor) | none: the hand-off's review, 2026-12-12 | `chain_after_trial.sh:106-114`, `sweep_70B.sh:142-150`, `check_gate.sh:62-67`; `chain_host_trial.sh:52-57` if the trial runs again | the NUMA samplers loop over nodes 0 and 1 under a fixed `n0_`/`n1_` header: on a one-node host each row comes out 7 fields short (on this VM: `awk: fatal: cannot open file '/sys/devices/system/node/node1/meminfo'`), and a GPUs' node other than 0 or 1 is never sampled; `check_gate.sh` reads the columns by position (`$6` n0_held, `$11` n1_held, `$13` n0_foreign, `$16` oom_kill), so it then misses OOM kills | loop over `/sys/devices/system/node/node[0-9]*` and write the header to match; change `check_gate.sh:62-67` with them, by header name, with the GPUs' node in place of node 0 |

What the new host changes in them (from §3.2): the GPU indices and node in the chain's and the sweep's launch guards;
`BL_NUMA_NODE` and `NUMA_IDLE_GB` in `after_trial.patch`'s profile hunk (re-cut the patch: the staged README's recipe);
`check_gate.sh`'s node checks (node 0 holds the tiers, node 1 grows under 10 GB) and `trial_rule.py`'s node-1 record,
both written for a two-node box with the GPUs on node 0; H's allowed values (600, 800) wherever they are checked;
`SSD_CAP_GB` for the new disk; the forced docker shim (keep it only where docker needs sudo); and the trial folder:
on a new host the calibration runs go to a new folder (for example `results/calib_70b_<host>_<date>/`), so the scripts
never mix this VM's runs with the new host's (main runs every run of a cell on one unit, `EVAL_PLAN.md` §3.5). The
folder is written into `chain_after_trial.sh:36`, `install_after_trial.sh:15`, `calib_rule.py:37`, `trial_rule.py:21`,
`check_gate.sh:23` and `sweep_70B.sh:61` (as code), into the texts of `handoff_s2_edits.py` and
`handoff_s5_edits.py`, and, if the trial runs again (§4.2), into `results/host_trial_70b_1208/chain_host_trial.sh:20`
(`D=`), with its usage lines 11-12, whose `>` would overwrite this VM's `chain.log`, its forced shim at :18, and its
sampler's node loops at :52-57. Also:

- The profile's lines 28-35 and 42-47 (`LMC_GPU_WORKERS`, `CUDA_VISIBLE_DEVICES` among them) are the context of
  `after_trial.patch`'s profile hunks: change them after the install (§4.3), or re-cut the patch from
  `staged_tree_1211.tgz` (the staged README's recipe), or the install's `git apply --check` stops.
- The chain's and the sweep's GPU guards read the first four GPUs in `nvidia-smi`'s order, and sum `memory.used`
  over every GPU it lists; the engines use `CUDA_VISIBLE_DEVICES=0,1,2,3` in CUDA's order. The two orders agree on a
  host of identical GPUs (inference, not tested); on a host with other GPUs busy, the sum refuses every launch.
- Process priority (round 2's open item, workflow `wf_735e3d94-b0d`): the trial's chain and runner ran at nice 5,
  the container's servers at 0 (`ps -o pid,ni`, measured 2026-12-11), so the host-side baselines ran niced. The cause
  is zsh's `BG_NICE` (row 13), not a niced shell: the launching shell was at nice 0. Launch through `bash -c` and
  check the driver's niceness after the launch (§4.4, §4.6); the scripts may also record `ps -o ni= -p $$` in each
  driver log.
- The tests in the staged README (its lines 92-95) ran in this VM's scratch folders (`r3h/`, `recover/`), which are
  gone: rebuild them before the review.
- Round 2 left optional items open (round 2's journal, workflow `wf_735e3d94-b0d`, lines 6, 12 and 14; not in the
  staged README): the samplers lack `allocstall`,
  `pgsteal` and `nr_free_cma`; TokenCake's patch has no page alignment and its error names no CUDA error string.

**Expected result:** the scripts pass their own tests again (the staged README's test list) and a review finds nothing
to fix.
**If it differs:** a finding the fix does not cover: fix and review again; record each round in `LOG.md`.
**Expected lessons:** each review round here found real defects in the round before it; plan for one more round
after the host changes.

### 4.2 The host tier H

**Status:** not started; checkpoint D
**Goal:** the host tier for every method of the sweep, chosen with the author.
**Runs on:** the author's decision; the trial (if run) on the new host
**Touches:** nothing (a decision), or a new trial folder (and, as §4.4, the SSD's stores, the launcher's state files
and the servers)
**Takes:** 0, or about 4 h 30 min to run the trial again (derived: four runs of 1 h 05 min to 1 h 10 min with their
boots, measured in `chain.log`); GPUs busy if run

The evidence (§1): at cap 48 the 600 and 800 GB runs gave the same throughput with no read refused, and the GPU pool,
not the host tier, limited our arm; 160 GB failed. Two choices for the author:

1. **Take 600 GB** (150 GB a rank) on that evidence, if the GPUs' node holds it with the weights' page cache (§3.2).
   The calibration's caps 24 and 48 are then measured at 600 GB on the new host (§4.4).
2. **Run the trial again** on the new host, into a new folder under `results/` (§4.1): copy
   `results/host_trial_70b_1208/chain_host_trial.sh` there; set its `D`, its log path and its sampler's nodes; add
   the GPU-node guard of `staged_changes/chain_after_trial.sh:49-50`; point `trial_rule.py`'s folder (its line 21) at
   it; then its four runs, its rule unchanged. The two at the chosen size are the calibration's caps 24 and 48. Never
   launch it from its header line: that line's `>` overwrites this VM's `chain.log`, the record of the trial's times.

```bash
# host (new host), choice 2 only: the trial from its copy, through bash (zsh runs a `&` job at nice 5); <NEW_FOLDER>
# is the new folder's absolute path
bash -c 'setsid nohup bash <NEW_FOLDER>/chain_host_trial.sh >> <NEW_FOLDER>/chain.log 2>&1 < /dev/null &'
sleep 2; echo "trial nice: $(ps -o ni= -p "$(pgrep -fo '^bash /[^ ]*chain_host_trial\.sh')" | tr -d ' ')"
```
-> `trial nice: 0`. Watch: `tail -f <NEW_FOLDER>/chain.log`. Stop: §4.4's stop block, with `chain_host_trial` in
place of `chain_after_trial` in its two patterns. After a power-off: §4.8.

**Expected result:** H recorded in `LOG.md` with the author's words.
**If it differs:** a host with less memory on the GPUs' node: a smaller H, which nothing here measured between 160
and 600 GB; the author decides.
**Expected lessons:** the trial's question was this box's; its answer at cap 48 (no difference) is evidence, not a
measurement of the new host.

### 4.3 Install the staged changes

**Status:** not started
**Goal:** the staged patch and scripts in the checkout, with backups.
**Runs on:** the new host's shell, from `agent_cache/`, as its own command: it stops while any command line names a
driver script (`run_baselines.sh`, `chain_*.sh`, `sweep_70B.sh` and others), the line that started it included
**Touches:** the 7 files of `after_trial.patch`, TokenCake's fork (`baselines/tokencake/src`), `launcher.patch`,
`RTX_70B_HANDOFF.md`, the chain and gate copied beside the trial folder; backups under `/home/wanhr/rtx70b_backups/`
**Takes:** 10 min (estimate); GPUs idle

STOP until the author answers F (the baselines' NUMA binding, §1), and record the answer in `LOG.md`. The staged
profile hunk sets `BL_NUMA_NODE=0` with the patched `lib.sh`'s default `BL_NUMA_MEM=bind` (`--membind`,
`after_trial.patch:18-21`). For `--preferred`, add `BL_NUMA_MEM=preferred` to the profile after the install (the
patched `lib.sh` reads it from there). For no binding, the chain's and the sweep's guards (`chain_after_trial.sh:53`,
`sweep_70B.sh:57`) and the gate's node checks change as well (§4.1).

```bash
# host (new host): the install at H (600 or 800); it checks that the patch applies and stops on a second run
cd /home/wanhr/sglang/agent_cache && bash results/host_trial_70b_1208/staged_changes/install_after_trial.sh 600
```
-> `checks: the trial's four runs DONE, no driver, the patch applies, TokenCake's fork clean`, `backup: ...`,
`1. after_trial.patch applied: 7 files`, then a line for each of steps 2 to 5, and last
`installed for H = 600; tracked files changed now: <n>`.
`STOP: after_trial.patch does not apply (already installed?)`: it ran before. On a new host with the bundle's trial
folder, unless §4.1 changed the check, it stops first at
`STOP: h600/70B_FreeInference/points/n24_s0 has no DONE line: the trial is not over`.

**Expected result:** `git status` shows the 7 files changed as the patch says, TokenCake's patch 0001 applied, the
handoff rewritten for five rates; then record the install in `LOG.md`, and in `baselines/FROZEN.md` the 70B row it
still lacks (the kernels, LMCache's sm_120 rebuild, TokenCake's patch, Continuum's FlashInfer 0.3.0; owed since
2026-12-08).
**If it differs:** the trial check above: §4.1 adapts it to the new host's calibration folder.
**Expected lessons:** tested end to end on a scratch repo on 2026-12-11 (every step passed; a second run stops at the
patch check).

### 4.4 The check, then the calibration's caps at H

**Status:** not started
**Goal:** the four other methods booted and run at H (600 s at cap 48 each, TokenCake first), the verdict, then
unified's calibration caps at H.
**Runs on:** the new host's shell
**Touches:** the calibration folder (§4.1), its `check_h<H>/`, `chain_after_trial.log`; `/mnt/ssd/hicache_l3` and
`/mnt/ssd/baselines` (emptied before every boot, `baselines/common/run_baselines.sh:167`); `results/.current_run`
(rewritten at every boot) and `results/.run_baselines.pid` (rewritten by the runner, `run_baselines.sh:59`); the
container's and the host's servers
**Takes:** 1 h 40 min for the check, then 1 h 10 min a cap: 2 h 50 min with cap 12 alone, about 5 h with caps 24 and
48 as well (estimate: the trial's runs); GPUs busy

```bash
# host (new host): the chain at H, through bash: zsh runs a `&` job at nice 5 (its BG_NICE option). Add 24 48 after
# 600 when the trial did not run here, once §4.1 lets the chain take them; it needs §4.1's row 12, or §3.3's export
bash -c 'setsid nohup bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.sh 600 \
  >> /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.log 2>&1 < /dev/null &'
sleep 2; echo "chain nice: $(ps -o ni= -p "$(pgrep -fo '^bash /[^ ]*chain_after_trial\.sh')" | tr -d ' ')"
```
-> `chain nice: 0`. Within a minute the log shows five point lines, each
`<point>: RATE=0.125 CAP=<cap> HOST_GB=... DURATION=<600 or 3600> SEED=0 RUNS=... --trees,<K>` followed by its
`  <method>: ok` line (the four `check_h600/<method>/...` points, then `h600/70B_FreeInference/points/n12_s0`), then
`<time> check start, GPUs ...`; a `<time> STOP: ...` line names the guard that failed. Watch:
`tail -f /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_trial.log`. Paths change with §4.1's new
folder.

```bash
# host (new host): stop the chain as its header does, the replay added: the chain, its runner, the replay, then both
# servers (docker through the shim only where docker needs sudo)
docker ps > /dev/null 2>&1 || export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
pkill -f '^bash /[^ ]*chain_after_trial\.sh'; pkill -f '^bash [^ ]*run_baselines\.sh'; docker exec sglang_hicache pkill -f "[r]eplay_"
bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
echo "drivers left: $(pgrep -fc '^bash [^ ]*(chain_after_trial|run_baselines)\.sh')"
```
-> the two stop scripts print `stopped: ...`, `already stopped: ...` or `nothing to stop...`; then `drivers left: 0`.
The patterns start with `^bash `, so they never match the shell that holds this text (anchors:
`chain_after_trial.sh:20-21`). After a power-off, not this block: §4.8.

**Expected result:** in `chain_after_trial.log`, one line a method,
`  <method>: <method> DONE <time> requests <n> errors 0; <tier>; node 0 held +<g> GB, ..., OOM kills +0, ...`,
none containing `FAIL`; then one `check: PASS` line (`check_gate.sh:86`, `:88`); then the caps'
`unified DONE ... errors 0,` lines.
**If it differs:** `check: FAIL`: the method line above it that contains `FAIL` (`  <method>: FAIL, ...`, `(FAIL)` or
`(FAIL: ...)`) gives the method and the reason; move that method's folder `check_h<H>/<method>/` aside and run the
chain again after the fix.
**Expected lessons:** the check shows each tier's size and NUMA node at boot and its first offloads; it does not show
a tier filling, or a method's speed. It is also `continuum_lmcache`'s first boot at the sweep's pool (§6), and every
baseline's first boot at 600 or 800 GB on any host: TokenCake's pinned tier at that size (its patch 0001) and
LMCache's pinned buffers are untested there (on the H200 one pinned allocation of TokenCake's succeeded at 122 GiB and
failed at 130 and 149 GiB, `baselines/tokencake/start_server.sh:30`).

### 4.5 The calibration rule and the numbers check

**Status:** not started; checkpoint C, a report: once the numbers are checked the sweep starts without waiting for
the author (their instruction of 2026-12-11, `LOG.md` "The sweep is laid out as main's cells")
**Goal:** main's cap, capacity and five rates from the calibration's caps, checked before the sweep.
**Runs on:** the new host's shell (CPU only)
**Touches:** `evaluations/rate/README_70B.md` (new: the rule's numbers); a scratch layout for the analysis check
(below), under the calibration folder in `results/`
**Takes:** 1 h with the check of the numbers (estimate)

```bash
# host (new host): main's rule over the measured caps at H (prints the table, the rule, the five rates, the sweep line);
# the path is the trial folder's until §4.1 moves the scripts to the new folder
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B results/host_trial_70b_1208/staged_changes/calib_rule.py 600
```
-> per cap its windows and late test; `X_max`, the cycle, N*, CAP (1.85 N* to a multiple of 8, 1.77 N* beside it), c =
X_max / 57.5, the five rates 0.5 c to 2.5 c with their tags and K, and
`sweep: setsid nohup bash .../sweep_70B.sh <CAP> <H> <X_MAX> <five tags> ...`. `still rising`: measure cap 64 first
(§4.4's launch block with `64` after `600`; finished points are skipped). `STOP: the ceiling does not hold to CAP`:
main's action, the multiple of 8 below the flagged cap (§4.1, rows 3 and 4).

Beside the rule (the staged README's step 4), run main's per-point analysis on the five methods' runs at H (the check's
four and unified's cap 12) at TP 4, so a log these scripts cannot read shows before the sweep and not after it:
`cell_summary.py`, `session_summary.py` and `trace_fidelity.py`; in the container under `nice`,
`plot_ttft_over_time.py`, `timeline_point.py`, `compare_point.py` and `plot_rate_prefill_decode.py --partial`; over a
scratch layout under the calibration folder in `results/`, never under `evaluations/rate/`. Count
`grep -ac 'Extracted func_call'` in `continuum_lmcache`'s `server.log` against its finishing requests,
`grep -ac 'Request job id finishing'` (main's four headline 14B SWE-bench runs: 4 in 47,018, §5). A script that fails on
a TP-4 log is fixed before step 10.

**Expected result:** the sweep line, and `README_70B.md` with X_max, both forms of N*, the 1 s bracket, CAP, c, the
tags, K and the arrivals in the window. Check each window, the cycle, the rounding and K against the seeded arrivals
before step 10 (this box used an adversarial review for it).
**If it differs:** the two forms of N* give different caps: CAP stands (main's rule); say so beside CAP in
`README_70B.md`. Fewer than 25 arrivals in the window at 0.5 c is likely at the 70B's low capacity (§5); record it.
**Expected lessons:** at cap 48 this box queued about half the sessions at the server (§1), and the cut cap-24 run
at 600 GB had a mean TTFT of 0.38 s over 300-900 s and 0.60 s over 600-1,020 s (`closed_loop.py --client`, measured
2026-12-12; not a result: early windows, shorter prompts, cut), so the 1 s bracket likely lies between 24 and 48;
caps 12, 24 and 48 at H decide it. A CAP above 64 becomes 64 by the agent's rule, which the author has not
confirmed for the 70B (§1, "Open for the author"): checkpoint C's report says so when it applies.

### 4.6 The SWE-bench sweep

**Status:** not started
**Goal:** the 25 runs (five rates x five methods) in main's order, as `evaluations/rate/r<tag>/70B_FreeInference/`.
**Runs on:** the new host's shell
**Touches:** `evaluations/rate/` (the five points and their 25 run folders, `runner_70B.log`, `numa_memory_70B.tsv`,
`sweep_70B.sh` and `stage1_70B.py` copied there); `/mnt/ssd/hicache_l3` and `/mnt/ssd/baselines` (emptied before
every boot, `baselines/common/run_baselines.sh:167`); `results/.current_run` and `results/.run_baselines.pid`
(rewritten at every boot and by the runner); the container's and the host's servers
**Takes:** about 30 h (estimate: 25 runs of 1 h 10 min, with boots); GPUs busy

```bash
# host (new host): the scripts beside the sweep, then the sweep through bash (zsh runs a `&` job at nice 5), with the
# arguments of the `sweep:` line §4.5 printed (that line without its `sweep: ` prefix is the same command)
cp /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/staged_changes/{sweep_70B.sh,stage1_70B.py} /home/wanhr/sglang/agent_cache/evaluations/rate/
bash -c 'setsid nohup bash /home/wanhr/sglang/agent_cache/evaluations/rate/sweep_70B.sh <CAP> <H> <X_MAX> <T1> <T2> <T3> <T4> <T5> \
  >> /home/wanhr/sglang/agent_cache/evaluations/rate/runner_70B.log 2>&1 < /dev/null &'
sleep 2; echo "sweep nice: $(ps -o ni= -p "$(pgrep -fo '^bash /[^ ]*sweep_70B\.sh')" | tr -d ' ')"
```
`<CAP>`: §4.5's CAP; `<H>`: 600 or 800; `<X_MAX>`: X_max to three decimals (1.143 in the trial); `<T1>` to `<T5>`: the
five rate tags, three digits each, ascending (`010` for 0.010), as `sweep_70B.sh:13-15` defines them and `:29-39` checks
them. -> `sweep nice: 0`. Within a minute the log shows the gate's four `  <method>: <method> DONE ... errors 0; ...`
lines and `check: PASS`; then five point lines,
`evaluations/rate/r<tag>/70B_FreeInference/points/n<CAP>_s0: RATE=0.<tag> ... (K <K>)`, each followed by five
`  <label>: ok` lines; then
`<time> 70B_FreeInference sweep: cap <CAP>, host <H> GB (...), X_max <X_MAX>, rates <tags>; the pair launched, ...`.
A `STOP` line names what was refused. Watch: `tail -f /home/wanhr/sglang/agent_cache/evaluations/rate/runner_70B.log`.
Order: the pair at the top rate (unified, then continuum_lmcache) and at the bottom rate (continuum_lmcache, then
unified); then stage 1 by script; then the other three methods at both; then the middle rates. After an interruption:
§4.8, then the same command; finished methods are skipped.

```bash
# host (new host): stop the sweep in its header's order (sweep_70B.sh:19-21): the sweep, its runner, the replay, then
# both servers (docker through the shim only where docker needs sudo)
docker ps > /dev/null 2>&1 || export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
pkill -f '^bash /[^ ]*sweep_70B\.sh'; pkill -f '^bash [^ ]*run_baselines\.sh'; docker exec sglang_hicache pkill -f "[r]eplay_"
bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
echo "drivers left: $(pgrep -fc '^bash [^ ]*(sweep_70B|run_baselines)\.sh')"
```
-> the two stop scripts print `stopped: ...`, `already stopped: ...` or `nothing to stop...`; then `drivers left: 0`.

**Expected result:** about 4 h 40 min in (derived: the pair's four runs of 1 h 10 min), `stage 1: go on (...)` after the
five `stage 1, ...` rows; at the end `70B_FreeInference sweep end`, and 25 runs done with 0 errors:
`grep -cE '^[a-z_]+ DONE .* errors 0,' /home/wanhr/sglang/agent_cache/evaluations/rate/runner_70B.log` prints 25 (the
gate's indented lines and the `ALL DONE` lines are not counted).
**If it differs:** `stage 1 stops the chain before the rest`: main's action is the next lower multiple of 8 as CAP
(new points, the same command with it); keeping CAP is the author's call (main did so once, for 14B_GAIA). Unified's
slots never fill at the top rate: main then adds two higher rates (its 0.175 and 0.250, `EVAL_PLAN.md` §4.16; about
3.5 c and 5 c here, derived from the 14B's c of 0.0495); nothing is written for the 70B, so ask the author.
**Expected lessons:** stage 1 is main's check that unified holds its ceiling with every slot in use at the top rate;
here a script reads it, since nobody is sure to be awake when the pair ends.

### 4.7 Tables, figures and README_70B.md

**Status:** not started
**Goal:** the cell's tables and main's ten figures, and `README_70B.md` in the form of `evaluations/rate/README.md`.
**Runs on:** the new host's shell and the container (the figures, under `nice`)
**Touches:** `evaluations/rate/` (tables, `figures/70B_FreeInference/`, `README_70B.md`)
**Takes:** 30 min (estimate); GPUs idle

Main's per-cell commands (`EVAL_PLAN.md` §4.16.7: its table blocks at lines 2301-2309, its figure block at
2313-2317) read main's rate tags (`r125`); the 70B's tags are §4.6's. `<CAP>` and `<T1>` to `<T5>` as in §4.6.

```bash
# host (new host): per rate, the point's tables, then every run of the cell checked against its trace (about a minute
# a point)
cd /home/wanhr/sglang/agent_cache && CELL=70B_FreeInference; CAP=<CAP>
for t in <T1> <T2> <T3> <T4> <T5>; do P=evaluations/rate/r$t/$CELL/points/n${CAP}_s0; echo "== r$t"
  nice -n 19 ionice -c3 python3 -B evaluations/scripts/cell_summary.py $P --csv
  nice -n 19 ionice -c3 python3 -B evaluations/scripts/session_summary.py $P --csv; done
for c in evaluations/rate/r*/$CELL; do
  echo "== $c"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py $c --csv; done
```
-> per rate a `== r<tag>` line, a `cell_summary.py` table (one row a method) ending in its `WALL CAP: [...]` line,
and a `session_summary.py` table; then per rate five `trace_fidelity.py` rows and `wrote .../trace_fidelity_s0.csv`.
Pass: 0 errors, no `NOT CLEAN` or `CHECK` line, `PASS` on every `trace_fidelity.py` row (as
`evaluations/rate/README.md:834-836` shows for the 30B).

Then main's figure block (`EVAL_PLAN.md:2313-2317`) with `CELL=70B_FreeInference; CAP=<CAP>` in its first line:
`plot_rate_sweep.py` finds the points by `r*/<cell>/points/n<cap>_s<seed>`
(`evaluations/scripts/plot_rate_sweep.py:102`), so the cell and the cap are all it needs.

```bash
# host (new host): the per-rate figures, drawn in the container as the host user (about 3 min; docker through §3.3's
# export where it needs sudo)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'for r in r<T1> r<T2> r<T3> r<T4> r<T5>; do P=evaluations/rate/$r/70B_FreeInference/points/n<CAP>_s0; nice -n 19 python3 -B evaluations/scripts/plot_ttft_over_time.py $P; nice -n 19 python3 -B evaluations/scripts/timeline_point.py $P; nice -n 19 python3 -B evaluations/scripts/compare_point.py $P; done'
```
-> per rate `wrote .../n<CAP>_s0_ttft_over_time.png, .pdf and .csv`, five
`wrote .../n<CAP>_s0_timeline_<method>.png: ...` lines and
`cut: minute 50; common requests ...; wrote .../n<CAP>_s0_compare.png and .csv` (as `evaluations/rate/README.md:842-843`
shows for the 30B).

**Expected result:** per rate the tables with no `NOT CLEAN` or `CHECK` line and `PASS` on every `trace_fidelity.py`
row; ten figures in `evaluations/rate/figures/70B_FreeInference/`.
**If it differs:** `STOP: ... prompt tokens computed from the log is 0.000 times the client's`: the TP-4 log fix of
2026-12-11 is missing from the checkout (§2's table).
**Expected lessons:** at TP 4 the server logs carry a rank tag; only two figure scripts read them, and both were fixed
and tested on main's H200 runs and this box's 70B runs. Both admit rank 0's lines only (`(?: TP0)?`,
`scripts/timeline.py:69`, `evaluations/scripts/plot_rate_prefill_decode.py:83`), so no event is counted four times.

### 4.8 After a power-off

**Status:** when needed (this VM powered off from outside four times, 2026-12-06 and 2026-12-08)
**Goal:** a chain or a sweep cut by a power-off relaunched on the same settings, with the cut run kept aside and never
counted, as main's rule asks (`EVAL_PLAN.md:2207-2214`) and as the trial did twice
(`results/host_trial_70b_1208/interrupted_20261208_0640/`, `interrupted_20261208_1507/`).
**Runs on:** the new host's shell, as the account (sudo for the mount and for a root-owned run folder)
**Touches:** `/mnt/ssd` (mounted), the container (started), `results/interrupted_70b_<STAMP>/` (new: the cut run, its
driver log, a copy of its `launcher.log`), the cut point's `launcher.log` (its last line removed), `runner_70B.log`
(one line, the sweep only); then, by the relaunch, all that §4.4 or §4.6 touches
**Takes:** 10 min (estimate), then the relaunch; GPUs idle until the relaunch

Never run a `stop_server.sh` before the cut run is moved aside: `results/.current_run` still names that run, whose
`server.pid` holds a pid of the dead boot, which the stop script would signal (the trial's README, lines 63-67).

```bash
# host (new host): the SSD and the container after a restart; <SSD_DEVICE> is the disk runbook §3.3 formatted (this
# VM's was /dev/vdc); docker through the shim only where docker needs sudo
docker ps > /dev/null 2>&1 || export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
findmnt -n /mnt/ssd > /dev/null || sudo mount <SSD_DEVICE> /mnt/ssd
echo "ssd: $(findmnt -n -o SOURCE,FSTYPE /mnt/ssd)"; echo "container: $(docker start sglang_hicache)"
```
-> `ssd: <SSD_DEVICE> ext4` and `container: sglang_hicache`. `wrong fs type` from `mount`: the restart wiped a local
disk; format it again (runbook §3.3). The stores are emptied before every boot anyway.

```bash
# host (new host): the NUMA node of each of GPUs 0 to 3 (read-only)
echo "GPU nodes: $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -4 | tr 'A-Z' 'a-z' | sed 's/^0000//' | while read -r b; do cat "/sys/bus/pci/devices/$b/numa_node"; done | tr '\n' ' ')"
```
-> `GPU nodes: 0 0 0 0 ` (or four of the node §3.2 recorded). Another node, or fewer than four: a GPU did not come back
(on this VM, the boot of 2026-12-08 21:30 UTC); do not relaunch; ask the author.

```bash
# host (new host): the cut run, read-only: a point whose launcher.log ends in a LAUNCH line; <ROOT> is the folder the
# chain or the sweep writes (§4.1's calibration folder, or evaluations/rate), relative to agent_cache/
bash -c 'cd /home/wanhr/sglang/agent_cache && for l in $(find <ROOT> -path "*/points/*/launcher.log" | sort); do
  last=$(tail -n 1 "$l"); case "$last" in *" LAUNCH "*) ;; *) continue ;; esac
  pt=${l%/launcher.log}; arm=${last%% *}; run=$(set -a; . "$pt/settings.env"; echo "$RUNS/$arm/$POINT")
  echo "point: $pt"; echo "  arm: $arm"; echo "  run folder: $run (owner: $(stat -c %U "$run" 2> /dev/null || echo none))"
  echo "  driver log: ${last##*-> }"; done; echo "points searched: $(find <ROOT> -path "*/points/*/launcher.log" | wc -l)"'
```
-> `points searched: <n>` after one `point:` group: the cut point, its `arm:`, its `run folder:` with its owner and
its `driver log:`. No group: nothing was cut (a power-off between runs); go to the relaunch. Two groups: an earlier
cut was never moved aside; move each, one at a time.

```bash
# host (new host): move the cut run aside, keeping it (<POINT_DIR>, <ARM>, <RUN_DIR> and <DRIVER_LOG> as the block above
# printed them; <STAMP>: the power-off's UTC day and time, for example 20261214_0310); sudo only for a root-owned folder
bash -c 'cd /home/wanhr/sglang/agent_cache && D=results/interrupted_70b_<STAMP> && { [ ! -e "$D" ] || { echo "STOP: $D exists"; false; }; } \
  && case "$(tail -n 1 <POINT_DIR>/launcher.log)" in "<ARM> LAUNCH "*) ;; *) echo "STOP: launcher.log does not end in a <ARM> LAUNCH line"; false ;; esac \
  && mkdir -p "$D" && cp <POINT_DIR>/launcher.log "$D/" && mv <DRIVER_LOG> "$D/" \
  && { mv <RUN_DIR> "$D/<ARM>_run" 2> /dev/null || sudo mv <RUN_DIR> "$D/<ARM>_run"; } \
  && { [ -z "$(find "$D" ! -user "$(id -un)" -print -quit)" ] || sudo chown -R "$(id -u):$(id -g)" "$D"; } \
  && sed -i "\$d" <POINT_DIR>/launcher.log && echo "moved aside: $(ls "$D" | tr "\n" " ")" \
  && echo "launcher.log now ends: $(tail -n 1 <POINT_DIR>/launcher.log | cut -d" " -f1-3)"'
```
-> `moved aside: <driver log> launcher.log <ARM>_run` and `launcher.log now ends: <arm> DONE <time>` (or nothing, if
the cut run was the point's first). Tested on a scratch layout on 2026-12-12 (both STOP guards included).
`STOP: ... exists`: pick another `<STAMP>`. `mv: cannot stat` the driver log: the run was cut before its log began;
delete the new folder, take `mv <DRIVER_LOG> "$D/" &&` out of the block and run it again.

```bash
# host (new host): every point's pinned files unchanged since its first launch (read-only; the runner checks the same
# at each launch, run_baselines.sh:147-148)
bash -c 'cd /home/wanhr/sglang/agent_cache && for f in $(find <ROOT> -path "*/points/*/inputs.sha256" | sort); do
  echo "${f%/inputs.sha256}: $(sha256sum --quiet -c "$f" > /dev/null 2>&1 && echo unchanged || echo CHANGED)"; done'
```
-> one line a point, each `unchanged`. `CHANGED`: a pinned script or the trace changed since the first launch; the
runner would refuse that point (`run_baselines.sh:147-148`); find the change
(`cd /home/wanhr/sglang/agent_cache && sha256sum -c <point>/inputs.sha256`) and ask the author.

```bash
# host (new host), the sweep only: main's relaunch record (EVAL_PLAN.md:2209-2210)
echo "relaunch $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -4 | tr '\n' ' ')" \
  >> /home/wanhr/sglang/agent_cache/evaluations/rate/runner_70B.log \
  && echo "last line: $(tail -n 1 /home/wanhr/sglang/agent_cache/evaluations/rate/runner_70B.log)"
```
-> `last line: relaunch <time>, GPU GPU-<uuid> GPU-<uuid> GPU-<uuid> GPU-<uuid> `.

Then note the power-off, the cut run and the relaunch in `evaluations/rate/README_70B.md` (the sweep) or the
calibration folder's `README.md` (the chain), and in `LOG.md`; then the same launch block as before, unchanged:
§4.4's for the chain, §4.6's for the sweep. Finished methods are skipped; the cut method runs again from its start.

**Expected result:** the cut run in `results/interrupted_70b_<STAMP>/`, the account's; the cut point's `launcher.log`
ending in its last `DONE` line; every point `unchanged`; the relaunch's driver line and `<driver> nice: 0`.
**If it differs:** the relaunch prints `<arm> STOP ...: <run folder> exists, left by an earlier attempt`: the move
above did not run for that point; `STOP: the trace or a script changed since this folder's first launch`: the pins
check above.
**Expected lessons:** the runner refuses a run folder an earlier attempt left (`run_baselines.sh:151-153`), so a cut
run is never silently overwritten or mixed into a result; keeping it aside, rather than deleting it as main does,
keeps its server log for the record of when and how the box went down.

## 5. Later: the GAIA and Terminal-Bench cells

The author put these after SWE-bench (2026-12-11). The traces are in `data/eval/` (copied from the H200 box, checked
against main's pins, `LOG.md`:732); the 70B replays them as they are, as main's 14B and 30B did.

**Status:** not started; checkpoint E
**Goal:** the author's decisions below, then a GAIA and a Terminal-Bench sweep laid out as §4.6's.
**Runs on:** the author's decisions; then the new host's shell
**Touches:** nothing until decided; then copies of `sweep_70B.sh` and `stage1_70B.py`, `evaluations/rate/`
**Takes:** unknown until decided (estimate: about 30 h a column, as §4.6); GPUs busy when run

Before they run, the author decides (checkpoint E; workflow `wf_19ffb53a-cea`'s readiness lens has the evidence):

- **The cap:** main used one cap per model across its columns (the SWE-bench cell's), by the author's choice.
- **The rates:** main shares SWE-bench's rates across a model's columns, "so the columns share an axis"; capacities
  use 21.4 requests a session for GAIA and 28.0 for Terminal-Bench, not SWE-bench's 57.5.
- **Stage 1:** `stage1_70B.py` judges against SWE-bench's X_max and would have stopped main's own 14B_GAIA cell, which
  main ran on (its refused reads, 12.6 %, stated as a limit). Each column needs its own expected X (main's simulator is
  not on this box; main's measured unified X at the top rate, 0.125, was 0.33 to 0.37 of the model's SWE-bench X_max:
  derived from 0.932 and 1.012 against the 14B's 2.847, 1.670 and 1.521 against the 30B's 4.482) and a rule for
  refused reads.
- **Terminal-Bench's sessions are long** for the 70B: a mean session among seed 0's first 23 to 146 carries 17,411 to
  21,016 output tokens, so at the 160 GB calibration's cap-24 speed (210 ms a token) its decode alone takes 61 to 74
  min (derived), longer than the 1 h wall; at cap 12's 58 ms a token, 17 to 20 min.
- **Few arrivals at the low rates:** at the 160 GB calibration's provisional rates (0.008 to 0.039 a second), the
  window held 14 arrivals at 0.5 c and 95 at 2.5 c, where main's held 53 to 256; and seed 0's first sessions are
  heavier than the trace's mean (mean prompt at K 23: GAIA +33 %, Terminal-Bench +40 %). Both derived in workflow
  `wf_19ffb53a-cea` by its scratch scripts `k_rule.py` and `trace_limits.py`, no longer on disk; its journal (in
  `notes.tgz`), lines 9 and 13, holds the numbers. The new host's rates replace these; the check is the same.
- **More rates:** main adds 0.175 and 0.250 to a cell where unified's slots never fill at the top rate (`EVAL_PLAN.md`
  §4.16); nothing is written for the 70B (§4.6).
- **The order:** main ran its four cells' top-rate pairs first, then each cell's rest; the 70B runs SWE-bench to the
  end first (the author, 2026-12-11), so the GAIA and Terminal-Bench questions above wait about 30 h.
- **The script:** `sweep_70B.sh` names the SWE-bench cell in its points, checks, stamps and logs; a GAIA or
  Terminal-Bench copy changes them, adds a `TRACE` check, and its launch guard must match every sweep's name. Write
  points only through it: a raw `make_cell.py` point names `engine_main1f68_20261201` (which refuses TP 4), the
  column's default rate (GAIA 1.5, Terminal-Bench 0.45) and `HOST_GB=160`. Unified's reply-key source stays
  `--hicache-storage-next-turn-reply-key-source hint` (`scripts/start_server.sh:177-178`).
- **Untested sizes:** the largest requests (GAIA 130,694 tokens with its output, Terminal-Bench 129,497; the limit is
  131,072) and outputs of 8,192 tokens or more have never been sent to the 70B here (its outputs measured to 5,246).
- **The SSD:** a SWE-bench cap-48 run ended with the disk 60 % full; main's GAIA runs ended 2 to 5 points above its
  SWE-bench runs. Check the `ssd used` of the first GAIA run against the cleaner's 90 % mark (§3's SSD row).
-  **Continuum** can read a tool name from the model's own output: on main's four H200 headline 14B SWE-bench runs it
  did 4 times in 47,018 finishing requests, and 0 times in 114,530 in main's 21 rate-sweep Continuum logs (4 in 161,548
  over all 25; measured by the hand-off's review, 2026-12-12). Count it on the check's run (§4.5) and after the first
  70B run of each column: `grep -ac 'Extracted func_call' server.log` against
  `grep -ac 'Request job id finishing' server.log`.

**Expected result:** each decision in `LOG.md` with the author's words, then the two sweeps' 25 `DONE` lines each.
**If it differs:** a decision that changes a SWE-bench setting (the cap, the rates): the SWE-bench cell stays as run,
and the change is recorded as a deviation for the later columns.
**Expected lessons:** main's columns share one cap and one set of rates per model by the author's choice, not by a
measurement; the 70B's columns inherit that choice only if the author says so.

## 6. Traps

- A VM deleted before §2.1 loses the whole evaluation: nothing of it is committed.
- This box powered off from outside four times (2026-12-06 and three times on 2026-12-08): after a restart, mount the
  SSD, start the container, check the GPUs' node, move the cut run aside, relaunch (§4.8). Never run a
  `stop_server.sh` before the cut run is moved: it would signal the dead boot's pid (§4.8).
- The trial's cut run (`results/host_trial_70b_1208/h600/70B_FreeInference/unified/n24_s0/`, no `DONE`, its server log
  ends 20:22 UTC 2026-12-11) is not a result. On this VM it is root-owned, so moving it aside needs `sudo mv`;
  unpacked from the bundle on a new host, it belongs to the account. Either way, move it aside before any relaunch
  (§4.8). Runs the container writes on the new host are likely root's, as here (inference).
- Check boots on a new host write to `$CHECK_OUT` (§3.3), never into `evaluations/checks/llama3_3_70b/` or
  `results/baselines_70b_tp4_tests_1206/official_checks_1208/`: those are this VM's records, and runbook §4's grep
  would read this VM's `ours: PASS` as the new host's gate B.
- New-host runs must not land beside this VM's: the scripts skip a point whose manifest says it is done (§4.1, the new
  folder).
- `make_cell.py`'s unified line names `engine_main1f68_20261201`, which refuses TP 4: write 70B points only through
  the staged scripts, which switch it to `engine_tp_20261206` (§4.6).
- HEAD's profile has an empty `GPU_KV_TOKENS`; the working tree's 615,808 travels with the bundle (§2.1).
- At TP 4 every server log line carries a rank tag, and each read event is four `srs_dispatch` lines (§4.7).
- LMCache at TP > 1 finds nothing unless `PYTHONHASHSEED` is fixed (§3).
- TokenCake's pinned tensors round up to a power of two (256 GiB a rank) unless its patch 0001 is applied (§4.3).
- The first FA2 request on a host with an empty `~/.nv/ComputeCache` compiles for about 74 s (§2); a failed vLLM
  0.10.2 boot holds GPUs 0 to 3 until its 1800 s readiness limit (`LOG.md`, 2026-12-06): stop it by hand (§3.3).
- The two vLLM 0.33 venvs compile FlashInfer's modules at boot into one shared cache, so a boot after the other venv's
  rebuilds them, about 80 s (`LOG.md`, 2026-12-08 tests); expect it in boot times, not as a failure (§4.4).
- `continuum_lmcache` has never booted at the sweep's pool (615,808 tokens): the 2026-12-08 pool test left it out
  (`LOG.md`, tests); §4.4's check is its first boot there.
- Host vLLM boots need `HF_HUB_OFFLINE=1` and the Python headers' `CPATH` from the launching script; the staged chain
  and sweep do not set them yet (§4.1, row 12).
- `trial_rule.py` prints `rule: 2 of 4 runs finished; not applied` on this trial, and `install_after_trial.sh` stops
  unless all four trial points have `DONE`: both need §4.1's changes before they serve a new host.
- The weights' page cache lands on whatever node has room while they load (§3.2).
- `nvidia-smi` during a run disturbs it; the scripts query the GPUs only between runs (§4.4).
- The staged NUMA samplers and `check_gate.sh` assume nodes 0 and 1 by position: on a host with another node layout
  the gate misreads its columns (§4.1, row 14).
- zsh runs every `&` job at nice 5 (its `BG_NICE` option), `setsid` and `nohup` included, and a driver passes that
  niceness to the host-side baselines but not to the container's servers: the trial's chain ran at nice 5 (§4.1,
  row 13). Launch through `bash -c` and check `<driver> nice: 0` (§4.4, §4.6).
- `results/.current_run` and `results/.run_baselines.pid` are the launcher's own: never edit them while runs go on,
  never commit them as they are, never carry them to another host (the first stop there would signal a stale pid,
  §2.1). HEAD's `.current_run` is stale too: §3.3 empties it on a new checkout before the first boot.

## 7. Layout and hygiene

- Checks, verifications and trials stay in `results/`; the evaluation goes to `evaluations/rate/` (the author,
  2026-12-08).
- The record is `evaluations/rtx70b/LOG.md`, UTC; the sweep's own record is `evaluations/rate/README_70B.md`.
- A frozen engine copy is never edited; a change gets a new folder under `frozen/`.
- A finished run's folder is never edited; an interrupted one is moved aside into `interrupted_<date>/`.
- Before the author's commit: restore `results/.current_run` and `results/.run_baselines.pid` from HEAD; keep
  `frozen/` and `data/eval/` out of git, as main does.
- If the author commits the python change: `decision_clock.py` goes with it (three modified files import it); the
  launcher changes stay a patch (`evaluations/rtx70b/launcher.patch`): main's 22 rate points pin HEAD's launcher
  files, and against this tree each fails 6 of its 26 pins on them (`sha256sum -c` of each point's `inputs.sha256`
  from `agent_cache/`, measured 2026-12-12; the 10 SWE-bench points fail a seventh, this box's rebuilt trace, which
  differs from main's only in its header's `converter.created`, `LOG.md`:744).
- Server logs over 25 MB go into git xz-compressed (`agent_cache/.gitignore`, the large-file rule); five 70B logs are
  over it, the largest 48 MB.
- `RTX_70B_HANDOFF.md`'s Status lines and the profile's header ("nothing here has booted yet") predate the runs; the
  record is `LOG.md`, and §4.3's install rewrites the runbook's sections for five rates. The profile's comments also
  point at the wrong runbook sections: lines 3-4 name §3.1 for the patch (it is §3.2), lines 15-17 name §3.2 for the
  pool (it is §3.7).
