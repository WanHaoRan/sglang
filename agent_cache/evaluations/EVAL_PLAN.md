# Evaluation plan for the paper

Written 2026-12-01. It says what the ICML submission's evaluation should contain, what each part costs, and in which
order to run it. The author settled the matrix's decisions by 2026-12-02 (§2.2). None of the matrix has run; the
engine copy under test was validated in campaign 46 (2026-12-02, 03:40 to 05:44 UTC, compared with campaign 40;
`results/campaign46/README.txt`). The design under test is the unified design ("Four actions, three prices",
`UNIFIED_DESIGN_HANDOFF.md`); the baselines are frozen (`baselines/FROZEN.md`).

Paths are under `/home/wanhr/sglang/agent_cache/` unless they start with `/`. Numbers are tagged measured (with a
source), derived (with the inputs) or estimate. The trace numbers come from `evaluations/profiles/*.json`, written by
`evaluations/scripts/trace_profile.py` on 2026-12-01 (measured); the profiles of traces the repository does not hold
are planning records, each labelled so in its `note` field. Numbers measured in the campaigns before the evaluation
(26 to 46: setting A's gains, §4.4; the GPU units' spread, §3.5; TokenCake's 404 replies, §2.1; the engine copy's
validation in campaign 46, D11) are cited from tracked records (`results/campaign*/DECISIONS.md` and `README.txt`,
`BASELINES_HANDOFF.md`, `UNIFIED_DESIGN_HANDOFF.md`). The 21 check outputs they cite (`*.out`, 67 KB) are tracked since
2026-12-14 (`agent_cache/.gitignore`), but not every script that wrote them is in the repository: `compare_arms.py` and the campaign scripts are in
`frozen/oracle_scripts_staging/`, kept outside it, and `results/campaign30/checks/gpu_unit_vllm.out` cannot be redone
(`BASELINES_HANDOFF.md`). So a clone can read those numbers but cannot re-derive them all. How a clone reruns and
re-derives the evaluation itself: `evaluations/REPRODUCE.md` (§5.7).

## 0. The short version

| # | What | § | Runs | GPU hours | Priority |
|---|---|---|---|---|---|
| 1 | Settle the open issues and the decisions | §2 | none | none | done 2026-12-02 |
| 2 | Build what the matrix needs on H200: one launcher for the five systems, per-run isolation, model profiles (incl. YaRN for Qwen3-14B), trace subsets and converters, client changes, analysis | §5.1 to §5.7 | 5 to 10 check boots, about 5 test runs (§5.1, §5.4, §5.7) | about 5 (estimate); 7 to 9 working days | first |
| 3 | Pilot on H200: run times, the steady-third check, Qwen3-14B's knee, seed spread, neighbours | §4.1 | 14 | about 21 (estimate) | P0 |
| 4 | Headline sweep on the current model, three benchmark columns | §3 | 120 | about 120 (estimate) | P0 |
| 5 | Mechanisms on H200: ablation and hint sources at points 1 and 3, time series | §4.2, §4.4 | 14 | about 21 (estimate) | P0 |
| 6 | Headline sweep on Qwen3-14B, one H200 a run | §3 | 120 | about 120 (estimate) | P1 |
| 7 | On H200: the identity, sensitivity, overhead, realistic arrivals | §4.3, §4.5, §4.7, §4.8 | 45 | about 70 (estimate) | P1 |
| 8 | The RTX PRO 6000 box, when it arrives: the common attention kernel, tensor parallel 4 in all five, check boots, two runs side by side | §5.8 | 5 check boots, 3 runs | about 25 on the RTX box (estimate); 3 to 4 days | P1 |
| 9 | Llama-3.3-70B on the RTX box (four RTX PRO 6000 a run, two runs a box): the pilot's knees, then the headline sweep, mechanisms point 2 and hint robustness | §4.1, §3, §4.4, §4.6 | 135 | about 810 on the RTX box (estimate: 24, 720, 42 and 24) | P1 |
| 10 | Stretch: the 8B model, long context, multi-agent, another GPU, live agents | §4.9 to §4.12, §4.14 | about 150 | about 160 (estimate) | P2 |
| 11 | Arrival-rate sweep at a cap of 48 sessions, Qwen3-14B on FreeInference SWE-bench (planned 2026-12-04): stage 1 at two rates, the author's review, stage 2 at the other two | §4.15 | 20 | about 21 (estimate) | ready; the author launches it |
| 12 | The same sweep on the columns the author chose on 2026-12-08 (D4), GAIA and Terminal-Bench 2.0, for Qwen3-14B and Qwen3-30B-A3B: build the two traces, find each cell's knee and cap, then five rates per cell, `unified` and `continuum_lmcache` at the two end rates first | §4.16 | 100 sweep runs (the knee came from a calculation and 2 test runs instead of 16 pilot runs) | about 110 (estimate) | traces built and checked on the box 2026-12-08 (§4.16.1); caps decided 2026-12-09: the SWE-bench sweeps' 48 (14B) and 64 (30B) in all four cells (§4.16.3); the four 0.125 pairs run first, then the cells in the order 14B_GAIA, 30B_GAIA, 14B_TerminalBench, 30B_TerminalBench (§4.16.5) |

**Totals (estimate; a headline run takes about 1 h with its boot on one H200, and §4's K = 3N runs are priced at 1.5 h, a
margin (the timed §4.3 at its own length); a 70B run holds four RTX PRO 6000 for about 1.5 h, 6 GPU-hours; the pilot measures both):**
- **H200, the current server setting (rows 2 to 7):** about 360 GPU-hours for Qwen3-30B-A3B, Qwen3-14B and their
  extras: about 20 days on this single H200, about 2.5 days on an 8 x H200 node. All of P0 runs on H200.
- **The 70B on 8 x RTX PRO 6000 (TP 4, two runs a box; rows 8 and 9, all P1):** about 840 GPU-hours: about 6 days if
  the work splits evenly over the box's two halves, about 7 under §3.5's blocking (§3.8), plus 3 to 4 days of setup
  first (§5.8). The box arrives later; it then runs beside the H200 part.
- **Engineering first:** about two weeks (estimate: 7 to 9 working days for §5.1 to §5.7, the sum of their Takes, plus
  3 to 4 for §5.8 when the RTX box arrives).

## 1. What the evaluation must show

Each claim the paper makes, and the experiment that carries it:

| Claim | Evidence |
|---|---|
| C1. Across models and agent workloads, the unified design gives the lowest TTFT and serves the most requests of the five systems. The gap grows with the number of concurrent sessions once their KV outgrows GPU and host memory. | §3 |
| C2. The gain comes from the load hold and the cache rules (Fetch, Retain, Preempt, Price). At saturation mean TTFT = (N - B) g - Z' (`results/design_unified_1126/DESIGN.md` §0): the design lowers g, the GPU-seconds per request. | §4.2, §4.4, §4.8 |
| C3. It is practical. Hints learned during the run get most of the oracle's gain, survive noise, add little overhead and cost nothing at low load. | §4.4, §4.6, §4.7 |
| C4. When it matters: host memory, SSD bandwidth, think time, and the model's cost of recomputing KV against reading it. | §3.3, §4.5 |
| C5. Generality: three models (a 30B MoE and a 14B dense, each on one H200; a 70B dense at TP 4 on four RTX PRO 6000) and three agent workloads (FreeInference SWE-bench, GAIA and Terminal-Bench 2.0 since 2026-12-08; before, the second and third were GitHub Copilot 2026 and LMCache's agentic traces, D4); stretch: B200 (§4.11), a small model, multi-agent. | §3, §4.9 to §4.12, §4.16 |

The paper must not claim more than `UNIFIED_DESIGN_HANDOFF.md` §1 allows, e.g. the index order under hard capacity is
a heuristic.

## 2. Before the matrix

The matrix will take weeks of GPU time, so anything that would force a rerun is settled first. At the end of this
section, the engine copy under test, the issues to fix and the open decisions are fixed.

### 2.1 Settle the open issues

**Status:** each row settled, done or assigned by 2026-12-02 (its last column says which); the launcher row (§5.7)
closed 2026-12-14 with no copy needed; one GPU unit per cell on a multi-GPU host (§3.5) waits for §5.1; our switches
under one launcher are done (`SWITCHES=`, `baselines/FROZEN.md` §4)
**Goal:** fix, or accept and document, every known issue that would change the matrix's numbers.
**Runs on:** planning, then the steps of §5
**Touches:** none (decisions)
**Takes:** about 1 h to decide (estimate); the fixes are in §5

| Issue | Source | Effect on the evaluation | Proposal |
|---|---|---|---|
| The client writes a request's record only when it ends | `BASELINES_HANDOFF.md` §5 | Continuum's starved first requests become lower bounds. With caps of 96 and 128 there will be many. | **Done 2026-12-01:** a `first_token` record is written when the first token arrives (`scripts/replay_programs.py`, `_first_token`; both clients' tests pass, 25 and 9). |
| The client's read timeout is 3,600 s | `scripts/replay_programs.py`, `baselines/common/replay_baseline.py` | A starved request is re-sent after an hour and recorded at the re-send. | **Done 2026-12-01:** `--read-timeout` (default 3,600 s, as before); the evaluation sets it to 14,400 s, above the 3 h wall cap (§3.1). |
| The SSD cleaner's scan runs in the scheduler's process | `UNIFIED_DESIGN_HANDOFF.md` §6 | Decode steps are 17 to 39 % longer during an 11 s scan (measured there). | **Settled 2026-12-01: left as is.** The cleaner is upstream SGLang (#28258), run by both systems: by SGLang + HiCache on its frozen copy `frozen/engine_fa3fix_20261122` (`baselines/frozen_queue.txt:5`), and by ours on `frozen/engine_main1f68_20261201` (D11), where `SGLANG_HICACHE_NIXL_SKIP_STORED_WRITES`, on in ours only, adds a re-check of a page group's file times before deleting (`UNIFIED_DESIGN_HANDOFF.md` §4). The paper states this difference. It runs only above 90 % SSD use. Changing it would be an engine improvement outside the design, against the rule of the freeze. Each pass logs `NIXL L3 cleanup: deleted ... in X s`, so the analysis reports passes and their durations per run (18 passes of 0.6 s mean on a 48 GB-host run, measured; the 11 s pass was on a fuller SSD). Its one traceback on record is a shutdown race (`cannot schedule new futures after shutdown`), benign. |
| Which engine copy is "ours" (D11: freeze `main`, decided 2026-12-01; **validated 2026-12-02**, `results/campaign46/`) | `UNIFIED_DESIGN_HANDOFF.md` §4 | `engine_unified_20261126` is what campaign 40 ran. `main` (`1f68567e93`) adds a tie fix and the cleaner's re-check. | Done: frozen as `frozen/engine_main1f68_20261201`. Setting A paired with campaign 40's `unified_load`: the same mechanisms in every window and +1 ms before saturation; +0.70 s [+0.59, +0.81] saturated, which this GPU unit's 1.6 % lower throughput explains (Little's law: +0.85 s; measured, `results/campaign46/README.txt`). Pair new arms on GPU-dfe98332 with baselines run on it. |
| TokenCake answers 1.4 % of its stall notifications with 404 | `results/campaign30/DECISIONS.md` (235 of 16,577) | A reviewer can call TokenCake mis-driven. | **Explained 2026-12-01, no fault.** TokenCake expires a stalled lifecycle at max(60 s, 4 x its predicted stall) and deletes it 60 s later (`baselines/tokencake/src/TokenCake/vllm/tokencake/lifecycle.py:24-25, 182-196, 259-274`); a later `stall_finished` gets 404. In the rerun, 268 returning requests followed waits over 120 s, against 235 404s and 176 late finishes (measured): long human waits outlive TokenCake's own expiry. |
| The launcher and `compare_arms.py` exist only in `frozen/` | `UNIFIED_DESIGN_HANDOFF.md` §3 | The paper's artifact cannot rebuild the tables from git. | **Done 2026-12-14, no copy needed:** the evaluation's launcher is the tracked `baselines/common/run_baselines.sh`, and its tables and figures read the runs through the tracked `evaluations/scripts/` and `scripts/c30_records.py`, which stands in for `compare_arms.py` and `adapt_runs.py` (its docstring); no evaluation script reads `frozen/oracle_scripts_staging/`. The earlier campaigns' checks still need it (this file's opening paragraph). A clone's route: `evaluations/REPRODUCE.md` (§5.7). |
| `run_baselines.sh` cannot set our engine's switches | `baselines/common/run_baselines.sh` passed a fixed list of variables to an SGLang server | Ours (16 switches, `results/campaign46/settings.env`) could not run beside the baselines under one launcher. | **Done 2026-12-02:** an sglang line may name `SWITCHES=<env file>` (ours: `evaluations/systems/unified.env`); `settings.env` never reaches an SGLang server, so the HiCache baseline keeps the stock policy (`baselines/FROZEN.md` §4). |
| The client's arrival mode sends each session once | `scripts/replay_programs.py:169-170, 626-638` | At a high arrival rate the session pool runs out (942 SWE-bench sessions by minute 16 at 1 a second). | **Settled 2026-12-01 (D1):** a run replays only K = 3N sessions, at most 384, against 942 SWE-bench and 767 LMCache sessions, so arrival mode never runs out (§3.1, §6); no client change. The exception is §4.9's AgentX pool of 83 at N = 48. |
| A host restart moves this box to another GPU unit | five units across campaigns 30 to 40 (`BASELINES_HANDOFF.md` §1) | Units differ by up to 16 % in mean cold prefill (measured there), so a curve could mix units. | One unit per cell, the UUID logged per run (§3.5). |
| The host-room price is too low at saturation; an unexplained +0.16 to +0.22 s in minutes 50 to 70 | `UNIFIED_DESIGN_HANDOFF.md` §6 | Small, and the design stands as measured. | Log only. |

**Expected result:** each row marked fix (with its §5 step) or accepted (with the sentence the paper will carry).
**If it differs:** none.
**Expected lessons:** the evaluation measures one frozen engine. A fix found mid-matrix means rerunning every arm of
ours, so this table is cheaper now than later.

### 2.2 Decide the matrix

**Status:** decided by 2026-12-02: D1, D3 to D7, D9 and D11 (D7 absorbed into the headline, §4.13); D10 declined by
the freeze; D2 follows from D1 and the pilot (§4.1); D8 declined by the author 2026-12-02 and reopened 2026-12-04
(§4.15)
**Goal:** fix the axes before any GPU time is spent.
**Runs on:** planning
**Touches:** none
**Takes:** a discussion

| # | Decision | Proposal (why: §) |
|---|---|---|
| D1 | Load control | **Decided 2026-12-01:** a fixed arrival rate per benchmark with caps 24, 48, 96, 128, realistic open arrivals, and fewer sessions per run: K = 3N, all finished (§3.1). |
| D2 | Run length | Set by K = 3N sessions with a 3 h wall cap; about 1 h a run on one H200 and about 1.5 h for the 70B on four RTX PRO 6000 (estimate; the pilot measures both, the 70B's at P1, §4.1). |
| D3 | Models | **Decided 2026-12-02 (revised the same day):** Qwen3-30B-A3B and Qwen3-14B on one H200 each; Llama-3.3-70B in bf16 off the H200s (platform: D5). GLM-4.7 was dropped by the author. Qwen3-14B is the newest 14B that all five systems run (Ministral 3 14B is newer, but Continuum's vLLM 0.10.2 lacks its config type and attention scaling) (§3.3). With a 14B and a 70B the set now also covers Strata's levels (§3.9). These are the paper's three models (the author, 2026-12-02). |
| D4 | Benchmarks | **Changed by the author 2026-12-08:** columns 2 and 3 are GAIA as OpenHands ran it and Terminal-Bench 2.0 as Terminus-2 ran it, both from public run records (§3.2; their traces and runs: §4.16). GitHub Copilot 2026 and LMCache's agentic traces are no longer columns; their traces stay in `data/eval/`. No column is human-paced now. **Before that, decided 2026-12-02:** three columns: FreeInference SWE-bench, GitHub Copilot 2026 and LMCache's agentic traces (§3.2). Two need a converter (§5.3). tau2-bench was dropped by the author on 2026-12-02: its trajectories carry no licence of their own. Copilot's settings (2026-12-02): sessions of at most 1.5 h capped span (1,836 of 2,000, rate 0.119 sessions a second), the lengths prefix rule, one system for the hint tables. SWE-bench's context limit: 128K, the author's choice of 2026-12-02 (1,033 of 1,035 sessions; rate 0.65 by §3.1's rule). §3.2's SWE-bench profile is still the 64K one. |
| D5 | Hardware | **Decided 2026-12-02:** Qwen3-30B-A3B and Qwen3-14B on the current server setting, one H200 a run (160 GB host tier, FA3, and Triton MoE for the 30B, as every measured campaign). Llama-3.3-70B on 8 x RTX PRO 6000 (96 GB each, 1,744 GB of host memory) at TP 4, two runs a box. The box arrives later, so every 70B run is P1, after §5.8. Its row needs one common attention kernel that runs on sm_120 (no FA3 build here does): FlashInfer's FA2 template in all five. Continuum + LMCache also needs an LMCache that runs on sm_120 and addresses vLLM 0.10.2's FlashInfer KV layout (§3.7, §5.8). |
| D6 | Seeds | **Decided 2026-12-02:** every model: 3 seeds at two caps (the knee and the top), 1 at the other two (40 runs a column). |
| D7 | Session completion time (the agent papers' headline metric) | Comes from the headline runs: every session finishes (§3.1, §4.13); no separate fixed-workload cells. |
| D9 | Caps per model | **Decided 2026-12-02:** 24, 48, 96, 128 for Qwen3-30B-A3B and Qwen3-14B (about 23 and 20 interactive requests at once on H200, derived); Llama-3.3-70B's four caps scaled to its own knee from the pilot (its 70B part, P1), estimate 12, 24, 48, 96 (its 160 GB host tier holds 488K tokens against the 30B's 1.63M, so its working set reaches the 30B's knee ratio at about 20 sessions, derived, §3.3); F1 plots N over the knee so the model rows line up (§3.3). |
| D10 | A tuned vLLM + LMCache arm | Declined by the freeze (`baselines/FROZEN.md`). Risk: a reviewer may point to LMCache's own O_DIRECT example (32 workers against the default 4). One arm at one panel's top cap would cost about 1 to 1.5 GPU-hours on an H200 panel and about 6 on the 70B's (estimate: one GPU, or four, for about 1 to 1.5 h a run, §0), if the author wants to answer it in advance. |
| D11 | The engine copy of ours | **Decided 2026-12-01 and validated 2026-12-02:** `frozen/engine_main1f68_20261201`. It behaves as campaign 40's engine; the current GPU unit is about 1.6 % slower at saturation, about +0.7 s of saturated TTFT at setting A (§2.1, `results/campaign46/README.txt`). |
| D8 | A second load axis | **Reopened by the author 2026-12-04:** an arrival-rate sweep at a fixed cap of 48 sessions is planned on Qwen3-14B and FreeInference SWE-bench, in two stages (§4.15). Whether it replaces the cap sweep as the headline's axis is decided after its stage 1; until then D1 and D9 stand. Before that, declined by the author 2026-12-02: no arrival-rate sweep, since at the plan's rates the cap is reached soon and the cap sweep is the load axis (§3.1). |

**Expected result:** the table, with each row accepted or changed.
**If it differs:** none.
**Expected lessons:** D1 and D2 together set the cost and the reading of the headline; everything after depends on
them.

## 3. The headline: TTFT against concurrent sessions

One figure carries C1: a grid of models by benchmarks. In each panel the x axis is N, the sessions in progress, over
the panel's knee, with the absolute N on the points (24 to 128 on the 30B and the 14B, 12 to 96 on the 70B). The y axis
is mean TTFT, one line per system, with the range over three seeds as a band at the knee and top caps (D6); the other
two caps have one seed. This section fixes each axis, the metrics and the cost.

### 3.1 Load control: a fixed arrival rate with caps, and a fixed number of sessions

**Status:** decided by the author on 2026-12-01 (D1): a fixed arrival rate with caps, to mimic a realistic workload,
and fewer sessions per run, to shrink the time
**Goal:** keep the realistic open arrivals of campaign 30, while every system serves the same sessions and every cap
binds.
**Runs on:** planning
**Touches:** none
**Takes:** none

- **Arrivals.** Sessions arrive as a Poisson process at a fixed rate per benchmark, lambda_b. At most N are in session;
  the others wait for a slot in arrival order.
  - Client flags: `--arrival-rate lambda_b --max-active N --trees K --duration 0 --read-timeout 14400` (4 h, above
    the 3 h wall cap; `scripts/replay_programs.py:73-75, 90, 111`).
- **The rate.** lambda_b is set so that the sessions offered (lambda_b x the capped mean span, §3.2) are about 1.5
  times the largest cap, so every cap binds:
  - SWE-bench agents: 0.65 sessions a second at the 128K context limit the author chose on 2026-12-02 (192 / 295.78 s
    over the 1,033 sessions within 128K; it was 0.75 over the 942 within 64K, derived);
  - GitHub Copilot 2026 and LMCache's traces: set by the same rule from their profiles once converted (§5.3);
  - GAIA and Terminal-Bench 2.0, columns 2 and 3 since 2026-12-08 (§3.2): 1.5 and 0.45 by the same rule (192 /
    124.3 s and 192 / 429.8 s over the sessions within 128K; derived from `evaluations/profiles/openhands_gaia.json`
    and `terminal_bench.json`). `14B_GAIA`'s two test runs (§4.16.3) ran at GAIA's 1.5, and a knee pilot would run at
    these rates; their sweeps set their own (§4.16);
  - for reference, FreeInference's interactive subset: 0.2, and TraceLab: 0.57 (derived).
  - At campaign 30's 0.1, SWE-bench offers only 26 sessions, so caps above that would not bind (derived).
- **Fewer sessions.** Each run replays the first K = 3N sessions of the seeded order: 72, 144, 288 or 384. All K finish
  in every system, so:
  - every system serves the same requests, with no survivorship;
  - the pool never runs out (K is at most 384, against 1,033 SWE-bench sessions and 767 of LMCache's). Arrival mode
    sends each session once (`scripts/replay_programs.py:169-170, 626-638`).
- **A wall cap.** A run that has not finished its K sessions after 3 h stops, and the point is reported as beyond that
  system's capacity.
- **What is measured.**
  - **All K sessions:** the realistic view, with the ramp, saturation and drain, and each user's wait for a slot
    (arrival to first send).
  - **The steady third:** sessions N to 2N - 1 in arrival order. They arrive after the cap has filled and before the
    last arrival, and they are the same sessions in every system. A difference that holds on all K but not on the
    steady third comes from the ramp or the drain.
- **Run time: about 1 h (estimate).**
  - At N = 128 on SWE-bench, arrivals take about 10 min (384 / 0.65 a second, derived) and three rounds of 296 s
    sessions about 15 min, plus TTFT.
  - GitHub Copilot 2026's rate and span follow once it is converted (§5.3). Until then the estimate leans on the
    nearest human-paced profile, FreeInference's interactive subset: 32 min of arrivals at 0.2 a second, and three
    rounds of 987 s sessions.
  - Copilot's think times (p50 about 2.5 min, p90 22 to 32 min; each wait capped at 1,200 s, as in every campaign)
    may make its runs the longest.
  - The pilot measures them (§4.1), including whether they fit the 3 h wall cap.
- **After the pilot (2026-12-04).** On Qwen3-14B and SWE-bench, 0.65 sessions a second is about 13 times what the
  fastest system serves (about 0.05, derived in §4.15). So every cap fills within 50 to 207 s (measured), each run
  is a closed loop at its cap, and three of the four caps lie past the knee of about 26 sessions. §4.15 plans the
  other load axis on that cell: one cap of 48 sessions and a sweep of the arrival rate.

**Expected result:** in every run, the per-minute record shows N sessions in progress from the minute the cap fills
until arrivals end, and every session finished before the wall cap.
**If it differs:** a cap never fills: lambda_b is too low for that benchmark; raise it. A system misses the wall cap at
a high N: that point is beyond its capacity; report it.
**Expected lessons:** within the steady third the cap binds, so the x axis is N in the identity mean TTFT = (N - B) g
- Z' (C2). Over all K sessions the figure is the realistic one.

### 3.2 Benchmarks: FreeInference holds several, and they differ in what the design exploits

**Status:** decided 2026-12-02 (D4)
**Goal:** fix the three workloads, which differ in how long a session's KV sits idle and how much of it there is.
**Runs on:** planning
**Touches:** none
**Takes:** none

FreeInference's 12,002 sessions come from 14 agent harnesses (measured, `data/converted/freeinference_16w...stats.json`).
They group into three benchmarks with different behaviour. Below, sessions whose requests fit in 64K tokens, the replay's
`--max-context` (measured, `profiles/*.json`):

| Benchmark | Source | Sessions | Requests per session | Mean context | New tokens per request | Output per request | Waits that are human | Typical wait | Mean span, capped |
|---|---|---|---|---|---|---|---|---|---|
| SWE-bench agents | FreeInference `eval:swe-bench` | 942 | 52.2 | 21,851 | 587 | 183 | 0 % | tool 0.77 s | 256 s |
| Interactive coding agents | FreeInference opencode, claude-code, codex, kilo, pi, oh-my-pi and 6 smaller harnesses | 1,840 | 21.1 | 29,570 | 2,478 | 406 | 17 % | human 66 s, tool 1.3 s | 987 s |
| Assistant | FreeInference `hermes` | 1,005 | 19.1 | 33,968 | 2,674 | 365 | 15 % | human 76 s, tool 2.1 s | 946 s |
| The mix (campaigns 28 to 45) | all of FreeInference | 3,787 | 28.3 | 26,810 | 1,644 | 296 | 9 % | human 68 s, tool 1.0 s | 794 s |
| TraceLab | another collection (claude-code, codex) | 3,679 | 11.0 | 32,002 | 3,540 | 419 | 10 % | human 34 s, tool 0.14 s | 336 s |
| AgentX | multi-agent programs | 8 (83 within 128K) | 37.8 at 128K | 66,227 at 128K | 3,743 | 748 | none: subagents in 98 % of sessions | spawn 3.3 s | 2,414 s |

Only the SWE-bench row became a column; the other rows are planning records. From a clone, the SWE-bench row rebuilds
from the tracked cut (`data/eval/freeinference_swebench.programs.jsonl.gz`, profiled by `trace_profile.py`), and the
other FreeInference rows only after the 16-week trace is rebuilt from the public release (`evaluations/README.md`
§2.3). TraceLab's and AgentX's traces are not in the repository.

What each tests:
- **SWE-bench agents.** These are automated: tool waits under a second and no human, so a session's KV is reused
  within seconds. The GPU tier, Retain and the load hold decide. This is also Continuum's own benchmark
  (`baselines/continuum/official/swebench.sh`).
- **Interactive coding agents.** People in the loop leave a session's KV idle for a minute or more (p50 66 s), so it
  must leave the GPU and come back in time. The host and SSD tiers and Fetch decide. This is where hints should pay
  most.
- **Assistant.** Like interactive coding, with larger contexts. It adds little over interactive coding, so it is not
  proposed.
- **TraceLab.** A second source, whose tool waits are a tenth of FreeInference's. On FA3 at 0.1 users a second the
  pools held the live histories and the arms tied within 0.03 s (measured, `results/campaign33/DECISIONS.md`). It is
  the no-regression workload (§4.7), not a headline column (D4).
- **AgentX.** Multi-agent with long contexts; TokenCake's home turf. Only 8 sessions fit 64K, so it needs a 128K
  context (§4.9).

First proposal (superseded 2026-12-02 by the three columns below): SWE-bench agents and interactive coding agents, the
two ends: automated against human-paced. Add TraceLab as a third column if the pilot shows it saturates. The mix stays in §4.3 for
continuity with campaign 30. The subsets are separate trace files, cut from FreeInference by harness and pinned
(§5.3).

**Other benchmarks, searched 2026-12-02** (a workflow with a verifier per candidate; the full findings are in
`evaluations/research/traces_models_20261202.json`):

| Trace | What it covers | Regime | Size | Timing | Prompt content | Converter | Licence |
|---|---|---|---|---|---|---|---|
| GitHub Copilot coding agent 2026 (Microsoft, Azure Public Dataset) | Visual Studio agent mode | human-paced: tool loops (p50 0.7 s), think time p50 about 2.5 min, p90 22 to 32 min; real 7-day arrivals | about 268K usable sessions, about 143K multi-turn | real, per call, ms (timestamps are call ends, not starts) | lengths only (prefix reuse inferred from the provider's cached counts) | easy to medium: a lengths converter like `convert_tracelab.py`, about 200 lines | CC BY 4.0 |
| LMCache agentic traces | OpenHands on SWE-bench Verified (665), GAIA (94), WildClaw (8) | automated, short waits | 767 sessions, 24,880 requests | real gaps; the long tail is a 300 s timeout artefact to clean | full text, append-only | medium: `scripts/convert_lmcache.py` already parses it (campaigns 7 to 26 replayed it); a program-trace converter is new | CC BY 4.0 |
| tau2-bench leaderboard trajectories (Sierra) | customer service (banking, retail, telecom, airline) | automated, an LLM user simulator: waits of seconds | about 19K simulations | exact per call | full text, append-only; shared policy prefix | easy (lengths), medium (blocks) | the bucket states none: dropped 2026-12-02 |
| HAL agent traces | GAIA, TAU-bench, AssistantBench | automated, short | about 9K sessions | exact | full text, encrypted | medium | none stated: skip |

**Decided 2026-12-02: three columns.**
- **FreeInference SWE-bench:** automated coding.
- **GitHub Copilot 2026:** human-paced, a second source, the largest set of real think times. It carries the regime where
  §3.4 expects the design to win.
- **LMCache's agentic traces:** automated, LMCache's own benchmark, so the best baseline's home turf.

Copilot's prompts are long: p50 57K and p90 136K tokens, with 11 % of calls over 128K (the research file). Two
consequences:
- **Its context filter** must not exceed the smallest window, Llama-3.3-70B's 131,072 tokens. The converter reports how
  many sessions survive it.
- **Fewer requests run at once** than the 29,570-token yardstick of §3.3: about 12 on Qwen3-30B-A3B on one H200
  (derived, 668K / 57K). The pilot measures the dense models' knees on the human-paced column (§4.1). Each panel's
  knee cap, where D6 puts the extra seeds, is read from that panel's seed-0 sweep.

**Changed by the author 2026-12-08: columns 2 and 3.** The author's words: "replace the Copilot with OpenHands +
GAIA labelled as GAIA", and for the third "another one ... in a different benchmark", chosen as Terminal-Bench 2.0
from the candidates measured that day. A column is named by its benchmark, the task set; the agent that ran it and
the source of its recorded runs stand beside it. The sessions within 128K, every column's limit (measured,
`evaluations/profiles/freeinference.json`, `openhands_gaia.json` and `terminal_bench.json`):

| Column | Benchmark | Agent | Recorded runs | Sessions | Requests a session, mean (median) | Mean prompt | Peak context p50 / p90 | New / output tokens a request | Tool wait p50 / p90 | Mean span, capped |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SWE-bench | not stated by the source | FreeInference `eval:swe-bench` | 1,033 | 58.8 (52) | 26,536 | 32,436 / 64,150 | 600 / 195 | 0.73 s / 4.17 s | 296 s |
| 2 | GAIA, its 165 validation tasks | OpenHands | OpenHands Index run archives of four models | 1,237 | 21.4 (15) | 36,906 | 34,781 / 92,799 | 1,993 / 399 | 0.89 s / 2.41 s | 124 s |
| 3 | Terminal-Bench 2.0, 89 tasks x 5 trials | Terminus-2 | the benchmark's leaderboard runs of three models | 1,310 | 28.0 (20) | 24,131 | 22,569 / 61,863 | 1,035 / 524 | 2.44 s / 31.96 s | 430 s |

- **GAIA.** Web research with search, a browser and a terminal; nobody in the loop. A session in service holds
  40,127 tokens on average (derived: prompt plus output, weighted by time over each session's span), 1.5 times
  SWE-bench's mean prompt, and a request brings 3.3 times SWE-bench's new tokens. Prefill and host memory weigh more.
  Like for like, 1.35 times SWE-bench: by the same rule a SWE-bench session holds 29,805 tokens, not its mean prompt
  of 26,536 (derived on the traces 2026-12-09, `evaluations/planning/gaia_tb_knee/trace_check/result.json`).
- **Terminal-Bench 2.0.** Shell tasks in a container: builds, installs, servers. Its tool waits average 10.4 s; 26%
  exceed 10 s and 8% a minute (measured, the trace's `.stats.json`), and a session spends 66% of its span waiting
  (derived). It is the one column where a prefix cache sits idle long enough to leave the GPU and be read back
  before its next request. A session in service holds 25,994 tokens (derived, as GAIA's), 0.87 times SWE-bench's by
  the same rule. The 66% is at the trace's own pace (the converter's duration model, 0.742 s + 8.5 ms an output token
  + 77 us a new token, as on GAIA); replayed on the H200 at 25 to 37 ms a token, a session waits about 35 to 40% of its
  cycle below the knee (derived over the whole trace with a 0.5 s TTFT: 34 to 42%; 24 to 40% on seed 0's first 72 to
  288 sessions; `evaluations/planning/gaia_tb_knee/trace_check/result.json`).
- **What the change costs.** No column is human-paced: §3.4's ranks 1 and 2 have no column, so the evidence for
  Fetch rests on Terminal-Bench's tool waits. LMCache's own benchmark set is no longer a column.
- **Limits of the two traces.**
  - OpenHands's archives state no licence (the Index's leaderboard snapshot on Hugging Face is Apache-2.0);
    Terminal-Bench's leaderboard dataset is Apache-2.0. tau2-bench was dropped on 2026-12-02 for stating none (D4).
  - GAIA's archives record no tool parameter schemas, so its rebuilt prompts are about 5,000 tokens short of the
    recorded ones: the first prompt is 6.8K tokens against 11.8K recorded (measured on MiniMax-M2.5's runs). The
    shortfall is about 5,000 tokens on every session's first call (4,973 to 4,980 from p10 to p90, 4,897 to 6,570 in
    all, over the 162 sessions with recorded usage) and smaller on later calls (median 4,058, p10 800; part of it is
    the two tokenizers' drift; checked 2026-12-08 on MiniMax-M2.5's archive).
  - Sessions over 131,072 tokens are dropped: 60 of 1,297 on GAIA, 18 of 1,328 on Terminal-Bench (measured).
- **Considered and left out** (measured 2026-12-08 on the public files; not filed):
  - DeepResearch Bench: no public record of it has per-call timing (its official dataset holds final reports;
    Salesforce's EDR-200 holds tool calls without times or token counts);
  - LMCache's other benchmarks (tau-bench, InterCode, MINT): peak contexts under 10K tokens at the median, which
    fit the GPU pool at any load;
  - Commit0 as OpenHands ran it: 15 sessions a model; BrowseComp-Plus (Exgentic): its recorded call times are
    unreliable for several agents.
- **Where the details are.** The converters' docstrings state each trace's rules
  (`scripts/convert_openhands_index.py`, `scripts/convert_terminal_bench.py`); §4.16.1 builds both traces.

**Expected result:** three pinned trace files, with their profile numbers above.
**If it differs:** none.
**Expected lessons:** the benchmark decides whether idle KV exists at all. With sub-second tool waits (SWE-bench,
TraceLab) the design can win only through GPU time (the load hold, Retain). With human waits it can also win
through Fetch.

### 3.3 Models: span the cost of recomputing KV against reading it

**Status:** decided 2026-12-02 (D3, D9)
**Goal:** pick three models whose ratio of read to recompute time, and whose KV per token, put the SSD tier in
different roles.
**Runs on:** planning
**Touches:** none
**Takes:** none

Derived for one H200 (the chosen 70B row: for four RTX PRO 6000 at TP 4, §3.7):
- **GPU pool:** the static fraction 0.85 of 150.75 GB, minus weights, minus 1.5 GB.
- **Host tier:** 160 GB.
- **SSD read:** 0.97 GB/s end to end. The one end-to-end read measured on this box took 2.032 s for 19,968 tokens of
  Qwen3-30B-A3B (measured, `baselines/sglang_hicache/README.md`); the raw volume reads at about 2 GB/s under load
  (measured, `BASELINES_HANDOFF.md` §5).
- **Recompute per token:** Qwen3-30B-A3B measured (0.637 s for a 20,000-token cold prefill on FA3,
  `baselines/README.md`). The dense models are estimated from their FLOPs at about 600 TFLOPS effective.
- **Working set:** the cap times the mix's 26,810-token mean context, divided by the host tier alone. HiCache's host
  pool is write-through, so every GPU page also sits there.
- **Requests the pool can run at once:** the GPU pool over one interactive context of 29,570 tokens. A running request
  needs its whole context on the GPU, so this, not the 64-request limit, caps the batch.

| Model | KV per token (bf16) | Weights | GPU pool | Interactive requests running at once | Host tier holds | SSD read : recompute per token | Working set / host at 24, 48, 96, 128 sessions | Native context |
|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 (MoE; current) | 98,304 B | 61 GB | 668,096 tokens (measured) | about 23 | 1.63 M | 101 : 32 us (3.2, measured end to end) | 0.40, 0.79, 1.58, 2.11 | 262,144 |
| **Qwen3-14B** (dense; chosen 2026-12-02) | 163,840 B | 29.5 GB | about 593 K | about 20 | 977 K | 169 : about 70 us (2.4) | 0.66, 1.32, 2.64, 3.51 | 40,960 (131,072 with YaRN) |
| **Llama-3.3-70B-Instruct**, bf16, TP 4 on 4 x RTX PRO 6000 (chosen 2026-12-02, D5; pool from 0.85 x about 102.6 GB reported a GPU, an estimate) | 327,680 B | 141.1 GB | about 616 K | about 21 | 488 K | 338 : about 150 to 250 us (1.4 to 2.3; reads capped at 0.97 GB/s, §3.7) | 1.3, 2.6, 5.3, 7.0 (its caps 12 to 96: 0.66 to 5.3) | 131,072 |
| Qwen3-32B (dense; weights in the HF cache) | 262,144 B | 67 GB | about 229 K | about 8 | 610 K | 270 : about 150 us (1.8) | 1.05, 2.1, 4.2, 5.6 | 40,960 |
| Llama-3.3-70B-Instruct, bf16, tensor parallel 2 on H200 (dropped 2026-12-02; kept for reference, §3.7) | 327,680 B | 141 GB | about 343 K | about 12 | 488 K | 338 : about 150 us (2.3) | 1.3, 2.6, 5.3, 7.0 | 131,072 |
| Llama-3.1-8B-Instruct (dense; gated download) | 131,072 B | 16 GB | about 843 K | about 28 | 1.22 M | 135 : about 40 us (3.4) | 0.53, 1.05, 2.1, 2.8 | 131,072 |
| Qwen3-8B (dense; config only in the cache) | 147,456 B | 16 GB | about 748 K | about 25 | 1.09 M | 152 : about 45 us (3.4) | 0.59, 1.2, 2.4, 3.2 | 40,960 |

How to read the table:
- **The read : recompute ratio is above 1 for every model on this disk.** A read from the SSD on the critical path
  always loses to recompute here. The SSD tier pays only if the read lands before the request, which is Fetch. It is
  also where vLLM + LMCache's requests queued on its SSD loads in campaign 30 (`baselines/TODOS.md` §4). On a faster
  disk the dense models' ratios fall toward 1 (§4.5).
- **The working set over host memory** says whether live sessions spill to the SSD.
  - Below 1, host memory holds every session in progress, so the tier policies matter little.
  - Above 1, the SSD carries live sessions. The measured knee of Qwen3-30B-A3B on the mix (about 69 sessions, §3.4)
    sits at 1.1.
- **Requests running at once** sets where a model saturates. The chosen dense models run about 20 (Qwen3-14B) and
  about 21 (the 70B at TP 4 on RTX PRO 6000) interactive requests at a time, close to the current model's 23. What
  moves their knees is host memory, which holds 977K tokens of the 14B and 488K of the 70B against 1.63M of the 30B:
  their working sets reach the 30B's knee ratio (1.1) at about 40 and 20 sessions (derived). The 70B's caps are set
  around its own knee; the 14B keeps the 30B's (D9).
- **Why the dense models.** Their working set is 0.66 to 3.5 times host memory (Qwen3-14B, caps 24 to 128) and 0.66
  to 5.3 (Llama-3.3-70B, caps 12 to 96). Recomputing an interactive session costs about 2.1 s on Qwen3-14B and 4.4 to
  7.4 s on the 70B (29,570 tokens at about 70 us, and at 150 to 250 us; derived). Every miss therefore costs GPU
  seconds, which is the g of the identity (C2).

The author's choice, revised 2026-12-02: GLM-4.7 is dropped, Qwen3-14B is added, and the 70B leaves the H200s. These
are the paper's three models.
- **Qwen3-30B-A3B on one H200** (the current server setting), for continuity with every measured result.
- **Qwen3-14B on one H200** (the current server setting), chosen 2026-12-02 against the author's rule "the newer the better, but all baselines
  should support it":
  - `Qwen3ForCausalLM`, released 2025-04-27. 40 layers and 8 KV heads of 128: 163,840 B of KV a token. 14.77B
    parameters, 29.5 GB in bf16 (HF metadata). The class is registered in every engine (checked locally).
  - On one H200 (derived, §3.3's rule): a pool of about 593K tokens, about 20 interactive requests at once; the host
    tier holds about 977K tokens, so the working set is 0.66 to 3.5 times host memory over the sweep. An SSD read costs
    about 169 us a token, against about 70 us to recompute it (estimate).
  - Its native window is 40,960 tokens. YaRN with factor 4 on 32,768 (Qwen's documented setting), set the same way in
    all five engines (SGLang `--json-model-override-args`, vLLM `--hf-overrides`), admits contexts up to 131,072. The
    replay forces output lengths (`ignore_eos`), so the rope setting only decides which contexts are admitted.
  - Why nothing newer (checked 2026-12-02):
    - Ministral 3 14B (Mistral, 2025-12) has full attention and the same KV a token. But its config type `ministral3`
      and its Llama-4 attention scaling (`llama_4_scaling_beta`) are in vLLM 0.22, vLLM 0.33 and SGLang, and nowhere
      in Continuum's vLLM 0.10.2, whose transformers 4.56.1 does not know the type. Its instruct weights also ship in
      FP8.
    - Qwen3.5 (2026-02) has no 14B (9B, 27B and MoE sizes). Three layers in four are linear attention, so KV tiering
      would cover a quarter of the model, and Continuum's vLLM 0.10.2 lacks the class.
    - Later 14B releases (NousCoder-14B, 2026-01; Carbon-X, 2026-10) are Qwen3-14B fine-tunes with the same
      architecture, so they serve identically.
- **Llama-3.3-70B in bf16 on 8 x RTX PRO 6000 at TP 4, two runs a box (the author, 2026-12-02; §3.7, §5.8).**
  - It is a second family, and the large model reviewers expect: 8 of 9 related papers include one of 65B or more
    (§3.9). Continuum and Strata ran it at TP 4, TokenCake its 72B at TP 2.
  - At TP 4 on RTX PRO 6000 it runs about 21 interactive requests at once (derived, §3.7); its working set is 0.66 to
    5.3 times host memory at its caps 12, 24, 48, 96 (derived: N x 26,810 / 488,281).
  - So it is where §3.4 expects the largest gains.
  - The AWQ copy in the cache runs on one GPU, but its quantized matrix kernels differ across the five engines, against
    the frozen-kernel rule (`baselines/FROZEN.md`).
- **Dropped 2026-12-02:** GLM-4.7 (the search below is kept as the record). Qwen3-32B and the 8B models stay in the
  table above for reference; Llama-3.1-8B remains the optional §4.12.

**The newer, larger model (dropped 2026-12-02).** The search that led to GLM-4.7 (2026-12-02; the author named GLM 5.2
as the kind). No 2026 model checked runs on all five systems unmodified:

| Model | Released | Attention, KV | GPUs | Runs on | Blocked on |
|---|---|---|---|---|---|
| GLM-5.3 (GLM-5.2 has the same base and config) | 2026 | MLA with DeepSeek sparse attention; 87.75 KiB a token (bf16 latent) | 8 x H200, TP 8 (FP8) | ours, SGLang + HiCache, vLLM + LMCache (FlashMLA sparse) | Continuum's vLLM 0.10.2 has no sparse attention; TokenCake's vLLM 0.22 mishandles its index sharing (the bf16 checkpoint fails to load, the FP8 one computes wrong top-k) |
| DeepSeek-V4.1-Flash | 2026-09-10 | compressed sparse latents; about 1.7 KB a token on H200 | 8 x H200 | ours, vLLM 0.33 | TokenCake and Continuum cannot load it; its KV is so small that the pool never fills, so tiering has nothing to do |
| Kimi-K2.7-Code | 2026-06 | MLA, 68.6 KiB a token | 8 x H200, TP 8 | ours, HiCache, vLLM 0.33, TokenCake (class registered) | Continuum lacks its class |
| **GLM-4.7** (config identical to GLM-4.6; checked 2026-12-02) | 2025-12 | GQA, 8 KV heads x 128, 92 layers: 376,832 B (368 KiB) a token in bf16; 358B total, 32B active MoE, bf16 weights (about 716 GB) | 8 x H200, TP 8: about 89 GB of weights per GPU, a pool of about 0.8M tokens per replica (derived) | all five: `Glm4MoeForCausalLM` is registered in every engine (checked locally); today's pins hold unchanged (FA3, Triton MoE in bf16) | nothing found in code; check boots at TP 8 (TokenCake was tested at TP 1 only) |
| **Kimi-K2-Thinking** | 2025-11 | MLA, 68.6 KiB a token; 1T total, 32B active MoE, INT4 experts | 8 x H200, TP 8 | the DeepSeek-V3 class, registered in all five engines | unverified on a GPU: INT4 on Continuum's vLLM 0.10.2, and TokenCake at TP 8 (tested at TP 1 only) |

Thinking mode never arises in this replay: the client sends token ids with the recorded output length,
`ignore_eos` and temperature 0, with no chat template (`scripts/replay_programs.py:475-487`).

**A finding for the paper.** Compressed and sparse attention (DeepSeek-V4.1) shrinks KV by about 60 times against
the current model, and then the pool never fills. The paper should say that the design targets models whose KV
outgrows the GPU, which MLA and GQA models at agent context lengths still do.

**Alternative to YaRN for Qwen3-14B:** cut every trace at 40,960 tokens. That keeps 2,266 of FreeInference's sessions
with an 18K mean context, and 661 of the 942 SWE-bench sessions with 15K (measured,
`evaluations/profiles/freeinference.json`, by_limit 40,960). GitHub Copilot 2026, with a p50 prompt of 57K (§3.2),
would lose more than half its calls: fewer users and less pressure. Not proposed.

**Caps per model (D9).** Qwen3-30B-A3B and Qwen3-14B keep 24, 48, 96 and 128 (about 23 and 20 interactive requests
at once on one H200; the 30B's knee is near 70, §3.4). Llama-3.3-70B gets four caps around its own knee, found by the
pilot (§4.1; its 70B part runs at P1, after §5.8): its 160 GB host tier holds 488K tokens against the 30B's 1.63M (and
the 14B's 977K), so its working set reaches the 30B's knee ratio (1.1 times host memory, §3.3) at about 20 sessions
(derived), and the estimate is 12, 24, 48 and 96. F1 plots N over each panel's knee, so the panels compare, with the
absolute N on the points.

**Expected result:** three models with a profile each (§5.2): KV bytes per token, the GPU pool SGLang profiles, the
context, rope scaling (Qwen3-14B), and check boots for all five systems on each model's platform.
**If it differs:** a baseline cannot boot a model at the frozen kernels: that model is replaced, not the kernels.
**Expected lessons:** the model sets where the knee falls and whether the SSD helps on demand. A design that wins only
on the current model would be a narrow paper.

### 3.4 Where the design should win, by scenario

**Status:** estimate, to be checked by the pilot
**Goal:** know before the runs which cells should show the largest gains, so the figure's story and the budget's
priorities match.
**Runs on:** planning
**Touches:** none
**Takes:** none

Ranked by expected gain over the best baseline. The reasoning is from §3.2 and §3.3; the measured anchor is the mix at
128 sessions on the current model, where the best baseline is 26.3 s slower than the unified design
(`UNIFIED_DESIGN_HANDOFF.md` §2).

Measured knees on the current model and the mix (`evaluations/scripts/knees_c30.py`, output in
`evaluations/profiles/knees_c30.out`, from the client records of campaigns 30, 34 and 40; the output is git-ignored,
and the block below rewrites it). The minute in which each system's mean TTFT first passed 1 s, and the users in
session then (69 sessions is a working set of 1.1 times host memory, derived):
- ours (both designs), SGLang + HiCache and vLLM + LMCache: minute 25, about 69 users;
- Continuum + LMCache and TokenCake: minute 15, about 75;
- the GPU-only systems: minute 10, 48 to 57.

```bash
# host: rewrite knees_c30.out from the tracked client records (CPU only, under a second)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/knees_c30.py > evaluations/profiles/knees_c30.out
```
-> prints nothing. Pass: the file's `unified_load` row reads `min  25, live  68.8` first; the whole file matched the one
these lines cite byte for byte (checked 2026-12-14). The script reads the records under
`/home/wanhr/sglang/agent_cache/results` (`knees_c30.py:13`), so it runs only in a clone at that path.

The tiered systems thus cross 1 s at about the same load, and separate afterwards by how fast they degrade (the slope
g in §4.8). Over the whole run the four rules averaged 11 s with about 109 users in session from minute 30, vLLM +
LMCache 31 s with about 120 (its slower sessions keep more users in). On this model, caps 24 and 48 should tie, and
caps 96 and 128 should separate the systems.

| Rank | Scenario | Why |
|---|---|---|
| 1 | Llama-3.3-70B on GitHub Copilot 2026 (the human-paced column), at and above its knee | Working set 1.3 to 5.3 times host memory. Human think times (p50 about 2.5 min between turns) are far longer than an SSD read (about 10 s for a 29,570-token context and about 19 s at Copilot's p50 prompt of 57K, at 0.97 GB/s; derived: tokens x 327,680 B / 0.97 GB/s), so Fetch can land in time. Recompute costs seconds a session (§3.7). |
| 2 | Qwen3-30B-A3B and Qwen3-14B on GitHub Copilot 2026, 96 to 128 | The 30B is the measured anchor (campaigns 35 to 45, on the FreeInference mix); SSD reads on demand lose to recompute, so read timing decides. The 14B's working set is 2.6 to 3.5 times host memory there. |
| 3 | Llama-3.3-70B on the automated columns (SWE-bench, LMCache's traces), at and above its knee | Large working set but sub-second waits: an SSD read cannot land in time, so the gain is through GPU time (Retain, the load hold), not Fetch. |
| 4 | Qwen3-30B-A3B and Qwen3-14B on the automated columns, 96 to 128 | Request-dense (0.2 requests a second per session on SWE-bench, derived); decode and the load hold dominate. |
| 5 | Llama-3.1-8B, 96 to 128 | Working set 2.1 to 2.8 times host memory, but about 28 requests run at once: SSD use with little saturation. |
| 6 | Any model at 24 sessions; TraceLab if unsaturated | Everything fits; the lines should meet. This is the no-regression evidence. |

**Expected result:** the pilot's H200 knees and gaps agree with ranks 2, 4 and 6, or the ranking is redone before the
P1 H200 work. Ranks 1 and 3 (the 70B) are checked by the pilot's 70B knee runs (P1, after §5.8, §4.1) before the
70B's sweep.
**If it differs:** the gain is largest where this table says smallest: the mechanism is not the one assumed, and the
ablation (§4.4) must explain it before the paper does.
**Expected lessons:** the headline figure should show the crossing, ties at 24 and a gap that opens with N, not only
the regions where the design wins.

### 3.5 Systems, pairing and budgets

**Status:** proposed
**Goal:** run the five systems on identical work and resources, so that every difference is a policy difference.
**Runs on:** planning
**Touches:** none
**Takes:** none

- **Systems.**
  - Ours: the unified design with everything on, as campaign 46's `unified_load` line (`results/campaign46/queue.txt`,
    `settings.env`: campaign 40's switches, identical line for line, on `frozen/engine_main1f68_20261201`, D11). It
    takes hints learned during the run: per tool, the 10th, 50th and 90th percentile of earlier pauses
    (`--hints dist`), with no oracle and no offline training.
  - SGLang + HiCache, vLLM + LMCache, Continuum + LMCache and TokenCake: their frozen lines
    (`baselines/frozen_queue.txt`).
- **Resources, the same for all.**
  - the GPU pool in bytes;
  - 64 running requests and 8,192 batched tokens;
  - a 160 GB host tier (TokenCake 120 GiB, its stated deviation);
  - an SSD budget of about 1.8 TB;
  - FlashAttention 3 (and Triton MoE for the 30B) on H200; on the RTX box, the one attention kernel §5.8 pins for the
    70B's row (FlashInfer's FA2 template, §3.7);
  - servers bound to 127.0.0.1.
- **Pairing.** The five systems of one point (model, benchmark, cap, seed) receive the same sessions in the same order.
  Requests pair by user, stream and request. Ours minus each baseline is reported with a 95 % interval from resampling
  users (compare_arms.py's rules).
- **Blocking.** All the runs of one cell (one model and benchmark: every cap, seed and system) run on one GPU unit (for
  the 70B, one fixed set of four GPUs, a half of the RTX box, with all four UUIDs logged), in a random order. Each run
  logs its GPU UUID. GPU units differ by up to 16 % in mean cold prefill (measured, `BASELINES_HANDOFF.md` §1), so the
  unit then cancels in every pair and stays out of every curve and slope. If a restart moves the cell to another unit,
  the runs already done stay as a record, and the cell reruns on the new one. An 8-GPU H200 host takes eight cells at
  once, the RTX box two.

**Expected result:** a queue file per point that lists the five systems with identical client flags.
**If it differs:** none.
**Expected lessons:** one unit per cell is what lets the matrix spread over many GPUs without the unit effect landing
in a comparison or a curve.

### 3.6 Metrics and figures

**Status:** proposed
**Goal:** fix what each run reports and which figures the paper draws, so that the analysis is written once, before the
runs.
**Runs on:** planning
**Touches:** none
**Takes:** none

Per run, over all K sessions and, separately, over the steady third (sessions N to 2N - 1, §3.1):
- **TTFT:** mean (the headline), p50, p90 and p99, separately for first and returning requests.
- **Goodput:** requests completed a minute, and sessions completed an hour.
- **SLO attainment:** the share of requests with TTFT at most 1 s, and at most 10 s.
- **Capacity at an SLO:** the largest N at which at least 90 % of requests get their first token within 2 s,
  interpolated between caps. This could be the abstract's sentence (e.g. "ours sustains N sessions, the best baseline
  half of that"). It is defined by attainment, not by the mean, because the mean and the median can disagree: at
  setting C the mean fell while the median rose from 0.26 to 2.99 s (measured, `UNIFIED_DESIGN_HANDOFF.md` §2).
- **Decode:** TPOT p50 and p90, to show the load hold does not trade decode for prefill.
- **Sessions:** time to finish each steady session (job completion time), paired by session.
- **Resources:** history recomputed, the tier of each hit (SGLang-based systems), SSD bytes read and written, host
  memory in use, and GPU busy time from a 1 Hz sampler (§5.5). The sampler is the same for every system, unlike the
  engines' own logs.

Figures:
- **F1 (headline):** models by benchmarks. x = N over the panel's knee (absolute N on the points), y = mean TTFT on a
  log axis; 5 lines with a band over seeds at the knee and top caps. A companion row gives p50 and p90 on the same axes.
- **F2:** the same grid for goodput.
- **F3:** one point over time (§4.2).
- **F4:** the identity (§4.8).
- **F5:** the ablation bars (§4.4).
- **F6 (candidate, 2026-12-04):** the arrival-rate sweep at one cap (§4.15): requests answered a second and mean
  TTFT against the arrival rate, with the wait for a slot. After its stage 1 the author decides whether it
  replaces F1.
- **Table:** paired differences at every cap.

**Expected result:** an analysis script that reads a point's five runs and writes these numbers (§5.6) before the first
headline run.
**If it differs:** none.
**Expected lessons:** none; this is the contract between the runs and the paper.

### 3.7 Hardware and parallel runs

**Status:** decided 2026-12-02 (D5)
**Goal:** run the matrix in days, not weeks, without letting hardware differences into the comparison.
**Runs on:** planning
**Touches:** none
**Takes:** none

- **H200 for Qwen3-30B-A3B and Qwen3-14B, one GPU a run.** Every earlier result, the frozen kernels (FA3 plus Triton
  MoE) and the GPU pool come from H200.
- **What one run needs** (estimate from campaign 30):
  - one GPU (four RTX PRO 6000 for Llama-3.3-70B, TP 4) and 12 to 16 CPU cores on its NUMA node;
  - at least 200 GB of host memory. HiCache's pool is 160 GB, LMCache pins 149 GiB, and TokenCake pins 128 GiB, its
    120 GiB tier rounded to a power of two;
  - an SSD of at least 2 TB of its own. LMCache's store reached 1.4 and 1.7 TiB in 2 h (measured,
    `results/campaign30/launcher.log`).
- **One node, eight runs.** An 8-GPU node with 2 TB of memory and one NVMe per GPU can take eight runs at once.
  Without one NVMe per run, runs contend for the SSD and its bandwidth leaks into the result. Even then, neighbours
  share PCIe switches and host-memory bandwidth, so the pilot runs one point alone and beside seven busy neighbours
  (§4.1).
- **SSD bandwidth.**
  - This box's volume reads at about 2 GB/s raw, 0.97 GB/s end to end for one KV read (measured, §3.3); a bare-metal
    NVMe reads at 3 to 7 GB/s (estimate).
  - Faster reads shrink the cost of reading on demand, and so the baselines' handicap.
  - So either cap each run's reads at a fixed rate (cgroup v2 `io.max`) on every host, or run the whole matrix on one
    kind of host. Report the rate in the paper either way; §4.5 makes bandwidth an axis on purpose.
- **B200 changes the kernels and the regime.**
  - FA3 does not run on Blackwell. Continuum's vLLM 0.10.2 falls back to FA2
    (`baselines/continuum/src/vllm-continuum/vllm/attention/utils/fa_utils.py:47`) and has no FA4. A common kernel
    there means FlashInfer in every engine, installed into Continuum's environment, and new check boots. Continuum +
    LMCache would also need the LMCache fix of the RTX box (below): vLLM 0.10.2 uses the same FlashInfer KV layout on
    B200.
  - B200 has about 1.3 times the memory and twice the compute of an H200 (estimate). Recompute gets cheaper and more
    fits on the GPU, so for the same model the design has less to do.
  - Hence a separate experiment (§4.11), never mixed into the H200 figures.
- **Llama-3.3-70B on 8 x RTX PRO 6000 at TP 4, two runs a box: decided by the author 2026-12-02 (D5).** The options
  weighed ("2 or 8 H100", or 8 x RTX PRO 6000 with 96 GB each and 1,744 GB of host memory), derived with §3.3's rule (pool per GPU = 0.85 of the memory the driver
  reports, minus the weights' share, minus 1.5 GB; 141.1 GB of bf16 weights; 327,680 B of KV a token):
  - **H100 SXM** (80 GB, 85.5 GB reported; 989 TFLOPS bf16 dense; 3.35 TB/s; NVLink; spec):
    - TP 2 leaves under 1 GB a GPU for KV: the bf16 70B does not fit. FP8 weights would give about 215K tokens (about
      7 interactive requests at once) and need new FP8 GEMM pins in all five.
    - TP 4: about 438K tokens, about 15 at once; two runs a node. Strata's and Continuum's setting.
    - TP 8: about 1.31M tokens, about 44 at once; one run a node. Recompute gets cheap (about 45 us a token, against
      about 150 at H200 TP 2), so gains should be smaller (estimate); the caps 24 to 128 may fit it.
    - Kernels as frozen: H100 is Hopper, and the FA3 builds are sm_90a.
  - **RTX PRO 6000 Blackwell** (96 GB GDDR7, about 102.6 GB reported, estimate; about 0.5 PFLOPS bf16 dense, since
    NVIDIA's 1 PFLOPS matches its sparse rate, estimate; 1.6 to 1.8 TB/s; PCIe 5.0, no NVLink listed):
    - TP 2: about 93K tokens, about 3 at once: too small.
    - TP 4: about 616K tokens, about 21 at once; two runs a box. Recompute about 150 to 250 us a token (half an
      H100's compute, and every all-reduce over PCIe; estimate): close to the original plan's H200 at TP 2.
    - TP 8: about 1.66M tokens, about 56 at once.
    - Engineering first (checked locally 2026-12-02 by reading the five engines' code and builds, medium confidence:
      nothing has booted on sm_120 yet; the step is §5.8), about 3 to 4 days (estimate):
      - FA3 does not run on its sm_120: no FA3 build here has sm_120 code or PTX (vLLM 0.33's `_vllm_fa3_C` is sm_90a
        only; Continuum's `_vllm_fa3_C` also carries sm_80, and sgl-kernel's `flash_ops` sm_80 and sm_86). FA2 exists in the vLLMs only as sm_80 code,
        and SGLang has no FA2 backend.
      - **The common kernel: FlashInfer's FA2 template in all five**, for prefill and decode, with the XQA/TRT-LLM,
        cuDNN, fmha_v2 and FA3 routes off. The pins:
        - ours and SGLang + HiCache: `--attention-backend flashinfer` (the 70B queue line, or `SERVER_EXTRA`);
        - vLLM + LMCache and TokenCake: `--attention-config '{"backend":"FLASHINFER","use_trtllm_attention":false}'`;
        - Continuum: `VLLM_ATTENTION_BACKEND=FLASHINFER VLLM_USE_FLASHINFER_SAMPLER=0` in place of
          `VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=3` (`baselines/continuum/start_server.sh:41`; the FA
          version variable is dropped), with `flashinfer-python==0.3.0` installed.
      - The FlashInfer release differs per engine: 0.6.18 with prebuilt sm_120 code in SGLang's container;
        0.7.2.post1 (vLLM 0.33), 0.6.11.post2 (TokenCake) and 0.3.0 (Continuum) compile at run time. TokenCake's
        0.6.11 needs a CUDA 12.9 or newer toolkit.
      - **The blocker: Continuum + LMCache.** It needs an LMCache that runs on sm_120 and addresses vLLM 0.10.2's
        FlashInfer KV layout (HND on sm_120). Its LMCache 0.3.6 assumes FlashAttention's layout and has no sm_120
        code; as is, it would copy KV to and from the wrong addresses with no error at boot. The fix changes a frozen
        version (`baselines/FROZEN.md` §3): a deviation the author must accept. If it fails: drop Continuum + LMCache's
        70B arm, or move the whole 70B row to Triton attention, which runs in all five unmodified but slower; its
        per-engine prefill gap must then be measured.
      - vLLM + LMCache's LMCache 0.5.7.post1 already carries sm_120 code, vLLM's own kernels carry sm_120 in all
        three vLLMs, and sgl-kernel's `common_ops` carries sm_120a.
      - TokenCake's start script hard-codes `--tensor-parallel-size 1` (`baselines/tokencake/start_server.sh:38`),
        and upstream validated TP 1 only: TP 4 needs a script change and its own check boot (`check_server.py` and
        `check_session.py`).
      - Communication may need its own pin: custom all-reduce turns itself off on more than two PCIe-only GPUs, so
        check which all-reduce each engine uses.
      - Only the box answers: its toolkits and driver, the first-boot compile times, the maximum shared memory per
        block, NCCL peer-to-peer across each half, and whether the row is level (each engine's cold and recomputed
        prefill at 20,000 tokens and near 64K).
      - Check boots of all five on the box.
    - The 70B's row then runs a kernel family the other rows do not. It stays fair within the row (every system on
      the same GPUs and the same FA2 template, at each engine's FlashInfer release; the level check shows whether that
      holds); the paper states it.
  - **Budget for the 70B's 120 headline runs:**
    - H100 at TP 4: about 480 GPU-hours, about 60 node-hours: about 3.3 days on one node at 75 % use if split evenly,
      about 4.4 under §3.5's blocking (one half runs two cells: 80 runs x 1 h / 0.75; derived).
    - H100 at TP 8: about 960 GPU-hours, about 7 days.
    - RTX PRO 6000 at TP 4: about 720 GPU-hours with runs of about 1.5 h (estimate: slower decode), about 90
      box-hours: about 5 days if split evenly over the box's two halves, about 7 under §3.5's blocking (one half runs
      two of the three cells, §3.8), after the engineering above.
  - **One platform per model.** Never mix platforms within a cell or a model's row.
- **This box alone:** one H200, preemptible (twice in campaign 30, `results/campaign30/DECISIONS.md`). It can run the
  Qwen3-30B-A3B and Qwen3-14B parts in about 20 days, but not the 70B (§3.8).

**Expected result:** a host for the matrix chosen, and its per-run resources written in the launcher's configuration
(§5.1).
**If it differs:** none.
**Expected lessons:** the comparison is fair only if every system in a pair saw the same GPU, SSD and memory; blocking
(§3.5) and a fixed SSD rate make that true on many GPUs.

### 3.8 Budget and calendar

**Status:** derived; redo after the pilot fixes D2
**Goal:** know what fits before the deadline.
**Runs on:** planning
**Touches:** none
**Takes:** none

A run does a fixed amount of work (§3.1), so its length depends on the system and the point. A run replays K = 3N
Poisson-arriving sessions and ends when all have finished, or at the 3 h wall cap (§3.1). Estimate about 1 h with its
boot on one H200 (D2) and about 1.5 h for the 70B on four RTX PRO 6000 (slower decode); the pilot measures both
(§4.1). §4's K = 3N extras are priced at 1.5 h a run, a margin for their top-cap and long-span points; the
timed one keeps its own length (§4.3: 2 h 5 min). A cell is 5 systems
x 4 caps, with 3 seeds at two caps and 1 at the other two: 40 runs.

| Matrix (three benchmark columns, 40 runs a model and column), extras and checks | Runs | GPU-hours |
|---|---|---|
| P0: Qwen3-30B-A3B, one H200 a run | 120 | about 120 |
| P0: extras on H200: the pilot's H200 runs, mechanisms points 1 and 3 (§4.1, §4.4) | 28 | about 42 |
| P1: Qwen3-14B, one H200 a run | 120 | about 120 |
| P1: extras on H200 (§4.3, §4.5, §4.7) | 45 | about 70 |
| P1: Llama-3.3-70B, four RTX PRO 6000 a run (TP 4), two runs a box, about 1.5 h a run (estimate) | 120 | about 720 |
| P1: extras on the RTX box, after §5.8: the pilot's 70B knees, mechanisms point 2, hint robustness (§4.1, §4.4, §4.6), 6 GPU-hours a run | 15 | about 90 |
| Checks: §5.1 to §5.7's check boots and test runs on H200; §5.8's check boots, level check and side-by-side runs on the RTX box | 5 to 10 boots and about 5 test runs; 5 boots and 3 runs | about 5 on H200 (boots of 10 min, test runs of up to 1 h); about 25 on the RTX box (5 boots x 4 GPUs x 10 min, 3 runs x 6, the level check) |
| P2: Llama-3.1-8B, one H200 a run | 120 | about 120 |

Calendar for P0 and P1 (estimate):
- **GPU use.** 75 % is assumed. Campaign 30 lost two attempts and 8 hours to preemption on its first day (measured,
  `results/campaign30/DECISIONS.md`).
- **The H200 part** (Qwen3-30B-A3B, Qwen3-14B, their extras and the H200 checks), on the current server setting:
  about 360 GPU-hours. All of P0 is here. On this H200 alone that is about 20 days; more H200s with the same setting
  cut it in proportion (about 2.5 days on an 8 x H200 node).
- **The 70B part** on the RTX box, all P1: about 840 GPU-hours (the sweep's 720, about 90 of extras and about 25 of
  checks), about 105 box-hours: about 6 days if the work splits evenly over the box's two halves; about 7 days under
  §3.5's blocking (each 70B cell on one half, so one half runs two of the three cells: 80 runs x 1.5 h = 120 h, 160 h
  at 75 % use; derived), after 3 to 4 days of setup (§5.8).
- **The two run at once** once the box is set up, so on this H200 alone the H200 part sets the calendar.
- **Engineering first:** about two weeks (estimate: 7 to 9 working days for §5.1 to §5.7, the sum of their Takes,
  plus 3 to 4 for §5.8). §5.1 to §5.7 come before the first headline run; §5.8 when the RTX box arrives.

**Expected result:** a calendar agreed against the submission deadline.
**If it differs:** none.
**Expected lessons:** on one GPU the full matrix does not leave room for reruns. Either more GPUs, or fewer caps where
the pilot shows ties.

### 3.9 What related work evaluated, and what reviewers will expect

**Status:** done 2026-12-01 (a survey of the papers' latest arXiv versions; ranges read from figure axes are approximate)
**Goal:** choose axes, models and metrics that read against the systems a reviewer will compare with.
**Runs on:** planning
**Touches:** none
**Takes:** none

| Paper | Load axis | Models | GPUs | Headline metric | Memory and SSD studies |
|---|---|---|---|---|---|
| [Continuum](https://arxiv.org/abs/2511.02230) | Poisson jobs a second: SWE-bench about 0.01 to 0.125, BFCL 0.5 to 5 | Llama-3.1-8B, 70B; Gemma-3-12B | A100, H100, B200; TP 4 for 70B | job completion time (mean, P90, P95), throughput | DRAM 100/200 GB; SSD capacity 400/800 GB |
| [TokenCake](https://arxiv.org/abs/2510.18586) | Poisson apps a second, 0.05 to 1.0 | Qwen2.5-14B, 32B, 72B | A100-80GB; H20, TP 2 | application latency (mean, tail), GPU KV use | GPU memory 0.5/0.8; tool-time noise of 25 and 50 % |
| [LMCache](https://arxiv.org/abs/2510.09665) | QPS about 1 to 7.5 | Llama-3.1-8B, 70B; Qwen2.5-32B, 72B; Qwen3-32B on SGLang; others | 8 x H100 | TTFT, ITL, throughput at equal TTFT | load bandwidth, network 32 to 128 Gbps |
| [InferCept](https://arxiv.org/abs/2402.01869) (ICML 2024) | requests a second, about 0.4 to 4 | GPT-J-6B, Vicuna-13B, Llama-3-70B (TP 4) | A100 | normalized latency, finished requests a second | duration estimator at 93 % of the oracle |
| [KVFlow](https://arxiv.org/abs/2507.07400) | concurrent workflows, 10 to 128 | Llama-3.1-8B, Qwen2.5-32B | A10G, H100 | latency speedup over SGLang + HiCache | prefix and output lengths |
| [CachedAttention](https://arxiv.org/abs/2403.19708) (ATC 2024) | sessions a second, 0.5 to 2.0 | LLaMA-2-13B, 70B; others | 4 x A100 | hit rate, TTFT, prefill throughput, cost | DRAM and SSD capacity grid |
| [Strata](https://arxiv.org/abs/2508.18572) (OSDI 2026, per the author; arXiv says under review) | Poisson request rate; at most 128 queries in flight | Llama-3.1-8B, 70B; Qwen2.5-14B-Instruct-1M | 8 x H200: 8B and 14B on one GPU, 70B at TP 4; GH200 | mean TTFT, throughput at equal TTFT | 1 TB of pinned host DRAM; no disk ("limited support in baseline systems") |
| [Autellix](https://arxiv.org/abs/2502.13965) | programs a second, about 0.05 to 4 | Llama-3.1-8B, 70B; Falcon-180B | 8 x A100 | program latency (mean, P95, P99) | an SRPT oracle in simulation |
| [Pensieve](https://arxiv.org/abs/2312.05516) | requests a second, 0 to 10 | OPT-13B, 66B; Llama-2-13B, 70B | A100 (TP 4 for the largest) | throughput against normalized latency | think time 30 to 600 s |

What it implies for this plan:
- **Load axis.** Eight of nine sweep an arrival rate; only KVFlow sweeps concurrency. The cap sweep stays the
  headline, because it is the identity's N (§3.1). An arrival-rate sweep at one cell (§4.15) was declined by the
  author (D8): at the plan's rates the cap is reached soon. The author reopened it on 2026-12-04, after the pilot
  showed every cap above 24 past the knee: §4.15 now plans a sweep of the rate at a cap of 48 sessions.
- **Metrics.** The agent papers headline job completion time; the tiering papers headline TTFT and throughput. Report
  both: TTFT in the sweep, session completion time on a fixed workload (§4.13).
- **Think time.** Where modelled it is synthetic: an exponential with mean 60 s (Pensieve), a fixed 60 s (Strata). None
  of these nine papers replays real human-paced agent sessions, so the GitHub Copilot 2026 column (§3.2) is new.
- **Models.** 8 of 9 include a model of 65B or more on 2 to 8 GPUs, so the 70B is a core model (§3.3). MoE appears
  only in LMCache. Strata's levels (Llama-3.1-8B, Qwen2.5-14B-Instruct-1M, Llama-3.1-70B at TP 4) were weighed on
  2026-12-02. The author then chose Qwen3-14B and moved the 70B off the H200s, so the set also covers Strata's 14B and
  70B levels (§3.3).
- **Host memory.** Strata gives its host tier 1 TB of pinned DRAM and no disk, so its working sets fit in host
  memory. Here the working sets are 0.4 to 5.3 times the 160 GB host tier (derived, §3.3), so most cells reach the
  SSD: the regime the design is for.
- **SSD.** Only CachedAttention and Continuum vary the SSD tier, and only its capacity. Nobody varies its bandwidth,
  so §4.5's bandwidth axis is new.
- **Hint accuracy.** Only TokenCake injects noise, so §4.6 fills a gap.
- **Repetitions** are almost never reported; KVFlow averages 10 runs. Three seeds at each model's knee and top caps and
  one at the other two (D6) is above the bar.
- **Baselines.** KVFlow and Strata compare against SGLang + HiCache, as this plan does. Strata itself links no code.
  It "builds upon SGLang by extending its RadixTree to a HiRadixTree"; SGLang's HiCache (HiRadixCache, added in
  #2693 on 2025-02-23 by Zhiqiang Xie, Strata's first author; `git log -- python/sglang/srt/mem_cache/hiradix_cache.py`
  from the repository root) began that structure upstream. #40787 (2026-09-22) removed it as unused, and HiCache now
  runs through `UnifiedRadixCache`, which our SGLang + HiCache system runs with the kernel I/O backend
  (`--hicache-io-backend kernel`, `scripts/start_server.sh:105`). KVFlow (workflow-aware prefetch on HiCache) is the
  closest idea: if its code is public, expect the question why it is not a baseline.
- **More public traces with timing** (the first two are now headline columns, §3.2, D4):
  - GitHub Copilot 2026 (Microsoft): 301K sessions with per-call timing and no token hashes, so replaying it needs a
    converter;
  - LMCache's agentic traces: OpenHands on SWE-bench Verified, plus GAIA and WildClaw, 767 sessions (the card says
    787), tool gaps with a 0.71 s median;
  - SemiAnalysis cc-traces, which is the AgentX trace here (393 traces).

**Expected result:** the decisions D3, D7 and D8 (§2.2) follow these points.
**If it differs:** none.
**Expected lessons:** the evaluation should read as a superset of the closest papers' setups (an arrival sweep, a 70B
model, job completion time), plus what none of them has: real human-paced sessions, SSD bandwidth and hint noise.

## 4. Other experiments

Each experiment below answers one question the headline cannot. All use the headline's launcher, resources and
pairing unless stated.

### 4.1 Pilot

**Status:** changed by the author 2026-12-02: the pilot is the 14B's headline cell on FreeInference SWE-bench, the
five methods at N = 24 and then N = 128, seed 0, 128K context, then a stop for the author's review. Launched
2026-12-02 18:31 UTC (`evaluations/headline/14B_FreeInference/README.md`). The runs below remain the plan's original
pilot. The 70B's knee runs are P1, after §5.8 (the RTX box arrives later)
**Goal:** measure run times under K = 3N and the 3 h wall cap (D1, D2), check that the steady third is steady, find the
dense models' knees (D9), measure the spread between seeds, and test neighbours on a multi-GPU host.
**Runs on:** one H200 a run (Qwen3-30B-A3B, Qwen3-14B), the launcher of §5.1; four RTX PRO 6000 a run for the 70B's
knees (D5, after §5.8); the neighbour test on an 8-GPU host
**Touches:** new campaign folders `results/eval_pilot_*` in the original plan, which never ran under that name; the
pilot that ran is in `evaluations/headline/14B_FreeInference/` (Status)
**Takes:** 18 runs, about 45 GPU-hours (estimate: 14 x 1.5 h = 21 on H200 at P0; 4 x 4 GPUs x 1.5 h = 24 on the RTX
box at P1)

Runs, all with K = 3N (§3.1):
- **Run time and the steady third:** Qwen3-30B-A3B x {SWE-bench, Copilot 2026} x N in {24, 128} x {ours, vLLM +
  LMCache}, seed 0. 8 runs.
- **Knees of the new models:** ours on Qwen3-14B (one H200) at N = 16 and 32, and on Llama-3.3-70B (four GPUs on its
  platform, D5; P1, after §5.8) at N = 8, 16, 32 and 64, on the human-paced column. 6 runs.
- **Seed spread:** ours at Qwen3-30B-A3B, Copilot 2026, N = 96, seeds 1 and 2. 2 runs.
- **Neighbours:** one Qwen3-30B-A3B point alone, then beside seven busy runs on the 8-GPU host. 2 runs.

**Expected result:**
- N sessions in progress from the minute the cap fills until arrivals end (§3.1).
- Mean TTFT flat across the steady third (sessions N to 2N - 1).
- Both pilot systems (ours, vLLM + LMCache) finish their K sessions within the 3 h cap at N = 128 on the current
  model; the other three are first tested by the headline sweep (§3.1's wall-cap rule).
- The dense models' knees on GitHub Copilot 2026 near 20 sessions (Qwen3-14B) and 10 (Llama-3.3-70B) (estimate: where
  each working set reaches the 30B's knee ratio of 1.1 times host memory at Copilot's p50 prompt of 57K, §3.2; at the
  mix's 26,810-token mean they would be 40 and 20, §3.3, §3.4). Replace 57K by the converted trace's mean (§5.3).
- The seed spread of ours under 10 % of its mean (estimate).
- Neighbours change TTFT by under 5 % (estimate).

**If it differs:**
- TTFT still climbs across sessions N to 2N - 1: that cap's steady third is not steady; report it as such and keep
  K = 3N.
- A system cannot finish within 3 h at N = 128: that point is beyond its capacity. Report it (§3.1).
- The seeds spread more than the gaps between systems: put the seeds where the gaps are, and report paired
  differences per seed.
- Neighbours interfere: run fewer runs per host, or pin each run to its own PCIe switch and NUMA node.

**Expected lessons:** the pilot is the cheapest place to learn that a cell is flat (all systems tie) or broken (a
system cannot finish its work). Both change the budget of §3.8.

### 4.2 Time series of one point

**Status:** not started; P0; no extra runs
**Goal:** show how the gap forms, over time, at one point: requests completed, TTFT by minute, queue length, the tier
of each hit, SSD traffic.
**Runs on:** host, no GPU (from the headline's runs)
**Touches:** the cell's figures folder: `evaluations/headline/<cell>/figures/`, or `evaluations/rate/figures/<cell>/`
for a rate sweep (§7)
**Takes:** minutes

Point: Qwen3-30B-A3B, GitHub Copilot 2026 (the human-paced column), 96 sessions, seed 0 (or the pilot's most telling
point). Drawn as `results/compare_c30_baselines/baselines_vs_ours.png` is, by `scripts/c30_baseline_figures.py`
generalized (§5.6).

**Expected result:** the baselines fall behind once the host tier fills, ours later, by more than the band between
seeds.
**If it differs:** ours falls behind at the same minute as a baseline: the gain is not from tiering, and §4.4 must say
where it is.
**Expected lessons:** the figure reviewers read first after F1; it ties the gap to a mechanism.

### 4.3 Realistic arrivals: campaign 30's setting

**Status:** not started; P1
**Goal:** show the user's view (wait for a slot plus TTFT) at a realistic arrival rate, and tie the new matrix to the
recorded campaign.
**Runs on:** one H200
**Touches:** one campaign folder
**Takes:** 5 runs x 2 h 5 min = about 10.5 GPU-hours (derived)

The five systems at 0.1 users a second, cap 128, the mix, 2 h, seed 0, campaign 30's setting, on one GPU unit.
Campaigns 30, 34 and 40 ran this setting across four units, so they are not reused in the paper's figure; they stay
as the record this rerun is compared with.

**Expected result:** ours ahead on TTFT and on slot wait. In campaign 30, users of the baselines waited 255 to 792 s
for a slot against 46 s with the unified design (measured, `BASELINES_HANDOFF.md` §1).
**If it differs:** on a new host, the gap differs from campaign 30's 26.3 s by more than its interval: the host
changed the regime (most likely the SSD rate, §3.7).
**Expected lessons:** TTFT leaves out the slot wait, and slow systems keep sessions longer. This experiment shows
both effects.

### 4.4 Mechanism ablation and hint sources

**Status:** partly measured (campaigns 35 to 45, on the mix); points 1 and 3 are P0; point 2 (the 70B) is P1, after
§5.8 (the RTX box arrives later)
**Goal:** attribute the gain to the load hold and the cache rules, and show what the hints add (C2, C3).
**Runs on:** one H200 (points 1 and 3); four RTX PRO 6000 a run on the RTX box (point 2, D5, after §5.8)
**Touches:** one campaign folder per point
**Takes:** 21 runs, about 63 GPU-hours (estimate: 14 x 1.5 h = 21 on H200; 7 x 4 GPUs x 1.5 h = 42 on the RTX box)

Three points, each on its cell's GPU unit and the matrix's load control (§3.1), with the same seven arms:
- **Point 1, Qwen3-30B-A3B, GitHub Copilot 2026, N = 128.** Campaigns 35 to 45 measured the parts on the mix at
  setting A (`UNIFIED_DESIGN_HANDOFF.md` §2): the hold alone -1.61 s, the rules alone -0.38 s, everything -1.79 s. This
  repeats it under the paper's load.
- **Point 2, Llama-3.3-70B, the human-paced column, at its top cap:** the expected strongest cell (§3.4). P1, on the
  RTX box after §5.8.
- **Point 3, Qwen3-30B-A3B, SWE-bench, N = 128:** sub-second waits, where hints can do least.

The seven arms:
- everything;
- everything without the load hold;
- everything without the cache rules;
- hints none, program id only, learned distribution (the default), and oracle (`--hints none|program|dist|oracle`,
  `scripts/replay_programs.py:95`).

**Expected result:** the parts add to roughly the whole, as at setting A. The learned hints get most of the oracle's
gain over no hints. In campaign 26 the engine without hints went 96 % of the way from original HiCache to exact hints
(0.71 s against 0.51 s with exact hints, measured, `results/campaign26/DECISIONS.md`).
**If it differs:** hints add nothing at point 2: the paper's claim about hints rests on the human-paced workload, and
must say where hints do not matter.
**Expected lessons:** the paper's mechanism story is only as good as this table. Each arm runs on the same point, the
same GPU and the same seed as its "everything" arm.

### 4.5 Sensitivity: memory, SSD rate, think time

**Status:** not started; P1
**Goal:** map when the design matters (C4).
**Runs on:** one H200
**Touches:** campaign folders
**Takes:** about 36 runs, about 54 GPU-hours (estimate)

At Qwen3-14B, GitHub Copilot 2026 (the human-paced column), a cap above its knee (its working set is 2.6 to 3.5 times
host memory at caps 96 to 128, §3.3), seed 0, for ours, vLLM + LMCache and SGLang + HiCache:
- host tier 40, 80, 160, 320 GB (320 needs a host with the memory; else 40 to 160);
- SSD read rate capped at 0.25, 0.5 and 1 GB/s on this box, whose own volume gives 0.97 GB/s end to end (§3.3); or
  1, 2 and 4 GB/s on a host with faster NVMe (cgroup `io.max`);
- SSD capacity 0.5, 1 and 1.8 TB. The cache rules pay most once the SSD cleaner deletes (-0.38 s at setting A, -0.99 s
  at B, measured, `UNIFIED_DESIGN_HANDOFF.md` §2), and with 1.8 TB HiCache's cleaner never ran in campaign 34's 2 h
  (`BASELINES_HANDOFF.md` §5);
- human waits scaled x0.5, x1, x2 (the gap scale on user waits only, a client change in §5.4).

**Expected result:** the gap grows as host memory shrinks and as the SSD slows, and grows with longer think time
(more idle KV to move in time).
**If it differs:** the gap does not move with the SSD rate: the SSD is not on the critical path at this point, and
§4.4 should say what is.
**Expected lessons:** the boundaries of the claim, e.g. "with fast enough SSDs on-demand reads catch up", which a
reviewer will ask about.

### 4.6 Hint robustness

**Status:** not started; P1, after §5.8 and §4.4's point 2
**Goal:** show the design degrades gracefully when the hints are wrong (C3).
**Runs on:** four RTX PRO 6000 a run on the RTX box (the 70B, D5)
**Touches:** campaign folders
**Takes:** 4 runs, about 24 GPU-hours (estimate: 4 x 4 GPUs x 1.5 h)

At the same point as §4.4's point 2: the learned distribution scaled by a random log-normal factor (sigma 0.5 and 1.0),
and tool keys removed (every pause gets the per-system distribution). The perturbation is a client option to add
(§5.4).

**Expected result:** with sigma 1.0 the gain stays above the no-hint arm of §4.4.
**If it differs:** wrong hints are worse than none: the design needs a confidence rule, which is design work, not
evaluation.
**Expected lessons:** whether "hints" is a safe interface to expose.

### 4.7 Overhead and no regression

**Status:** not started; P1
**Goal:** show the design costs nothing where it cannot help (C3).
**Runs on:** one H200
**Touches:** campaign folders
**Takes:** about 4 runs, about 6 GPU-hours (estimate), plus numbers read from the headline runs

- From the headline runs at 24 sessions: ours against SGLang + HiCache on TTFT and TPOT.
- TraceLab at 24 and 96 sessions: ours against SGLang + HiCache.
- From ours' logs: the scheduler's time per step and the policy's memory.

**Expected result:** ours within 0.1 s of SGLang + HiCache wherever both are unsaturated (0.1 s is a pair's
resolution, measured). The policy's time per step is under 1 % of a decode step (estimate).
**If it differs:** ours is slower at low load: the hold or the rules cost something they should not; find it before
the paper.
**Expected lessons:** the "do no harm" sentence of the paper.

### 4.8 The identity: TTFT against N, and g

**Status:** not started; P1; no extra runs
**Goal:** check mean TTFT = (N - B) g - Z' on the sweep, and show that the design's gain is a smaller g (C2).
**Runs on:** host, no GPU (from the headline's runs and the 1 Hz GPU sampler, §5.5)
**Touches:** the cell's figures folder: `evaluations/headline/<cell>/figures/`, or `evaluations/rate/figures/<cell>/`
for a rate sweep (§7)
**Takes:** hours of analysis

Per system and cell, fit a line to mean TTFT against N above the knee, and measure g as GPU-busy seconds per request
from the sampler, the same for every system. With the GPU near 100 % busy, slope = g is the response-time law and holds
for any system. So the finding is not the fit but the split of g into:
- recompute (prompt tokens computed that a cache could have held);
- prefill of new tokens;
- decode;
- stall: the GPU idle while requests wait, e.g. on loads.

The split uses each system's own counters (prompt tokens computed against cached, output tokens) and the per-token
costs measured in §5.2's check boots.

**Expected result:** slopes near the measured g for every system. Ours has the smallest g, and the difference sits
in recompute and stall, not in prefill or decode (estimate).
**If it differs:** the slope of a baseline exceeds its measured g: that system idles the GPU while requests wait
(e.g. on loads), which the identity counts in g only if the sampler sees the GPU as idle. That is itself a finding
(vLLM + LMCache's deferred loads, `BASELINES_HANDOFF.md` §5).
**Expected lessons:** a theory-backed figure that explains the headline instead of only showing it. This suits ICML.

### 4.9 Multi-agent: AgentX

**Status:** not started; P2
**Goal:** test on TokenCake's home turf, sessions with many subagents.
**Runs on:** one H200
**Touches:** campaign folders
**Takes:** 5 runs, about 7.5 GPU-hours (estimate); 10 runs and about 15 if N = 48 is kept (below)

Qwen3-30B-A3B (262K window) with `--max-context 131072`: 83 sessions, 98 % with subagents (measured). Five systems at
N = 24 (K = 3N = 72 of the 83 sessions), seed 0. N = 48 would need 144 sessions, more than the pool, and arrival mode
sends each session once (`scripts/replay_programs.py:632-637`; §6). It runs only if arrival mode gains recycling with
cache-bust markers (a client change, §5.4), or as a stated lanes-mode exception (`--lanes` with
`--cache-bust recycle`).

**Expected result:** TokenCake closer to the others here than on FreeInference.
**If it differs:** none planned.
**Expected lessons:** whether the design's advantage holds where a competitor was designed to be strong.

### 4.10 Long-context agents

**Status:** not started; P2
**Goal:** double the KV per session on the current model.
**Runs on:** one H200
**Touches:** campaign folders
**Takes:** 10 runs, about 15 GPU-hours (estimate)

FreeInference sessions within 128K (7,144 sessions, 52,801 mean context, measured), on Qwen3-30B-A3B. Five systems at
caps 48 and 96.

**Expected result:** with twice the mean context (52,801 tokens against the mix's 26,810 within 64K), the working set
reaches the 30B's knee ratio (1.1 times host memory, §3.3) at about 34 sessions (derived: 1.1 x 1.63M / 52,801), so
both caps sit above the knee: the systems separate at cap 48 already, and the gap grows at 96 (estimate).
**If it differs:** the systems tie at cap 48: the working set alone does not set the knee here, and the paper should
not claim the one-for-one trade.
**Expected lessons:** context length and session count trade one for one in the working set; the paper can say so.

### 4.11 Another GPU

**Status:** not started; P2
**Goal:** show the result is not an H200 artefact (C5).
**Runs on:** a B200 (or an H100)
**Touches:** a kernel decision for B200 (§3.7); campaign folders
**Takes:** 10 runs, about 15 GPU-hours, plus check boots (estimate)

B200: first a common attention kernel (FlashInfer in every engine) and check boots. Then Llama-3.3-70B, the human-paced column, two caps
around its B200 knee, five systems. The pressure case on B200 is a 70B model in bf16 on one GPU (141 GB of weights). H100 is the
cheaper alternative: the 8B model there has the current model's pressure on the H200.

**Expected result:** the same order of systems.
**If it differs:** the order changes: the faster compute moves the read : recompute ratio (§3.3); explain with the
ratio.
**Expected lessons:** which part of the gain is hardware-dependent.

### 4.12 The optional fourth model: Llama-3.1-8B

**Status:** not started; P2
**Goal:** show where the design stops mattering, on the model size most related papers use (§3.9).
**Runs on:** one H200 per run
**Touches:** campaign folders
**Takes:** 120 runs (three columns x 40, D6), about 120 GPU-hours (estimate, as §3.8's P2 row)

The headline sweep of §3 on Llama-3.1-8B, with cap 192 added if the pilot shows 128 unsaturated.

**Expected result:** ties up to 96 sessions; a gap at 128 to 192, smaller than on the larger models.
**If it differs:** a large gap at 48: something other than memory pressure separates the systems on a small model.
Look at the engines' speed (`baselines/README.md`, cold prefill) before claiming it.
**Expected lessons:** the honest boundary of the claim, which reviewers trust more than a uniform win.

### 4.13 Session completion time

**Status:** absorbed into the headline (§3.1) on 2026-12-01; no extra runs
**Goal:** report session completion time, the agent papers' headline metric (§3.9), on identical work.
**Runs on:** host, no GPU (from the headline's runs)
**Touches:** the cell's figures folder: `evaluations/headline/<cell>/figures/`, or `evaluations/rate/figures/<cell>/`
for a rate sweep (§7)
**Takes:** none beyond the analysis

Every headline run finishes all its sessions, so the steady sessions' completion times pair across the five systems.

**Expected result:** session completion time mean, P90 and P99 per point, in the order of the TTFT sweep.
**If it differs:** a baseline finishes sessions faster while its TTFT is worse: its queue order favours whole sessions
(Continuum's does, by design). That is a result to report, not a fault.
**Expected lessons:** TTFT and session time can rank systems differently; the paper reports both.

### 4.14 Live agents

**Status:** idea; P2
**Goal:** one end-to-end measure with real model outputs, not synthetic tokens.
**Runs on:** one H200
**Touches:** a run folder
**Takes:** a few hours (estimate)

mini-swe-agent on SWE-bench Verified (the dataset is in the HF cache; Continuum's harness drives it,
`baselines/continuum/official/swebench.sh`), against ours and vLLM + LMCache: task wall time and tasks solved per
hour.

**Expected result:** shorter task times with ours; the same tasks solved (same model, same outputs up to bf16
non-determinism).
**If it differs:** none planned.
**Expected lessons:** a sentence for reviewers who distrust replays.

### 4.15 Arrival-rate sweep at a fixed cap

**Status:** planned at the author's request on 2026-12-04, which reopens D8 (§2.2). The author chose the four rates
the same day. A pilot of two methods, `unified` and `continuum_lmcache` at 0.125 and 0.025, was launched at the
author's request at 19:08 UTC on 2026-12-04 (`evaluations/rate/README.md`); the other runs have not started. This
section's first proposal, declined on 2026-12-02, is kept at its end.
**Goal:** find the arrival rate at which each system saturates, and show what its throughput and TTFT do past that
rate, on one cell: Qwen3-14B, FreeInference SWE-bench, at most 48 sessions in service.
**Runs on:** one H200 a run (the current server setting, the launcher of §5.1); the summaries on the host, CPU only
**Touches:** new folders `evaluations/rate/r<rate>/14B_FreeInference/` (four points and their runs),
`evaluations/rate/runner.log`, `/mnt/ssd` (wiped before each method); one figure script still to write (§4.15.4)
**Takes:** 20 runs of about 1 h 4 min, about 21.3 GPU-hours (estimate): about 10.7 a stage

**The question (the author, 2026-12-04).**
- The cap sweep "seems to always saturate the GPU", so its TTFT "depends heavily on the queuing delay", which the
  GPU's throughput sets.
- The author expects the design to keep its throughput past the saturation point, and wants the evaluation to show
  that strength.
- Which shows it better: the current plan, or one cap with a sweep of the arrival rate? The author then asked for
  this plan: a sweep of the rate on FreeInference with at most 48 sessions in service.

**What the pilot cell shows.** Measured on seed 0, in each run's window with all slots in use
(`evaluations/headline/14B_FreeInference/KNEE.md` and `closed_loop_s0.csv`). Each entry is the requests answered a
second and the mean TTFT:

| Cap | `unified` | `sglang_hicache` | `vllm_lmcache` | `continuum_lmcache` | `tokencake` |
|---|---|---|---|---|---|
| 24 | 2.59, 0.38 s | 2.51, 0.36 s | 2.45, 0.68 s | 2.14, 0.88 s | 2.10, 0.69 s |
| 48 | 2.85, 7.49 s | 0.89, 29.86 s | 1.48, 25.05 s | 1.61, 13.62 s | 1.09, 21.51 s |
| 96 | 1.77, 41.16 s | 0.68, 106.39 s | 0.88, 100.60 s | 1.59, 42.11 s | 0.86, 81.78 s |
| 128 | 1.28, 83.09 s | 0.72, 142.00 s | 0.91, 132.21 s | 1.60, 63.90 s | 0.88, 115.01 s |

- **The author's reading is right: every run is saturated at its cap.**
  - The fastest system serves about 0.05 sessions a second (derived: `unified`'s 2.847 requests a second at cap 48,
    over the 57.5 requests a session of seed 0's first 288 sessions, 16,568 requests).
  - §3.1's rate, 0.65 sessions a second, is 13 times that. All slots are in use within 50 to 207 s, and from then on
    a run is a closed loop at its cap.
  - The cell's knee is about 26 sessions, so caps 48, 96 and 128 sit at 1.85, 3.7 and 4.9 times it. There queuing is
    94 to 99.8% of every method's mean TTFT (40 to 67% at cap 24).
- **The design keeps its throughput to about twice the knee, not beyond.**
  - From cap 24 to cap 48 `unified` answers 10% more requests a second, while every baseline falls to 35 to 75% of
    its cap-24 rate. At cap 48 `unified` answers 1.8 to 3.2 times as many requests as a baseline, at 25 to 55% of
    its mean TTFT.
  - At caps 96 and 128 `unified` holds 2.81 and 2.69 requests a second until minute 30, then 1.45 and 1.06, as its
    SSD reads are refused host room (61% and 80% of dispatches; none of 1,157 at cap 48). `continuum_lmcache` holds
    1.59 to 1.60 there: it ties `unified` on mean TTFT at cap 96 and leads at cap 128.
  - Cap 48's ceiling rests on one seed and a 25-minute window.

**The two load designs.**

| | Cap sweep at 0.65 sessions a second (D1) | Rate sweep at a cap of 48 (this section) |
|---|---|---|
| What varies | the sessions admitted at once: 24, 48, 96, 128 | the sessions arriving a second |
| Where the points sit | one below the knee, three at 1.85 to 4.9 times it (measured) | one at half `unified`'s capacity, one at it, two above it (estimate) |
| What TTFT measures | the queue: 94 to 99.8% of it from cap 48 on (measured) | below saturation, prefill and short waits; above it, a queue the cap bounds |
| Where overload goes | into TTFT and into the wait for a slot | into the wait for a slot, which TTFT leaves out |
| Where `unified` stands | ahead at cap 48, tied with `continuum_lmcache` at 96, behind it at 128 on mean TTFT (measured) | tied below saturation; ahead at every overloaded rate, if cap 48's result holds (estimate) |
| A run takes | 54 min to 3 h 4 min (measured) | about 1 h 4 min (estimate) |
| One seed of the cell | 20 runs, 43.6 GPU-hours (measured) | 20 runs, about 21.3 GPU-hours (estimate) |
| Who else plots it | KVFlow (§3.9) | eight of the nine papers of §3.9 |

- **Why the rate sweep serves the author's point.** "Past saturation" means an arrival rate above capacity. With a
  cap of 48, an overloaded run settles into the closed loop at 48 sessions, the one setting where the pilot shows
  `unified` level and every baseline down. The sweep also has points below saturation, which the cap sweep lacks.
  They show where each system saturates, and that the design costs nothing before that.
- **How a run behaves.** Below a system's saturation rate its sessions in service stay under 48, so the cap never
  binds and the run is open-loop. Above it the slots fill, the run becomes the pilot's cap-48 point, and the excess
  sessions wait for a slot.
- **Why 48.** It is the largest cap at which `unified` kept its ceiling in the pilot and the smallest at which every
  baseline had lost throughput. No cap between 24 and 48 has run.
- **Why a cap at all.** Without one an overloaded run has no steady state: the sessions in service grow until the
  run ends. Strata fixes its client at 128 requests in flight for the same reason ("to avoid benchmark timeouts and
  unbounded client-side queuing").
- **Precedents (read 2026-12-04).** Strata's Figure 8 plots mean TTFT against achieved output tokens a second, one
  marker per Poisson request rate, joined in rate order. Continuum sweeps Poisson jobs a second with no cap on jobs
  in progress and reports the mean job delay (arXiv 2511.02230 v7; its released client starts one thread a job).

**Limits to state with the result.**
- **The claim is bounded by the cap.** "Keeps its throughput" holds for at most 48 sessions in service. Caps 96 and
  128 of the cap sweep show where `unified` degrades too; they stay in the paper as that limit.
- **Below saturation the five tie.** At cap 24 they are within 0.36 to 0.88 s (measured). The gain can only show as
  a higher saturation rate, which stage 1 tests, and as the throughput kept past it.
- **The overloaded end is already measured once.** An overloaded run with a cap is the closed loop at that cap,
  which the pilot's cap-48 point measured at 13 times capacity. The sweep adds the part below saturation, each
  system's saturation rate, and the check that the plateau holds for a full half hour.
- **TTFT leaves out the wait for a slot.** Every figure of the sweep carries that wait beside TTFT (§4.3's point).
- **Near saturation one seed is noisy** (the spread below). A point near a system's saturation rate needs seeds
  before it carries a claim.
- **Four rates locate saturation coarsely.** With 0.025 and 0.050 as the two lower rates, a system that saturates
  between them is only bracketed.
- **SWE-bench cannot show Fetch.** Its tool waits are under a second, so the gain here is GPU time (§3.4, ranks 3
  and 4). A TTFT gain that is not queueing needs the human-paced column (ranks 1 and 2).

**The design.**
- **Cell.** Qwen3-14B, FreeInference SWE-bench at its 128K limit, the five methods, seed 0. Every setting is the
  pilot cell's except the rate, the cap, the sessions and the wall cap.
- **Cap.** 48 sessions in service.
- **Rates.** 0.025, 0.050, 0.075 and 0.125 sessions a second, nominal: the author's choice of 2026-12-04, about
  0.5, 1, 1.5 and 2.4 times `unified`'s capacity (the table below). This section's first draft had six rates, from
  0.020 to 0.100.
- **A run.** Arrival mode with a 1 h wall cap (`DURATION=3600`: no request is sent after it).
  - It offers K sessions, those whose seeded arrival time is before the wall cap, so arrivals never stop early.
  - The client creates no session that would arrive at or after the wall cap, and a session still waiting for a
    slot then never starts (`scripts/replay_programs.py:632-634, 644-645`).
  - It takes about 1 h 4 min with its boot (estimate: the pilot's runs that ended at the 3 h wall cap took 3 h 3 to
    3 h 4 min, measured).
- **The window.** Requests sent from 900 s to 3,000 s: the first 15 minutes warm the run up, and the last 10 are
  `closed_loop.py`'s margin before the wall cap.
- **Pairing.** The five methods of a rate get the same sessions at the same times (§3.5).
- **Stages.** Stage 1 is rates 0.050 and 0.075 (10 runs), then a stop for the author's review. Stage 2 is 0.125
  and 0.025 (10 runs). The launcher runs the folders it is given back to back, so all four in one command skip the
  stop.
- **Seeds.** Seed 0 only. Seeds 1 and 2 come after stage 2, at the rates where a claim needs them (D6's rule): 10
  runs and about 10.7 GPU-hours a rate.
- **The pilot's cap-48 runs** (0.65 sessions a second) go on the figure as a reference far past saturation, marked
  as run to completion with 144 sessions.

**Estimates.** `evaluations/scripts/rate_sweep_estimate.py` (written 2026-12-04; its output is
`evaluations/profiles/rate_sweep_estimate_14B_FreeInference.txt`) replays the client's own rules against a small
model of one server, for `unified` and, at the author's request, for `continuum_lmcache`:
- **Both models.** The client's seeded arrival times, the cap, and each session's recorded requests, rebuilt from
  the pilot's client records (the 304 sessions some run finished). Requests run while the running requests' tokens
  fit the method's share of the GPU pool. A decode step gives each running request one token and takes a fixed
  time plus a time per 1,000 prompt tokens running, fitted on the method's own cap-24 run.
- **`unified`.** Requests in arrival order; 97.6% of the pool; a step of 11.0 ms plus 0.047 ms per 1,000 tokens (R²
  0.80). No host memory and no SSD: a server that keeps its ceiling, as `unified` does at caps 24 and 48.
- **`continuum_lmcache`.** The release's queue: pinned jobs first, then the oldest session first, never preempting
  (`baselines/continuum/README.md`). The whole pool; a step of 10.5 ms plus 0.061 ms per 1,000 tokens (R² 0.46).
  An idle session's context stays in the GPU pool, pinned for 2 s, until another request needs the room. A request
  whose prefix has left reloads it from LMCache, which stalls the engine for 10.7 us a token.
  - That cost is measured, from LMCache's lines in its engine logs: 901 s for 83.3 M tokens at cap 48 (3,544
    retrieves, 45% of the requests), and 17 to 24% of the engine's time at caps 48 to 128.
  - Nothing in this model is fitted to its TTFT.
  - The reloads also account for its lower throughput past cap 24, which `KNEE.md` §4 left open: 512 retrieves
    costing 80 s at cap 24, 3,544 costing 901 s at cap 48 (measured).

Their checks against the pilot's closed-loop windows, model / measured:

| Method | Cap | Requests answered a second | Mean TTFT (s) | p99 TTFT (s) | Requests in flight |
|---|---|---|---|---|---|
| `unified` | 24 | 2.60 / 2.59 | 0.46 / 0.38 | 3.3 / 2.8 | 17.9 / 18.6 |
| `unified` | 48 | 2.81 / 2.85 | 7.40 / 7.49 | 18.8 / 34.7 | 39.0 / 40.1 |
| `unified` | 96 | 2.29 / 1.77 | 24.0 / 41.2 | 55 / 128 | 71.9 / 91.5 |
| `unified` | 128 | 1.87 / 1.28 | 33.8 / 83.1 | 67 / 195 | 86.4 / 124.6 |
| `continuum_lmcache` | 24 | 1.90 / 2.14 | 2.12 / 0.88 | 29 / 14.5 | 19.3 / 19.9 |
| `continuum_lmcache` | 48 | 1.57 / 1.61 | 15.7 / 13.6 | 362 / 326 | 42.2 / 42.8 |
| `continuum_lmcache` | 96 | 1.57 / 1.59 | 43.6 / 42.1 | 1,544 / 1,605 | 91.1 / 91.1 |
| `continuum_lmcache` | 128 | 1.54 / 1.60 | 62.6 / 63.9 | 2,722 / 2,789 | 123.2 / 123.3 |

- **`unified`.** The pool share was chosen to match cap 48's TTFT, so cap 24 is the check. Caps 96 and 128 show the
  model's limit: it knows nothing of host memory. The estimates below therefore assume that `unified` holds at cap
  48 as it did in the pilot. Its p99 at cap 48 is about half the measured one (18.8 against 34.7 s), since the
  model's queue is more regular than the engine's: at a saturated rate the measured 35 s is the better guess.
- **`continuum_lmcache`.** Caps 48, 96 and 128 agree within 15% on mean and p99, and the model's reloads match
  LMCache's own count (3,686, 8,928 and 10,336 against 3,544, 8,947 and 10,391 retrieves). At cap 24 it is
  pessimistic (2.1 s where 0.88 s was measured), so near Continuum's knee it overstates the wait.

`unified` at a cap of 48, seed 0, a 1 h wall cap, over the window (estimate, the model):

| Nominal rate (sessions/s) | K, sessions before the wall cap | Arrivals in the window (sessions/s) | Times capacity (0.05) | Requests answered a second | Sessions in service: mean (range) | Mean TTFT (s) | p99 TTFT (s) | All 48 slots first in use | Waiting for a slot at the wall cap |
|---|---|---|---|---|---|---|---|---|---|
| 0.025 | 99 | 0.025 | 0.5 | 1.52 | 10 (6 to 18) | 0.09 | 0.4 | never | 0 |
| 0.050 | 186 | 0.051 | 1.0 | 2.77 | 31 (23 to 40) | 1.35 | 8.9 | never | 0 |
| 0.075 | 276 | 0.077 | 1.5 | 2.89 | 47 (33 to 48) | 6.58 | 17.8 | minute 19 | 76 |
| 0.125 | 461 | 0.122 | 2.4 | 2.71 | 48 | 7.75 | 19.9 | minute 9 | 253 |

- **The nominal rate is a label.** In seed 0 the arrivals counted in the window are within 2% of it at these four
  rates. In seeds 1 to 3 they run from 17% under it to 28% over, because a window holds only about 50 to 260
  arrivals. The figure's x axis is the arrivals counted in the window.
- **At 0.050 the model is at its capacity:** it answers what arrives, 2.77 requests a second, with 23 to 40
  sessions in service and the slots never all in use.
- **Past saturation the model is level:** 2.89 and 2.71 requests a second at 0.075 and 0.125, with the mean TTFT at
  the cap-48 point's 7.5 s once the slots fill early.
- **The wait for a slot grows instead.** A session arriving in the window waits a median 356 s at 0.075 and
  1,308 s at 0.125, where 173 of the window's 256 arrivals never start (estimate, the model).
- **Seed spread.** Over eight other arrival seeds with the finished sessions reshuffled (stand-ins: another seed's
  session order needs the trace), the window's mean TTFT is:
  - 0.08 to 0.09 s at 0.025, with the slots never all in use;
  - 0.10 to 2.71 s at 0.050 (median 0.57 s), where the slots all fill in two of the eight runs, at minute 51;
  - 2.82 to 7.68 s at 0.075, where they fill in all eight, first at minute 20 to 51;
  - 6.47 to 10.19 s at 0.125, where they fill in all eight, first at minute 7 to 14.

  So 0.025 and 0.125 are stable in a 1 h run, and 0.050 and 0.075 depend on the seed.

`unified` against `continuum_lmcache`, seed 0, over the window (estimate, the two models):

| Nominal rate (sessions/s) | `unified`: requests a second | mean TTFT | p99 TTFT | `continuum_lmcache`: requests a second | mean TTFT | p99 TTFT | Continuum's 48 slots first in use |
|---|---|---|---|---|---|---|---|
| 0.025 | 1.52 | 0.09 s | 0.4 s | 1.52 | 0.09 s | 0.4 s | never |
| 0.050 | 2.77 | 1.35 s | 8.9 s | 1.65 | 12.9 s | 296 s | minute 28 |
| 0.075 | 2.89 | 6.6 s | 17.8 s | 1.61 | 16.3 s | 298 s | minute 16 |
| 0.125 | 2.71 | 7.8 s | 19.9 s | 1.64 | 16.2 s | 377 s | minute 9 |

- **0.025: a tie.** Neither model has a request waiting.
- **0.050: the rate that separates them.** `unified` keeps up. Continuum cannot: 2.80 requests a second arrive, and
  in the pilot it answered 2.14 at most (cap 24). Its slots fill near minute 28 and it drops to its cap-48 state.
  - Over the eight other seeds its mean is 1.3 to 12.2 s (median 6.3 s) and its p99 22 to 317 s (median 158 s);
    its slots fill in seven of the eight runs.
  - `unified`'s are 0.10 to 2.71 s and 0.4 to 11.3 s.
  - The model is pessimistic near Continuum's knee, so its slots may fill later than minute 28.
- **0.075 and 0.125: both saturated.** The pilot's cap-48 windows are the measured version: 7.49 s mean and 34.7 s
  p99 for `unified`, 13.62 s and 325.5 s for Continuum. So Continuum's mean is about twice `unified`'s, and its p99
  about 9 times (measured; 17 to 19 times in the models, whose `unified` p99 is low).
- **Why Continuum's p99 is high and its median low.** Its queue serves the oldest sessions first, so a new
  session's first request waits behind every older session: a median 60 s at cap 48 in the pilot, 25 min at cap 96
  (measured). The sessions it has admitted wait little: its median TTFT is 1.2 to 1.5 s at the three upper rates,
  against 0.5, 6.0 and 7.4 s for `unified` (the models; 1.13 against 4.06 s at cap 48, measured).
- **Waiting for a slot at the wall cap:** 0, 41, 128 and 315 sessions for Continuum, against 0, 0, 76 and 253.

The other three baselines are not modelled. Reasoned from the pilot (estimate):
- **At 0.025** about 10 sessions are in service. Every baseline was sub-second with 24 in service throughout
  (`continuum_lmcache`'s 5-minute means passed 1 s twice there), so the five should tie.
- **At 0.050** `unified` needs about 31 sessions in service to keep up. The baselines were sub-second at 24 and had
  lost 25 to 65% of their throughput at 48; where in between they tip is not measured, and the Continuum model
  saturates there. This rate shows whether the design saturates later than the baselines.
- **At 0.075 and 0.125** their slots fill, and they should sit at their cap-48 values: 0.89 to 1.61 requests a
  second and 13.6 to 29.9 s. At 0.075 that leaves about 130 to 170 sessions waiting for a slot at the wall cap,
  against 76 for `unified` (derived: 276 arrivals, less 48 in service, less the 55 to 100 sessions an hour that
  0.89 to 1.61 requests a second finish).

**Expected result (estimate):**
- **0.025:** the five within a few tenths of a second of each other, each answering what arrives.
- **0.050:** `unified` keeps up, with a mean TTFT of about a second (0.1 to 2.7 s over other seeds).
  `continuum_lmcache` saturates (its model: 12.9 s mean, 296 s p99). Each other baseline either keeps up or has
  saturated, which is the finding.
- **0.075 and 0.125:** `unified` level at 2.7 to 2.9 requests a second with a mean TTFT of 6 to 8 s; each baseline
  at 0.9 to 1.6 requests a second and 14 to 30 s. So `unified` answers 1.8 to 3.2 times as many requests, and
  fewer of its sessions wait for a slot.

**If it differs:**
- `unified`'s throughput falls during its plateau at 0.075 or 0.125: the hold at cap 48 does not survive
  sustained load, and the claim as the author states it fails at this cap (§4.15.2 names the options).
- The five lines coincide up to 0.050 and part only above: the systems saturate at nearly the same rate, and the
  sweep's one message is what happens past saturation.
- A baseline at 0.075 answers well above its cap-48 rate: its collapse in the pilot came from the burst of
  arrivals (144 sessions in 213 s), not from the load. Check its sessions in service before claiming either.

**Expected lessons:** whether the strength the author names exists as stated, a level throughput past saturation
with 48 sessions in service; whether the design also saturates later than the baselines or only degrades less; and
so whether this sweep, the cap sweep or both should carry the headline.

#### 4.15.1 Write the four points

**Status:** `r125` and `r025` written 2026-12-04 for the pilot with two methods each (`--systems ... --order fixed`;
`evaluations/rate/README.md`); `r050` and `r075` not written
**Goal:** one point folder per rate: the five methods' validated and frozen lines, cap 48, seed 0, a 1 h wall cap,
and exactly the sessions that arrive before it.
**Runs on:** host shell as `wanhr`, in `/home/wanhr/sglang/agent_cache`; CPU only
**Touches:** new folders `evaluations/rate/r025`, `r050`, `r075` and `r125`, each holding
`14B_FreeInference/points/n48_s0/settings.env` and `queue.txt` and five empty method folders. Nothing existing
changes.
**Takes:** seconds; GPU idle

`make_cell.py` writes the column's rate, 0.65, into `settings.env` and has no option for another
(`evaluations/scripts/make_cell.py:155`). The launcher reads the rate from that file when it launches a method
(`baselines/common/run_baselines.sh:200, 207`), and a point may change until it launches. So the block sets `RATE`
right after it writes each point. A rate's folder is named by its thousandths: `r050` is 0.050 sessions a second.

```bash
# host: write the four points (cap 48, seed 0, 1 h wall cap, K sessions), then set each point's arrival rate
cd /home/wanhr/sglang/agent_cache && for p in 025:99 050:186 075:276 125:461; do
  tag=${p%%:*}; k=${p##*:}; pt=evaluations/rate/r$tag/14B_FreeInference/points/n48_s0
  python3 -B evaluations/scripts/make_cell.py --model qwen3_14b --column swe-bench --cap 48 --seed 0 \
      --study rate/r$tag --sessions "$k" --wall-s 3600 \
    && sed -i "s/^RATE=.*/RATE=0.$tag/" "$pt/settings.env"
done
```
-> prints one line a point, `<point>: 5 methods (...), K = <K>, wall cap 3600 s; runs in ...`. A
`STOP: ... queue.txt exists` line means that point was written before and is left as it is.

```bash
# host: check the four points before any launch
cd /home/wanhr/sglang/agent_cache && for d in evaluations/rate/r*/14B_FreeInference/points/n48_s0; do
  echo "$d: $(grep -E '^(RATE|CAP|DURATION|SEED)=' "$d/settings.env" | tr '\n' ' ')trees $(grep -o -- '--trees,[0-9]*' "$d/queue.txt" | sort -u | tr '\n' ' ')methods $(grep -vc '^#' "$d/queue.txt")"
done
```
-> prints four lines, e.g.
`evaluations/rate/r050/14B_FreeInference/points/n48_s0: RATE=0.050 CAP=48 DURATION=3600 SEED=0 trees --trees,186 methods 5`.
Pass: each `RATE` equals its folder's tag, `CAP=48`, `DURATION=3600`, `SEED=0`, one `--trees` value a point (99,
186, 276, 461) and 5 methods.

**Expected result:** the four lines above (measured 2026-12-04: both blocks were run on a copy of the generator).
**If it differs:** `RATE=0.65`: `make_cell.py` stopped before the `sed` (its `STOP` line says why), or the `sed`
did not match. Fix it before launching: a run at 0.65 repeats the pilot's cap-48 point. Another K: K is the count
of the client's seeded arrival times before 3,600 s, and `rate_sweep_estimate.py` prints it per rate.
**Expected lessons:** the nominal rate is a label; the analysis counts the arrivals in the window (§4.15.4).

#### 4.15.2 Stage 1: rates 0.050 and 0.075

**Status:** not started; the author launches it
**Goal:** settle the two open questions before the other 10 runs: does `unified` keep its ceiling while all 48
slots stay in use for half an hour, and are the baselines already saturated at `unified`'s capacity?
**Runs on:** host shell as `wanhr` (the launcher boots SGLang in the container `sglang_hicache` and the baselines
on the host)
**Touches:** the two point folders (launcher.log, manifest.txt, inputs.sha256, driver logs); ten run folders,
`evaluations/rate/r050/14B_FreeInference/<method>/n48_s0/` and the same under `r075`; `evaluations/rate/runner.log`;
`evaluations/rate/README.md` (new: the sweep's settings, GPU unit and status, as the pilot cell's); `/mnt/ssd`
(wiped before each method)
**Takes:** 10 runs, about 10.7 h (estimate: 1 h 4 min a run); GPU busy

```bash
# host: before launching: no other runner, an idle GPU, and the GPU unit (a point's five runs share one, §3.5)
echo "runner: $(pgrep -af '[r]un_baselines.sh' || echo none)"
echo "gpu memory used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
echo "gpu uuid: $(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
```
-> pass: `runner: none`, memory used under 2,000 MiB, one `GPU-...` id. Write the id into
`evaluations/rate/README.md`; stage 2 compares against it.

```bash
# host: launch stage 1: rate 0.050, then 0.075, five methods each (about 10.7 h; GPU busy)
R=/home/wanhr/sglang/agent_cache/evaluations/rate
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r050/14B_FreeInference/points/n48_s0 $R/r075/14B_FreeInference/points/n48_s0 >> $R/runner.log 2>&1 < /dev/null &
```
-> prints nothing. Within a minute `evaluations/rate/r050/14B_FreeInference/points/n48_s0/launcher.log` holds a
`unified LAUNCH` line; a `STOP` line in `evaluations/rate/runner.log` names what the launcher's checks refused.

```bash
# host: progress: the rates launched, each method's LAUNCH and DONE (or STOP), and the running client's last minute
R=/home/wanhr/sglang/agent_cache/evaluations/rate
echo "rates launched: $(grep -ho 'RATE=[0-9.]*' $R/r*/14B_FreeInference/points/n48_s0/launcher.log | sort | uniq -c | tr '\n' ' ')"
cut -c1-72 $R/r*/14B_FreeInference/points/n48_s0/launcher.log
echo "last minute: $(grep -h '^\[' "$(ls -t $R/r*/14B_FreeInference/points/n48_s0/driver_*.log | head -1)" | tail -1)"
```
-> pass: the rates launched are 0.050 and 0.075 only, never 0.65. A method's `DONE` line ends `errors 0`. The
last minute reads `[1800 s] live 30, in flight 21, requests ...` (empty while a server boots): `live` is the
sessions in service.

```bash
# host: stop a stage; then delete the interrupted method's run folder before a relaunch (evaluations/README.md §2.5)
pkill -f "[r]un_baselines.sh"; docker exec sglang_hicache pkill -f "[r]eplay_"
bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
```
-> the stop scripts print `stopped: ...; port 30000 free`, or that nothing was running.

The methods run in each point's shuffled order, which §4.15.1's first block prints (it is seeded by the point's
path): at 0.050 `unified`,
`tokencake`, `vllm_lmcache`, `sglang_hicache`, `continuum_lmcache`; at 0.075 `continuum_lmcache`, `unified`,
`sglang_hicache`, `tokencake`, `vllm_lmcache`. So the first hour is `unified` at 0.050.

**Expected result:** ten `DONE` lines with `errors 0`, then `ALL DONE` (about 10.7 h). In `unified`'s run at
0.050 the client's `live` is between about 23 and 40 from minute 15 on, and never 48. At 0.075 it reaches 48
near minute 19 and stays (estimate, the model; minute 20 to 51 over other seeds). Then the author reviews these
four, with §4.15.4's commands:

| What | Pass |
|---|---|
| `unified` at 0.075 keeps its ceiling | With all slots in use: at least 2.6 requests a second (within 10% of the pilot's 2.85); minutes 40 to 50 no more than 10% under minutes 30 to 40; under 5% of its SSD read dispatches refused host room |
| `unified` at 0.050 keeps up | Over the window: at least 2.5 requests a second (the model: 2.77, what arrives); mean TTFT under 3 s (the model: 1.35 s; 0.10 to 2.71 s over other seeds); its 48 slots not all in use for more than a few minutes |
| The baselines at 0.075 repeat cap 48 | With all slots in use, each near its own cap-48 rate: 0.89, 1.48, 1.61 and 1.09 requests a second for `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache` and `tokencake` |
| The baselines at 0.050 | No pass or fail: record which keep up and which are saturated (their slots fill and stay full). The model has `continuum_lmcache`'s slots full from about minute 28 |

**If it differs:**
- `unified` at 0.075 slows through its plateau, with reads refused host room: the hold at cap 48 does not
  survive sustained load. Stop before stage 2. The options are a lower cap (40 or 32, each needing its own pilot
  point), or the refused-read fix first (`OPEN_ITEMS.md` §1, Fix A).
- `unified` at 0.050 is saturated, its slots full to the end: its capacity is under the 0.051 sessions a second
  that arrive, and its saturation lies between 0.025 and 0.050, as a baseline's may. A rate of 0.040 (0.046
  arrivals a second in seed 0) would bracket it.
- Every baseline keeps up at 0.050: the five saturate at about the same rate, and the sweep's message is what
  happens past saturation, at 0.075 and 0.125.
- A baseline is saturated at 0.050 while `unified` keeps up: the design saturates later. To say by how much, add
  0.040 or a second seed.
- A `STOP` line: the driver log it names says why. After an interruption delete that method's run folder, note
  it in `evaluations/rate/README.md`, and launch the same command again (`evaluations/README.md` §2.5).

**Expected lessons:** whether the paper may say "keeps its throughput past saturation" at this cap, and whether
the design also saturates later than the baselines. Both decide whether the sweep can carry the headline.

#### 4.15.3 Stage 2: rates 0.125 and 0.025

**Status:** the pilot's four runs (`unified` and `continuum_lmcache` at both rates) launched 2026-12-04 at the
author's request, ahead of stage 1; the other three methods at these rates are to be appended to the two points'
`queue.txt` (`evaluations/rate/README.md`), so the method orders below no longer hold for these points
**Goal:** complete the curve: one rate at 2.4 times `unified`'s capacity (0.125) and one at half of it (0.025).
**Runs on:** host shell as `wanhr`, as §4.15.2
**Touches:** the two point folders; ten run folders under `evaluations/rate/r125` and `r025`;
`evaluations/rate/runner.log`; `evaluations/rate/README.md`; `/mnt/ssd` (wiped before each method)
**Takes:** 10 runs, about 10.7 h (estimate); GPU busy

Run §4.15.2's first block again before launching; its GPU id must equal stage 1's. To skip the stop between the
stages, append this block's two folders to stage 1's launch command instead.

```bash
# host: launch stage 2: rate 0.125, then 0.025, five methods each (about 10.7 h; GPU busy)
R=/home/wanhr/sglang/agent_cache/evaluations/rate
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r125/14B_FreeInference/points/n48_s0 $R/r025/14B_FreeInference/points/n48_s0 >> $R/runner.log 2>&1 < /dev/null &
```
-> prints nothing; watch and stop it with §4.15.2's progress and stop blocks. The rates launched then also show
0.125 and 0.025.

The methods run at 0.125 as `vllm_lmcache`, `continuum_lmcache`, `tokencake`, `sglang_hicache`, `unified`, and at
0.025 as `continuum_lmcache`, `vllm_lmcache`, `sglang_hicache`, `tokencake`, `unified`.

**Expected result:** ten `DONE` lines with `errors 0`, then `ALL DONE`. `unified`'s `live` is about 10 at 0.025;
at 0.125 it reaches 48 near minute 9 and stays (estimate, the model).
**If it differs:**
- Another GPU id than stage 1's: the two stages ran on different units, up to 16% apart in cold prefill (§3.5).
  Comparisons within a rate hold; the curve across rates then mixes units, so say so or rerun stage 1's two
  points.

**Expected lessons:** where each system's line bends, and whether the plateau is the same at 1.5 and 2.4 times
capacity as at the pilot's 13.

#### 4.15.4 Summaries, the sweep's table and its figure

**Status:** the per-point tools exist and need no change; the sweep's table and figure script is not written
**Goal:** per run, what it served in the window; per rate, the paired comparison; across rates, throughput and
TTFT against the arrival rate, with the wait for a slot beside them.
**Runs on:** host, CPU only (keep `nice` and `ionice` while a GPU run is going); figures in the container
`sglang_hicache` as the host user
**Touches:** each point's `cell_summary.csv` and `session_summary.csv`; each rate folder's `figures/` and
`trace_fidelity_s0.csv`; new: `evaluations/scripts/plot_rate_sweep.py` and
`evaluations/rate/figures/<cell>/<cell>_rate_sweep_s0.png`, `.pdf` and `.csv`
**Takes:** about a minute a point; half a day to write the script (estimate)

```bash
# host: one rate's tables: sessions and requests per method, then every session timed from its arrival
cd /home/wanhr/sglang/agent_cache
nice -n 19 ionice -c3 python3 -B evaluations/scripts/cell_summary.py evaluations/rate/r050/14B_FreeInference/points/n48_s0 --csv
nice -n 19 ionice -c3 python3 -B evaluations/scripts/session_summary.py evaluations/rate/r050/14B_FreeInference/points/n48_s0 --csv
```
-> `cell_summary.py` prints one row a method and a `WALL CAP: [...]` line. Pass: 0 errors, and no `NOT CLEAN` or
`CHECK` line. The `WALL CAP` line is expected, since every run of the sweep ends at its wall cap, and the steady
third column has no meaning here. `session_summary.py` prints, per method, the median time from a session's
arrival to its first reply, which includes its wait for a slot.

```bash
# host: every finished run's window (requests sent from 900 to 3,000 s): requests answered a second, TTFT, sessions in service
cd /home/wanhr/sglang/agent_cache && for d in evaluations/rate/r*/14B_FreeInference/points/n48_s0; do
  while read -r label run prog; do
    echo "== $(grep '^RATE=' "$d/settings.env") $label"
    nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py --client "results/$run/$prog/client.jsonl" --window 900-3000
  done < "$d/manifest.txt"
done
```
-> per run a header, e.g. `== RATE=0.050 unified`, and one row: `X /s` is the requests answered a second, `TTFT`
its mean, `live` the sessions in service, `uncach` the tokens prefilled a request. Pass for `unified`: near its row
of the estimates table (2.77 requests a second and 1.35 s at 0.050; 2.89 and 6.58 s at 0.075), within the seed
spread listed there.

```bash
# host: the plateau of each run whose slots all filled (closed_loop.py's window, as the cap sweep's cap-48 row)
cd /home/wanhr/sglang/agent_cache && for c in evaluations/rate/r*/14B_FreeInference; do
  echo "== $c"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py $c --seed 0 --settle 240
done
```
-> one row for each run that had all 48 slots in use for over 4 minutes; `... the slots never all filled ...; left
out` for the others; `STOP: no point ... has every method done` for a rate still running. Pass at an overloaded
rate: `unified` near the pilot's cap-48 row (2.85 requests a second, 7.49 s).

```bash
# host: unified at 0.075, minutes 30 to 40 against 40 to 50, then its SSD read dispatches refused host room
cd /home/wanhr/sglang/agent_cache && U=evaluations/rate/r075/14B_FreeInference/unified/n48_s0
nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py --client "$(ls $U/programs_*/client.jsonl)" \
  --window 1800-2400 --window 2400-3000
echo "read dispatches: $(grep -c 'srs_dispatch' $U/server.log); refused host room: $(grep 'srs_dispatch' $U/server.log | grep -c 'launched=0')"
```
-> two rows and one line. Pass (§4.15.2's first row): `live` 48 in both rows, the second `X /s` at least 0.9 of
the first, and under 5% of the dispatches refused. If `live` is under 48 in the first row, the slots filled after
minute 30: take the windows from the previous block's row instead.

```bash
# host: every run of the sweep checked against its trace (writes <rate folder>/trace_fidelity_s0.csv)
cd /home/wanhr/sglang/agent_cache && for c in evaluations/rate/r*/14B_FreeInference; do
  echo "== $c"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py $c --csv
done
```
-> one row a run. Pass: `PASS` on every row (only the wall cap ended sessions short).

```bash
# host: one rate's TTFT over the run, one line per method, drawn in the container as the host user
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
  /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_ttft_over_time.py evaluations/rate/r050/14B_FreeInference/points/n48_s0
```
-> prints `wrote .../evaluations/rate/r050/14B_FreeInference/figures/n48_s0_ttft_over_time.png, .pdf and .csv`.

```bash
# host: this section's estimates again (about 30 s; it reads the pilot cell's runs and writes nothing)
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B evaluations/scripts/rate_sweep_estimate.py \
  evaluations/headline/14B_FreeInference
```
-> prints, for `unified` and for `continuum_lmcache`, the check, sweep and spread tables, then the two side by
side. Pass: they equal `evaluations/profiles/rate_sweep_estimate_14B_FreeInference.txt`.

The sweep's own table and figure need one new script, `evaluations/scripts/plot_rate_sweep.py`, in the house style
of `plot_ttft_vs_cap.py`:
- **Input:** every `evaluations/rate/r*/14B_FreeInference/points/n48_s<seed>` whose five methods are in its
  manifest.
- **Per rate:** the sessions that arrived in the window over its length, from the client's seeded arrival times
  (`session_summary.py`'s `arrivals`). This is the x axis. Also the requests those sessions bring a second, the
  offered line.
- **Per run, over requests sent in the window:** requests answered a second, output tokens a second, mean, median
  and p99 TTFT (`closed_loop.py`'s accounting); the mean sessions in service and the first minute with all 48 in
  use (the once-a-minute client records).
- **Per run, the wait for a slot:** for each session that arrived in the window, its start minus its arrival, with
  the wall cap for a session that never started (a lower bound); the median, and how many never started.
- **Output:** `rate_sweep_s<seed>.csv` with every value drawn, and one figure of three panels over the arrival
  rate: requests answered a second with the offered line, mean TTFT on a log axis, and sessions waiting for a slot
  at the window's end. One line per method. The pilot's cap-48 windows are drawn as detached reference markers.
- **A second figure in Strata's form:** mean TTFT against output tokens a second, one marker per rate, joined in
  rate order.

**Expected result:** per rate, the tables above; across rates, the picture of this section's expected result.
**If it differs:** a method's window row disagrees with its `cell_summary.py` row: they cover different requests
(the window against the whole run), as in `KNEE.md` §2. `trace_fidelity.py` fails a run: read its first failure
before using that run.
**Expected lessons:** TTFT and the wait for a slot can rank the methods differently at an overloaded rate, as the
two views did at cap 128 (the pilot cell's README); the figure shows both.

**If the author adopts the sweep for the headline.**
- F1's x axis becomes the arrival rate over each panel's capacity, with one cap per model and benchmark. That cap
  is chosen as here, the largest at which the design keeps its ceiling, so each cell first needs two or three
  cap points.
- One seed of a cell costs about 21 GPU-hours on one H200 with four rates (estimate), against the 43.6 the pilot
  cell's four caps took (measured). D1, D6 and D9 are then restated and §3.8's budget redone.
- The human-paced column needs longer runs: a Copilot session averages 27 min (`evaluations/README.md` §2.5), so
  a 1 h run holds too few session lifetimes. Size it with `rate_sweep_estimate.py` once a Copilot cell has runs.
- Caps 96 and 128 of the pilot cell stay in the paper as the stated limit of the claim.

**The first proposal, declined by the author on 2026-12-02 (kept as the record).** One figure in the related
papers' own axis: Qwen3-30B-A3B on GitHub Copilot 2026, five systems, seed 0, at four arrival rates around the
cell's knee that offer about 20 to 160 sessions at the column's capped mean span, with a cap of 256 that must not
bind; 20 runs of 1 h, about 22 GPU-hours (derived). Expected: the same order of systems as the cap sweep, and a
knee in rate where the cap sweep had one in N; if the order changed, the users in session per minute would explain
it (§4.3). It was declined because at the plan's rates the cap is reached soon (D8). The plan above differs in its
cap, which binds on purpose.

### 4.16 The columns chosen 2026-12-08: GAIA and Terminal-Bench 2.0 at swept arrival rates

**Status:** planned 2026-12-08 at the author's request, after the author replaced columns 2 and 3 that day (D4,
§3.2). Both traces built and checked on the box 2026-12-08 (§4.16.1). Rates decided by the author on 2026-12-09 from a
calculation on the box (§4.16.3); caps first 32, 48, 40 and 64 by the knee rule, then, after `14B_GAIA` ran at 0.125
with caps 32 and 48, the author chose the SWE-bench sweeps' caps for all four cells, 48 on the 14B and 64 on the 30B,
"for the consistency" (about 06:20 UTC). Running: `unified` and `continuum_lmcache` at 0.125 in each cell, then the
rest of each cell in the order `14B_GAIA`, `30B_GAIA`, `14B_TerminalBench`, `30B_TerminalBench` (§4.16.5).
**Goal:** §4.15's sweep, as it ran on FreeInference SWE-bench for the 14B and the 30B (25 runs each,
`evaluations/rate/README.md`), on the two new columns: per cell, each system's throughput and TTFT over the arrival
rate at one cap.
**Runs on:** one H200 a run (the launcher of §5.1); the traces and the summaries on the host, CPU only
**Touches:** new only: `data/raw/openhands_index_gaia/`, `data/raw/terminal_bench_2/`, two traces under `data/eval/`,
`results/eval_knee_<cell>/` (test runs), `evaluations/rate/r<rate>/<cell>/`, `evaluations/rate/runner_<cell>.log`,
`evaluations/rate/figures/<cell>/`; `/mnt/ssd` (wiped before each method)
**Takes:** per cell 25 sweep runs of about 65 min, about 27 GPU-hours; the four cells about 110 (estimate: the 30B's
sweep runs took 64.5 min, measured). The knee pilots of the first plan (16 runs) were replaced by the calculation and
two 40-min test runs.

**The cells.** Two models by two columns. `<cell>` is a cell's folder name below; every block is written for
`14B_GAIA`, and its first line changes for another cell as this table says. Knee and cap: §4.16.3.

| `<cell>` | `M` (`--model`) | `COL` (`--column`) | Knee (sessions) | `CAP` (the author, 2026-12-09) | Cap over knee | Tokens in service at the cap, share of GPU pool + host tier |
|---|---|---|---|---|---|---|
| `14B_GAIA` | `qwen3_14b` | `gaia` | 15 to 17 (derived from two test runs, neither below the knee) | 48 (the knee rule gave 32) | about 3 | 1.98M, 126% |
| `14B_TerminalBench` | `qwen3_14b` | `terminal-bench` | 28 to 29 (calculated) | 48 | about 1.7 | 1.26M, 80% |
| `30B_GAIA` | `qwen3_30b_a3b` | `gaia` | 20 to 23 (calculated) | 64 (the knee rule gave 40) | 2.8 to 3.2 | 2.64M, 115% |
| `30B_TerminalBench` | `qwen3_30b_a3b` | `terminal-bench` | 38 to 39 (calculated) | 64 | about 1.65 | 1.68M, 73% |

The SWE-bench sweeps, for comparison: cap 48 at 1.85 times the 14B's knee of 26, cap 64 at 1.77 times the 30B's
36.1. Tokens in service here are the cap times what a session holds over the whole trace at a nominal replay pace (30
ms an output token, 0.5 s TTFT): 30.9K on SWE-bench, 41.2K on GAIA, 26.2K on Terminal-Bench (derived,
`evaluations/planning/gaia_tb_knee/mine/trace_inputs.json`); on it the SWE-bench caps hold 1.48M (94% of the
14B's 1.57M of GPU pool plus host tier) and 1.97M (86% of the 30B's 2.30M). Simulated in the sweeps' own window at
0.125 (`evaluations/planning/gaia_tb_knee/simulation/`), the SWE-bench sweeps held less, 1.31M (84%) and 1.70M
(74%): a session there holds about its mean prompt. On that measure the Terminal-Bench caps hold about as much as the
SWE-bench sweeps did (pages shared between sessions counted once: 14B 1.24M against 1.29M, 30B 1.70M against 1.67M),
and the GAIA caps of the knee rule (32 and 40) 77 to 84% of it, so stage 1's refused reads decide the Terminal-Bench
caps. Terminal-Bench's knee rule gives the SWE-bench sweeps' caps; GAIA's longer contexts move its knees lower, and
the author kept the SWE-bench caps there too, so the GAIA cells run about 3 times past their knees, as the 14B's
SWE-bench cap-96 point did.

**Why one cap per model (the author, 2026-12-09).** `14B_GAIA` at 0.125 with both caps, measured, `unified` against
`continuum_lmcache` (`evaluations/rate/README.md`; cap 32's pair in `results/eval_cap32_14B_GAIA/`):

| 14B GAIA, rate 0.125 | `unified` cap 32 | `continuum_lmcache` cap 32 | `unified` cap 48 | `continuum_lmcache` cap 48 |
|---|---|---|---|---|
| Requests a second | 0.938 | 0.850 | 0.932 | 0.840 |
| Mean / median TTFT | 16.1 / 13.7 s | 11.9 / 0.44 s | 32.8 / 16.0 s | 30.1 / 0.45 s |
| p95 / p99 TTFT | 35 / 46 s | 51 / 256 s | 81 / 91 s | 202 / 559 s |
| A session's first request, mean TTFT | 14 s | 68 s | 29 s | 257 s |
| SSD read dispatches refused host room | 0.1% | - | 12.6% | - |

Cap 48 gives neither method more throughput, doubles every wait, lets Continuum's first requests starve four times as
long, and refuses 12.6% of `unified`'s SSD reads (past §4.16.5's 5%). The author chose it for one cap per model
across the three columns; the refused reads at cap 48 are a limit to state with the result.

**The first estimates (2026-12-08, on the laptop; superseded by §4.16.3).** They scaled the SWE-bench cells' measured
ceilings by output length alone, which takes decode as the bound and ignores the columns' larger prefills and
contexts: knees 21, 30, 27 and 40 sessions and caps about 39, 55, 47 and 71, in the table's order. On the box, GAIA's
contexts fill the GPU pool with about 15 running requests instead of SWE-bench's 20 on the 14B, and its requests
prefill 3.3 times SWE-bench's tokens: its ceilings came out 26 to 34% under the estimates (the measured 1.017 at
cap 32 is 27% under 1.39) and its knees about a quarter lower (14 to 34%). Terminal-Bench's came out within about
10%.

**What each column adds to SWE-bench** (§3.2, measured on the traces).
- **GAIA: more context a session.** At equal caps it loads memory 1.33 times as much as SWE-bench on the
  whole-trace measure above (41.2K against 30.9K tokens a session): 48 sessions hold about 1.98M tokens, against
  1.48M on SWE-bench and the 14B's 1.57M of GPU pool plus host tier.
- **Terminal-Bench: long tool waits.** They average 10.4 s, against a p90 of 4.2 s on SWE-bench, and fill about 35
  to 40% of a cycle at the replay's pace (66% at the trace's own pace, §3.2). Its 48 sessions hold about 1.26M
  tokens on the whole-trace measure, less than SWE-bench's 1.48M; in the sweeps' own window about as much.

**The design.** §4.15's, with each cell's own cap.
- **Rates.** 0.025, 0.050, 0.075, 0.100 and 0.125 sessions a second, nominal: the five of the SWE-bench sweeps, so
  the columns share an axis. They offer K = 99, 186, 276, 372 and 461 sessions before the wall cap (derived: the
  client's seeded arrival times, which do not depend on the trace). Decided 2026-12-09: no cell needs 0.175 or 0.250,
  since every cell's capacity, 0.038 to 0.076 sessions a second, is under 0.083 and 0.125 is 1.6 to 3.3 times it
  (§4.16.3); least on `30B_GAIA`, whose simulated slots first fill at 0.100, so there 0.125 is 1.25 times its first
  saturating rate. If a cell's stage 1 puts its capacity above 0.083, add 0.175 and 0.250 (K = 644 and 900, derived)
  to its stage 2. Optional for the two 14B cells: 0.0375 (K = 141), decided after their stage 1 (below).
- **Cap.** One per cell, the table's (§4.16.3).
- **A run, the window, the pairing:** §4.15's. Arrival mode with a 1 h wall cap, requests sent from 900 to 3,000 s,
  the five methods of a point on the same sessions at the same times.
- **The GPU unit.** The SWE-bench sweeps all ran on `GPU-dfe98332-eaaa-89ef-7c02-f98ece56f758`. The box was
  preempted twice on 2026-12-08 and came back with another H200 each time; `14B_GAIA` runs on
  `GPU-2eb1bb10-d60c-8de3-8829-efc16d740cba`. The chain writes the unit into the cell's runner log when it starts
  the pair (`14B_GAIA`'s, as run, also when it starts the rest); `run_baselines.sh` writes none, so a relaunch by hand
  first appends `relaunch <time>, GPU <uuid>` to `evaluations/rate/runner_<cell>.log` (§4.16.5). A preemption can move
  a cell's later runs to another unit (§4.15.3 says how to report that).
- **Stages, per cell (the author, 2026-12-09).** Stage 1: `unified` and `continuum_lmcache` at 0.125 (`unified`
  first) and at 0.025 (`continuum_lmcache` first), as the SWE-bench pilot ran. As run: the four cells' 0.125 pairs
  first (04:07 to about 12:45 UTC), then per cell its 0.025 pair, the other three methods at both rates (appended by
  `append_methods.py`) and stage 2 (0.050, 0.075 and 0.100, five methods each), in one chain without a stop
  (§4.16.5, §4.16.6).
- **Order of the cells (the author, 2026-12-09).** `14B_GAIA`, `30B_GAIA`, `14B_TerminalBench`, `30B_TerminalBench`
  for the rest; the first plan was the 14B first, as the
  SWE-bench sweeps ran. The author may set another.
- **Seeds.** Seed 0 only, as §4.15. Seed 0's first sessions are heavier than each trace's average (Terminal-Bench:
  prompts 11 to 23% longer and think 7 to 30% shorter in the first 72 to 288; GAIA: 2 to 9% longer prompts), which
  puts Terminal-Bench's simulated seed-0 knees at or near the lowest of seeds 0 to 7 (14B 27.6 against a median of
  33.4; 30B 38.2 against 40.1), but not GAIA's (14B 13.8, the median; 30B 23.2 against 21.9) (derived:
  `evaluations/planning/gaia_tb_knee/mine/trace_inputs.json`, `simulation/result.json` there).

**Expected result (simulated, `unified` alone, at the caps):** requests answered a second and mean TTFT over the window.

| `<cell>` (cap) | 0.025 | 0.050 | 0.075 | 0.100 | 0.125 |
|---|---|---|---|---|---|
| `14B_GAIA` (48) | 0.54, 0.25 s | 0.98, 4.7 s | 1.07, 25.7 s | 0.98, 30.3 s | 0.96, 31.7 s |
| `14B_TerminalBench` (48) | 0.71, 0.16 s | 1.11, 9.8 s | 1.05, 15.9 s | 1.01, 18.4 s | 0.99, 18.9 s |
| `30B_GAIA` (64) | 0.52, 0.17 s | 1.07, 0.30 s | 1.46, 4.7 s | 1.66, 19.1 s | 1.63, 25.3 s |
| `30B_TerminalBench` (64) | 0.72, 0.10 s | 1.44, 0.21 s | 1.67, 9.7 s | 1.58, 16.4 s | 1.48, 18.6 s |

So on the 30B cells 0.025 and 0.050 sit below `unified`'s capacity, 0.075 at its bend and 0.100 and 0.125 past it,
as on the 30B's SWE-bench sweep. On the 14B cells `unified` is at or past capacity already at 0.050: the stretch where
it keeps up and the baselines do not, SWE-bench's 0.050 on the 14B, lies between 0.025 and 0.050 here. Hence the
optional 0.0375: add it if, at stage 1, the five tie at 0.025 and the four baselines have saturated well before
0.125. The simulation has no host memory or SSD, so it cannot show refused reads; the baselines were not simulated.

**If it differs:**
- `unified`'s throughput falls during its plateau at 0.125, with SSD read dispatches refused host room: the cap
  loads host memory beyond what the design holds. On SWE-bench the 14B kept its ceiling with about 1.48M tokens in
  service (cap 48) and lost it with about 2.96M (cap 96), on the whole-trace measure. Take the next lower multiple of 8
  as the cell's cap (or measure it first with §4.16.3's knee pilot), write the cell's five points at it (§4.16.4), and
  launch its chain again (§4.16.5).
- The five tie at every rate of a cell: its rates are below every system's capacity. Check the sessions in service
  (`live`) at 0.125, then add the two higher rates.
- A baseline leads `unified` at an overloaded rate: report it as measured, after checking that both had all slots
  in use.

**Expected lessons:** whether the SWE-bench result holds with larger contexts and web tools (GAIA) and with long
tool waits (Terminal-Bench), and at which cap for each.

**Limits to state with the result.**
- **Recorded sessions of other models.** Each column replays sessions that other models produced, with forced
  output lengths, as SWE-bench does: GAIA's from four models' OpenHands runs, Terminal-Bench's from three models'
  Terminus-2 runs.
- **GAIA's prompts are about 5,000 tokens short** of the recorded ones on every first call, less on later ones (§3.2).
- **OpenHands's archives state no licence** (§3.2).
- **§4.15's limits hold here too:** the cap bounds the claim, one seed, and TTFT leaves out the wait for a slot.
- **GAIA's caps sit about 3 times past its knees** (one cap per model, the author's choice), where `unified` on the
  14B refused 12.6% of its SSD reads at 0.125 and its TTFT split into requests under 10 s and over a minute.
- **The knees rest on one tested cell.** `14B_GAIA` has two test runs, neither below the knee; the other three were
  calculated. The simulator predicted both runs' throughput within 3% (0.922 against 0.938, recorded during that run;
  0.990 against 1.017); the closed form matched cap 16 within 1% and read cap 32 5 to 6% low (0.958 against 1.017,
  recorded before it ran) (§4.16.3). Each cell's stage 1 at 0.125 checks its cap.

#### 4.16.1 Build the two traces

**Status:** built and checked on the laptop 2026-12-08 (there in `data/converted/`), then on the box the same day
(GAIA 22:20 UTC, Terminal-Bench 23:33 UTC): the check block's two lines (`openhands_gaia: kept 1237 | ...` and
`terminal_bench: kept 1310 | ...`) came out exactly as below. The plan's
Terminal-Bench download failed on the box (HTTP 429, below); the folder-by-folder block replaced it
**Goal:** the two pinned traces under `data/eval/`, equal to the laptop's.
**Runs on:** host shell as `wanhr`, in `/home/wanhr/sglang/agent_cache`; CPU only
**Touches:** new `data/raw/openhands_index_gaia/` (four archives, 956 MB) and `data/raw/terminal_bench_2/` (2,667
files, 188 MB); new `data/eval/openhands_gaia.programs.jsonl.gz`, `data/eval/terminal_bench.programs.jsonl.gz`,
their `.stats.json` and two logs; `/home/wanhr/agent_cache_dev/venv_lmc` (the converters' venv: made when missing,
then set to `evaluations/env/converters.lock`). Nothing else existing changes: the converters refuse to overwrite a
trace.
**Takes:** minutes to download; 4.4 min and 2.6 min to convert (measured on the laptop, one core each); GPU idle

`scripts/convert_openhands_index.py` and `scripts/convert_terminal_bench.py` rebuild each call's messages from the
recorded runs, and `scripts/chat_calls.py` turns them into a blocks trace as `convert_lmcache_programs.py` does:
Qwen3-30B-A3B-Instruct-2507's chat template, 16-token blocks with chained ids, one scope a trace. Their docstrings
state the rules. `--dur-model` passes the LMCache column's fitted durations (`evaluations/columns/lmcache.md` §2), so
no other trace is read.

```bash
# host: the converters' venv, made when missing, then set to exactly evaluations/env/converters.lock (network, or
# uv's cache; seconds to a minute)
V=/home/wanhr/agent_cache_dev/venv_lmc
[ -x $V/bin/python ] || uv venv --python 3.12 $V
uv pip sync -p $V/bin/python /home/wanhr/sglang/agent_cache/evaluations/env/converters.lock
```
-> uv lists what it installed or removed (`Audited 20 packages` when the venv already matches) and warns that
`transformers==4.57.0` is yanked; it works. Pass: no `error:` line. The lock holds the 20 packages of the venv that
built both traces on 2026-12-08 (uv 0.12.17, CPython 3.12.14; a scratch venv from it installed the same set offline,
checked 2026-12-14). A transformers 5.19.0 venv built the same Terminal-Bench trace (`trees_sha256`
`1d76089056afa514`, checked 2026-12-08); GAIA was not built with it.

```bash
# host: the converters' tests in that venv
cd /home/wanhr/sglang/agent_cache/scripts && PY=/home/wanhr/agent_cache_dev/venv_lmc/bin/python
echo "transformers: $($PY -c 'import transformers; print(transformers.__version__)')"
$PY -B -m unittest test_convert_openhands_index test_convert_terminal_bench 2>&1 | tail -3
```
-> after transformers' note that it found no PyTorch, `transformers: 4.57.0`, then `Ran <n> tests in ...` (30 on
2026-12-08) and `OK`. Pass: `transformers: 4.57.0` and `OK`.

```bash
# host: GAIA: the run archives of four models into a new folder (956 MB), then their checksums
cd /home/wanhr/sglang/agent_cache && R=data/raw/openhands_index_gaia && mkdir -p $R
U=https://results.eval.all-hands.dev/gaia
curl -sSL -o $R/MiniMax-M2.5.tar.gz $U/litellm_proxy-jade-spark-2862/21896759788/results.tar.gz
curl -sSL -o $R/Kimi-K2.5.tar.gz    $U/litellm_proxy-moonshot-kimi-k2-5/21497407856/results.tar.gz
curl -sSL -o $R/Kimi-K2.6.tar.gz    $U/litellm_proxy-moonshot-kimi-k2-6/25710749383/results.tar.gz
curl -sSL -o $R/GLM-5.1.tar.gz      $U/litellm_proxy-openrouter-z-ai-glm-5-1/24376299760/results.tar.gz
sha256sum -c - <<'EOF'
85fd9216af1bc74beec6a269a3f1dd6c4b33cd0cc6821967b4667ba027212a38  data/raw/openhands_index_gaia/MiniMax-M2.5.tar.gz
a7adae3e1f4aba576fb46beca7f2ab77283a9a45c00e27c48ce3ca3a3b5a8c85  data/raw/openhands_index_gaia/Kimi-K2.5.tar.gz
b248ac85bb3460d2afe6f326b7cf69f7df76a6ebc23db6a6f169af6b44b66c5a  data/raw/openhands_index_gaia/Kimi-K2.6.tar.gz
20a73e561d75200639ab476d1d51e9d9140d613ee0b77270064a16a8bcb9c2a3  data/raw/openhands_index_gaia/GLM-5.1.tar.gz
EOF
```
-> four lines ending `: OK`. Pass: all four. The links are each model's GAIA `full_archive` in
`github.com/OpenHands/openhands-index-results` (`results/<model>/scores.json`); the commit of that repository read on
2026-12-08 was not recorded, so the checksums above are the pin. The archives state no licence (§3.2).

```bash
# host: convert GAIA (about 4.5 min; writes the trace, its stats and a log; stops if the trace exists)
cd /home/wanhr/sglang/agent_cache && R=data/raw/openhands_index_gaia && PY=/home/wanhr/agent_cache_dev/venv_lmc/bin/python
TOK=/home/wanhr/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
nice -n 15 $PY -I scripts/convert_openhands_index.py --benchmark gaia --tokenizer $TOK \
  --dur-model 0.742,0.00850,0.0000770 \
  --archive MiniMax-M2.5=$R/MiniMax-M2.5.tar.gz --archive Kimi-K2.5=$R/Kimi-K2.5.tar.gz \
  --archive Kimi-K2.6=$R/Kimi-K2.6.tar.gz --archive GLM-5.1=$R/GLM-5.1.tar.gz \
  --output data/eval/openhands_gaia.programs.jsonl.gz > data/eval/convert_openhands_gaia.log 2>&1
echo "gaia converter exit: $?"
```
-> `gaia converter exit: 0`. While it runs, `data/eval/openhands_gaia.programs.jsonl.part.gz` grows; Ctrl-C stops it
and leaves only that part file. The archives' order and labels are part of the trace: keep both.

```bash
# host: Terminal-Bench 2.0: each trial's step log and result of three Terminus-2 runs (2,667 files, 188 MB), at the
# dataset commit the evaluated trace was built from
cd /home/wanhr/sglang/agent_cache && PY=/home/wanhr/agent_cache_dev/venv_lmc/bin/python
$PY - <<'EOF'
from huggingface_hub import snapshot_download
runs = ("Terminus2__Minimax-m2.5", "Terminus2__Kimi-k2.5", "Terminus2__DeepSeek-V3.2")
files = ("agent/trajectory.json", "result.json")
snapshot_download("harborframework/terminal-bench-2-leaderboard", repo_type="dataset",
                  revision="572b2614be2c0cb2527e14f5b1e4026f1072e6c1", local_dir="data/raw/terminal_bench_2",
                  allow_patterns=[f"submissions/terminal-bench/2.0/{r}/*/*/{f}" for r in runs for f in files])
EOF
S=data/raw/terminal_bench_2/submissions/terminal-bench/2.0
echo "step logs: $(find $S -name trajectory.json | wc -l); results: $(find $S -name result.json | wc -l)"
```
-> `step logs: 1332; results: 1335`. Pass: both counts (three Kimi-K2.5 trials have no step log in the dataset).
On the box (2026-12-08) this block failed: `snapshot_download` lists the whole dataset (about 200 pages of 1,000
files) and Hugging Face answered HTTP 429 to the anonymous client before the list was done. This one lists only the
three run folders and fetches each file with retries; it is resumable (files already there are skipped), and its
`allow_patterns` filter is `snapshot_download`'s, so it fetches the same 2,667 files:

```bash
# host: the same download folder by folder, with retries on 429 (resumable; about 15 min with the rate limit's waits)
cd /home/wanhr/sglang/agent_cache && /home/wanhr/agent_cache_dev/venv_lmc/bin/python - <<'EOF'
import concurrent.futures as cf, os, time
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.utils import HfHubHTTPError, filter_repo_objects
REPO, TYPE, LOCAL = "harborframework/terminal-bench-2-leaderboard", "dataset", "data/raw/terminal_bench_2"
REV = "572b2614be2c0cb2527e14f5b1e4026f1072e6c1"   # the dataset commit the evaluated trace was built from
runs = ("Terminus2__Minimax-m2.5", "Terminus2__Kimi-k2.5", "Terminus2__DeepSeek-V3.2")
allow = [f"submissions/terminal-bench/2.0/{r}/*/*/{f}" for r in runs for f in ("agent/trajectory.json", "result.json")]
def retry(fn, what):
    for i in range(12):
        try:
            return fn()
        except (HfHubHTTPError, LocalEntryNotFoundError, OSError) as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if (not isinstance(e, LocalEntryNotFoundError) and isinstance(e, HfHubHTTPError)
                    and code not in (429, 500, 502, 503, 504)):
                raise
            print(f"{what}: HTTP {code}, retry {i + 1}", flush=True); time.sleep(min(120, 5 * 2 ** i))
    raise SystemExit(f"STOP: {what} kept failing")
api, paths = HfApi(), []
for r in runs:
    d = f"submissions/terminal-bench/2.0/{r}"
    listed = retry(lambda: [e.path for e in api.list_repo_tree(REPO, repo_type=TYPE, path_in_repo=d, recursive=True,
                                                               revision=REV) if hasattr(e, "size")], f"list {r}")
    paths += list(filter_repo_objects(listed, allow_patterns=allow))
todo = [p for p in paths if not os.path.exists(os.path.join(LOCAL, p))]
print(f"to download: {len(todo)} of {len(paths)}", flush=True)
with cf.ThreadPoolExecutor(2) as ex:
    list(ex.map(lambda p: retry(lambda: hf_hub_download(REPO, p, repo_type=TYPE, revision=REV, local_dir=LOCAL), p),
                todo))
EOF
S=data/raw/terminal_bench_2/submissions/terminal-bench/2.0
echo "step logs: $(find $S -name trajectory.json | wc -l); results: $(find $S -name result.json | wc -l)"
```
-> `to download: 2667 of 2667` (fewer when resumed), retry lines while the rate limit holds, then the same counts as
above. Pass: `step logs: 1332; results: 1335`.

```bash
# host: the dataset commit each downloaded file came from, as Hugging Face's download metadata records it (seconds)
cd /home/wanhr/sglang/agent_cache && find data/raw/terminal_bench_2/.cache/huggingface/download -name '*.metadata' \
  -exec head -qn1 {} + | sort | uniq -c
```
-> one line, `2667 572b2614be2c0cb2527e14f5b1e4026f1072e6c1` (measured 2026-12-14 on the download of 2026-12-08, which
named no revision: it was the dataset's `main` then). Pass: that line alone. Another commit or count: files from
another revision are mixed in; move `data/raw/terminal_bench_2/` aside and download again.

```bash
# host: convert Terminal-Bench (about 3 min; writes the trace, its stats and a log; stops if the trace exists)
cd /home/wanhr/sglang/agent_cache && S=data/raw/terminal_bench_2/submissions/terminal-bench/2.0
PY=/home/wanhr/agent_cache_dev/venv_lmc/bin/python
TOK=/home/wanhr/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
nice -n 15 $PY -I scripts/convert_terminal_bench.py --tokenizer $TOK --dur-model 0.742,0.00850,0.0000770 \
  --run MiniMax-M2.5=$S/Terminus2__Minimax-m2.5 --run Kimi-K2.5=$S/Terminus2__Kimi-k2.5 \
  --run DeepSeek-V3.2=$S/Terminus2__DeepSeek-V3.2 \
  --output data/eval/terminal_bench.programs.jsonl.gz > data/eval/convert_terminal_bench.log 2>&1
echo "terminal-bench converter exit: $?"
```
-> `terminal-bench converter exit: 0`; watch and stop it as GAIA's.

```bash
# host: both traces against the laptop's build: sessions kept, requests, the tree lines' hash, the two self-checks;
# then the digest of the files each Terminal-Bench run was converted from
cd /home/wanhr/sglang/agent_cache && for t in openhands_gaia terminal_bench; do
  python3 -c "import json, sys; s = json.load(open(sys.argv[1])); c = s['converted']; print(sys.argv[2] + ': kept', s['kept'], '| requests', c['requests'], '| trees_sha256', s['trees_sha256'][:16], '| token mismatches', s['tokenize']['mismatches'], '| unchained ids', c['unchained_ids'])" data/eval/$t.programs.jsonl.gz.stats.json $t
done
python3 -c "import json; s = json.load(open('data/eval/terminal_bench.programs.jsonl.gz.stats.json')); print('\n'.join('terminal_bench run ' + k + ': files_sha256 ' + r['files_sha256'] for k, r in s['runs'].items()))"
```
-> five lines. Pass, exactly:
`openhands_gaia: kept 1237 | requests 26525 | trees_sha256 b04580a9d5096c1d | token mismatches 0 | unchained ids 0`
`terminal_bench: kept 1310 | requests 36695 | trees_sha256 1d76089056afa514 | token mismatches 0 | unchained ids 0`
`terminal_bench run MiniMax-M2.5: files_sha256 ad8ddcd910122a4256018dec938e9bfec1f7e0670570750a91d5ebbfb1131b28`
`terminal_bench run Kimi-K2.5: files_sha256 e5ad7d5a83dcdc5bba70f0bb38046358d3ec73aa6629facbc2749886bf59cf58`
`terminal_bench run DeepSeek-V3.2: files_sha256 8b80c387949bdbb2b70328765bc64c87b2db55e830a24b74e3fecfd465fc791b`

**The two traces as built** on the box on 2026-12-08, which every point of §4.16 pinned by its file sha256
(`inputs.sha256`, line 1). The Terminal-Bench one, v1, played each command's run time one request early; its 50 runs
are archived in `results/eval_tb_v1_20261214/`, and the Terminal-Bench points now pin
`data/eval/terminal_bench_v2.programs.jsonl.gz`, rebuilt on 2026-12-14 by the fixed converter with the conversion
block above and only the output name changed (out_sha256 `faadb62a0edd2739...`, trees_sha256 `9ed5200aea632a36...`;
`evaluations/rate/README.md`, "The Terminal-Bench trace fix and rerun"). Both converters and `scripts/chat_calls.py` were those of commit `9938bd5b18` (2026-12-08
21:59 UTC, the last commit of each before either build), so rebuilding these two files needs the converters as of
that commit.

| Trace | Built (UTC, gzip header to file) | File sha256 (the stats' `out_sha256`) | `trees_sha256` |
|---|---|---|---|
| `data/eval/openhands_gaia.programs.jsonl.gz` | 2026-12-08 22:12:57 to 22:20:26 | `134819021abe231b8759183deae47d55338d2fcfc3eacab2e3f72573c585ad69` | `b04580a9d5096c1d700267ee4a7e1d6e3f3e3f09ceb5d40f7776fb120ad953b7` |
| `data/eval/terminal_bench.programs.jsonl.gz` | 2026-12-08 23:28:40 to 23:32:59 | `4d112d0a8aab9150b8f67e62ffea0deec7b5037b4f389507a1ddb7050a404cba` | `1d76089056afa514879ebe036af417c727744891ecbded50db0e6f5b56f57865` |

A clone of the repository holds both files and their `.stats.json` (tracked in place, `evaluations/REPRODUCE.md`), so
it needs none of the blocks above to rerun a point. On the box, the quicker way was to copy the laptop's two traces and
their `.stats.json` (`agent_cache/data/converted/` there, 14 MB) into `data/eval/` instead of downloading and
converting. Either way, check what arrived:

```bash
# host: the tree hashes of two copied traces (CPU only, seconds; needs no transformers)
cd /home/wanhr/sglang/agent_cache && python3 -B -c "
import sys; sys.path.insert(0, 'scripts'); import chat_calls
for t in ('openhands_gaia', 'terminal_bench'):
    print(t + ': trees_sha256', chat_calls.trees_sha256('data/eval/' + t + '.programs.jsonl.gz')[:16])"
```
-> `openhands_gaia: trees_sha256 b04580a9d5096c1d` and `terminal_bench: trees_sha256 1d76089056afa514`.

**Expected result:** both traces under `data/eval/` with the counts and hashes above (measured 2026-12-08 on the
laptop: transformers 4.57.0, the tokenizer's `tokenizer.json` sha256 `aeb13307...`, chat template sha256
`64f85b19...`; repeated conversions gave the same content; both traces pass `replay_programs.load_trees`,
`program_trace.check_tree` and `BlockPrompts` there). Their profiles are `evaluations/profiles/openhands_gaia.json`
and `terminal_bench.json` (§3.2).
**If it differs:**
- A `trees_sha256` differs: compare the stats' `archives.<label>.sha256` or `runs.<label>.files_sha256` with the
  values above (the GAIA download block's checksums, the check block's three digests) first (a download differs),
  then the header's `chat_template_sha256` (the box's transformers 5 renders the template differently), then the
  converters' commit. A trace that differs is another trace: say so in §3.2 before using it.
- `step logs: 0`: the download took only the results. Give both file names in one `allow_patterns` list, as above.
- `STOP: ... exists`: a trace is pinned once written; convert to another name and compare the hashes.
**Expected lessons:** the file hash of a rebuilt trace differs between machines, since its header names the
tokenizer's folder and the date; the tree lines decide whether it is the same trace. The runs pin the file hash, so
only the files as built reproduce a point's pins; hence they are tracked.

#### 4.16.2 The two columns in the launcher and in the figure titles

**Status:** done 2026-12-08 in the repository, with this section
**Goal:** `make_cell.py` writes points for `--column gaia` and `--column terminal-bench`, and the figures title
them "GAIA" and "Terminal-Bench 2.0".
**Runs on:** host, CPU only
**Touches:** none (a check)
**Takes:** seconds

`evaluations/scripts/make_cell.py`'s `COLUMNS` gained `gaia` (folder name `GAIA`, the trace of §4.16.1, rate 1.5)
and `terminal-bench` (`TerminalBench`, rate 0.45), both with the 131,072-token limit; the rates are §3.1's rule and
serve the knee pilots only. `BENCHMARKS` in `plot_ttft_over_time.py` and `timeline_point.py` gained the two titles.
The runner pins neither script (`baselines/common/run_baselines.sh:47-51`), so no launched point changes.

```bash
# host: the two columns in the generator, and the GAIA title in each figure module
cd /home/wanhr/sglang/agent_cache
echo "columns in make_cell.py: $(grep -c '"gaia": {\|"terminal-bench": {' evaluations/scripts/make_cell.py)"
grep -c '"openhands_gaia": "GAIA"' evaluations/scripts/plot_ttft_over_time.py evaluations/scripts/timeline_point.py
```
-> `columns in make_cell.py: 2`, then one line a figure module, each ending `:1`. Pass: those three lines.

**Expected result:** as printed.
**If it differs:** `0`: the checkout predates this section; pull first.
**Expected lessons:** a cell's folder is `<model>_<column name>`, so the new cells are `14B_GAIA`,
`14B_TerminalBench`, `30B_GAIA` and `30B_TerminalBench`.

#### 4.16.3 The knee and the cap of a cell

**Status:** done 2026-12-09 for the four cells: a calculation on the box, checked against two test runs of
`14B_GAIA`; the knee rule gave caps 32, 48, 40 and 64 and the author decided the rates the same day. After
`14B_GAIA` ran at 0.125 with caps 32 and 48, the author chose 48 and 64, the SWE-bench sweeps' caps, for all four
cells (§4.16). The knee pilot below, the first plan, did not run; it stays for a cell whose stage 1 rejects its cap.
**Goal:** each cell's knee by `KNEE.md` §1 and §3, and from it the cap of its sweep, as the 30B's on SWE-bench
(`results/eval_qwen3_30b_knee/README.md`), without four pilot runs a cell.
**Runs on:** host, CPU only (the calculation); the H200 for the test runs
**Touches:** the working folder `/home/wanhr/agent_cache_dev/gaia_tb_knee/` (outside the repository: the cost-model
fits `cal14b/` and `cal30b/`, the closed form `analytic/`, the simulator `simulation/sim.py`, the trace checks
`trace_check/`; the evidence copied to `evaluations/planning/gaia_tb_knee/` on 2026-12-14);
`results/eval_knee_14B_GAIA/` (two test runs, README there)
**Takes:** about 2 h of CPU for the calculation, 1.5 GPU-hours for the two test runs

**How the knees were found.** Three steps, each checked against the SWE-bench measurements before use.
1. **The H200's cost, fitted on the SWE-bench runs' server logs** (14B: 18 runs, `unified` and `sglang_hicache` at
   caps 24 to 128 and at the five rates; 30B: 16 runs, `unified` at its knee pilot's six caps and both methods at the
   five rates, 12 of them in the final fit):
   - 14B: a decode step takes 8.40 ms - 0.037 ms x B + 43.95 ns x K (B running requests, K tokens of KV read; KV read
     at 3.73 TB/s; R2 0.99); a prefill batch 8.35 ms + 42.0 us a new token + 1.42 ns a new-token x context-token pair.
   - 30B: 2.98 ms + 0.006 ms x B + 25.4 ns x K + 4.33 ms x (1 - 0.85^B) a step (the last term the experts a batch
     touches); prefill 16.7 ms + 11.9 us a token + 1.35 ns a pair.
   - At saturation the GPU pool bounds the running batch: B = 0.96 x pool / (KV a decoding request holds). So a
     column's ceiling falls with its contexts as well as its output: GAIA's run about 15 requests at once on the 14B
     where SWE-bench's ran 20.
2. **Two estimates of each knee from those costs**, on the sessions seed 0 replays: a closed form on the requests a
   pilot's window serves, and a simulation of the server (admission into the GPU pool, chunked prefill, decode steps)
   driven by the client's own seeded arrivals. Checked on SWE-bench, in sample (the cost fits came from these runs'
   logs; the closed form also takes their measured below-knee TTFT): as applied to the cells, the closed form gives N*
   26.2 (14B) and 37.8 (30B) and the simulator 25.8 and 36.4, against 25.9 and 36.1 derived from the measured runs
   (KNEE.md §3, `results/eval_qwen3_30b_knee/README.md` §3); the simulator reproduced all eleven 30B SWE-bench runs'
   throughput within 2.0%.
3. **Two test runs on the new GPU unit** (`results/eval_knee_14B_GAIA/`, `unified` alone, §4.16.3's pilot setting):
   cap 16, 0.938 requests a second, mean TTFT 1.39 s; cap 32, 1.017 a second, 14.5 s, 0 of 539 SSD reads refused.
   The simulation's predictions, recorded at 00:35:53 UTC (28 minutes into the cap-16 run, before any of its records
   were read; before the cap-32 run launched at 00:48), had 0.922 and 1.39 s, then 0.990 and 14.8 s.

**The result** (the cells' knee inputs and runs: `evaluations/planning/gaia_tb_knee/`; capacity is the
ceiling over the requests a session):

| `<cell>` | Ceiling, requests a second | Knee N* (closed form; simulation) | 1.85 or 1.77 x N* | Capacity, sessions a second | Cap by the rule (used) |
|---|---|---|---|---|---|
| `14B_GAIA` | 0.94 to 1.02 (1.017 measured at cap 32) | 16.2; 13.8; 15 to 17 from the test runs | 26 to 31 | 0.044 to 0.048 | 32 (48) |
| `14B_TerminalBench` | 1.07 to 1.14 | 29.3; 27.6 | 51 to 54 | 0.038 to 0.041 | 48 (48) |
| `30B_GAIA` | 1.44 to 1.63 (plateau 1.48 to 1.53) | 20.2; 23.2 | 36 to 41 | 0.067 to 0.076 | 40 (64) |
| `30B_TerminalBench` | 1.68 to 1.81 | 39.1; 38.2 | 68 to 69 | 0.060 to 0.065 | 64 (64) |

- **The cap:** 1.85 N* on the 14B and 1.77 N* on the 30B, the SWE-bench sweeps' ratios, rounded to a multiple of 8
  (the author: "a nice number such as 24, 48, 64, 72, 96"): up on `14B_GAIA` (26 to 31, to 32), to 40 on `30B_GAIA`
  (36 to 41), and down on the two Terminal-Bench cells, to the SWE-bench sweeps' own caps 48 and 64 (51 to 54 lies
  between 48 and 56, 68 to 69 between 64 and 72), after the author asked whether the same caps could serve. Every
  cap's tokens in service stay under the SWE-bench sweeps' on §4.16's whole-trace measure; simulated in the sweeps'
  window the Terminal-Bench caps hold about as much as they did, so stage 1's refused reads decide those two caps.
- **14B_GAIA's knee rests on two test runs, neither below it.** Cap 16 is just past the knee (TTFT 1.39 s, 2.9 to
  3.0 s in the minutes whose prompts averaged 40K to 47K tokens), and cap 32 doubled the sessions for 8% more
  throughput. With no sub-second cap run (cap 12 was cancelled), N* is derived: 0.938 to 1.017 requests a second times
  cap 16's cycle, its TTFT at 0.5 s or as measured (16.2 to 17.1 s), gives 15 to 17; the simulated cycle at cap 12
  (13.97 s) would give 14. Its cap-32 run already filled the host tier and read about 1 GB/s from the SSD (about 15M
  tokens in 40 min), with no read refused. Cap 48 would hold about a third more tokens than the 14B's SWE-bench cap
  48 on §4.16's measure (1.98M against 1.48M), and about a fifth more counting each shared page once (1.49M against
  1.24M, simulated).
- **The SWE-bench caps on GAIA, tried at the author's request:** `unified` at 0.125 with cap 48 on `14B_GAIA` ran 22
  min before the author chose cap 32 and stopped it (`results/eval_r125_check/14B_GAIA/`, kept as a record); the
  other three such checks did not run.
- **What the trace checks changed:** 74 of the 78 checks of this plan's trace numbers (the new columns, §3.2's
  SWE-bench row and the K of each rate) match the traces; four differ. §3.2 now corrects two (the memory comparison
  and GAIA's prompt shortfall); the other two were inputs of the first estimates, now superseded. The memory comparison with SWE-bench was not like for like (a SWE-bench
  session holds 29,805 tokens by GAIA's rule, not 26,536), GAIA's prompt shortfall varies after the first call, the
  SWE-bench decode times a token were 7 to 9% low (35.9 and 27.0 ms, not 33.4 and 24.6), and think per request with 0
  for a session's first is 1.51 and 10.07 s, not the waits' 1.59 and 10.44 s.

**Expected lessons:** a column's knee moves with the KV a running request holds as much as with its output; GAIA's
long contexts cut the sessions a cap can carry on the 14B by about a third (cap 32 against SWE-bench's 48; knee 15
to 17 against 26) before host memory and the SSD bind, while Terminal-Bench's long waits let more sessions share the
same GPU.

**The knee pilot (the first plan; not run).** For a cell whose stage 1 rejects its cap, or to measure a calculated
knee. Each block is written for `14B_GAIA`; per cell, the caps bracket the knee above (`CAPS`) with `KN` sessions a
cap: `14B_GAIA` `12 16 24 32`, `KN=6`; `14B_TerminalBench` `24 32 48 64`, `KN=3`; `30B_GAIA` `16 24 32 48`, `KN=6`;
`30B_TerminalBench` `32 48 64 96`, `KN=3`. `14B_GAIA`'s caps 16 and 32 have run (above).

The 30B pilot's setting on the cell's column: `unified` alone, a 40 min wall cap, sessions arriving at the column's
rate (1.5 a second on GAIA, 0.45 on Terminal-Bench), seed 0. K is 3N on Terminal-Bench, as there. On GAIA it is 6N:
a GAIA session has 21 requests against SWE-bench's 59, so 3N of them would keep the slots full about half as long
(estimate).

```bash
# host: write the cell's knee points not yet written (CPU only, seconds); points written 2026-12-09 for the
# cancelled test flights are kept (each equals what this block would write)
cd /home/wanhr/sglang/agent_cache && M=qwen3_14b; COL=gaia; CELL=14B_GAIA; CAPS="12 24"; KN=6
for n in $(echo $CAPS); do
  [ -f results/eval_knee_$CELL/$CELL/points/n${n}_s0/queue.txt ] && { echo "n${n}_s0: written before, kept"; continue; }
  python3 -B evaluations/scripts/make_cell.py --model $M --column $COL --cap $n --seed 0 \
    --study ../results/eval_knee_$CELL --systems unified --sessions $((KN * n)) --wall-s 2400 || break
done
sed -i 's#evaluations/\.\./results/#results/#g' results/eval_knee_$CELL/$CELL/points/n*_s0/settings.env
grep -H -E '^(RATE|CAP|DURATION|RUNS)=' results/eval_knee_$CELL/$CELL/points/n*_s0/settings.env
```
-> one line per cap in `CAPS`, either `n<cap>_s0: written before, kept` or `... 1 methods (unified), K = <KN x cap>,
wall cap 2400 s` (for `14B_GAIA`: `n12_s0: written before, kept`, then `.../n24_s0: ... K = 144, ...`), then per point
its `RATE` (1.5 on GAIA,
0.45 on Terminal-Bench), `CAP`, `DURATION=2400` and `RUNS=results/eval_knee_<cell>/<cell>`. Pass: no `STOP` line and
no `evaluations/../` left in a `RUNS` (checked 2026-12-08 on a copy of the generator, for `14B_GAIA` and
`30B_TerminalBench`). `$(echo $CAPS)` splits the list in bash and in zsh.

```bash
# host: launch the cell's knee pilot (one run of about 43 min for each cap in CAPS; GPU busy). §4.15.2's first block first
AC=/home/wanhr/sglang/agent_cache; CELL=14B_GAIA; CAPS="12 24"
setsid nohup bash $AC/baselines/common/run_baselines.sh \
  $(for n in $(echo $CAPS); do echo $AC/results/eval_knee_$CELL/$CELL/points/n${n}_s0; done) \
  >> $AC/results/eval_knee_$CELL/runner.log 2>&1 < /dev/null &
```
-> prints nothing. Each point's `launcher.log` gains `unified LAUNCH`, then `unified DONE ... errors 0`; the last
ends with `ALL DONE`. Stop it with §4.15.2's stop block.

```bash
# host: the pilot's window rows and its trace check, after ALL DONE (CPU only, about a minute)
cd /home/wanhr/sglang/agent_cache && CELL=14B_GAIA
nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py results/eval_knee_$CELL/$CELL --seed 0 --settle 240 --csv
nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py results/eval_knee_$CELL/$CELL --seed 0 --csv
```
-> one row a cap (requests a second, TTFT, decode, think, cycle, Little's law's TTFT) and `PASS` on every fidelity
row.

The derivation, as the 30B's (`results/eval_qwen3_30b_knee/README.md` §3):
- **Ceiling:** X_max, `unified`'s highest window throughput among the caps where it stopped rising.
- **Cycle below the knee:** TTFT + decode + think at the largest cap whose TTFT is still under a second.
- **Knee:** N* = X_max x cycle. **Cap:** 1.85 N* (the 14B's 48 / 26), rounded; the author sets it, as 64 for the
  30B on SWE-bench (1.77 N*). It is `CAP` in the blocks below (48 there, `14B_GAIA`'s; §4.16's table gives each
  cell's).
- **Capacity:** X_max over the column's requests a session (21.4 on GAIA, 28.0 on Terminal-Bench). Above 0.083
  sessions a second, add the rates 0.175 and 0.250 (K 644 and 900; §4.16.4).
- **Memory at the cap:** `<CAP>` x 41.2K tokens on GAIA or x 26.2K on Terminal-Bench (a session at the replay's
  pace), against the SWE-bench sweeps' 1.48M (the 14B at 48) and 1.97M (the 30B at 64; 30.9K a session, like for
  like; the first plan's 1.27M and 1.70M used SWE-bench's mean prompt, 26,536).

Write the rows, the derivation and the author's cap into `results/eval_knee_<cell>/README.md`, as the 30B's.

**Expected result (estimate):** throughput rises with the cap and levels near the calculated knee above. In a 40 min
pilot it keeps creeping up past the knee, since at higher caps the window holds younger, shorter sessions (simulated
on `14B_GAIA`: the window's mean prompt falls from 38K to 31K tokens between caps 24 and 128), so N* by this rule
depends on which caps ran.
**If it differs:**
- Throughput still rises at the top cap: add the next cap (64 after 48, 96 after 64, 128 after 96) by the first
  block with `CAPS` set to it alone, and launch that point, as the 30B's pilot did.
- TTFT is over a second at the lowest cap: the knee is below it; add a cap of half the lowest.
- The slots were full for under 10 minutes at a cap (`closed_loop.py` leaves the run out or its window is short):
  raise `KN` for that cap and rerun it under another `--study` folder.
- A cap above 64 on Terminal-Bench: the servers run at most 64 requests at once (frozen), but a session there
  waits on its tool about 40% of a cycle (estimate), so its requests in flight stay under the sessions in service.
**Expected lessons:** how a column's output length and tool waits move the knee: longer outputs lower the ceiling,
and longer waits let more sessions share it.

#### 4.16.4 Write a cell's points

**Status:** all four cells written 2026-12-09 at the caps the author chose (48 on the 14B, 64 on the 30B): the 0.125
pairs 04:07 to 04:15 UTC, the other points 06:20 UTC. `14B_GAIA`'s cap-32 points of 01:54 UTC: the 0.125 pair's two
runs moved to `results/eval_cap32_14B_GAIA/`, the unrun points deleted
**Goal:** one point folder per rate: the methods' frozen lines at the cell's cap, seed 0, a 1 h wall cap, and exactly
the sessions that arrive before it. The two end points start with the stage-1 pair only (§4.16.5).
**Runs on:** host shell as `wanhr`, in `/home/wanhr/sglang/agent_cache`; CPU only
**Touches:** new folders `evaluations/rate/r<rate>/<cell>/` beside the SWE-bench cells', each with
`points/n<CAP>_s0/settings.env` and `queue.txt` and empty method folders. Nothing existing changes.
**Takes:** seconds; GPU idle

As §4.15.1: `make_cell.py` writes the column's rate, so the blocks set each point's `RATE` right after it. `CAP` is
the cell's, from §4.16's table: 48 on the 14B, 64 on the 30B.

```bash
# host: the two end points with the stage-1 pair: 0.125 (unified first) and 0.025 (continuum_lmcache first)
cd /home/wanhr/sglang/agent_cache && M=qwen3_14b; COL=gaia; CELL=14B_GAIA; CAP=48
for p in 125:461:unified,continuum_lmcache 025:99:continuum_lmcache,unified; do
  IFS=: read -r tag k sys <<< "$p"; pt=evaluations/rate/r$tag/$CELL/points/n${CAP}_s0
  python3 -B evaluations/scripts/make_cell.py --model $M --column $COL --cap $CAP --seed 0 \
      --study rate/r$tag --sessions "$k" --wall-s 3600 --systems "$sys" --order fixed \
    && sed -i "s/^RATE=.*/RATE=0.$tag/" "$pt/settings.env"
done
```
-> two lines, `...r125/<cell>/points/n<CAP>_s0: 2 methods (unified, continuum_lmcache), K = 461, ...` and
`...r025/...: 2 methods (continuum_lmcache, unified), K = 99, ...`.

```bash
# host: the other three points with all five methods, in each point's seeded order
cd /home/wanhr/sglang/agent_cache && M=qwen3_14b; COL=gaia; CELL=14B_GAIA; CAP=48
for p in 050:186 075:276 100:372; do
  tag=${p%%:*}; k=${p##*:}; pt=evaluations/rate/r$tag/$CELL/points/n${CAP}_s0
  python3 -B evaluations/scripts/make_cell.py --model $M --column $COL --cap $CAP --seed 0 \
      --study rate/r$tag --sessions "$k" --wall-s 3600 \
    && sed -i "s/^RATE=.*/RATE=0.$tag/" "$pt/settings.env"
done
```
-> one line a point, `<point>: 5 methods (...), K = <K>, wall cap 3600 s; runs in ...`, with the point's seeded
method order. The optional 0.0375 of the 14B cells: `for p in 0375:141` (`RATE=0.0375`). The two higher rates, if
a cell's stage 1 puts its capacity above 0.083 sessions a second (§4.16.5): `for p in 175:644 250:900` (K by
`replay_programs.py`'s `run_arrivals`, seed 0, 3,600 s; recounted 2026-12-09).

```bash
# host: check the cell's points before any launch
cd /home/wanhr/sglang/agent_cache && CELL=14B_GAIA; for d in evaluations/rate/r*/$CELL/points/n*_s0; do
  echo "$d: $(grep -E '^(TRACE|RATE|CAP|DURATION|SEED)=' "$d/settings.env" | sed 's#.*/data/eval/##' | tr '\n' ' ')trees $(grep -o -- '--trees,[0-9]*' "$d/queue.txt" | sort -u | tr '\n' ' ')methods $(grep -vc '^#' "$d/queue.txt")"
done
```
-> five lines, e.g. `evaluations/rate/r050/14B_GAIA/points/n48_s0: openhands_gaia.programs.jsonl.gz RATE=0.050
CAP=48 DURATION=3600 SEED=0 trees --trees,186 methods 5`. Pass: the column's trace, each `RATE` equal to its
folder's tag, the cell's cap, `DURATION=3600`, `SEED=0`, one `--trees` value a point (99, 186, 276, 372, 461), 2
methods at 0.125 and 0.025 and 5 at the others.

**Expected result:** the five lines above. For `14B_GAIA` (2026-12-09): as printed, and each point's `settings.env`
equals the SWE-bench cell's point of the same rate but for `TRACE`, `CAP`, `RUNS` and `POINT`, and each method's line
equals the SWE-bench point's (checked by diff).
**If it differs:** `RATE=1.5` or `RATE=0.45`: `make_cell.py` stopped before the `sed` (its `STOP` line says why).
`STOP: no trace`: §4.16.1 has not run on this box. `STOP: .../points/n<CAP>_s0/queue.txt exists`: a point at that
rate and cap is there already; look at it before anything else (the author's 0.125 checks of 2026-12-09 left two
such points, moved to `results/eval_r125_check/14B_TerminalBench/` and `30B_TerminalBench/` the same day).
**Expected lessons:** none beyond §4.15.1's: the nominal rate is a label, and the analysis counts the arrivals.

#### 4.16.5 Stage 1 of a cell: rates 0.125 and 0.025

**Status:** the four 0.125 pairs: `14B_GAIA` (cap 48) done 06:12 UTC, the other three in
`/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_r125_pairs.sh` from 06:12 UTC; then
`/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_rest_all.sh` runs each cell's 0.025 pair, the append and the rest,
in the order of §4.16 (both chains, as run, copied to `evaluations/rate/launchers/`). All on
`GPU-2eb1bb10-d60c-8de3-8829-efc16d740cba` so far; record in `evaluations/rate/README.md`.
`14B_GAIA`'s first chain (cap 32, 01:54 UTC) was stopped after its 0.125 half when the author tried cap 48
**Goal:** the two ends before the other runs: does `unified` keep its throughput with all slots in use for most of an
hour, how far behind is `continuum_lmcache` there, and do the two tie at the low end; then the other three methods at
both ends.
**Runs on:** host shell as `wanhr` (the launcher boots SGLang in the container `sglang_hicache` and the baselines
on the host)
**Touches:** the two point folders (`queue.txt`, to which `append_methods.py` appends three methods; launcher.log,
manifest.txt, inputs.sha256, driver logs); three new method folders and the run folders under
`evaluations/rate/r125/<cell>/` and `r025/<cell>/`; through the chain, stage 2's points (§4.16.6);
`evaluations/rate/runner_<cell>.log`; the new chain file `/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_<cell>.sh`;
`/mnt/ssd` (wiped before each method)
**Takes:** the pair 4 runs, about 4.3 h; the other three methods 6 runs, about 6.5 h (estimate: 65 min a run); GPU busy

The author's order (2026-12-09): the pair first, as the SWE-bench pilot ran, and the author looks at those four runs;
the same chain then goes on to the other three methods at both ends and to stage 2. Run §4.15.2's first block before
launching: no other runner, an idle GPU; write the GPU id into `evaluations/rate/README.md`.

The block below is the history of how the cells were launched (the chains as run are in `evaluations/rate/launchers/`).
A reproduction needs no chain: it writes its points and runs `baselines/common/run_baselines.sh` on them
(`evaluations/REPRODUCE.md`).

```bash
# host: the chain, as a script file outside the repository (its command line must not name run_baselines.sh: the
# append's runner guard looks for one). Pair, then append_methods.py, then the rest (stage 1's other methods, stage 2):
# 25 runs, about 27 h; GPU busy; watch with the progress block below
AC=/home/wanhr/sglang/agent_cache; CELL=14B_GAIA; CAP=48; M=qwen3_14b
cat > /home/wanhr/agent_cache_dev/gaia_tb_knee/chain_$CELL.sh <<EOF
R=$AC/evaluations/rate; P=$CELL/points/n${CAP}_s0
echo "$CELL chain: the pair launched \$(date -u +%FT%TZ), GPU \$(nvidia-smi --query-gpu=uuid --format=csv,noheader)"
bash $AC/baselines/common/run_baselines.sh \$R/r125/\$P \$R/r025/\$P
sleep 5
tail -n 1 \$R/r025/\$P/launcher.log | grep -q '^ALL DONE' || { echo "$CELL chain: no ALL DONE; the rest not launched"; exit 1; }
python3 -B $AC/evaluations/scripts/append_methods.py --model $M --cell $CELL --cap $CAP || { echo "$CELL chain: append stopped"; exit 1; }
exec bash $AC/baselines/common/run_baselines.sh \$R/r125/\$P \$R/r025/\$P \$R/r050/\$P \$R/r075/\$P \$R/r100/\$P
EOF
setsid nohup bash /home/wanhr/agent_cache_dev/gaia_tb_knee/chain_$CELL.sh >> $AC/evaluations/rate/runner_$CELL.log 2>&1 < /dev/null &
```
-> prints nothing. Within a minute `r125`'s `launcher.log` holds `unified LAUNCH`; `runner_<cell>.log` gets the
chain's lines (`the pair launched`, later the append's two `appended ...` lines). `14B_GAIA`'s chain, as run, is
`/home/wanhr/agent_cache_dev/gaia_tb_knee/chain_14b_gaia.sh`, copied to `evaluations/rate/launchers/` (the same
steps; its append script is the one copied to `evaluations/scripts/append_methods.py`).

```bash
# host: progress: each launched point's LAUNCH and DONE (or STOP) lines, and the running client's last minute
R=/home/wanhr/sglang/agent_cache/evaluations/rate; CELL=14B_GAIA
cut -c1-72 $R/r*/$CELL/points/n*_s0/launcher.log
echo "last minute: $(grep -h '^\[' "$(ls -t $R/r*/$CELL/points/n*_s0/driver_*.log | head -1)" | tail -1)"
```
-> a method's `DONE` line ends `errors 0`. The last minute reads `[1800 s] live 30, in flight 21, requests ...`
(empty while a server boots); `live` is the sessions in service.

Stop: `pkill -f '[c]hain_<cell>.sh'`, then §4.15.2's stop block (the brackets keep a pattern from matching the shell
that runs the line). During the pair the first command alone lets the pair finish and launches nothing after it. After
a preemption, delete the interrupted method's run folder, driver log and `launcher.log` lines, note it in
`evaluations/rate/README.md`, append `relaunch <time>, GPU <uuid>` to `runner_<cell>.log`
(`nvidia-smi --query-gpu=uuid --format=csv,noheader`), then relaunch:
- if `runner_<cell>.log` has no `appended` line: the chain file again; its first runner skips finished methods, then
  it appends and goes on;
- otherwise: the chain's last line, `run_baselines.sh` on the five points (finished methods are skipped), as
  `evaluations/rate/README.md` does for `14B_GAIA`.

**Expected result:** four `DONE` lines with `errors 0`, then `ALL DONE`, then the author looks at them with §4.16.7's
blocks:

| What | Pass |
|---|---|
| `unified` at 0.125 keeps its ceiling | With all slots in use: within 10% of §4.16's expected requests a second at 0.125 (`14B_GAIA` 0.96; `14B_TerminalBench` 0.99; `30B_GAIA` 1.63; `30B_TerminalBench` 1.48); minutes 40 to 50 no more than 10% under minutes 30 to 40; under 5% of its SSD read dispatches refused host room |
| The low end at 0.025 | Both answer what arrives and never have all slots in use; mean TTFTs within a few tenths of a second |
| `continuum_lmcache` at 0.125 | No pass or fail: its requests a second and mean TTFT against `unified`'s, with its slots in use |

**If it differs:**
- `unified` slows through its plateau with reads refused host room: stop the chain before the rest, take the next
  lower multiple of 8 as the cell's cap (or measure it first with §4.16.3's knee pilot), write the cell's five points
  at it (§4.16.4, both blocks), and launch its chain again.
- `unified`'s slots never fill at 0.125: the cell's capacity is above 0.125 sessions a second; add 0.175 and 0.250.
- A method's slots fill at 0.025: its capacity is below 0.025; record it, and consider one lower rate.
- A `STOP` line: the driver log it names says why (`evaluations/README.md` §2.5).
**Expected lessons:** whether the cell's cap carries the claim "keeps its throughput past saturation", and how
large the gap to the baselines is on this column.

#### 4.16.6 Stage 2 of a cell: the other rates

**Status:** in `chain_rest_all.sh` (§4.16.5), per cell after stage 1's other three methods; not started
**Goal:** complete the cell's curve.
**Runs on:** host shell as `wanhr`, as §4.16.5
**Touches:** the three point folders; fifteen run folders under `evaluations/rate/r050/<cell>/`, `r075/<cell>/`
and `r100/<cell>/`; `evaluations/rate/runner_<cell>.log`; `/mnt/ssd` (wiped before each method)
**Takes:** 15 runs, about 16.3 h (estimate); 5 more runs and 5.4 h with the optional 0.0375 of the 14B cells; GPU
busy

The chain of §4.16.5 runs this stage without a stop after stage 1 (the author's order of 2026-12-09); the block
below is for a cell launched by hand. The optional 0.0375 (14B cells only, §4.16): if, at stage 1, the five tie at
0.025 and the baselines have saturated well before 0.125, write its point (§4.16.4) and append it to the list. For a
launch by hand, run §4.15.2's first block first; its GPU id must equal stage 1's (`evaluations/rate/README.md`).

```bash
# host: launch the cell's stage 2: rates 0.050, 0.075 and 0.100, five methods each (about 16.3 h; GPU busy)
AC=/home/wanhr/sglang/agent_cache; R=$AC/evaluations/rate; CELL=14B_GAIA; CAP=48
echo "$CELL stage 2 launched $(date -u +%FT%TZ), GPU $(nvidia-smi --query-gpu=uuid --format=csv,noheader)" >> $R/runner_$CELL.log
setsid nohup bash $AC/baselines/common/run_baselines.sh \
  $R/r050/$CELL/points/n${CAP}_s0 $R/r075/$CELL/points/n${CAP}_s0 $R/r100/$CELL/points/n${CAP}_s0 \
  >> $R/runner_$CELL.log 2>&1 < /dev/null &
```
-> prints nothing; watch and stop it as §4.16.5. With the optional rate, append `$R/r0375/$CELL/points/n${CAP}_s0`;
with the higher rates, `$R/r175/$CELL/points/n${CAP}_s0 $R/r250/$CELL/points/n${CAP}_s0`; or launch them alone after
the chain's `ALL DONE`.

**Expected result:** fifteen `DONE` lines with `errors 0`, then `ALL DONE`.
**If it differs:** another GPU id than stage 1's (a preemption moved the box, as twice on 2026-12-08): comparisons
within a rate hold; the curve across rates mixes units, so say so or rerun stage 1's two points (§4.15.3).
**Expected lessons:** where each system's line bends on this column, and whether the order of the systems is
SWE-bench's.

#### 4.16.7 Summaries and figures of a cell

**Status:** the tools exist (§4.15.4, `evaluations/rate/README.md`); the four cells' interim figures drawn
2026-12-09 15:19 UTC (`--partial`), no table yet
**Goal:** per run what it served in the window; per rate the paired comparison; across rates the cell's figures.
**Runs on:** host, CPU only (keep `nice` and `ionice` while a GPU run is going); figures in the container
`sglang_hicache` as the host user
**Touches:** each point's `cell_summary.csv` and `session_summary.csv`; each rate folder's
`<cell>/trace_fidelity_s0.csv`; new `evaluations/rate/figures/<cell>/`
**Takes:** about a minute a point; about a minute for the figures

```bash
# host: every finished run's window (requests sent from 900 to 3,000 s): requests answered a second, TTFT, sessions in service
cd /home/wanhr/sglang/agent_cache && CELL=14B_GAIA; for d in evaluations/rate/r*/$CELL/points/n*_s0; do
  while read -r label run prog; do
    echo "== $(grep '^RATE=' "$d/settings.env") $label"
    nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py --client "results/$run/$prog/client.jsonl" --window 900-3000
  done < "$d/manifest.txt"
done
```
-> per run a header, e.g. `== RATE=0.125 unified`, and one row: `X /s` is the requests answered a second, `TTFT`
its mean, `live` the sessions in service.

```bash
# host: unified at 0.125, minutes 30 to 40 against 40 to 50, then its SSD read dispatches refused host room
cd /home/wanhr/sglang/agent_cache && CELL=14B_GAIA; CAP=48; U=evaluations/rate/r125/$CELL/unified/n${CAP}_s0
nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py --client "$(ls $U/programs_*/client.jsonl)" \
  --window 1800-2400 --window 2400-3000
echo "read dispatches: $(grep -c 'srs_dispatch' $U/server.log); refused host room: $(grep 'srs_dispatch' $U/server.log | grep -c 'launched=0')"
```
-> two rows and one line. Pass (§4.16.5's first row): `live` at the cap in both rows, the second `X /s` at least
0.9 of the first, and under 5% of the dispatches refused.

```bash
# host: one point's tables, then every run of the cell checked against its trace
cd /home/wanhr/sglang/agent_cache && CELL=14B_GAIA; CAP=48
nice -n 19 ionice -c3 python3 -B evaluations/scripts/cell_summary.py evaluations/rate/r125/$CELL/points/n${CAP}_s0 --csv
nice -n 19 ionice -c3 python3 -B evaluations/scripts/session_summary.py evaluations/rate/r125/$CELL/points/n${CAP}_s0 --csv
for c in evaluations/rate/r*/$CELL; do
  echo "== $c"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py $c --csv
done
```
-> `cell_summary.py`: one row a method and a `WALL CAP: [...]` line; pass: 0 errors and no `NOT CLEAN` or `CHECK`
line. `trace_fidelity.py`: `PASS` on every row.

```bash
# host: the cell's figures into its own folder, drawn in the container as the host user (about a minute)
CELL=14B_GAIA; CAP=48
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -e CELL=$CELL -e CAP=$CAP -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'ulimit -v 4000000; X="--cell $CELL --cap $CAP"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_sweep.py $X; for a in "" "--stat p95" "--stat p99" "--x throughput" "--tail p95" "--tail p95 --panels"; do nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_ttft.py $a $X; done; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_session_time.py $X; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_prefill_decode.py $X'
```
-> nine `rates ...; wrote .../figures/<cell>/<cell>_<name>...` lines, each after its table, and no `partial:` or
`CHECK:` line. Before a cell is complete, add `--partial` to `X`: it draws the runs finished so far and titles
them "(interim)". The titles read "GAIA" or "Terminal-Bench 2.0" (§4.16.2).

**Expected result:** per rate the tables; across rates the SWE-bench sweeps' ten figures (§4.15.4's eight and the mean
and p95 pair, in one panel and in two), for this cell, in `evaluations/rate/figures/<cell>/`, each name starting
with the cell.
**If it differs:** a figure lands in `figures_14B`, `figures_30B` or `figures_<cell>`, or its name lacks the cell:
the scripts predate 2026-12-09's layout (`evaluations/rate/README.md`, "The figures, a folder a cell"). A title
shows a trace's path: §4.16.2's labels are missing in this checkout.
**Expected lessons:** the folder and the name carry the cell (since 2026-12-09), so a second column on a model
needs no `--out` and a copied figure still names its sweep.

## 5. Infrastructure before the matrix

These steps turn today's two launchers and one-GPU scripts into a matrix runner. Each is engineering with little GPU
time; together about two weeks (estimate: 7 to 9 working days for §5.1 to §5.7, the sum of their Takes, plus 3 to 4
for §5.8). §5.1 to §5.7 come first; §5.8 waits for the RTX box (P1).

### 5.1 One launcher for the five systems, one run per GPU set

**Status:** in progress; P0. One run at a time works and is verified: `baselines/common/run_baselines.sh` with model
profiles and per-arm switches ran the Qwen3-14B smoke cell, five systems, 0 errors, 2026-12-02
(`evaluations/README.md`, its step 2.5). Several runs at once on a multi-GPU host remain.
**Goal:** run ours and the four baselines from one queue, on a free GPU set (one GPU for the 30B and the 14B, four for
the 70B at TP 4), without runs touching each other.
**Runs on:** host
**Touches:** `baselines/common/run_baselines.sh` (or a successor under `evaluations/scripts/`), `baselines/common/lib.sh`
**Takes:** 2 to 3 days (estimate)

- **Our engine's switches:** done 2026-12-02 (`SWITCHES=evaluations/systems/unified.env` on our sglang line,
  `baselines/FROZEN.md` §4).
- **Per-instance resources.** The server port, LMCache's ports (6555, 6580), the SSD directories (`/mnt/ssd/baselines`,
  `/mnt/ssd/hicache_l3`), the results pointer and the launcher's pid lock become per run. `CUDA_VISIBLE_DEVICES` and
  NUMA pinning are set per run.
- **A scheduler.** It takes queue lines from all campaign folders and starts each on a free GPU set (one GPU, or one
  half of the RTX box for the 70B), keeping all the runs
  of a cell on one GPU unit (§3.5).
- **Pinning.** `inputs.sha256` already pins every start script (`baselines/FROZEN.md` §4); extend it to the env files.

**Expected result:** two points run at once on two GPUs of one H200 host, with no shared port, directory or lock, and
each produces what a single run does. The 70B's two halves of the RTX box are checked when it arrives (§5.8, step 7;
P1).
**If it differs:** none.
**Expected lessons:** none beyond making the matrix possible.

### 5.2 Model profiles and check boots

**Status:** done for Qwen3-14B 2026-12-02 (profile `evaluations/models/qwen3_14b.env`, pool 593,984 tokens measured;
all eight systems pass their check boots and agree on the rope within 0.067 nats, `evaluations/checks/qwen3_14b/`,
`evaluations/README.md`, its step 2.2); the 30B's profile holds the campaigns' values; P1 for the 70B (with §5.8)
**Goal:** give every system the same pool, context and kernels for each new model, and prove each boots correctly.
**Runs on:** each model's platform: one H200 (Qwen3-30B-A3B, Qwen3-14B); four RTX PRO 6000 at TP 4 for the 70B (D5)
**Touches:** `evaluations/models/<model>.env` (one profile per model, read by `run_baselines.sh` as `MODEL_PROFILE`),
`baselines/common/lib.sh` (`KV_BYTES_PER_TOKEN`, `GPU_KV_TOKENS`), run folders of the checks, `evaluations/checks/`
**Takes:** about 10 min per system per model with full pools (estimate; the small-pool kernel checks of
`baselines/FROZEN.md` §5 took about 3 min each, measured: five in 13 min, `baselines/frozen_checks/kernel_checks.log`):
about 2 h for the ten boots of Qwen3-14B and Llama-3.3-70B, about 2.5 h if Qwen3-30B-A3B's five are redone at full
pools; the 70B's five hold four GPUs each (about 3.3 GPU-hours)

Per model:
- KV bytes per token;
- the GPU pool SGLang profiles at a static fraction of 0.85;
- the context, with Qwen3-14B's YaRN (factor 4 on 32,768, so 131,072) set the same way in all five;
- the synthetic token range (100 to 30,000 is valid for all three tokenizers; derived from their vocab sizes);
- per-token prefill (a 20,000-token recompute, three samples) and decode cost for each system, for §4.8's split of g.

Then `check_server.py` for all five systems, as `baselines/FROZEN.md` §5 did.

For Llama-3.3-70B (TP 4 on its platform), also:
- tensor parallel 4 in all five engines. Continuum (TP 4) and TokenCake (TP 2) ran tensor parallel in their own
  papers (§3.9), but not yet in this setup;
- the GPU pool per GPU;
- one host and SSD budget per run, not per GPU: one SSD per run, or a capped read rate, so the 70B's SSD tier is not
  faster than the other models' because its node has more drives (§3.7);
- on RTX PRO 6000: FlashInfer's FA2 pin in all five, an LMCache for Continuum that runs on sm_120 and addresses its
  FlashInfer KV layout, and the check boots on that box (§3.7, §5.8).

**Expected result:** five passing checks per model, with the frozen kernels in each log, and each system's per-token
prefill and decode cost (§4.8).
**If it differs:** a system fails to boot the model: replace the model (§3.3), not the kernel.
**Expected lessons:** the "same resources" sentence holds per model only if the pool is measured, not assumed.

### 5.3 Trace subsets

**Status:** SWE-bench (`evaluations/scripts/cut_trace.py`) and LMCache's agentic traces
(`scripts/convert_lmcache_programs.py`) done 2026-12-02; GitHub Copilot 2026 converted (`scripts/convert_copilot2026.py`)
and verified; the author's settings (2026-12-02): sessions of at most 1.5 h capped span (1,836 of 2,000, rate 0.119),
the lengths prefix rule, one system for the hint tables (`evaluations/columns/copilot.md`, section 8); P0. The
traces of columns 2 and 3 since 2026-12-08 (GAIA, Terminal-Bench 2.0; D4) are built by §4.16.1
**Goal:** one pinned trace file per benchmark.
**Runs on:** host
**Touches:** `data/eval/freeinference_swebench.programs.jsonl.gz`, a GitHub Copilot 2026 and an LMCache agentic
`.programs.jsonl.gz` (new), and their converters under `scripts/` (a new Copilot converter; `convert_lmcache.py`
extended)
**Takes:** about 10 min for the SWE-bench subset; half a day to a day for each converter (estimate: the Copilot one is
about 200 lines, like `scripts/convert_tracelab.py`; LMCache's extends `scripts/convert_lmcache.py`)

Filter FreeInference's trees by harness (§3.2), keeping the header, and record sha256 and the profile. Then two
converters to `program_trace.py`'s format:
- GitHub Copilot 2026: a lengths converter like `scripts/convert_tracelab.py`, about 200 lines. Timestamps are call
  ends, not starts.
- LMCache agentic traces: blocks, by tokenizing the message text. `scripts/convert_lmcache.py` already parses and
  chains it; clean its 300 s timeout tail.

**Expected result:** 942 SWE-bench sessions within 64K (measured above); the Copilot and LMCache files with their
session counts after the context filter.
**If it differs:** different counts: the filter differs from `trace_profile.py`'s grouping.
**Expected lessons:** none.

### 5.4 Client changes

**Status:** first-token event and `--read-timeout` done 2026-12-01 (§2.1); gap scale for user waits and hint noise not
started; P0
**Goal:** a client that never needs lower bounds, never re-sends a starved request, and can perturb hints and think
time.
**Runs on:** host
**Touches:** `scripts/replay_programs.py`, `baselines/common/replay_baseline.py`, both pinned by every campaign
(change only between campaigns)
**Takes:** about 1 day for the rest (estimate)

- Done 2026-12-01 (§2.1): write a first-token event when the first token arrives, not only at the end.
- Done 2026-12-01 (§2.1): a read timeout that can be set above the run length (`--read-timeout`).
- Add a gap scale for user waits only (§4.5) and hint noise (§4.6).
- Optional, for §4.9's N = 48: recycle sessions in arrival mode, with cache-bust markers.
- Verify all of it on a 20-minute run against the old client: identical records except the new event.

**Expected result:** a 20-minute run whose records match the old client's, plus first-token events.
**If it differs:** none.
**Expected lessons:** none.

### 5.5 The same instrumentation for every system

**Status:** not started; P0
**Goal:** resource numbers that do not depend on each engine's own logging.
**Runs on:** host
**Touches:** the launcher (§5.1)
**Takes:** half a day (estimate)

Per run, at 1 Hz:
- `nvidia-smi dmon`: SM activity, memory, PCIe;
- `iostat` on the run's SSD;
- host memory used.

**Expected result:** three CSVs per run.
**If it differs:** none.
**Expected lessons:** §4.8 needs the GPU-busy series; without it g is measured differently for SGLang and vLLM.

### 5.6 Analysis for the matrix

**Status:** not started; P0
**Goal:** from a cell's 40 runs to F1 to F5 and the tables, in one command.
**Runs on:** host, no GPU
**Touches:** `evaluations/scripts/`
**Takes:** 2 days (estimate)

- **Generalize** `scripts/c30_records.py`, `scripts/c30_baseline_figures.py` (§4.2's figure) and compare_arms.py: any
  run length, cap and seed, with no campaign-30 constants.
- **Aggregate across seeds:** per-seed paired differences, and the range.
- **Test** that it reproduces campaign 30's table from campaign 30's runs.

**Expected result:** campaign 30's numbers to the digit, then F1 for the pilot.
**If it differs:** none.
**Expected lessons:** none.

### 5.7 Reproducibility

**Status:** written 2026-12-14, after a read-only audit of what a clone lacked: `evaluations/REPRODUCE.md` is the
route. Nothing is copied from `frozen/oracle_scripts_staging/`: no evaluation script reads it (§2.1)
**Goal:** a clone of the repository can rerun and re-analyse the paper's evaluation.
**Runs on:** host
**Touches:** `evaluations/REPRODUCE.md` (new: what a clone needs beyond git, and the steps from a clone to the points'
runs and to their tables and figures); the three evaluated traces and their `.stats.json`, tracked in place under
`data/eval/` (§4.16.1, `evaluations/README.md` §2.3)
**Takes:** about a day (estimate)

**Expected result:** a fresh clone, given the models, rebuilds the environments, checks each input against the pins of
the point it reruns, and re-derives the tables and figures from the tracked records (`evaluations/REPRODUCE.md`).
**If it differs:** a pin fails on a trace rebuilt from its source: the file hash depends on the build's date and
machine, so compare `trees_sha256` (§4.16.1) and use the tracked file.
**Expected lessons:** written before the matrix, this step would have pinned the traces' sources (dataset commits,
manifests) at download time; written after it, the files as built are the record, and two sources stay pinned by
content only (FreeInference's manifests, GAIA's archive checksums).

### 5.8 The RTX PRO 6000 box for the 70B

**Status:** not started; P1: when the box arrives, before any 70B run. The pilot's 70B knee runs (§4.1), then the
70B's sweep, §4.4's point 2 and §4.6 follow it (platform chosen by the author 2026-12-02)
**Goal:** boot all five systems on Llama-3.3-70B at TP 4 on the 8 x RTX PRO 6000 box with one common attention
kernel, the same host and SSD budgets per run, and two runs side by side.
**Runs on:** the RTX PRO 6000 box (8 x 96 GB, 1,744 GB of host memory)
**Touches:** each system's environment on that box (Continuum's gets `flashinfer-python==0.3.0` and an LMCache for
sm_120 and FlashInfer's layout); the start scripts' attention lines, chosen per platform so the H200 rows keep FA3, and
TokenCake's `--tensor-parallel-size`; `baselines/FROZEN.md` (a second kernel table and the LMCache deviation, for the
70B's row); the launcher's per-run GPU and NUMA map (§5.1)
**Takes:** about 3 to 4 days (estimate); GPUs busy for the check boots, the level check and the side-by-side runs
(about 25 GPU-hours, §3.8)

**Verified 2026-12-05 against the scripts and the engine (`RTX_70B_HANDOFF.md` §2, which now holds this step's
instructions and the 70B's arrival-rate sweep):**
- **Our arm does not boot at TP 4.** The next-turn prefetcher refuses any TP or PP above 1
  (`python/sglang/srt/mem_cache/next_turn_prefetch.py:597-603`), and the load hold, the admission pass-over and the
  retention switches assume one rank. A bf16 70B fits no single 96 GB GPU. So the 70B's `unified` runs wait for an
  engine change (the hand-off's §4); the four baselines' setup does not.
  **Update 2026-12-06:** that engine change is `frozen/engine_tp_20261206` (the TP ranks agree on the design's clock
  and read rate, `python/sglang/srt/mem_cache/decision_clock.py`); our arm boots on it at TP 4 and passes its check
  (`evaluations/rtx70b/LOG.md` §4; the change and its verification: `results/tp4_decision_clock_1206/README.md`).
- **The launcher was written for one GPU.** At TP 4, SGLang's `--hicache-size` is per rank, the vLLMs'
  `--kv-cache-memory-bytes` is per GPU, and Continuum's in-process LMCache builds one engine per worker; the hand-off
  sets each (its §2 table) and carries the script changes as `evaluations/rtx70b/launcher.patch`.
- **Step 4 needs no script edit** (a later `--tensor-parallel-size 4` wins), and **step 7 is dropped**: two runs side
  by side are not built (§5.1), and the sweep is about a day on one half of the box.
- **Nothing caps SSD reads** at the H200 box's rate, which §3.3's table assumes for this row; the hand-off measures
  the rate and leaves the cap to the author.

Steps:
1. Inventory the box: GPU topology (`nvidia-smi topo -m`: which four GPUs share a PCIe switch or a NUMA node), one SSD
   per run (§3.7), the driver, the CUDA toolkits (12.9 or newer with lib64 for TokenCake's FlashInfer; 12.8 or 12.9
   for Continuum's torch 2.8.0+cu128), the maximum shared memory per block, and NCCL peer-to-peer across each half.
2. Pin FlashInfer's FA2 template in all five, with §3.7's pins. Point each engine at its toolkit, and do one warm-up
   boot per engine for its run-time compiles for sm_120 (FlashInfer in the three vLLMs, SGLang's own kernels); time
   each.
3. Continuum + LMCache: build an LMCache that runs on sm_120 and addresses vLLM 0.10.2's FlashInfer KV layout (a later
   release that supports vLLM 0.10.2, or 0.5.7's FlashInfer addressing ported into 0.3.6). Record it in
   `baselines/FROZEN.md` as a deviation. vLLM + LMCache's LMCache needs no rebuild.
4. TokenCake at TP 4: change its start script's `--tensor-parallel-size 1`, then boot it with `check_server.py` and
   `check_session.py`.
5. Check boots: `check_server.py` for all five at TP 4, as `baselines/FROZEN.md` §5 did, keeping each log's attention
   lines and the all-reduce each engine uses (pin it if they differ).
6. The level check: each engine's cold and recomputed prefill at 20,000 tokens and near 64K, under the pin.
7. Two runs side by side on the two halves of the box, alone and together (the §4.1 neighbour check).

**Expected result:** five passing check boots on the 70B with FlashInfer in every log (SGLang's `server_args`:
`'attention_backend': 'flashinfer'`; vLLM 0.33 and TokenCake: `Using AttentionBackendEnum.FLASHINFER backend.`;
Continuum: `Using FlashInfer backend on V1 engine.`), Continuum + LMCache's `cached` verdicts passing for the CPU and
disk tiers, each engine's prefill times, and a second kernel table in `baselines/FROZEN.md`.
**If it differs:** Continuum + LMCache's LMCache cannot be fixed, or the author refuses the deviation: drop that arm's
70B runs, or move the whole row to Triton attention after measuring each engine's prefill under it (§3.7). Another
system cannot run FlashInfer on sm_120: the same choice. If Triton fails too, that system's 70B arms are dropped and
the paper says so.
**Expected lessons:** whether the PCIe-only all-reduce at TP 4 makes recompute expensive enough to move the 70B's
read : recompute ratio (§3.3); the pilot measures it. LMCache's layout mismatch gives no error at boot: only the
`cached` verdicts of `check_server.py` show it.

## 6. Traps

- **Mixed hosts.** Systems of one point on different hosts or GPU types: the unit effect lands in the pair (§3.5).
- **SSD budgets by percent.** HiCache's SSD cleaner marks are percentages of the volume (90 and 80 %), so on another
  disk size the SSD budget changes. Set them to the same bytes on every host (§3.7).
- **LMCache's 1,800 GiB disk cap** exceeds a smaller SSD; every run needs about 2 TB (§3.7).
- **Arrival mode does not recycle sessions.** K = 3N must fit each column's pool: 384 at most, against 942 SWE-bench
  sessions and 767 of LMCache's (§3.1, §3.2). AgentX's 83 fit N = 24 only (§4.9).
- **The first sessions start cold.** Their requests warm the caches; the steady third (sessions N to 2N - 1) is
  reported beside all K (§3.1).
- **A restart can change the GPU unit.** A cell's runs stay on one unit, with the UUID logged per run (§3.5).
- **Host tiers are write-through.** Memory pressure is the working set over host memory, not over GPU plus host
  (§3.3).
- **Lower bounds.** Without first-token logging, Continuum's starved requests are lower bounds again (§5.4).
- **TokenCake's tier** is a pinned power of two. On a host with more memory it could take 160 GB, but the frozen
  configuration keeps 120 GiB everywhere (`baselines/FROZEN.md` §2).
- **Pairing across seeds.** Seeds change the users; pair within a seed only.
- **Qwen3-14B's context.** It is a 40,960-token model; YaRN (factor 4 on 32,768) must be set identically in all five
  engines (§3.3, §5.2).
- **The RTX box's kernels.** No FA3 build here runs on sm_120, and vLLM 0.33 turns an FA3 pin into FA2 there with only
  a warning. An engine that silently picks another attention backend breaks the 70B row's pin: read the backend line
  in every 70B log (§5.8).
- **Continuum + LMCache on FlashInfer.** An LMCache that assumes FlashAttention's layout copies KV to and from the wrong
  addresses with no error at boot; only `check_server.py`'s `cached` verdicts catch it (§5.8).
- **Preemption.** This host can be preempted: an interrupted arm restarts from its start, and its attempt is deleted
  (`results/campaign30/DECISIONS.md`, Run).
- **A rate-sweep point's rate is set after the generator.** `make_cell.py` writes the column's 0.65; §4.15.1's block
  sets `RATE` and checks it. A sweep run left at 0.65 repeats the pilot's cap-48 point.
- **The nominal rate is not the arrival rate.** In a 1 h run the arrivals counted in the window can sit 20% off
  the nominal rate (0.037 a second at a nominal 0.030 in seed 0); plot the arrivals counted (§4.15).
- **One seed near saturation.** In §4.15's model the window's mean TTFT at 0.050 sessions a second spans 0.1 to
  2.7 s over eight seeds. Only rates well below or well above saturation are stable in a 1 h run.
- **A cap belongs to its cell.** On the whole-trace measure a GAIA session holds about 1.33 times a SWE-bench
  session's tokens at the replay's pace (41.2K against 30.9K), so 48 sessions there load memory as about 64 do on
  SWE-bench. Each cell of §4.16 has its own cap, from the calculation and test runs of §4.16.3; its knee pilot runs
  only if the cell's stage 1 rejects the cap.
- **The figures moved on 2026-12-09.** Each cell's are in `evaluations/rate/figures/<cell>/`, every name starting
  with the cell. Records before that date name `figures_14B/` and `figures_30B/` and names without the cell: the
  SWE-bench sweeps' figures, now in `figures/14B_FreeInference/` and `figures/30B_FreeInference/`.
- **A rebuilt trace is compared by its tree lines.** The header holds the tokenizer's folder and the date, so the
  file's hash differs between machines; `trees_sha256` in the stats does not (§4.16.1).
- **Terminal-Bench's two files a trial.** A download that fetched only `result.json` converts nothing, and three
  Kimi-K2.5 trials have no step log in the dataset: count both kinds of file before converting (§4.16.1).
- **Hugging Face rate-limits anonymous listings.** `snapshot_download` lists the whole leaderboard dataset first,
  and on the box Hugging Face answered HTTP 429 before the list was done; list the three run folders and fetch the
  files with retries (§4.16.1).
- **The GPU unit moves with a preemption.** After each of the box's two preemptions on 2026-12-08 it came back on
  another H200 (`GPU-dfe98332`, then `GPU-558416b2`, then `GPU-2eb1bb10`). A cell's runs can span units: the chain
  records the unit when it starts, but `run_baselines.sh` records none, so a relaunch by hand appends the unit to the
  cell's runner log first; say so when a curve mixes units (§4.16, §4.16.5, §4.15.3).
- **Compare memory like for like.** A column's tokens in service are what a session holds at the replay's pace (30.9K
  on SWE-bench, 41.2K on GAIA, 26.2K on Terminal-Bench over the whole trace); one column's mean prompt against
  another's held tokens understates SWE-bench by about 15% on this measure. In the sweeps' own windows (simulated) a
  SWE-bench session held 26 to 27K tokens, about its mean prompt, while a Terminal-Bench session held its whole-trace
  26K, so on that measure the Terminal-Bench caps load memory as the SWE-bench sweeps did (§4.16).
- **A short run at 0.125 measures the ramp.** At the SWE-bench caps 48 and 64 the slots take 10 to 15 minutes to
  fill at 0.125 (11 measured at cap 48 on `14B_GAIA`; 6 at its cap 32), so in a 30 min run `closed_loop.py`'s window
  (from 4 minutes after the slots fill to 10 minutes before the wall cap) is 1 to 6 minutes long, and its sessions are
  young: their throughput runs 14 to 24% above the hour's (simulated, 2026-12-09,
  `evaluations/planning/gaia_tb_knee/setup_check/`). A check at 0.125 needs the sweep's full hour, which then
  also serves as the sweep's run (§4.16.5).
- **A pilot's throughput creeps up with its cap.** In a 40 min closed-loop pilot the window at a higher cap holds
  younger, shorter sessions, so X keeps rising past the knee and KNEE.md's rule depends on which caps ran (§4.16.3).

## 7. Layout

- `evaluations/EVAL_PLAN.md`: this file.
- `evaluations/profiles/`: per-trace profiles (`trace_profile.py` output). Regenerate with
  `python3 -B evaluations/scripts/trace_profile.py <trace> --out <json>` (host, no GPU, a few minutes for FreeInference).
  A profile whose trace is not in the repository says so in its `note` field: a planning record a clone cannot rebuild.
- `evaluations/scripts/`: the profiler, the point generator (`make_cell.py`), the summaries, the rate sweep's
  estimates (`rate_sweep_estimate.py`, §4.15); the launcher is `baselines/common/run_baselines.sh` (§5.1).
- Results, decided by the author 2026-12-02: everything inside `evaluations/`. One folder per experiment and cell,
  e.g. `evaluations/headline/14B_FreeInference/`, holding `points/n<N>_s<seed>/` (the point's queue and records)
  and one folder per method (`unified`, `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache`, `tokencake`) with
  that method's run at each point, `<method>/n<N>_s<seed>/` (`evaluations/README.md` §1). Figures under each cell's
  `figures/` (e.g. `evaluations/headline/14B_FreeInference/figures/`), and for the rate sweeps under
  `evaluations/rate/figures/<cell>/`.
- `evaluations/rate/r<rate>/14B_FreeInference/`: the arrival-rate sweep, one folder a rate with the same layout
  inside (`points/n48_s<seed>/` and one folder a method); `r050` is 0.050 sessions a second (§4.15).
- Columns 2 and 3 since 2026-12-08 (§4.16), with `<cell>` one of `14B_GAIA`, `14B_TerminalBench`, `30B_GAIA` and
  `30B_TerminalBench`:
  - `data/eval/openhands_gaia.programs.jsonl.gz` and `data/eval/terminal_bench_v2.programs.jsonl.gz`: the two traces,
    each with its `.stats.json` (tracked; so is the v1 `terminal_bench.programs.jsonl.gz` of the 50 archived runs), written by `scripts/convert_openhands_index.py` and
    `scripts/convert_terminal_bench.py` through `scripts/chat_calls.py`; their downloads are under
    `data/raw/openhands_index_gaia/` and `data/raw/terminal_bench_2/`;
  - `results/eval_knee_<cell>/`: a cell's test runs or knee pilot (`14B_GAIA`'s caps 16 and 32 ran; the other three
    folders hold points that did not run); `results/eval_r125_check/14B_TerminalBench/` and `30B_TerminalBench/`: the
    points of two such checks that never ran, moved there on 2026-12-09; `results/eval_r125_check/14B_GAIA/`: the
    cap-48 check at 0.125 the author
    stopped at minute 22 (§4.16.3);
  - `evaluations/rate/r<rate>/<cell>/`: its sweep, in the rate folders of §4.15; `evaluations/rate/runner_<cell>.log`;
    `evaluations/rate/figures/<cell>/`: its figures, every name starting with the cell;
    `evaluations/scripts/append_methods.py` adds stage 1's other
    three methods (§4.16.5);
  - `results/eval_cap32_14B_GAIA/`: `14B_GAIA`'s 0.125 pair at cap 32, before the author chose cap 48 (§4.16);
  - `evaluations/planning/gaia_tb_knee/`: the knee calculation of §4.16.3 (cost-model fits, closed form, simulator,
    trace checks), copied on 2026-12-14 from `/home/wanhr/agent_cache_dev/gaia_tb_knee/`; the chains as run, from
    the same folder, are in `evaluations/rate/launchers/`.
