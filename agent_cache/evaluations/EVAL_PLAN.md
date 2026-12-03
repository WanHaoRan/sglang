# Evaluation plan for the paper

Written 2026-12-01. It says what the ICML submission's evaluation should contain, what each part costs, and in which
order to run it. The author settled the matrix's decisions by 2026-12-02 (§2.2). None of the matrix has run; the
engine copy under test was validated in campaign 46 (2026-12-02, 03:40 to 05:44 UTC, compared with campaign 40;
`results/campaign46/README.txt`). The design under test is the unified design ("Four actions, three prices",
`UNIFIED_DESIGN_HANDOFF.md`); the baselines are frozen (`baselines/FROZEN.md`).

Paths are under `/home/wanhr/sglang/agent_cache/` unless they start with `/`. Numbers are tagged measured (with a
source), derived (with the inputs) or estimate. The trace numbers come from `evaluations/profiles/*.json`, written by
`evaluations/scripts/trace_profile.py` on 2026-12-01 (measured).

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
| C5. Generality: three models (a 30B MoE and a 14B dense, each on one H200; a 70B dense at TP 4 on four RTX PRO 6000) and three agent workloads (FreeInference SWE-bench, GitHub Copilot 2026, LMCache's agentic traces); stretch: B200 (§4.11), a small model, multi-agent. | §3, §4.9 to §4.12 |

The paper must not claim more than `UNIFIED_DESIGN_HANDOFF.md` §1 allows, e.g. the index order under hard capacity is
a heuristic.

## 2. Before the matrix

The matrix will take weeks of GPU time, so anything that would force a rerun is settled first. At the end of this
section, the engine copy under test, the issues to fix and the open decisions are fixed.

### 2.1 Settle the open issues

**Status:** each row settled, done or assigned by 2026-12-02 (its last column says which); the launcher copy (§5.7),
one GPU unit per cell on a multi-GPU host (§3.5) waits for §5.1; our switches under one launcher are done
(`SWITCHES=`, `baselines/FROZEN.md` §4)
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
| The launcher and `compare_arms.py` exist only in `frozen/` | `UNIFIED_DESIGN_HANDOFF.md` §3 | The paper's artifact cannot rebuild the tables from git. | Copy into `scripts/` (§5.7). |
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
the freeze; D2 follows from D1 and the pilot (§4.1); D8 declined by the author 2026-12-02 (§4.15)
**Goal:** fix the axes before any GPU time is spent.
**Runs on:** planning
**Touches:** none
**Takes:** a discussion

| # | Decision | Proposal (why: §) |
|---|---|---|
| D1 | Load control | **Decided 2026-12-01:** a fixed arrival rate per benchmark with caps 24, 48, 96, 128, realistic open arrivals, and fewer sessions per run: K = 3N, all finished (§3.1). |
| D2 | Run length | Set by K = 3N sessions with a 3 h wall cap; about 1 h a run on one H200 and about 1.5 h for the 70B on four RTX PRO 6000 (estimate; the pilot measures both, the 70B's at P1, §4.1). |
| D3 | Models | **Decided 2026-12-02 (revised the same day):** Qwen3-30B-A3B and Qwen3-14B on one H200 each; Llama-3.3-70B in bf16 off the H200s (platform: D5). GLM-4.7 was dropped by the author. Qwen3-14B is the newest 14B that all five systems run (Ministral 3 14B is newer, but Continuum's vLLM 0.10.2 lacks its config type and attention scaling) (§3.3). With a 14B and a 70B the set now also covers Strata's levels (§3.9). These are the paper's three models (the author, 2026-12-02). |
| D4 | Benchmarks | **Decided 2026-12-02:** three columns: FreeInference SWE-bench, GitHub Copilot 2026 and LMCache's agentic traces (§3.2). Two need a converter (§5.3). tau2-bench was dropped by the author on 2026-12-02: its trajectories carry no licence of their own. Copilot's settings (2026-12-02): sessions of at most 1.5 h capped span (1,836 of 2,000, rate 0.119 sessions a second), the lengths prefix rule, one system for the hint tables. SWE-bench's context limit: 128K, the author's choice of 2026-12-02 (1,033 of 1,035 sessions; rate 0.65 by §3.1's rule). §3.2's SWE-bench profile is still the 64K one. |
| D5 | Hardware | **Decided 2026-12-02:** Qwen3-30B-A3B and Qwen3-14B on the current server setting, one H200 a run (160 GB host tier, FA3, and Triton MoE for the 30B, as every measured campaign). Llama-3.3-70B on 8 x RTX PRO 6000 (96 GB each, 1,744 GB of host memory) at TP 4, two runs a box. The box arrives later, so every 70B run is P1, after §5.8. Its row needs one common attention kernel that runs on sm_120 (no FA3 build here does): FlashInfer's FA2 template in all five. Continuum + LMCache also needs an LMCache that runs on sm_120 and addresses vLLM 0.10.2's FlashInfer KV layout (§3.7, §5.8). |
| D6 | Seeds | **Decided 2026-12-02:** every model: 3 seeds at two caps (the knee and the top), 1 at the other two (40 runs a column). |
| D7 | Session completion time (the agent papers' headline metric) | Comes from the headline runs: every session finishes (§3.1, §4.13); no separate fixed-workload cells. |
| D9 | Caps per model | **Decided 2026-12-02:** 24, 48, 96, 128 for Qwen3-30B-A3B and Qwen3-14B (about 23 and 20 interactive requests at once on H200, derived); Llama-3.3-70B's four caps scaled to its own knee from the pilot (its 70B part, P1), estimate 12, 24, 48, 96 (its 160 GB host tier holds 488K tokens against the 30B's 1.63M, so its working set reaches the 30B's knee ratio at about 20 sessions, derived, §3.3); F1 plots N over the knee so the model rows line up (§3.3). |
| D10 | A tuned vLLM + LMCache arm | Declined by the freeze (`baselines/FROZEN.md`). Risk: a reviewer may point to LMCache's own O_DIRECT example (32 workers against the default 4). One arm at one panel's top cap would cost about 1 to 1.5 GPU-hours on an H200 panel and about 6 on the 70B's (estimate: one GPU, or four, for about 1 to 1.5 h a run, §0), if the author wants to answer it in advance. |
| D11 | The engine copy of ours | **Decided 2026-12-01 and validated 2026-12-02:** `frozen/engine_main1f68_20261201`. It behaves as campaign 40's engine; the current GPU unit is about 1.6 % slower at saturation, about +0.7 s of saturated TTFT at setting A (§2.1, `results/campaign46/README.txt`). |
| D8 | A second load axis | **Declined by the author 2026-12-02:** no arrival-rate sweep. At the plan's rates the cap is reached soon, so the cap sweep is the load axis (§3.1); §4.15 stays as a record. |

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
`evaluations/profiles/knees_c30.out`, from the client records of campaigns 30, 34 and 40). The minute in which each
system's mean TTFT first passed 1 s, and the users in session then (69 sessions is a working set of 1.1 times host memory,
derived):
- ours (both designs), SGLang + HiCache and vLLM + LMCache: minute 25, about 69 users;
- Continuum + LMCache and TokenCake: minute 15, about 75;
- the GPU-only systems: minute 10, 48 to 57.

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
  author (D8): at the plan's rates the cap is reached soon.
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
**Touches:** new campaign folders `results/eval_pilot_*`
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
**Touches:** `evaluations/figures/`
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
**Touches:** `evaluations/figures/`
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
**Touches:** `evaluations/figures/`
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

### 4.15 Arrival-rate sweep

**Status:** declined by the author 2026-12-02 (D8, §2.2); kept as a record, not run
**Goal:** one figure in the related papers' own axis, arrival rate (§3.9).
**Runs on:** one H200 per run
**Touches:** campaign folders
**Takes:** 20 runs of 1 h (arrival mode is timed), about 22 GPU-hours (derived)

Qwen3-30B-A3B, GitHub Copilot 2026 (the human-paced column), five systems, seed 0. Four arrival rates around the
cell's knee, chosen from the pilot so that they offer about 20 to 160 sessions at GitHub Copilot 2026's capped mean span
(rate x span), taken from its profile once converted (§5.3). Cap 256; check that it does not bind at the highest rate.

**Expected result:** the same order of systems as the cap sweep, and a knee in rate where the cap sweep had one in N.
**If it differs:** the order changes: under open arrivals a slow system keeps more users in session (§4.3). Explain it
with the users in session per minute.
**Expected lessons:** none beyond comparability; the axis is the readers', not ours.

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
the lengths prefix rule, one system for the hint tables (`evaluations/columns/copilot.md`, section 8); P0
**Goal:** one pinned trace file per benchmark.
**Runs on:** host
**Touches:** `data/converted/freeinference_swebench.programs.jsonl.gz`, a GitHub Copilot 2026 and an LMCache agentic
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

**Status:** not started; P0
**Goal:** a clone of the repository can rerun and re-analyse the paper's evaluation.
**Runs on:** host
**Touches:** `scripts/` (copies from `frozen/oracle_scripts_staging/`), `evaluations/FROZEN_EVAL.md` (new: the engine
copy, its switches, the five lines, the models, the traces with sha256)
**Takes:** half a day (estimate)

**Expected result:** a fresh clone, given the traces and the models, runs one point and reproduces its record.
**If it differs:** none.
**Expected lessons:** the artifact review needs this; doing it before the matrix pins what the matrix ran.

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

## 7. Layout

- `evaluations/EVAL_PLAN.md`: this file.
- `evaluations/profiles/`: per-trace profiles (`trace_profile.py` output). Regenerate with
  `python3 -B evaluations/scripts/trace_profile.py <trace> --out <json>` (host, no GPU, a few minutes for FreeInference).
- `evaluations/scripts/`: the profiler, the point generator (`make_cell.py`), the summaries; the launcher is
  `baselines/common/run_baselines.sh` (§5.1).
- Results, decided by the author 2026-12-02: everything inside `evaluations/`. One folder per experiment and cell,
  e.g. `evaluations/headline/14B_FreeInference/`, holding `points/n<N>_s<seed>/` (the point's queue and records)
  and one folder per method (`unified`, `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache`, `tokencake`) with
  that method's run at each point, `<method>/n<N>_s<seed>/` (`evaluations/README.md` §1). Figures under
  `evaluations/figures/`.
