# Running the evaluation: a model's cells on this server

`EVAL_PLAN.md` says what the paper measures and why. This file says how to run it: a model's profile, its check boots,
the column traces, and the cells, on the current server setting (one H200 a run). Qwen3-14B is the worked example,
set up on 2026-12-02. Paths are under `/home/wanhr/sglang/agent_cache/` (the box); the container `sglang_hicache` sees
the same tree at `/sgl-workspace/sglang/agent_cache/`.

## 0. The short version

| # | Step | § | Takes | GPU |
|---|---|---|---|---|
| 1 | A model profile: measure the GPU pool, write `models/<model>.env` | §2.1 | about 10 min | busy (one boot) |
| 2 | Check boots: every system boots the model, passes its cache check, computes the same model | §2.2 | about 30 min | busy |
| 3 | The column traces (SWE-bench now; Copilot 2026 and LMCache's after their converters) | §2.3 | minutes | idle |
| 4 | Write a point folder per (model, column, cap, seed) | §2.4 | seconds | idle |
| 5 | Run points, one method at a time, five methods a point | §2.5 | about 1 h a method (estimate) | busy |
| 6 | Summarize a point: its table and its TTFT figure | §2.6 | a minute | idle |

## 1. What is where

- `EVAL_PLAN.md`: the plan and the author's decisions (§2.2 there).
- `models/<model>.env`: a model profile, read by every launcher: model, weights, context, KV bytes per token, the GPU
  pool every system is pinned to, and the rope flags for SGLang and for the vLLMs.
- `systems/unified.env`: our design's switches, copied from campaign 46's validated arm. Only our queue line names it.
- `scripts/`:
  - `cut_trace.py`: one benchmark cut out of a converted trace (§2.3).
  - `make_cell.py`: writes a point folder from the validated and frozen queue lines (§2.4).
  - `check_model.sh`, `check_rope.py`: the check boots and the cross-engine rope probe (§2.2).
  - `cell_summary.py`: one table per point (§2.6).
  - `plot_ttft_over_time.py`: a point's TTFT over the run, one line per method, in the campaign figures' style
    (§2.6).
  - `session_summary.py`: every session of a point timed from its arrival: first reply, finish, later requests' TTFT
    (§2.6).
  - `timeline_point.py`: one figure a run, its request lanes over its server's panels, as
    `results/compare_c30_baselines/timeline_<arm>.png` (§2.6).
  - `compare_point.py`: a point's compare.png, as `results/compare_c30_baselines/compare.png` (§2.6).
  - `plot_queue_vs_cap.py`: the same for each server's queuing delay, with ranges where a server logs no per-request
    queue time (§2.6).
  - `plot_ttft_vs_cap.py`: mean, median and 99th-percentile TTFT by cap, one line per method, over a cell's finished
    points (§2.6).
  - `trace_fidelity.py`: checks that each finished run followed its trace strictly: no session added, repeated, split
    or started mid-way, and each recorded request sent once, in order, with the trace's lengths (§2.6).
  - `closed_loop.py`: a cell's closed-loop accounting while every slot is in use, behind the cell's `KNEE.md`, with
    the work a request brought (mean prompt, uncached tokens, position k in its session) to compare caps.
  - `trace_profile.py`, `knees_c30.py`: planning profiles (`EVAL_PLAN.md` §3).
- `checks/<model>/`: check-boot logs, `summary.txt`, `rope/` probes.
- `columns/<column>.md`: how each column trace was converted (written with its converter).
- `headline/<model>_<benchmark>/` (e.g. `headline/14B_FreeInference/`): one cell of the headline (one model and
  benchmark column), its results included:
  - `points/n<N>_s<seed>/`: a point (cap N, seed): settings.env, queue.txt, inputs.sha256, manifest.txt,
    launcher.log and one driver log per method;
  - `<method>/n<N>_s<seed>/`: that method's run at that point: the server's folder (server.log, run.txt, ...) with
    the client's `programs_<UTC>_<method>/` inside (client.jsonl, summary.txt). The five methods: `unified` (ours),
    `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache`, `tokencake`;
  - `figures/`: the cell's figures, each as PNG, PDF and a CSV table view (e.g. `n24_s0_ttft_over_time.png`);
  - `runner.log`: the launcher's output; `README.md`: the cell's settings and status.
- Outside this folder:
  - `baselines/common/run_baselines.sh`: the launcher, shared with the baselines' records. It runs our arms and the
    baselines on one schedule; a point's `settings.env` names the model profile and, with `RUNS` and `POINT`, where
    each method's run goes (`baselines/FROZEN.md` §4).
  - `baselines/FROZEN.md`: the frozen configuration of every baseline.
  - `data/eval/`: the column traces.
  - `results/eval_qwen3_14b_smoke_*`: the two smoke cells of §2.5, written before the evaluation layout.

## 2. Steps

### 2.1 A model profile

**Status:** done for Qwen3-14B (2026-12-02) and Qwen3-30B-A3B (the campaigns' values); the 70B waits for its box
(`EVAL_PLAN.md` §5.8)
**Goal:** give every system the same model, context and GPU pool, measured on our engine rather than assumed.
**Runs on:** host, with our server in the container
**Touches:** the HF cache (the weights, about 28 GiB for Qwen3-14B), one run folder in `results/`, `models/<model>.env`
**Takes:** about 10 min; GPU busy for one boot

```bash
# host: boot our frozen engine on Qwen3-14B with its context and rope override, to read the pool it profiles
docker exec -e HOST_GB=160 -e MODEL=Qwen/Qwen3-14B -e CTX=131072 -e KV_DTYPE=auto -e TEMPLATE= \
  -e L3_CLEANER_PCT=90,80 -e ENGINE_PYTHONPATH=/sgl-workspace/sglang/agent_cache/frozen/engine_main1f68_20261201/python \
  -e SERVER_EXTRA='--attention-backend fa3 --host 127.0.0.1 --json-model-override-args {"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"max_position_embeddings":131072}' \
  sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/start_server.sh three_tier_wc NAT160
```
-> prints `device pool: max_total_num_tokens=<n>`; write `<n>` into the profile's `GPU_KV_TOKENS`. Then stop it:

```bash
# host: stop the server
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh
```

**Expected result:** for Qwen3-14B (measured 2026-12-02, `results/20261202_055704_three_tier_wc_custom_L1nat_H160`):
`max_total_num_tokens=593984` (the plan's estimate was about 593K), host pool 976,576 tokens at 160 GB, weights
27.57 GB, `'context_length': 131072`, `'attention_backend': 'fa3'`.
**If it differs:** a pool far from the estimate (`EVAL_PLAN.md` §3.3's rule): check the context and KV dtype first; both
change the pool.
**Expected lessons:** every system is pinned to this one number: SGLang in tokens (`--max-total-tokens`), the vLLMs in
bytes (`GPU_KV_TOKENS x KV_BYTES_PER_TOKEN`), so "the same GPU memory" holds per model.

### 2.2 Check boots

**Status:** done for Qwen3-14B 2026-12-02: all eight systems PASS, the rope comparison PASS
(`checks/qwen3_14b/summary.txt`)
**Goal:** before any cell, prove every system boots the model at the frozen kernels, serves its tiers correctly, and
computes the same model (the rope scaling set the same way everywhere).
**Runs on:** host
**Touches:** run folders in `results/`, the SSD stores (wiped first), `checks/<model>/`
**Takes:** about 4 min a system, about 35 min for all eight; GPU busy

```bash
# host: all eight systems, or name some after the profile
bash /home/wanhr/sglang/agent_cache/evaluations/scripts/check_model.sh qwen3_14b
```
-> watch `checks/qwen3_14b/check_model.log`; at the end `checks/qwen3_14b/summary.txt` holds one `PASS` or `FAIL`
line a system and the rope comparison, which ends `PASS: the engines agree ...`.

What each system runs: small pools (GPU 100,000 tokens, context 65,536, host 30 GB, SSD 200 GB), then
`check_server.py` with the stages of `baselines/frozen_checks/kernel_checks.sh` (cold, warm, extend, and the system's
tiers), then `check_rope.py probe` (8,000- and 36,000-token prompts, fixed tokens, the first token's top logprobs).

**Expected result:** eight PASS lines; the rope comparison PASS. Measured on 2026-12-02 (`checks/qwen3_14b/`):
- Every system passed cold, warm, extend and its tier stages (ours and SGLang + HiCache: host and SSD; vLLM + LMCache
  and Continuum + LMCache: CPU and disk; the GPU-only systems: recompute after eviction).
- The rope probe: the eight engines agree within 0.067 nats at 8,000 and 36,000 tokens; our engine without the
  override sits 0.45 to 1.14 away from all of them. So SGLang, vLLM 0.33, TokenCake's 0.22 and Continuum's 0.10.2
  compute the same YaRN-scaled model.
- The first run failed five systems, for two reasons fixed in the profile and the script (below); stock SGLang,
  Continuum and Continuum + LMCache passed it unchanged.
**If it differs:**
- A vLLM refuses the context ("derived max_model_len ... 40960"): its rope override did not apply (§3, traps). On the
  first run vLLM 0.33 and TokenCake did exactly that with an override of `rope_scaling` alone.
- An SGLang tier check gets a short SSD hit (12,544 of 20,000 cached, both ours and HiCache on the first run): the
  check sent its prompt before the filler's SSD writes landed. It runs with `--settle-s 30`, as campaign 46's
  pre-flight did.
**Expected lessons:** the 14B writes 160 KiB of KV a token, 1.67 times the 30B's, so the SSD tier falls behind sooner
under a burst; the check must leave it time, and the runs will show the same pressure.

### 2.3 Column traces

**Status:** SWE-bench and LMCache's agentic traces done 2026-12-02; GitHub Copilot 2026 converted, verified and in
`make_cell.py`'s columns with the settings the author chose 2026-12-02 (`columns/copilot.md`, section 8)
**Goal:** one pinned trace file per column (`EVAL_PLAN.md` §3.2, D4).
**Runs on:** host, CPU only
**Touches:** `data/eval/` (new files; never overwritten)
**Takes:** a few minutes for the cut

```bash
# host: cut the SWE-bench agents out of the FreeInference trace
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/cut_trace.py \
  data/converted/freeinference_16w.programs.jsonl.gz data/eval/freeinference_swebench.programs.jsonl.gz --bench swe-bench
```
-> prints the stats and writes `<out>.stats.json`.

**Expected result:** 1,035 sessions; 942 within 64K tokens (as the plan measured), 661 within 40,960, 1,033 within
131,072 (measured 2026-12-02, `data/eval/freeinference_swebench.programs.jsonl.gz.stats.json`). The other columns, each
converted by its own script and checked by an independent verifier (2026-12-02):
- LMCache's agentic traces: `scripts/convert_lmcache_programs.py` ->
  `data/eval/lmcache_agentic.programs.jsonl.gz`: 767 sessions, all within 131,072; rate 1.6 sessions a second (capped
  mean span 119.6 s; durations fitted, the dataset records none); verdict sound (`columns/lmcache.md`).
- GitHub Copilot 2026: `scripts/convert_copilot2026.py` -> `data/eval/copilot2026.programs.jsonl.gz`: 2,000 sessions
  sampled uniformly from 115,425 eligible (multi-turn, within 131,072), rate 0.089 (capped mean span 2,146 s); verdict
  fixable: at that rate runs at cap 128 take 4.5 to 6 h, past the 3 h wall cap, and the prefix rule is a choice
  (`columns/copilot.md`). The author's settings (2026-12-02): `filter_trace.py` keeps the 1,836 sessions with a
  capped span of at most 1.5 h under one system name (`data/eval/copilot2026_span90m_vs.programs.jsonl.gz`, rate
  0.119), with the lengths prefix rule.
**If it differs:** another count: the source trace or the harness grouping (`trace_profile.py`'s `BENCH`) changed.
**Expected lessons:** a cut keeps the source's bytes, so a cell's sessions are FreeInference's, unchanged.

### 2.4 A point folder

**Status:** done; the 14B's four FreeInference points written 2026-12-02 (`headline/14B_FreeInference/points/`)
**Goal:** one folder per (model, column, cap N, seed) holding the five methods, written from the validated and frozen
queue lines, never retyped.
**Runs on:** host, CPU only
**Touches:** `headline/<model>_<benchmark>/points/n<N>_s<seed>/settings.env` and `queue.txt` (new), and the empty
method folders beside `points/`
**Takes:** seconds

```bash
# host: the 14B on FreeInference SWE-bench at cap 24, seed 0 (K = 3N = 72 sessions, wall cap 3 h)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/make_cell.py --model qwen3_14b --column swe-bench --cap 24 --seed 0
```
-> prints the point's folder, its five methods in a seeded random order, and where their runs go.

What it writes:
- `settings.env`: `MODEL_PROFILE`, the column's trace, rate (`EVAL_PLAN.md` §3.1: 0.65 sessions a second for
  SWE-bench at its 128K limit, the author's choice of 2026-12-02), context limit, `CAP=N`, `SEED`, `DURATION=10800`
  (the wall cap: no request is sent after it), and
  `RUNS`/`POINT`, which put each method's run at `headline/<model>_<benchmark>/<method>/n<N>_s<seed>/`.
- `queue.txt`: `unified` is campaign 46's `unified_load` line (engine `frozen/engine_main1f68_20261201`) with
  `SWITCHES=evaluations/systems/unified.env`; the four baselines are `baselines/frozen_queue.txt`'s lines. Only the
  SGLang pool (`--max-total-tokens`) and the client flags (`--trees K --read-timeout 14400`) are filled in.

**Expected result:** five lines: `unified`, `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache`, `tokencake`.
**If it differs:** `STOP` lines name the missing profile, trace or frozen line.
**Expected lessons:** a point carries everything that makes it; a launched point is a record and is never rewritten.

### 2.5 Running points

**Status:** verified 2026-12-02 with the smoke cell `results/eval_qwen3_14b_smoke_swebench` (Qwen3-14B, SWE-bench,
cap 8, 16 sessions, 20 min wall cap): five arms DONE, 06:35 to 07:19 UTC. The 14B FreeInference pilot (caps 24 and
128) launched 2026-12-02 18:31 UTC (`headline/14B_FreeInference/README.md`).
**Goal:** run a point's methods back to back on wiped SSD stores, each on a fresh boot.
**Runs on:** host (the launcher boots SGLang in the container and the baselines on the host)
**Touches:** the point folder (launcher.log, manifest.txt, inputs.sha256, driver logs), one run folder a method
(`<method>/n<N>_s<seed>/`), `/mnt/ssd` (wiped before each method)
**Takes:** about 1 h a method at the headline's K = 3N (estimate, `EVAL_PLAN.md` §3.1); GPU busy

```bash
# host: run a cell's points in order (absolute paths); watch each point's launcher.log
H=/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $H/points/n24_s0 $H/points/n128_s0 >> $H/runner.log 2>&1 < /dev/null &
```
-> each point's `launcher.log` gets a `LAUNCH` and a `DONE` line a method; stop with the lines in `run_baselines.sh`'s
header. After an interruption, delete the interrupted method's run folder (the launcher refuses to reuse it) and
note it in the cell's README; the same command then resumes with that method.

**Expected result:** every arm `DONE` with 0 errors. Below the knee every session of K finishes before the wall cap;
past it a method may end at the wall cap with fewer (a result of load: at cap 128 the pilot's `tokencake` finished
152 of 384 and the cap cut 14 more between requests, measured 2026-12-03, `headline/14B_FreeInference/README.md`).
The smoke cell
(measured 2026-12-02, `results/eval_qwen3_14b_smoke_swebench/cell_summary.csv`):
- every system: 16 of 16 sessions, 513 requests, 0 errors, cached share 0.964 to 0.965, the same 231 requests in the
  steady third;
- the same pool everywhere: SGLang `max_total_num_tokens=593984`, every vLLM `GPU KV cache size: 593,984 tokens`;
  FlashAttention 3 in all five; context 131,072 with the rope override;
- our arm got its 16 switches (the retention and prefetch banners of campaign 46's arm); the HiCache arm got none (no
  retention banner, next-turn prefetch off);
- mean TTFT 0.104 (ours), 0.108 (SGLang + HiCache), 0.131 (vLLM + LMCache), 0.105 (Continuum + LMCache), 0.124 s
  (TokenCake): at cap 8 nothing spills, so the systems sit close, as the plan expects below the knee.
- the Copilot column, lengths-only, where each prompt re-sends the server's own reply ids
  (`results/eval_qwen3_14b_smoke_copilot`, cap 4, 8 sessions, a 10 min wall cap on purpose, 2026-12-02 14:31 to
  15:33 UTC): every system 94 or 95 requests, 0 errors, cached share 0.943 to 0.944, the same 42 or 43 steady-third
  requests. Five of eight sessions started inside 10 min: one finished and the cap cut four between requests
  (Copilot sessions average 27 min; counted again 2026-12-03, when `cell_summary.py` stopped counting cut sessions
  as finished), so `cell_summary.py` prints WALL CAP for the short cap (NOT CLEAN before 2026-12-03); its 155
  skipped requests are the cut sessions' unsent ones.
**If it differs:** `STOP` names the driver log; an arm stops when over 1 % of its requests failed.
**Expected lessons:** one arm at a time here (port 30000 and the SSD are shared); a multi-GPU host needs §5.1's
launcher.

### 2.6 Summarizing a point

**Status:** done (the scripts); results with the smoke cell; the figure since 2026-12-03 (the pilot's cap 24); both
scripts changed 2026-12-03 for wall-capped runs (cut sessions, first requests); session timing and per-run timelines
since 2026-12-03 (both pilot points)
**Goal:** per method: sessions finished, requests and errors, TTFT over all K and over the steady third, cached share,
slot waits; each session timed from its arrival; a figure of TTFT over the run, one line per
method; and one timeline a run.
**Runs on:** host, CPU only; the figure in the container `sglang_hicache` (it has matplotlib), as the host user
**Touches:** `<point>/cell_summary.csv` and `<point>/session_summary.csv` with `--csv`;
`<cell>/figures/<point>_ttft_over_time.png`, `.pdf` and `.csv`, and `<cell>/figures/<point>_timeline_<method>.png`
**Takes:** about 5 s a point (it reads the trace once a method, for each session's request count); the figure as long

```bash
# host: one table for a point (a path relative to agent_cache/, or a name under results/ for the smoke cells)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/cell_summary.py evaluations/headline/14B_FreeInference/points/n24_s0 --csv
```
-> one row an arm (sessions finished of K, sessions the wall cap cut between requests, sessions started, how the run
ended); `WALL CAP: [...]` names arms that
finished fewer than K sessions before the wall cap, `NOT CLEAN: [...]` arms with errors or fewer than K sessions for
another reason (exit 1), `CHECK: [...]` arms that started sessions out of arrival order (exit 1).

```bash
# host: check every finished run of a cell against its trace (--csv writes <cell>/trace_fidelity_s0.csv)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/trace_fidelity.py evaluations/headline/14B_FreeInference --csv
```
-> one row a run, PASS when all of these hold:
- the replay's options add, recycle, split or mid-start no session;
- each session played at most once;
- each recorded request was sent once, in order, with the trace's prompt length, output length and wait;
- only the wall cap ended sessions short.

FAIL names the first failures (exit 1); RUNNING (a run still going) checks only its requests so far. About 6 s for a
cell. Measured 2026-12-04: all 20 runs of `headline/14B_FreeInference` pass (caps 24, 48, 96 and 128). Since 2026-12-04 the author's
rule is that the replay follows the trace strictly, with no appended or shrunk sessions. The author kept the 3 h wall
cap the same day: sessions still running at the cap stop there.

```bash
# host: the point's TTFT over the run, drawn in the container as the host user (so the files stay the host user's)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_ttft_over_time.py evaluations/headline/14B_FreeInference/points/n24_s0
```
-> prints `wrote .../headline/14B_FreeInference/figures/n24_s0_ttft_over_time.png, .pdf and .csv`; a `findfont`
line about the semibold weight is harmless (the container's font falls back to bold).

```bash
# host: every session timed from its arrival, per method and session group (--csv writes <point>/session_summary.csv)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/session_summary.py evaluations/headline/14B_FreeInference/points/n128_s0 --csv
```
-> one row a method and group (all, the first N, the rest): sessions with a first reply and its median and p90 from
arrival, sessions finished and their median from arrival, finished within 1 and 2 h, the later requests' median TTFT;
"past stop" where over half the group had none by the client's stop.

```bash
# host: one timeline a run of the point, drawn in the container as the host user (about 20 s for cap 128)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B /sgl-workspace/sglang/agent_cache/evaluations/scripts/timeline_point.py evaluations/headline/14B_FreeInference/points/n128_s0
```
-> one line a method, `wrote .../figures/n128_s0_timeline_<method>.png: <requests>, <streams> ...`; for a vLLM-based
method that ran to the wall cap also the requests left without a record (Continuum's placed from its scheduler log:
16 red segments for 8 requests at cap 128).

```bash
# host: the point's compare.png and .csv, drawn in the container as the host user (about 20 s for cap 128)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B /sgl-workspace/sglang/agent_cache/evaluations/scripts/compare_point.py evaluations/headline/14B_FreeInference/points/n128_s0
```
-> a `loaded <method>: {...}` line a method, then `cut: minute 167; common requests 8,865 (246 first, 8,619
returning)` for the pilot's cap 128 (measured 2026-12-03), and `cut: none` when every run ended before the wall cap.

```bash
# host: mean, median and 99th-percentile TTFT by cap over the cell's finished points, drawn in the container
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_ttft_vs_cap.py evaluations/headline/14B_FreeInference
```
-> `caps [24, 48, 96, 128]; wrote .../figures/ttft_vs_cap_s0.png, .pdf and .csv` (2026-12-04); a point joins once every
method of its queue is in its manifest. No footnote (the author's choice): the CSV has the mean, median, 95th and 99th
percentiles, the requests answered and the first requests' count and median, for each method and cap. At cap 128
Continuum's first requests, 2.1% of its requests, lie above its 95th percentile and set its 99th.

```bash
# host: mean, median and 99th-percentile queuing delay by cap, drawn in the container as the host user
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_queue_vs_cap.py evaluations/headline/14B_FreeInference
```
-> `caps [24, 48, 96, 128]; ranges for ['tokencake', 'vllm_lmcache']; wrote .../figures/queue_vs_cap_s0.png, .pdf and .csv`
(2026-12-04). SGLang's queue time comes from ReqTimeStats in server.log, Continuum's from `scheduler_timestamps`, the
other vLLM-based servers' from vLLM's request_queue_time histogram in `metrics_end_vllm.txt` (its mean exact; its
percentiles as ranges, since interpolating within its buckets missed by up to 85 times on the servers with per-request
times). A `STOP` that a histogram's count differs from the client's answered requests means another population.
A `STOP` naming a request with no session means a stream no method recorded on a trace with more than one stream a
session; `compare_point.py` names such a stream only when every record has one stream a session.

**Expected result:** on campaign 46 (a test), it reproduces the client's own mean TTFT, 10.987 s. The 2026-12-03
changes (steady third by play id; a session finished only when all its requests were answered) left the pilot's cap-24
values unchanged; at cap 128 each method's cut sessions' unsent requests equal the client's skipped count (checked).
The figure: four panels over 5-minute bins of send time (mean, median and p99 TTFT, requests sent per second); its
footnote's whole-run numbers come from `cell_summary.py`, so they equal the point's table, and it adds the medians of
each session's first request and of the rest (pilot caps 24 and 128, 2026-12-03).
**If it differs:** `CHECK` means play ids no longer follow arrival order (a client change); the steady third then
needs each session's arrival rank from its trace position. `STOP: <file> changed since <point> was launched` means the
trace, `scripts/replay_programs.py` or `scripts/program_trace.py` differs from the point's `inputs.sha256`, so the
session counts taken through the client's `load_trees` would not match the run; summarize with the files the run used.
**Expected lessons:** the steady third (sessions N to 2N - 1) is the same users in every system, the fair pairing.
In a wall-capped run it counts these sessions' requests up to the cap, including sessions the cap cut; taking only
finished sessions would keep the luckier ones (the pilot's `tokencake` at cap 128: 48.15 s over 801 requests, against
97.59 s over all 4,962). A play record is not a finished session: the client writes one for a session the wall cap
ends between requests too (`scripts/replay_programs.py`, `_abandon`), which first counted the pilot's cap-128
`continuum_lmcache` as 376 finished sessions instead of 302. A session's first request can tell systems apart that
the whole-run numbers mix: at cap 128 `continuum_lmcache` answered first requests after 2,451 s at the median and the
rest after 1.29 s.

## 3. Traps

- **`settings.env` never reaches an SGLang server.** Our design's switches reach our arm only through
  `SWITCHES=evaluations/systems/unified.env` on its queue line; the HiCache baseline runs the same launcher path
  without it, so it keeps the stock policy (§2.4).
- **The pool is the profile's.** The launcher refuses an SGLang line whose `--max-total-tokens` is not the profile's
  `GPU_KV_TOKENS` (§2.1).
- **Rope overrides differ by engine version.** SGLang and vLLM 0.10.2 read `rope_scaling`; vLLM 0.22 and 0.33 read
  `rope_parameters`, set after the config loads, and 0.33 wants `max_position_embeddings` already scaled. The
  profile's flags cover all three, and `check_rope.py` compares the logits (§2.2).
- **Launched points are records.** `make_cell.py` refuses to rewrite a point with a `launcher.log`, and the launcher
  refuses a method's run folder that an earlier attempt left (§2.5).
- **Root-owned run folders.** The SGLang methods' run folders are made in the container, as root; delete one with
  `docker exec sglang_hicache rm -rf /sgl-workspace/sglang/agent_cache/evaluations/...` (§2.5).
- **A stale run folder stops the launch** (review of 2026-12-02, fixed 2026-12-03 after the pilot's runner exited:
  never edit a running bash script). The launcher's checks before the first boot look for a
  `<method>/n<N>_s<seed>/` folder of every method missing from a point's manifest, and refuse `sglang_*` wrapper
  systems in a point, since they do not pass `RUN_PATH` on (`make_cell.py` never writes them); before the fix a stale
  folder stopped the queue only when its method's turn came (`baselines/FROZEN.md`, "A point's checks").
- **The campaign figure tools cannot read a point's manifest.** `scripts/timeline.py`, `campaign_summary.py`,
  `gapclass.py`, `live_timeline.py` and others look for runs two levels above the manifest; a point lists them
  relative to `results/`. For a point use `evaluations/scripts/timeline_point.py` (it resolves the manifest against
  `agent_cache/results` and draws `timeline.py`'s and `c30_baseline_figures.py`'s per-run figures),
  `compare_point.py`, and `cell_summary.py`, `session_summary.py` and `plot_ttft_over_time.py`, which read points
  correctly.
- **Wall cap and read timeout.** `DURATION=10800` stops new requests at 3 h; `--read-timeout 14400` stays above it.
