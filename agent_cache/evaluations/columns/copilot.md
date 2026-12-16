# Column: GitHub Copilot coding agent 2026 (human-paced)

**Status:** converted and profiled 2026-12-02. Not replayed on a GPU.
**A planning record.** The author dropped this column on 2026-12-08 (`EVAL_PLAN.md` D4), so it was never evaluated.
Its traces and raw data (`data/eval/copilot2026*.programs.jsonl.gz`, `data/raw/ghcp_coding_agent_2026/`) are not in
the repository, so the numbers below cannot be rebuilt from a clone alone.
**Trace:** `data/eval/copilot2026.programs.jsonl.gz`: 2,000 sessions, 81,388 requests, 2.5 MB, sha256 `7e0f0c48904a9116c4642edd4fc633415cb052549542ee6cd998d4b7c1fca272`.
Its decompressed content hashes to `6311a140a7027c4a2d8647c99d91fe7c2c34d8473e91bd6e40dd33e58be530f4`. A rerun of the
converter reproduced that content and every stats section; only the gzip header's timestamp differed.
**For `make_cell.py` COLUMNS:** `"copilot": {"trace": "data/eval/copilot2026.programs.jsonl.gz", "rate": 0.089, "max_context": 131072}`.

The author has two decisions to make before this column runs:
1. **The 3 h wall cap does not fit this column.** A few sessions are hours long even with each wait capped at 1,200 s.
   In a replay simulation, 2 to 14 of the K sessions miss 3 h in every seed at N = 48 to 128 (§5).
2. **The prefix rule.** The trace uses the rule the task names, append-only from consecutive prompt lengths:
   1,469 new tokens per request. The provider's warm cache hits imply 3,706 (§6).

## 1. The trace

- **Source.** GitHub Copilot coding agent traces 2026, Azure Public Dataset, release `ghcp-coding-agent-2026`
  (published 2026-10-01), licence CC BY 4.0. Cite Liu et al., "Agentic Coding in the Wild", arXiv:2608.00101.
- **Content.** Visual Studio's Copilot agent mode, non-enterprise users, sampled at a fixed rate, June 1-7 2026 (UTC).
  301,026 sessions, 9,310,255 LLM calls and 37 anonymised models. It holds token counts, provider cache hits and
  millisecond timings: no text, no hashes.
- **Raw data.** `data/raw/ghcp_coding_agent_2026/`:
  - `archives/`: the 7 daily tar.gz files, 3.2 GB in all. Their sha256 match the release API's digests for all 7
    (`archives/SHA256SUMS.local` against `docs/release.json`).
  - `downloaded_data/date=2026-06-0X/`: the extracted archives, 606 shards, whose manifests sum to 301,026 sessions.
  - `docs/`: the dataset page, `schema.json`, `DATASET_CARD.md`, `LICENSE` and the release JSON.
- **Research facts used** (`evaluations/research/traces_models_20261202.json`, first entry):
  - A call's timestamp marks its end, not its start. The authors' `trace_loader.py` reads it the other way.
  - `tool-model` calls are the instant-apply helper inside edit batches.
  - Many sessions are fragments of longer conversations.
  - The end reading agrees with this conversion: only 10 of 4.5M consecutive kept pairs in eligible sessions overlap
    (under 1 s), and 385 of 301,026 sessions overlap by over 1 s.

## 2. Conversion

The converter is `scripts/convert_copilot2026.py`, tested by `scripts/test_convert_copilot2026.py` (8 tests, all pass,
no dataset needed). The output is a "lengths" program-trace/1, like `convert_tracelab.py`'s, read by `program_trace.py`
unchanged.

```
nice -n 15 python3 -I scripts/convert_copilot2026.py --input data/raw/ghcp_coding_agent_2026/downloaded_data \
    --output data/eval/copilot2026.programs.jsonl.gz --sessions 2000 --seed 0 --workers 8
```

This took 2 min 6 s on 8 workers (888 s of CPU). The log is in `data/eval/convert_copilot2026.log` and the stats in
`data/eval/copilot2026.programs.jsonl.gz.stats.json`.

Each session becomes one tree with one stream. The tree's harness is `copilot-vs` and its system is
`["copilot-vs", <main model>]`.
- **Requests:** the main calls that carry tokens, in start order.
  - Dropped: 111,315 `tool-model` calls and 143,798 calls with null tokens (UserCancel 71,110, Failure 40,831,
    Success 22,163, UserFault 9,694). These counts are over all sessions.
- **Timing:** `t` and `dur` come from start = timestamp - duration_ms.
- **Deps and wait:** `deps` is the previous request; `wait` = this start - the previous end, clamped at 0.
- **Output:** `out` = completion tokens.
- **Prefix:** `prefix` = min(prompt, previous prompt + previous output); `append` = the rest of the prompt.
- **Gap:** `gap` is `user` when initiator_type is user, or when the request is the first kept call of a later turn,
  and `tool` otherwise. The second case is 3,282 of 495,381 turn starts (0.66%), plus 22 with an empty initiator. Most
  such turns record no user call at all (43 of the sample's 60; a dropped user call explains only 4), and their waits
  look human (p50 181 s, p90 1,992 s, against p50 151 s after a user call), so `user` is the right label (verifier,
  2026-12-02).
- **Key:** `key` is the name of the longest-running function call in the tool batches before the next request, as
  TraceLab picks the call with the longest latency. 86.6% of requests have one.
- **Extra fields,** which the replay ignores:
  - per request, `cached`: the provider's hit count;
  - per tree: `date`, `start_utc`, `turns`, `n_models`, `resumed` (the first prompt already holds History) and
    `first_init`.

Checks on the written file (`data/eval/copilot2026_checks/invariants.out`):
- every tree passes `check_tree`;
- in every request, prefix <= the previous prompt + output, so the replay never pads a context;
- `LengthPrompts` rebuilds the recorded prompt lengths;
- the largest prompt + output is 130,925 tokens;
- no tree id repeats, and no session id repeats across days.

## 3. Selection

| Of 301,026 sessions | Sessions |
|---|---|
| No kept request | 29,095 |
| One user turn (no think time) | 124,437 |
| A call starting over 1 s before its predecessor ends | 385 |
| Turns out of time order | 15 |
| A request over 131,072 tokens (prompt + output) | 31,669 |
| **Eligible** | **115,425** |

Of the multi-turn, consistent sessions, 78.5% fit 131,072 tokens.

What the 131,072-token filter removes (the verifier's scan of all sessions, 2026-12-02): 31,669 sessions (10.5%) that
hold 37.0% of all kept requests, at 105.9 requests, 11.7 turns, a 6,072 s capped span and a 106K mean prompt a session.
The eligible sessions average 40.0 requests, 5.3 turns, 2,174 s and 49K. So this column is Copilot sessions that never
exceed 131,072 tokens: shorter than the release's long human sessions (all multi-turn sessions: mean context 73,195,
capped span 3,013 s). Cutting each session at its first request over the limit, instead of dropping it, would keep
them (a new file).

The sample is the 2,000 eligible sessions with the smallest blake2b("0|date|session_id"). That is a uniform sample
fixed by seed 0, drawn from all 7 days, and written in key order, so any prefix of the file is itself uniform.
Recorded waits are kept, not rescaled. The table compares the sample with every eligible session (the converter's
stats file):

| | Eligible (115,425) | Sample (2,000) |
|---|---|---|
| Requests per session, mean (p50, p90) | 40.0 (26, 86) | 40.7 (27, 86) |
| User turns per session, mean (p50, p90) | 5.29 (3, 10) | 5.33 (3, 10) |
| Peak context p50 / p90 | 50,471 / 110,153 | 50,755 / 108,930 |
| Prompt, request-weighted mean | 49,153 | 48,863 |
| New tokens / output per request | 1,467 / 469 | 1,469 / 467 |
| Capped span mean (p50, p90, p99) | 2,174 s (1,422, 5,032, 11,725) | 2,146 s (1,439, 4,885, 10,737) |
| Capped span over 1 h / 2 h / 3 h | 18.1% / 4.3% / 1.3% | 17.8% / 4.1% / 1.0% |
| User wait p50 / p90 | 159 s / 1,905 s | 149 s / 1,772 s |
| Tool wait p50 / p90 | 0.66 s / 8.2 s | 0.63 s / 7.8 s |
| Waits that are user / over 300 s / over 1,200 s | 11.1% / 4.3% / 1.7% | 11.0% / 4.1% / 1.6% |
| Resumed (History in the first prompt) | 24.8% | 25.2% |
| More than one model | 11.3% | 10.5% |
| June 1, 2, 3, 4, 5 / 6, 7 (Sat, Sun) | 18.7, 20.1, 20.4, 18.6, 15.5 / 3.3, 3.5% | 18.8, 20.3, 20.5, 16.5, 15.9 / 3.6, 4.5% |

## 4. Profile

`evaluations/scripts/trace_profile.py` on the trace gives `data/eval/copilot2026.programs.jsonl.gz.profile.json`. It
went next to the trace because `evaluations/profiles/` was outside what this step could write. The row below is
within 131,072 tokens, all 2,000 sessions, in §3.2's columns:

| Benchmark | Sessions | Requests per session | Mean context | New tokens per request | Output per request | Waits that are human | Typical wait | Mean span, capped |
|---|---|---|---|---|---|---|---|---|
| GitHub Copilot 2026 | 2,000 | 40.7 | 48,863 | 1,469 | 467 | 11% | human 149 s, tool 0.63 s | 2,146 s |

- **Other profile numbers:**
  - peak context p50 50,755 and p90 109,013;
  - span mean 5,224 s uncapped, p90 14,608 s;
  - one stream per session, no subagents.
- **Within 64K,** where SWE-bench runs: 1,241 sessions, mean context 27,545, capped span 1,376 s.
- **Within 40,960:** 798 sessions.

## 5. lambda_b and what a run would look like

**The rate rule (§3.1).** lambda_b x capped mean span = 1.5 x 128 = 192 sessions offered.
- lambda_b = 192 / 2,146 s = 0.0895 per second, written 0.089 (0.089 x 2,146 = 191 offered).
- The arrival window K / lambda_b is 13.5, 27, 54 and 72 minutes for K = 72, 144, 288 and 384 (derived).

**A server-free simulation of the replay.** Scripts and outputs are in `data/eval/copilot2026_checks/`
(`capbind`, `wallcap`, `options`). The simulation follows `replay_programs.py`'s arrival mode:
- the same seeded order (`"{seed}:order"`, first K);
- the same Poisson draws (`"{seed}:arrivals"`);
- a FIFO cap of N slots;
- each session lasting the sum of min(wait, 1,200 s) + the recorded duration. Real latency under load will be longer.

Result at lambda = 0.0895, seeds 0 to 2:

| N (K) | Cap first full, minute | Arrival minutes at the cap | Steady third starts arriving | Run length | K sessions done by 3 h |
|---|---|---|---|---|---|
| 24 (72) | 4-7 of 12-13 | 50-69% | minute 3.4-6.0 | 2.2-4.3 h | 69-72 |
| 48 (144) | 8-10 of 23-28 | 62-65% | 6.9-9.1 | 3.2-4.3 h | 139-142 |
| 96 (288) | 22-25 of 44-60 | 51-58% | 16.1-17.1 | 4.3-4.9 h | 280-282 |
| 128 (384) | 29-48 of 63-76 | 36-55% | 20.6-24.4 | 4.5-6.0 h | 370-373 |

- **What sets the run length:** a few long sessions, not the server.
  - With zero service time, the N = 128 runs still take 4.2 to 5.6 h.
  - 3 to 5 of the 384 sessions are over 3 h on their own, 2 even with zero service time; the longest is 17,470 s.
    Each has many user turns, every wait capped at 1,200 s.
  - So §3.1's "all K finish in every system" cannot hold under the 3 h wall cap at most caps.
- **The cap binds late.** The rate rule assumes steady state. Spans are heavy-tailed and the window is only about two
  mean spans long, so at N = 128 the cap fills about halfway through arrivals. The steady third (sessions N to 2N - 1)
  starts arriving before the cap is full.
- **Options for the author, measured at N = 128 (`options.out`); none is applied:**
  - **A higher rate fixes the cap, not the run length.** At 0.2/s the cap fills at minute 11-14 and binds in 59-62% of
    arrival minutes. At 0.5/s it fills at minute 4-5 (62-67%; the ceiling is about 2/3, because the first N arrivals
    are the ramp). The run length stays 4.3-5.9 h either way.
  - **Drop sessions whose capped span is over 2 h** (4.1% of the sample).
    - The mean span becomes 1,804 s and the rule's rate 0.106/s.
    - All 384 sessions finish in 2.6-3.0 h in the simulation, which leaves little margin for load.
    - Over 1 h instead drops 17.8%: mean 1,291 s, rate 0.149/s, 1.7-1.9 h.
    - Either way it removes the longest human sessions from the sample, so it would be a new trace file.
  - **Raise this column's wall cap to about 6.5 h** (the simulation's longest run is 6.0 h), or accept cut sessions
    and compare systems on the sessions that finish in all of them.

## 6. The prefix rule

The trace uses the task's rule, append-only from consecutive prompt lengths. Copilot's prompts are not strictly
append-only. Over all eligible sessions' consecutive requests (the stats file, `prefix_check`):

| Shape of a prompt against the previous prompt P and output O | Within a turn (4.0M) | Across turns (0.5M) |
|---|---|---|
| At least P + O (the lengths rule's own case) | 62.8% | 62.7% |
| Between P and P + O | 13.4% | 15.5% |
| Shorter than P (the tail replaced) | 23.5% | 21.0% |
| Under half of P (compaction) | 0.3% | 0.7% |

- **What the lengths rule does with these.** A prompt in the last three rows becomes a prefix of the context with
  `append` 0. That is 37.0% of the sample's requests.
- **Where the provider can check it.** "Warm" means the same model was called under 300 s before: 4.29M pairs. There,
  the provider's cached count against the lengths prefix is p10 0.86, p25 0.97, p50 0.99 and p90 1.00. 88.4% are at
  least 0.9, 1.9% are zero (misses) and 22.1% exceed P + O.
  - So the rule finds the shared prefix nearly everywhere, but the new tokens are a small difference of about 49K-token
    prompts.
- **Mean new tokens per request, sample (eligible):**

| Rule | New tokens per request |
|---|---|
| lengths (this trace) | 1,469 (1,467) |
| warm hits | 3,706 (3,671) |
| warm, counting zero hits | 4,419 (4,358) |
| the provider's count everywhere | 6,058 (6,066) |

  "Warm hits" is `--prefix warm`: the provider's count, capped at P + O, where warm and above 0; lengths elsewhere.
  "The provider's count everywhere" is TraceLab's converter rule. It removes reuse after every pause over 5 minutes,
  the provider's cache lifetime.
- **The rate does not depend on the rule.** Spans do not change with it, so lambda_b is the same under every rule.
- **A warm-rule variant:** the same command with `--prefix warm` and a new output name. It takes about 2 minutes.

## 7. Smaller issues

- **Whole-second timestamps.** 96.4% of sessions' first calls carry whole-second timestamps, against 0.1% of later
  turn starts, so only the first wait of a session can be off, by under 1 s.
- **Model mixing.** 11.3% of eligible sessions use more than one model, and one stream holds them all. Calls by a
  session's other models are 3.2% of requests. Giving each model its own context would raise new tokens per request
  from 1,467 to 1,530 (`copilot2026_checks/models.out`).
- **Resumed sessions.** 24.8% of sessions start with History in the first prompt: their first request prefills an
  earlier conversation.
- **No cross-session sharing.** The provider shows hits on 42-45% of fresh sessions' first calls (research file), but
  lengths content cannot share prefixes across sessions.
- **Recorded durations.** `dur` is the provider's end-to-end time, about 16% of the capped span (2,189 s against
  1,831 s without it, N = 128, seed 0). The rate rule counts it; the replay uses our own latency.
- **Approval waits are labelled `tool`.** 2,536 of the sample's 70,653 tool waits (3.6%) follow a batch with
  auto_continue = false: a person approving a tool run (p50 12 s, p90 132 s, p99 2,155 s). The replay uses `gap` only
  in reports and in the "11% of waits human" figure; dist hints key by tool name, so they are unaffected.
- **Hint tables split by model.** Each tree's system is ['copilot-vs', main model], 24 systems in the file, and the
  replay keys its online wait tables by system. At K = 72, 27 to 28 of the 72 sessions sit in tables of fewer than 10
  sessions; at K = 384, 40 to 49. Every session runs the same Visual Studio harness, and the research mapping said to
  map all models to one. Pooling means a new file with system ['copilot-vs'] (an open decision of the author).
- **Fragments.** Sessions that start with an agent call are 1.4%; the client clock puts 1-2% of sessions outside their
  date (research file). Neither affects the replay, which uses Poisson arrivals.
- **GPU pool.** Contexts average 49K tokens, so a GPU pool of 594K (14B) or 668K (30B-A3B) tokens holds about 12 or 14
  sessions. Most of the N sessions' KV lives off the GPU at every cap.

## 8. The column's settings (decided by the author 2026-12-02)

The author took the three recommended settings ("go with your three Copilot defaults"). Each lives in a derived file;
`copilot2026.programs.jsonl.gz` stays as converted:
- **Run length: sessions with a capped span of at most 1.5 h.** `evaluations/scripts/filter_trace.py --max-span-s 5400`
  keeps 1,836 of the 2,000 sessions (91.8 %); the capped mean span falls from 2,145.5 s to 1,610.0 s, so
  lambda_b = 192 / 1,610 = 0.119 sessions a second. The verifier's server-free simulation finishes every run within
  the 3 h wall cap at every cap and seed at this bound; at 2 h some do not. The cost: the longest 8 % of human
  sessions are out. Other options: a 6.5 h wall cap for this column (all sessions; about +240 H200 and +400 RTX
  GPU-hours, estimate), or the 3 h cap with cut sessions.
- **Prefix rule: the lengths rule** (section 6), as converted: 1,469 new tokens a request. Where the provider's cache was
  warm its hits matched this prefix at median 0.99 (p10 0.86); the gap to its raw counts (3,706 new tokens a request)
  is mostly the provider's own misses, which each system's cache should decide, not the trace.
- **Hint tables: one system, `copilot-vs`** (`--system copilot-vs`): every session runs the same Visual Studio harness
  and the research mapping said to map all models to one; split by model, small tables held 27 of 72 sessions at K = 72.

The file: `data/eval/copilot2026_span90m_vs.programs.jsonl.gz` (sha256 f6968c6a..., stats beside it); all 1,836 trees
pass `program_trace.check_tree`, and the replay's loader keeps 384 at seeds 0, 1 and 2 with none dropped at 131,072.
It is `make_cell.py`'s `copilot` column (rate 0.119, max_context 131072). Changing a setting later means a new file from
`filter_trace.py` (or `convert_copilot2026.py --prefix warm` for the other prefix rule) and a new `COLUMNS` entry; no
cell has run on it beyond the smoke cell `results/eval_qwen3_14b_smoke_copilot` (Qwen3-14B, cap 4, 8 sessions, a
10 min wall cap): all five systems 94 or 95 requests and 0 errors, cached share 0.943 to 0.944, so every backend
returns its reply ids and the re-sent reply is a cache hit; 5 of 8 sessions finished inside the short cap.
