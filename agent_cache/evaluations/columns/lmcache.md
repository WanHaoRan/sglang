# LMCache's agentic traces: the `lmcache` column

The third benchmark column of `EVAL_PLAN.md` §3.2 (D4): LMCache's own agentic benchmark set, automated agents with short
tool waits. This file says what the trace is, how `scripts/convert_lmcache_programs.py` turned it into a program trace,
how the sessions were selected, what `trace_profile.py` measures on it, the arrival rate by §3.1's rule, and the
caveats. Written 2026-12-02 (UTC). Paths are under `/home/wanhr/sglang/agent_cache/` unless they start with `/`. Numbers
are tagged measured (with a source), derived (with the inputs) or estimate.

**A planning record.** The author dropped this column on 2026-12-08 (`EVAL_PLAN.md` D4), so it was never evaluated.
Its trace and raw data (`data/eval/lmcache_agentic.programs.jsonl.gz`, `/home/wanhr/data/lmcache/`) and §6's venv and
rebuild folder (under `/home/wanhr/agent_cache_dev/`) are not in the repository, so the numbers below cannot be rebuilt
from a clone alone. §6.1's venv, with transformers unpinned, is not the one the GAIA and Terminal-Bench converters ran
in: that one is `evaluations/env/converters.lock` (`EVAL_PLAN.md` §4.16.1). §2's duration fit is still in use: those
converters take its constants (`--dur-model 0.742,0.00850,0.0000770`), and they re-derive from the tracked SWE-bench
trace:

```bash
# host: the duration fit on the SWE-bench column's sessions within 64K (stdlib python; under a second)
cd /home/wanhr/sglang/agent_cache && python3 -B -c "
import sys; sys.path.insert(0, 'scripts'); import convert_lmcache_programs as c
m = c.fit_dur_model('data/eval/freeinference_swebench.programs.jsonl.gz', max_context=65536)
print('dur fit:', {k: m[k] for k in ('a', 'b_per_out', 'c_per_new', 'r2', 'requests')})"
```
-> `dur fit: {'a': 0.7421507974489847, 'b_per_out': 0.00850081647146657, 'c_per_new': 7.695737096707984e-05, 'r2':
0.6013, 'requests': 49210}` (checked 2026-12-14). Pass: a, b and c round to the converters' 0.742, 0.00850 and
0.0000770, with R^2 0.6013 over 49,210 requests.

## 0. The short version

- **Trace:** `data/eval/lmcache_agentic.programs.jsonl.gz`, 4,094,073 bytes; its decompressed content has sha256
  `c92a516ad0ed441d0f0cc419d0c3b1823474b572192fbe1d3df818ceed6b11a0` (a second run gave the same; the `.gz` file's own
  hash changes with each write's gzip timestamp). Beside it: `<trace>.stats.json` (the converter's counts),
  `<trace>.profile.json` (`trace_profile.py`) and `data/eval/convert_lmcache.log`.
- **Sessions:** all 767 session ids, 24,880 requests; every session fits 131,072 tokens (measured: largest peak 105,233).
- **Rate:** lambda_b = **1.6 sessions a second** (derived: 192 / 119.64 s, §5).
- **For `evaluations/scripts/make_cell.py`'s `COLUMNS`** (not edited here):
  `"lmcache": {"trace": "data/eval/lmcache_agentic.programs.jsonl.gz", "rate": 1.6, "max_context": 131072}`.
- **Rebuild:** §6; about 4 min on the CPU, GPU idle.

## 1. The trace

- **Source:** `huggingface.co/datasets/sammshen/lmcache-agentic-traces`, CC BY 4.0. Nothing was downloaded: the local
  copy `/home/wanhr/data/lmcache/` (5 parquet shards, 2.37 GB, downloaded 2026-09-22) holds the full message text. The
  research file (`evaluations/research/traces_models_20261202.json`, entry "LMCache agentic traces") found its shards
  byte-identical to the repo at head `6e043b9e`; the converter records each shard's sha256 in the stats (`files`).
- **Content:** one row per LLM call: `session_id`, `model`, `input` (the whole OpenAI-format message list sent: role,
  content, tool_calls, tool_call_id, name), `output_length`, `pre_gap` (seconds from the previous reply's end to this
  call; 0 on a session's first call). No timestamps, durations, token counts or tool schemas.
- **Counts** (measured by this conversion; a session's rows are contiguous):

| Subset | Agent (research file) | Sessions | Calls | Models, sessions |
|---|---|---|---|---|
| SWE-bench Verified | OpenHands | 665 | 23,356 | MiniMax-M2.5 490, Claude Sonnet 4.6 110, DeepSeek V3.1 65 |
| GAIA, levels 2 and 3 | Inspect-style tools | 94 | 1,377 | Claude Sonnet 4.6 94 |
| WildClaw | OpenClaw | 8 | 147 | Claude Opus 4.6 8 |

- **Regime:** automated, no human in the loop. Tool waits p50 0.71 s, p90 1.75 s (measured, §4); the ~0.7 s floor of
  every bash call is OpenHands overhead (research file). Pressure on host memory and SSD has to come from concurrency
  times context, not from idle time.

## 2. Conversion

`scripts/convert_lmcache_programs.py` (new) writes `program-trace/1` with `blocks` content, the format
`scripts/program_trace.py` defines and `scripts/replay_programs.py` reads, as `convert_freeinference.py` does. Its
module docstring states the rules; the counts are measured, from `<trace>.stats.json`:

| Field | Rule | Counts |
|---|---|---|
| tree | one per session id; `harness` the subset (`swebench`, `gaia`, `wildclaw`), `system` [subset, model], `scope` `lmcache` for every tree, `midrun_start` when the first call already holds assistant turns | 767 trees, 137 mid-run starts |
| stream, deps | one stream: the calls in recorded order, each depending on the one before | 24,880 requests |
| prompt | each call's messages rendered with Qwen3-30B-A3B-Instruct-2507's chat template, generation prompt added, and tokenized; 16-token blocks with chained ids numbered by first appearance; `tail` the partial last block; `base`/`keep`/`new` a delta against the earlier call sharing the longest prefix (the predecessor, the 8 calls before it, or the call whose message list it extends) | 635,119,626 prompt tokens, 27,091,194 of them new; 1,288,438 distinct blocks |
| wait | `pre_gap`, with the timeout cluster dropped (below) | 7 zero waits, all in the interleaved WildClaw session (its second context's start and 6 switches): unknown rather than zero |
| gap | `tool` after the first call, `null` on it | 24,113 tool waits |
| out | `output_length` (at least 1) | 5,254,918 output tokens |
| key | the reply's first tool call: the tool and the first word of its command, as `gap_hints.reply_key`, read from the first later call that extends this one | 18,463 text calls (`<function=...>`), 3,833 native calls, 36 replies without a call (null), 1,779 rejected replies (1,723 keep the tool their error names, e.g. `execute_bash`; 56 name none: null), 769 last calls of a chain (null) |
| t, dur | synthesized (below) | mean dur 2.62 s a call |

**The 300 s timeout cluster: dropped, not capped.** Of the 84 recorded gaps of 60 s or more, 73 end 0.5 to 11.4 s past a
multiple of 300 s, all in MiniMax-M2.5 SWE-bench sessions and after file views, shell commands or rejected calls: an API
timeout and retry counted into `pre_gap` (research file; the dataset does not say how `pre_gap` was captured). The
converter removes the whole multiples of 300 s from a gap that ends within 15 s past one, keeps the remainder as the
wait, and stores the removed seconds in the request's `timeout_s`:
- 73 waits in 57 sessions: 70 of 300.5 to 302.8 s (300 s removed), 2 of 601.6 and 602.3 s (600 s), 1 of 1,511.4 s
  (1,500 s); 23,700 s in all, 30.9 s a session on average (measured).
- Kept as recorded: the other 11 gaps of 60 to 131 s, real tool runs (5 pip installs, 3 GAIA python fetches, 2 GAIA
  curl calls, 1 WildClaw process poll; measured), and nothing else over 60 s.
- After cleaning: waits p50 0.708 s, mean 1.10 s, p99 10.0 s, max 131.5 s (measured, `converted.wait_s`).

**The chat template.** Both models have the same tokenizer (`tokenizer.json` sha256 `aeb13307...`, measured on both
snapshots); their chat templates differ. Qwen3-30B-A3B-Instruct-2507's renders message content verbatim, as the harness
sent it. Qwen3-14B's strips the `<think>` blocks of assistant turns before the last user message; MiniMax sessions,
whose tool results come back as user messages, then lose all their reasoning from the history: the last calls of 30
MiniMax sessions are 12.7 % shorter under it (1,024,644 against 1,173,988 tokens; measured). The replay sends token ids
built from block ids, so this one trace serves both models at the token counts the harness sent.

**Durations: synthesized.** The dataset records none. The converter sets
`dur = 0.742 + 0.00850 x out + 0.0000770 x new tokens` seconds, fit by least squares to the 49,210 recorded durations
of the SWE-bench column's 942 sessions within 64K (`data/eval/freeinference_swebench.programs.jsonl.gz`; R^2 0.60;
measured), so both columns' spans are in the same recorded-provider seconds; `t` follows from waits and durations. The
replay in arrival mode never sleeps on them; only the span, and with it lambda_b (§5), reads them. The synthesized mean
is 2.62 s a call against 2.35 s recorded on the SWE-bench column: LMCache's calls carry 211 output and 1,089 new tokens
on average, the SWE-bench column's 183 and 587.

**Checks** (measured 2026-12-02):
- Tokenizing: the converter splits the rendered text at the tokenizer's 26 added tokens and encodes each piece once per
  session; every 10th call (2,488) was also encoded whole: 0 differences.
- Token prefixes: of the 24,105 calls whose message list extends their predecessor's, 22,319 repeat its tokens whole and
  1,786 stop 1 to 4 tokens short: the 1,779 rejected replies (the next call replaces the generation prompt) and 7
  WildClaw replies that open with a blank line, which BPE merges with the generation prompt's newline. The other 8 calls
  belong to the interleaved WildClaw session: its second context's first call, 6 switches between the two contexts, and
  1 call (the 34th) whose history was rewritten after its first two messages.
- Block ids: none sits at two positions; `program_trace.check_tree` passes on all 767 trees.
- The replay: `replay_programs.load_trees` keeps all 767 at `--max-context 131072`; `BlockPrompts` rebuilt 1,333 calls
  of 40 sessions at their recorded lengths, with each kept prefix repeated on the wire.
- Determinism: two further runs wrote the same decompressed content, the last with the converter's final text
  (sha256 `497d70c7868520ff5c7249443a792ead3b072c68c71d337b05b1a4d26236b519`; the 06:28 run differed only in a
  docstring).
- Unit tests: `scripts/test_convert_lmcache_programs.py`, 11 tests (§6.4).

## 3. Selection

Every session is kept: peaks (prompt plus output, the replay's `--max-context` measure) p50 35,757, p90 51,871, max
105,233 tokens (measured, profile and stats). The replay's loader drops none at 131,072, 17 at 65,536 and 243 at 40,960
(measured with `replay_programs.load_trees`). A run replays the first K = 3N sessions of the seeded order (§3.1); K is
at most 384 against 767, so arrival mode never runs out. Seed 0 draws (measured, the same loader):

| N | K | SWE-bench | GAIA | WildClaw |
|---|---|---|---|---|
| 24 | 72 | 65 | 7 | 0 |
| 48 | 144 | 127 | 17 | 0 |
| 96 | 288 | 250 | 35 | 3 |
| 128 | 384 | 333 | 48 | 3 |

## 4. Profile

`evaluations/scripts/trace_profile.py` at 131,072 tokens (measured 2026-12-02, `<trace>.profile.json`), with the
SWE-bench column at its 64K for comparison (`evaluations/profiles/freeinference.json`):

| | Sessions | Calls a session, mean / median | Peak context p50 / p90 | Mean prompt, request-weighted | New tokens a call | Output a call | Tool wait p50 / p90 | Capped span mean (p50) |
|---|---|---|---|---|---|---|---|---|
| LMCache, all | 767 | 32.4 / 34 | 35,757 / 51,871 | 25,527 | 1,089 | 211 | 0.71 / 1.75 s | 120 s (119) |
| its SWE-bench | 665 | 35.1 / 38 | 36,941 / 52,537 | 26,502 | 1,055 | 212 | 0.71 / 1.27 s | 124 s (127) |
| its GAIA | 94 | 14.6 / 15 | 21,724 / 40,604 | 9,817 | 1,599 | 181 | 2.18 / 6.58 s | 86 s (76) |
| its WildClaw | 8 | 18.4 / 23 | 19,178 / 71,985 | 17,804 | 1,769 | 338 | 0.21 / 8.71 s | 114 s (97) |
| FreeInference SWE-bench, the first column | 942 | 52.2 / 47 | 29,329 / 55,050 | 21,851 | 587 | 183 | 0.77 / 4.14 s | 256 s (178) |

- The LMCache spans hold 34.6 s of waits and 85.0 s of synthesized durations a session on average (derived from the
  trace); no wait reaches the 1,200 s cap, so capped and uncapped spans are equal.
- Sharing across sessions: in file order, 32.5 % of all prompt tokens are a prefix an earlier session already sent
  (measured, `converted.prompt_share_held_by_earlier_sessions`), against 5.2 % on the SWE-bench column (measured with
  `convert_freeinference.describe`). 555 sessions share the OpenHands system prompt and 160 SWE-bench instances appear
  in 2 to 4 sessions (research file).

## 5. The arrival rate

§3.1's rule: lambda_b x the capped mean span = about 1.5 x 128 = 192 sessions offered.
- Capped mean span S = 119.64 s (derived: the mean over the 767 sessions of the sum over their calls of
  min(wait, 1,200 s) + dur, as `trace_profile.py`'s `span_capped`, which prints it rounded to 120).
- lambda_b = 192 / 119.64 = 1.605, rounded to **1.6 sessions a second** (derived); it offers 1.6 x 119.64 = 191
  sessions.
- Arrivals of K sessions take K / 1.6 s: 45 s at N = 24, 90 s at 48, 180 s at 96, 240 s at 128 (derived), against
  8.5 min at N = 128 on the SWE-bench column (0.75 a second, span 256 s).

How much lambda_b rests on the synthesized durations and the timeout rule (derived from the trace):

| Span model | S | lambda_b = 192 / S |
|---|---|---|
| As converted: waits plus the fit durations | 119.6 s | 1.6 |
| Waits only (dur = 0) | 34.6 s | 5.55 |
| The fit durations, timeouts kept (each restored wait capped at 1,200 s) | 150.1 s | 1.28 |

The sessions' durations on the H200 are unclear until the pilot (`EVAL_PLAN.md` §4.1) measures them. A server slower
than the fit only lengthens sessions, which offers more than 192 and makes the caps bind harder at 1.6.

## 6. Rebuild

These steps made the trace on 2026-12-02. The trace is pinned: the converter refuses to overwrite an existing output, so
a rebuild writes another name and is compared by its content hash (§6.2).

### 6.1 An environment with pyarrow and transformers

**Status:** done 2026-12-02, in this session's scratchpad, which a reboot wipes; recreate it with the commands below
**Goal:** a Python that can read the parquet (pyarrow) and render the chat template (transformers, jinja2); the host's
`python3` has neither.
**Runs on:** host
**Touches:** a new venv folder, `/home/wanhr/agent_cache_dev/venv_lmc`; the uv cache (read only)
**Takes:** seconds (measured: offline install from the uv cache); GPU idle

```bash
# host: a Python 3.12 venv with pyarrow, transformers and jinja2 from uv's cache (no network)
uv venv --offline --python 3.12 /home/wanhr/agent_cache_dev/venv_lmc && \
  uv pip install --offline -p /home/wanhr/agent_cache_dev/venv_lmc/bin/python pyarrow transformers jinja2 numpy
```
-> prints `Installed <n> packages` and a `+` line per package; pass: `pyarrow`, `transformers` and `jinja2` among them.

**Expected result:** pyarrow 26.0.1, transformers 5.24.0, tokenizers 0.23.3, jinja2 3.1.6 (measured 2026-12-02).
**If it differs:** "not found in the cache" (offline): install with network, or run in the sglang container, which has
both (`scripts/convert_lmcache.py` ran there).
**Expected lessons:** transformers 5 does not pull in jinja2, which `apply_chat_template` needs.

### 6.2 Convert

**Status:** done 2026-12-02, 06:28 to 06:31 UTC
**Goal:** the column's pinned trace and its stats.
**Runs on:** host, CPU only
**Touches:** writes `data/eval/lmcache_agentic.programs.jsonl.gz` and `<trace>.stats.json` (new; never overwritten) and
`data/eval/convert_lmcache.log`; reads `/home/wanhr/data/lmcache/*.parquet`, the Qwen3-30B-A3B-Instruct-2507 snapshot's
tokenizer and the SWE-bench column (the duration fit)
**Takes:** 3 min 12 s and 1.2 GB of memory (measured); GPU idle

```bash
# host: the conversion (nice 15: check boots may share the box); prints its stats into the log at the end. The 2026-12-02
# run used a scratchpad venv, which a reboot wipes: create the venv of §6.1 first and use its python here
cd /home/wanhr/sglang/agent_cache && nice -n 15 /home/wanhr/agent_cache_dev/venv_lmc/bin/python -I \
  scripts/convert_lmcache_programs.py \
  --input /home/wanhr/data/lmcache \
  --tokenizer /home/wanhr/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe \
  --output data/eval/lmcache_agentic.programs.jsonl.gz > data/eval/convert_lmcache.log 2>&1
```
-> prints nothing; while it runs, `data/eval/lmcache_agentic.programs.jsonl.part.gz` grows; Ctrl-C stops it and leaves
that part file to delete.

```bash
# host: a rebuild into a new folder, compared with the pinned trace by content hash
mkdir -p /home/wanhr/agent_cache_dev/lmcache_rebuild && cd /home/wanhr/sglang/agent_cache && \
  nice -n 15 /home/wanhr/agent_cache_dev/venv_lmc/bin/python -I scripts/convert_lmcache_programs.py \
  --input /home/wanhr/data/lmcache \
  --tokenizer /home/wanhr/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe \
  --output /home/wanhr/agent_cache_dev/lmcache_rebuild/lmcache_agentic.programs.jsonl.gz > /dev/null 2>&1 && \
  echo "pinned:  $(python3 -c "import json; print(json.load(open('data/eval/lmcache_agentic.programs.jsonl.gz.stats.json'))['out_content_sha256'])")" && \
  echo "rebuild: $(python3 -c "import json; print(json.load(open('/home/wanhr/agent_cache_dev/lmcache_rebuild/lmcache_agentic.programs.jsonl.gz.stats.json'))['out_content_sha256'])")"
```
-> prints two labelled hashes; pass: both `c92a516a...6b11a0`, when run on 2026-12-02 (the header carries the day).
Printing nothing means the conversion failed: rerun it without `> /dev/null` to see its stats or its STOP line.

**Expected result:** in the stats: `"kept": 767`, `"mismatches": 0`, `"unchained_ids": 0`, `"requests": 24880`,
`"requests_with_timeout_removed": 73` (measured 2026-12-02); exit status 0.
**If it differs:** `STOP: ... exists`: that output is pinned, write another name. Exit status 1 with `STOP: piecewise
tokens differ`: the tokenizer or transformers version changed how text splits; check `verified_whole` and `mismatches`.
A different content hash on another day: the header's `created` date; compare the trees, not the header.
**Expected lessons:** the conversion is deterministic; block ids are numbered by first appearance in file order, so a
different input order renumbers them without changing what is shared.

### 6.3 Profile

**Status:** done 2026-12-02
**Goal:** the numbers of §4 and the span behind §5.
**Runs on:** host
**Touches:** writes `data/eval/lmcache_agentic.programs.jsonl.gz.profile.json`
**Takes:** under a second (measured 2026-12-02: 0.32 s); GPU idle

```bash
# host: trace_profile.py on the trace (stdlib python)
cd /home/wanhr/sglang/agent_cache && nice -n 15 python3 -B evaluations/scripts/trace_profile.py \
  data/eval/lmcache_agentic.programs.jsonl.gz --out data/eval/lmcache_agentic.programs.jsonl.gz.profile.json > /dev/null && \
  echo "span_capped_s_mean at 131072: $(python3 -c "import json; print(json.load(open('data/eval/lmcache_agentic.programs.jsonl.gz.profile.json'))['by_limit']['131072']['all']['span_capped_s_mean'])")"
```
-> prints `span_capped_s_mean at 131072: 120`; pass: 120.

**Expected result:** 767 sessions at 131,072, 750 at 65,536, 524 at 40,960; the numbers of §4 (measured 2026-12-02).
**If it differs:** another span: the trace or `trace_profile.py` changed.
**Expected lessons:** `trace_profile.py` rounds the span; §5 uses the unrounded 119.64 s.

### 6.4 Unit tests

**Status:** pass 2026-12-02
**Goal:** the converter's rules on synthetic sessions, with no dataset: deltas, interleaved contexts, keys of native,
text and rejected calls, the timeout rule, durations, the fit, shared ids across sessions, and the tokenizer's pieces.
**Runs on:** host
**Touches:** read-only (temporary files)
**Takes:** about 2 s; GPU idle

```bash
# host: the tests under the stdlib python (the real-tokenizer test skips), then under the venv (all run)
cd /home/wanhr/sglang/agent_cache/scripts && python3 -B -m unittest test_convert_lmcache_programs && \
  /home/wanhr/agent_cache_dev/venv_lmc/bin/python -B -m unittest test_convert_lmcache_programs
```
-> prints `Ran 11 tests ... OK (skipped=1)`, then `Ran 11 tests ... OK`; pass: both OK.

**Expected result:** as above (measured 2026-12-02).
**If it differs:** a failing real-tokenizer test: the tokenizer splits text differently from the converter; §6.2's
check would stop on it too.
**Expected lessons:** none.

## 7. Caveats

- **Synthesized durations set lambda_b.** With durations at 0, the same rule gives 5.55 a second (§5). The fit borrows
  FreeInference's provider speed (R^2 0.60).
- **One scope: LMCache's home turf.** Every session shares block ids with every other, so the replay's caches see the
  32.5 % cross-session prefix share that the dataset has, against 5.2 % on the SWE-bench column (§4). That favors
  prefix caching across sessions, LMCache's strength. Among the sessions a run replays (seed 0, K = 384, arrival order)
  the share is 29.4 %, and 27.5 points of it lie in the first 9,600 tokens, the OpenHands system prompt of about 7.8K
  tokens; longer shared prefixes from repeated instances are 1.9 % (measured by the verifier, 2026-12-02). A hot
  system prompt like that is likely held on the GPU by every system (reasoning, not measured). Sessions with no sharing would need a per-session scope: a new
  file, as this one is pinned.
- **The mix is MiniMax.** MiniMax-M2.5 on SWE-bench is 490 of 767 sessions and 18,540 of 24,880 calls.
- **Missing tool schemas.** The 212 sessions with structured tool calls (Sonnet SWE-bench 110, GAIA 94, WildClaw 8)
  were sent API tool schemas the dataset lacks, so their prompts here are short of what those models received (research
  file: the Sonnet OpenHands system prompt has 12.9K characters, the MiniMax and DeepSeek one 29.4K with the tool
  descriptions in its text).
- **Mid-run starts.** 137 sessions begin with a first call that already holds earlier turns (a median of 26 assistant
  turns, research file): a large cold first prefill.
- **Rejected replies.** 1,779 calls' replies were malformed calls that OpenHands dropped (research file). The next
  prompt is exact (blocks content), but the key is tool-level (`execute_bash`) and the following wait is the harness's
  turnaround.
- **The 50-call stop.** 228 SWE-bench sessions stop at exactly 50 calls: a harness cap or the dataset's window,
  unresolved (research file; `scripts/gap_hints.py`, `CALL_CAP`).
- **The interleaved WildClaw session** (`wildclaw__01_Productivity_Flow_task_1_arxiv_digest__claude`): one stream in
  recorded order, each call based on its own context; the 7 gaps where its second context starts and where it switches
  are 0 in the dataset, so unknown, and its 34th call rewrites the history after the first two messages.
- **The timeout rule.** Kept, the cluster would add 30.9 s to the average session and lower lambda_b to 1.28 (§5).
- **The dataset card's counts** (787 sessions; 669, 85, 10) do not match the data (767; 665, 94, 8); the research file
  reads the card as describing another build.
