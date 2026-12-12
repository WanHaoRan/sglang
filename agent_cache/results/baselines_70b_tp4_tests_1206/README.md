# Tests beside the baselines' check boots: Llama-3.3-70B at TP 4 (2026-12-08)

Not official checks. The check boots of `evaluations/RTX_70B_HANDOFF.md` §3.8 and §3.9 (the record:
`evaluations/rtx70b/LOG.md`) left four questions open; each test here answers one, for the author's decisions at the
end. No baseline was changed for them: no source, venv, frozen copy, start script, check script or profile was
edited. The tests differ from the official checks only in the knobs and environment variables each section names,
and the LMCache kernels rebuilt for sm_120 load from outside the frozen venv, through `PYTHONPATH`. The kernel
follow-ups answer a question the author raised after them: whether Continuum on FlashAttention 2 serves
`continuum_lmcache` and is level with the row; they boot Continuum through copies of its start script and the check
runner (`kernels/`).

How they ran: `bash results/baselines_70b_tp4_tests_1206/run_tests.sh l1 w60 lmc120 pool` from
`/home/wanhr/sglang/agent_cache` on the host, from 2026-12-08 01:58:16Z (20:58 ET on 12-07), on GPUs 0 to 3, each test
after the GPUs read under 100 MiB and port 30000 was free, in LOG.md §3.8's launch environment (the docker shim on
`PATH`, `HF_HUB_OFFLINE=1`, `CPATH` for the Python headers; `CUDA_HOME` 12.9 for Continuum's launches only). The
driver's output is `tests_driver.log`; each test's run folder is named in its section. Two follow-ups to lmc120 ran
after it, from 02:29:34Z (`run_tests.sh lmc120h lmc120lwh`, output `tests_driver_followup.log`), and a third after
those, from 03:00:29Z (`run_tests.sh lmc120lwp`, output `tests_driver_followup2.log`). A fourth driver ran
`run_tests.sh kfa2lvl kfa2 kfilvl` from 04:26:56Z (output `tests_driver_kernels.log`; section "Kernel follow-ups",
which names what ran beside it). Since the box's restart GPUs 0 to 3 are other physical GPUs than LOG.md §3.1's four
(other UUIDs at the same bus ids; LOG.md, 2026-12-08), so a time here and one from §3.8 or §3.9 come from different
GPUs of the same model.

Beside the tests ran light work and no other GPU job. A read-only check of LOG.md's claims (75 agents reading files,
listing binaries with `cuobjdump` and hashing files, nearly all their commands under `nice -n 19 ionice -c3`, no GPU)
ran from 02:06:18Z to 02:39:04Z, and a second round of it, over this README and LOG.md, from 02:54:35Z past the tests'
end (journals `wf_9a997e3c-8e2` and `wf_41219df9-4f5` under
`~/.claude/projects/-home-wanhr-sglang/7e68a8df-f4a3-4b79-b1ad-e9037e631e0e/subagents/workflows/`). The session's own
work: reads of logs and code; edits of LOG.md and this README; at 02:02Z, during l1's weight loading, a download of
LMCache 0.3.6's sdist and a CPU-only `import torch` (`CUDA_VISIBLE_DEVICES=`); loops that read the Continuum
processes' `/proc/<pid>/maps` every 15 s (02:06:48Z to 02:18:52Z, 02:29:33Z to 03:00:27Z and 03:00:20Z to 03:04:36Z);
and one `nvidia-smi` query of GPU 0's total memory at 02:22:11Z, during the pool test's `vllm_lmcache` boot. Between
two drivers, with no server up, one more query read the GPUs' identity at 03:00:20Z (LOG.md, 2026-12-08). During
lmc120lwp's boot the session also searched the checkout for the old GPU ids with `grep -r` (03:01:23Z and 03:01:27Z,
not under `nice`). The box's own timers ran as usual (`journalctl`): `sysstat-collect` every 10 min,
`systemd-tmpfiles-clean` at 02:01:41Z, and `apt-news`, `esm-cache`, `packagekit` and `fwupd-refresh` from 02:32:20Z.
The TTFTs here were taken beside that work, not on a quiet box.

| Test | Question | Answer |
| --- | --- | --- |
| l1 | Is LMCache's L1 checked by `vllm_lmcache`'s `l1_cpu` stage? | Not at 60 GB: L1 evicts at 0.80, before the stage's 56.3 GB. At 90 GB: `PASS`, served from L1 in 0.373 s. |
| w60 | Does TokenCake keep a stalled session at TP 4? | Yes, given a wait longer than the fill: 20,000 of 20,528 cached with its signals (0.234 s), 0 without (4.674 s). |
| lmc120 | Does `continuum_lmcache` run with LMCache's kernels rebuilt for sm_120? | The kernels run, but every lookup finds 0 at TP 4: the chunk hashes are seeded per process. `FAIL: 3 of 5`. |
| lmc120h | ... and with `PYTHONHASHSEED=0`? | The lookups hit, and every restore DIFFERs (0.44 to 0.76): the layout blocker. `FAIL: 2 of 5`. |
| lmc120lwh | ... and in LMCache's layerwise mode? | Whole blocks come back from the CPU tier (`l1_cpu` equal to warm, 0.0 at the check's 4 decimals), but slower; a restore from the SSD kills the engine (`KeyError`), so the check printed no `l2_ssd` verdict and no `PASS`/`FAIL` line. |
| lmc120lwp | ... and with a prompt that ends inside a 16-token KV block? | No: warm DIFFERs from cold (0.53) and `l1_cpu` from warm (0.63); inside a block the copy uses FlashAttention's token order. `FAIL: 2 of 4`. |
| pool | Do the vLLM-family systems boot at the sweep's 615,808 tokens and 131,072 context? | Yes, all four, with 12.1 to 13.3 GiB a GPU free at idle. |
| kfa2lvl | Does `continuum` run on FlashAttention 2, vLLM 0.10.2's own pick on sm_120, and is it level? | Yes: `PASS: 4 of 4`, recompute 4.645 s against FlashInfer's 4.595 s on the same GPUs (1.011); the first request compiles FA2 (cold 30.257 s). |
| kfa2 | Does `continuum_lmcache` pass on FlashAttention 2, set up as on the H200? | Yes: `PASS: 5 of 5`, lookups 20,000, `l1_cpu` (0.090 s) and `l2_ssd` (19.266 s) equal to warm (0.0). |
| kfilvl | §3.9's `continuum` row again, on FlashInfer, on today's GPUs | `PASS: 4 of 4`, recompute 4.595 s (§3.9: 4.591 s, on the GPUs before the restart). |

## l1: vLLM + LMCache's L1 tier, at 90 GB

**Question.** The official check's `l1_cpu` stage was served from the SSD (LOG.md §3.8, second run): is LMCache's L1
too small for the stage, or does the stage not reach L1 at all?

**Why it could be too small.** By the stage's request LMCache holds the prompt, its extension and the filler in whole
256-token chunks: 19,968 + 2,048 + 149,760 (nine 16,384-token filler requests and one of 2,544) = 171,776 tokens, at
327,680 B a token for all four ranks (80 layers x 8 KV heads x 128 x 2 x 2 B): 56.3 GB.
LMCache 0.5.7's L1 evicts once it is 0.80 full (`trigger_watermark: float = field(default=0.8)`,
`lmcache/v1/distributed/config.py:444` in `baselines/vllm_lmcache/.venv`), so the profile's
`CHECK_LMCACHE_L1_GB=60` keeps about 48 GB before it evicts the oldest chunks, the prompt's first. The official run's
`lmcache_server.log` shows it: `L1 memory usage 0.80 above watermark 0.80; triggering eviction.` at 06:35:23Z
(`results/20261206_063130_vllm_lmcache`). It is not TP 4's doing: the 14B's check on the H200 at TP 1 (L1 30 GB for
163,840 B a token, the same ratio) served its `l1_cpu` stage from the SSD too, `78/78 retained keys (0 L1, 78 L2)`
(`results/20261202_062634_vllm_lmcache/lmcache_server.log`; `evaluations/checks/qwen3_14b/vllm_lmcache.log`).

**What ran.** The official check's command for `vllm_lmcache` with `HOST_GB=90` in place of 60 (`run.txt`:
`host_gb=90 (83.82 GiB)`; the server: `now total is 85888 MB / 85888 MB`), the same stages (`l1_cpu:150000:cached`,
`l2_ssd:400000:cached`), `SSD_CAP_GB=200`, the SSD wiped first. Run `results/20261208_015816_vllm_lmcache`,
`check_l1at90.json`.

**Result: `PASS: 5 of 5 checks passed`, and `l1_cpu` was served from L1.**

| Stage | Cached | TTFT (s) | First-token logprobs | Moved by the request |
| --- | --- | --- | --- | --- |
| cold | 0 | 4.974 | | |
| warm | 19,984 | 0.077 | equal to cold (0.0281) | |
| extend | 20,000 of 22,064 | 1.875 | | |
| `l1_cpu` (after 150,000 filler tokens, 45 s) | 19,968 | **0.373** | equal to warm (0.05; tolerance 0.25) | `lmcache_mp_lookup_hit_l1_tokens_total` +19,968 |
| `l2_ssd` (after 400,000 filler tokens, 126 s) | 19,968 | **5.115** | equal to `l1_cpu` (0.0; tolerance 0.02) | `lmcache_mp_l2_load_completed_requests_total` +1, `lmcache_mp_lookup_hit_l2_tokens_total` +19,968 |

The 400,000-token fill (131 GB) pushed the prompt out of L1, as it should: `L1 memory usage ... triggering eviction.`
9 times (02:06:56Z to 02:08:49Z) in this run's `lmcache_server.log`. The SSD tier evicted too, once:
`L2 usage 0.80 above watermark 0.80; triggering eviction.` at 02:08:34Z. The check stores 571,648 tokens in whole
chunks, 187.3 GB, against `SSD_CAP_GB=200`, which LMCache starts to evict at 160 GB. The prompt stayed on the SSD
(`312/312 retained keys (0 L1, 312 L2)`); which chunks L2 evicts first is not established here, so a longer fill or a
smaller cap could make the `l2_ssd` stage recompute. In the official run the `l1_cpu` stage took 4.687 s (from the
SSD) and `l2_ssd` 4.895 s.

What the stages compare (`baselines/common/check_server.py:186-189`): a tier's stage is held to 0.02 only against an
earlier result with the same cached count, otherwise to warm at 0.25. LMCache restores whole 256-token chunks (19,968)
and vLLM's GPU cache 16-token blocks (19,984), so `l1_cpu` meets warm at 0.25 (0.05 here), and the 0.02 comparison is
`l2_ssd` against `l1_cpu`: an SSD restore against an L1 restore. No stage compares LMCache's restored KV with the GPU's
at 0.02, in this test or the official check.

**What it means.**
- The 70B's check needs `CHECK_LMCACHE_L1_GB` of at least about 71 (56.3 GB / 0.80 = 70.4); 90 works. The upper bound
  is the `l2_ssd` stage's: its filler, 131.03 GB in whole chunks (399,872 tokens), must still push the prompt out of
  L1, so L1 must stay under about 164 GB (131.03 / 0.80 = 163.8; derived, untested). The profile's 60 makes the
  official check's `l1_cpu` stage a second SSD stage (both moved `lookup_hit_l2_tokens` +19,968 and
  `l2_load_completed_requests` +1, and not `lookup_hit_l1_tokens`: `check_llama3_3_70b.json` of
  `20261206_063130_vllm_lmcache`). This is §3.8's last "If it differs" case, with another cause than the one it names:
  `host_gb=60 (55.88 GiB)` did reach the server (its `run.txt`).
- LMCache's SSD tier restores 20,000 tokens no faster than recomputing them on this box: 5.115 s against 4.974 s cold
  (6.54 GB from `/mnt/ssd` with O_DIRECT, about 1.3 GB/s). HiCache's `ssd` stage restored a prompt of the same size
  in 2.428 s (LOG.md §3.9). A fact about the baseline as released, not a fault of the check.

## w60: TokenCake's session check with a 60 s wait

**Question.** §3.9's session check (`--wait-s 10`) found 0 of 20,528 cached at turn 1, and TokenCake's counters showed
it never chose to save (no `selected` decision; LOG.md §3.9). Does its CPU preservation fail at TP 4, or did the stall
end before the fill raised GPU usage to where TokenCake saves (0.60)? At this box's prefill rate (3,200 to
4,800 tok/s: TokenCake's `Avg prompt throughput` lines, every 10 s during the fill, `server.log:192-196` of the w60
run with the signals and `:191-196` of `20261206_072101_tokencake_offload-agent`) the 128,000-token fill takes about
30 s; on the H200 (Qwen3-30B-A3B, a mixture-of-experts model, at TP 1, run
`results/20261121_184959_tokencake_offload-agent`) it took 4.9 s, inside the 10 s.

**What ran.** §3.9's command with `--wait-s 60` in place of 10, the rest as written (`GPU_KV_TOKENS=100000 CTX=65536
HOST_GB=30`, `--prompt-tokens 20000 --fill 8x16000`); then the same with `--backend-opt events=off`, the control
`check_session.py` names: no `stall_started`/`stall_finished` signals, so TokenCake has no stall to act on. Runs
`results/20261208_020903_tokencake_offload-agent` (`check_session70b_w60_on.json`) and
`results/20261208_021150_tokencake_offload-agent` (`check_session70b_w60_off.json`).

**Result: with the signals, turn 1 found 20,000 of 20,528 cached, from CPU memory.**

| | Turn 1 cached | Turn 1 TTFT (s) | Turn 0 TTFT (s) | Fill TTFT max (s) | TokenCake |
| --- | --- | --- | --- | --- | --- |
| signals on | 20,000 of 20,528 | 0.234 | 4.888 | 30.169 | `selected` 1, `saved_blocks` `completed` 1,250, `cpu_hit_tokens` +20,000 |
| signals off (control) | 0 of 20,528 | 4.674 | 4.828 | 30.179 | no decision, nothing saved; `lifecycle` `expired` +1 |
| §3.9 as written (10 s, on) | 0 of 20,528 | 24.467 | 5.131 | 30.585 | no `selected`, nothing saved |

With the signals, both events answered 200 (`stall_started` ... `"state":"active"`, `stall_finished` ...
`"disposition":"applied"`), and the server's counters moved by exactly the session's prefix: 1,250 blocks of 16
tokens saved; `kv_offload_total_bytes` 6,553,600,000 B GPU to CPU and the same CPU to GPU (20,000 tokens x 327,680 B,
all four ranks); `external_prefix_cache_hits_total` +20,000 and `prompt_tokens_by_source` `external_kv_transfer`
+20,000. The server's usage line during the stall: `GPU KV cache usage: 24.2%` at 02:10:51Z, 65.2% at 02:11:01Z,
88.5% at 02:11:11Z, and 0.0% from 02:11:21Z with no request running or waiting; the stall's end and turn 1 follow the
02:11:31Z line, about 60 s after turn 0's reply. The 10 s run's usage climbed the same way (24.2% and 65.2%, ten
seconds apart), but its stall had ended in between.

**What it means.** TokenCake's preservation works at TP 4: this is §3.9's pass ("about 20,000 of about 20,500 cached,
with `cpu_hit_tokens` or `external_prefix_cache_hits_total` up by about 20,000"), and the official check's 0 is the
10 s wait being too short for this box's prefill rate, not a TP 4 failure. The control shows the 20,000 are
TokenCake's doing: without the signals the same session, fill and wait recompute turn 1 (4.674 s, about turn 0's
4.828 s), and no TokenCake decision, save or CPU hit moved. Its scheduling counters moved as with the signals
(`deferred` and `generation_capacity_denied` +111, `admitted` +10, `critical_admitted` +2), except `executed_tokens`,
+169,062 against +149,062: the 20,000 tokens of turn 1, recomputed. Its lifecycle counters moved by `associated` and
`completed` +10 and `expired` +1. The check's `--wait-s` must outlast the fill on the box that runs it; 60 does here.

## lmc120: Continuum + LMCache with LMCache's kernels rebuilt for sm_120

**Question.** The official check died at the cold request's first store: the PyPI wheel of LMCache 0.3.6 has no sm_120
code (LOG.md §3.8, third run). With its kernels rebuilt for sm_120 (last section), does `continuum_lmcache` run at
TP 4, and do its tiers restore the prefix? The handoff names the next blocker (§2): LMCache 0.3.6's default connector
addresses FlashAttention's KV layout, `(2, num_blocks, block_size, heads, head_size)`, while vLLM 0.10.2 allocates
FlashInfer's as `(num_blocks, 2, block_size, heads, head_size)` (`vllm/v1/attention/backends/flashinfer.py:174-180` in
Continuum's fork), and on this GPU in HND order: the fork sets HND whenever FlashInfer is chosen on compute capability
10.0 or newer (`vllm/platforms/cuda.py:309-313`), and the server logs `Setting KV cache layout to HND.` on each rank.

**What ran.** The official check's command for `continuum_lmcache`
(`HOST_GB=30 SSD_CAP_GB=200 POLICY=continuum LMCACHE=on`, stages `l1_cpu:150000:cached` and `l2_ssd:400000:cached`,
block 256), with `PYTHONPATH=/home/wanhr/.local/lmcache036_sm120_overlay` and `PYTHONDONTWRITEBYTECODE=1` (no
`__pycache__` written into the overlay) added, and CUDA 12.9 as all Continuum launches have it; the SSD wiped first.
Every 15 s a watcher read the memory maps of the processes whose command line held `continuum/.venv/bin/python`
(`lmc120_maps.txt`). vLLM renames its processes (`setproctitle`, `vllm/utils/__init__.py:3375-3389` in the fork),
after which the pattern no longer matches, so the watcher saw the four workers once, at 02:14:50Z, and never the
engine core. The four workers mapped
`/home/wanhr/.local/lmcache036_sm120_overlay/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so`. Run
`results/20261208_021406_continuum_continuum_lmcache`, `check_lmc120.json`.

**Result: `FAIL: 3 of 5 checks passed`. The kernels ran, but LMCache never found what it had stored.**

| Stage | Verdict | Cached | TTFT (s) | First-token logprobs |
| --- | --- | --- | --- | --- |
| cold | ok | 0 | 5.514 | |
| warm | ok | 19,984 | 0.107 | equal to cold (0.0224) |
| extend | ok | 20,000 of 22,064 | 0.652 | |
| `l1_cpu` (after 150,000 filler tokens, 34 s) | FAIL | 0 | 4.655 | equal to warm (0.0224): recomputed |
| `l2_ssd` (after 400,000 filler tokens, 91 s) | FAIL | 0 | 4.645 | equal to `l1_cpu` (0.0): recomputed |

- The rebuilt kernels work: no `no kernel image` error and no traceback in the server log, and every rank stored every
  chunk it was given (79 stores a rank, e.g. `Stored 8192 out of total 8192 tokens. size: 0.6250 gb`, which is 8,192
  tokens at 81,920 B a rank).
- Every one of the scheduler's 40 lookups answered `LMCache hit tokens: 0`, the `l1_cpu` and `l2_ssd` requests for the
  stored 20,000 tokens included. The two stages therefore recomputed the prompt, correctly: the first-token logprobs
  match, which is why nothing DIFFERs. No ranks disagreed (no `Lookup results ... differ` warning): all four said 0.
- Why, by the code: LMCache 0.3.6 starts every chunk's prefix hash from vLLM's `NONE_HASH`
  (`lmcache/v1/token_database.py:63-70`; hash function `builtin`, its default), and vLLM 0.10.2 draws `NONE_HASH` from
  `os.urandom(32)` in each process unless `PYTHONHASHSEED` is set (`vllm/v1/core/kv_cache_utils.py:90-93`); LMCache
  then hashes each chunk with Python's builtin `hash` (`token_database.py:142`), whose salt each new interpreter draws
  at random unless `PYTHONHASHSEED` is set. The lookup client hashes the prompt in the scheduler's process and sends
  the hashes to each rank's lookup server (`lmcache/v1/lookup_client/lmcache_lookup_client.py:90-149`), which keys
  them with the rank's own; at TP 4 the four workers are four other interpreters (`vllm serve` starts them with
  `spawn`, `vllm/entrypoints/utils.py:167-169` in the fork), so no hash can match. At TP 1 vLLM runs the scheduler and
  the worker in one process, so on the H200 the same check's lookups hit (`LMCache hit tokens: 20000`;
  `results/20261202_063311_continuum_continuum_lmcache`, `tensor_parallel_size=1`, 5 of 5). That run was Qwen3-14B
  with `attention=FLASH_ATTN fa3`, the layout the default connector addresses. LMCache's comment gives the remedy
  (`token_database.py:63-64`: "ensure PYTHONHASHSEED is set consistently across all processes"); nothing in the launch
  sets it.

### Follow-ups: `PYTHONHASHSEED=0` (lmc120h), LMCache's layerwise mode (lmc120lwh), a part-filled block (lmc120lwp)

Added to `run_tests.sh` after lmc120 ran: `lmc_variant` with `t_lmc120h` and `t_lmc120lwh`, inserted at 02:29:33Z,
after the first invocation's `tests end` (`tests_driver.log:645`), and run as `run_tests.sh lmc120h lmc120lwh` from
02:29:34Z (`tests_driver_followup.log`): lmc120's check with `PYTHONHASHSEED=0` added to the launch environment, then
with `LMCACHE_USE_LAYERWISE=True` as well (LMCache 0.3.6's switch to `VLLMPagedMemLayerwiseGPUConnector`,
`lmcache/integration/vllm/vllm_v1_adapter.py:491-505`, the option the handoff's §2 notes). Then `t_lmc120lwp`,
inserted at 03:00:20Z, after the second invocation's `tests end` (03:00:16Z): lmc120lwh's environment with a
20,008-token prompt and the `l1_cpu` stage only, run as `run_tests.sh lmc120lwp` from 03:00:29Z
(`tests_driver_followup2.log`). Each insertion was made by a script that waited for the driver before it to exit,
checked `run_tests.sh`, inserted the functions and started the next driver beside a watcher of the workers' memory
maps: `chains/chain_followups.sh` and `chains/chain_lwp.sh` (copies; the functions they read from the session's
scratch folder are in `run_tests.sh`). The watchers caught lmc120h's four workers (pids 48778 to 48781, 02:30:04Z),
two of lmc120lwh's (53657 and 53659, 02:34:20Z) and lmc120lwp's four (69906 to 69909, 03:01:06Z) mapping the overlay's
`c_ops` (`lmc120_followup_maps.txt`, `lmc120lwp_maps.txt`), and no rank of the three runs logged `no kernel image`.
All are environment variables and check arguments; no file of the baseline changed.

**lmc120h: `FAIL: 2 of 5 checks passed`. The lookups now hit, and every restore DIFFERs.** Run
`results/20261208_022934_continuum_continuum_lmcache`, `check_lmc120h.json`.

| Stage | Verdict | Cached | LMCache's lookup (`hit tokens`, `need to load`) | TTFT (s) | First-token logprobs |
| --- | --- | --- | --- | --- | --- |
| cold | ok | 0 | 0, 0 | 4.882 | |
| warm | FAIL | 19,999 | 20,000, 15 | 0.052 | DIFFER from cold (0.4375; tolerance 0.25) |
| extend | ok | 20,000 of 22,064 | 19,968, -32 | 0.609 | |
| `l1_cpu` (34 s fill) | FAIL | 19,999 | 20,000, 19,999 | 0.090 | DIFFER from warm (0.7578; tolerance 0.02) |
| `l2_ssd` (92 s fill) | FAIL | 19,999 | 20,000, 19,999 | 20.918 | DIFFER from warm (0.711; tolerance 0.02) |

- The seed was the whole lookup problem: with it, the scheduler finds all 20,000 stored tokens (`LMCache hits of the
  check's 20,000-token lookups: 0 20000 20000 20000`), and the stages are served from LMCache's CPU and disk tiers.
- What LMCache writes back is wrong. Even the warm stage DIFFERs, where vLLM's GPU cache held 19,984 tokens and
  LMCache was to add 15 (it wrote the last 32 a rank, from the chunk boundary at 19,968, `vllm_v1_adapter.py:744-750`:
  `Retrieved 32 out of total 32 out of total 20000 tokens`); the full restores DIFFER by 0.76 and 0.71. No error, no
  traceback: wrong data, silently. This is §3.8's `continuum_lmcache` "If it differs" case, the plan's blocker:
  LMCache 0.3.6 copying KV to the wrong addresses under FlashInfer's layout. The default connector sizes its paged
  buffer as `kv_caches[0].shape[1] * kv_caches[0].shape[2]`, pages times page size for FlashAttention's
  `[2, num_pages, page_size, ...]` (`lmcache/v1/gpu_connector.py:178-180`); for FlashInfer's
  `(num_blocks, 2, block_size, ...)` that is 2 x 16 (16-token blocks: `num_gpu_blocks is: 6250` for 100,000 tokens),
  so it addresses the wrong bytes.
- The disk restore took 20.9 s for 20,000 tokens, four times the recompute (4.9 s). On the H200 at TP 1 it was 3.9
  times, with exact logprobs (5.258 s against 1.341 s cold,
  `results/20261202_063311_continuum_continuum_lmcache/check_qwen3_14b.json`): the ratio comes with this arm's disk
  path, not with TP 4 or the layout.

**lmc120lwh: the first four stages pass, and `l1_cpu` comes back from the CPU tier equal to warm at the check's
resolution; in the `l2_ssd` stage the engine dies.** Run `results/20261208_023342_continuum_continuum_lmcache`,
`check_lmc120lwh.log` (no JSON: the check stopped on the error before writing it).

| Stage | Verdict | Cached | LMCache's lookup (`hit tokens`, `need to load`) | TTFT (s) | First-token logprobs |
| --- | --- | --- | --- | --- | --- |
| cold | ok | 0 | 0, 0 | 4.894 | |
| warm | ok | 19,999 | 20,000, 15 | 0.144 | equal to cold (0.0258; tolerance 0.25) |
| extend | ok | 20,000 of 22,064 | 19,968, -32 | 2.682 | |
| `l1_cpu` (161 s fill) | ok | 19,999 | 20,000, 19,999 | 0.342 | equal to warm (0.0; tolerance 0.02) |
| `l2_ssd` (about 1,329 s of fill) | none: the engine died | | 20,000, 19,999 | | |

- Whole blocks come back exact. The layerwise connector's kernel (`single_layer_kv_transfer`, `csrc/mem_kernels.cu` in
  PyPI's `lmcache-0.3.6.tar.gz`) takes the block and K/V strides of the cache it copies (`:506-515`), so it finds
  FlashInfer's blocks and their K and V halves. Inside a block it addresses slot `s` at `s x heads x head_size` from
  the start of the half (`:139-141`: `vllm_key_idx = block_idx * vllm_block_key_stride_in_64bit +`
  `block_offset * num_heads * head_size_in_64bit + head_idx * head_size_in_64bit + head_offset`; the sdist is not kept
  in the repo, `build.sh` deletes its download, and its sha256 is below), FlashAttention's token-major order, while
  the fork keeps FlashInfer's blocks head-major (`HND`, stride order `(0, 1, 3, 2, 4)`,
  `vllm/v1/attention/backends/flashinfer.py:183-190`). Store and restore apply the same permutation, so a block whose
  16 slots are all copied both ways comes back exactly. The layerwise load copies from vLLM's own hit, rounded down to
  a 256-token chunk, through the last token of LMCache's hit, here the prompt's last (the mask of
  `lmcache/integration/vllm/vllm_v1_adapter.py:744-750`, then `tokens[:lmcache_cached_tokens]`, `:768-773`): in warm
  the last 32 tokens, 19,968 to 19,999 (`Retrieved 32 out of 32 out of total 20000 tokens` on each rank), in `l1_cpu`
  all 20,000 (`Retrieved 20000 out of 20000 out of total 20000 tokens`). Both ranges start on a block boundary and end
  at the prompt's last token, and 20,000 tokens are 1,250 whole blocks, so every block written is whole: `l1_cpu`
  equals warm (largest difference 0.0 over the first token's 5 top logprobs, at the 4 decimals the check rounds to,
  `baselines/common/check_server.py:112`; by the code the copy is exact), and warm is as close to cold as lmc120's
  warm, which vLLM's own cache served (0.0258 against 0.0224).
- The engine dies when a hit has left the CPU tier. At 03:00:04Z the `l2_ssd` request's lookup answered
  `LMCache hit tokens: 20000, need to load: 19999`; the four workers raised `KeyError: LayerCacheEngineKey(...)` at
  `mem_obj = self.hot_cache[key]` (`lmcache/v1/storage_backend/local_cpu_backend.py:171`), the engine core logged
  `EngineCore encountered a fatal error`, and the check stopped on the server's `EngineCore encountered an issue`
  (`rc 1`). By the code (the overlay's Python files are the venv's): the layerwise restore reads every layer from the
  CPU tier only (`layerwise_batched_get`, `lmcache/v1/storage_backend/storage_manager.py:341-352`, under
  `TODO(Jiayi): need to make async loading and layerwise compatible`), while the lookup counts a chunk when any one
  layer's key is in any tier (`lmcache/v1/cache_engine.py:717-740`, `storage_manager.py:481-489`). The CPU tier is
  27.94 GiB a rank (the official check's `HOST_GB=30` as `LMCACHE_MAX_LOCAL_CPU_SIZE=27.94`, which LMCache multiplies
  by 1024^3, `cache_engine.py:1416-1417`), about 366,000 tokens at 81,920 B; the stage's 400,000 filler tokens push
  the prompt out of it, which is the stage's purpose. In this mode a restore from the disk tier kills the engine
  instead of loading.
- Slower: the `l1_cpu` fill took 161 s and the `l2_ssd` fill about 1,329 s (from the first filler's lookup at
  02:37:54.9Z to the checked request's at 03:00:04.3Z), against 34 s and 92 s with the default connector (lmc120h);
  extend 2.682 s against 0.609 s, warm 0.144 s against 0.052 s. The `l1_cpu` restore (0.342 s) is still 14 times
  faster than recomputing (4.894 s). Each filler took longer than the one before: the nine 16,384-token fillers of the
  `l1_cpu` fill took 3.7 s to 32.9 s and the 24 of the `l2_ssd` fill 35.0 s to 70.8 s (the gaps between consecutive
  `LMCache hit tokens` lines, `server.log:758-1238`), and lmc120lwp's nine 3.7 s to 31.5 s, against 3.8 s each
  throughout with the default connector (lmc120h, `server.log:441-1137`). The rise began before the CPU tier was full,
  and both layerwise runs had the disk tier on; a sweep run stores far more than the check's 550,000 filler tokens.
  The cause was not looked into.

**lmc120lwp: `FAIL: 2 of 4 checks passed`. A block the prompt fills only in part comes back wrong.** Run
`results/20261208_030029_continuum_continuum_lmcache`, `check_lmc120lwp.json`. The question: 20,000 tokens are 1,250
whole 16-token blocks, which most prompts are not; with 20,008 the last block holds 8 tokens. The function is
lmc120lwh's with `--prompt-tokens 20008` and the `l1_cpu` stage only (by the code its `l2_ssd` stage would end as
lmc120lwh's did; not run).

| Stage | Verdict | Cached | LMCache's lookup (`hit tokens`, `need to load`) | TTFT (s) | First-token logprobs |
| --- | --- | --- | --- | --- | --- |
| cold | ok | 0 | 0, 0 | 4.937 | |
| warm | FAIL | 20,007 | 20,008, 7 | 0.167 | DIFFER from cold (0.5281; tolerance 0.25) |
| extend | ok | 20,016 of 22,072 | 19,968, -48 | 2.374 | |
| `l1_cpu` (136 s fill) | FAIL | 20,007 | 20,008, 20,007 | 0.381 | DIFFER from warm (0.6343; tolerance 0.02) |

- Both restores DIFFER, and nothing else changed from lmc120lwh: no error or traceback in the server log, the same
  layerwise configuration (`use_layerwise': True`), and the four workers mapped the rebuilt `c_ops`
  (`lmc120lwp_maps.txt`). In the warm stage vLLM's own cache held the first 20,000 tokens and LMCache was to add the
  last block's first 7; that alone moves the first token's logprobs by 0.53.
- By the kernel's addressing above: the store copies the last block's 8 tokens from the first 8 x 2 x 128 values of
  each half of the block (each rank holds 2 of the 8 KV heads), which in vLLM's head-major block are head 0's 16
  slots. It saves head 0's 8 tokens (and 8 empty slots) and none of head 1's. The restore writes the same range back,
  so head 1's K and V for the 7 restored tokens keep whatever the newly allocated GPU block held; vLLM computes the
  prompt's last token itself, in its own layout. A block comes back whole only when all 16 slots are copied both ways.

## pool: the vLLM-family boots at the sweep's pool and context

**Question.** The checks boot a 100,000-token pool at 65,536 context; the sweep's profile asks for 615,808 tokens at
131,072 (`evaluations/models/llama3_3_70b.env`): about 50.4 GB of KV a GPU beside 35 GB of weights a GPU. Does each
vLLM-family baseline boot there at TP 4 and serve a request?

**What ran.** For `vllm_vanilla`, `vllm_lmcache`, `tokencake` and `continuum` (`POLICY=continuum LMCACHE=off`, with
CUDA 12.9): `start_server.sh` with the profile's `GPU_KV_TOKENS` and `CTX` and each script's own default host tier,
then `GET /v1/models`, one 8-token completion, the GPU memory in use, the pool the server logged, and
`stop_server.sh`. The driver's pattern for the context, `max_model_len=[0-9]+`, matched nothing; the table's
`max_model_len` is each `server.log`'s `max_model_len': 131072`. Runs `results/20261208_021845_vllm_vanilla`,
`results/20261208_022202_vllm_lmcache`, `results/20261208_022527_tokencake_offload-agent`,
`results/20261208_022744_continuum_continuum`.

**Result: all four boot and answer.**

| System | `GPU KV cache size` | `max_model_len` | GPU memory in use, each of 0 to 3 (MiB of 97,887) | The request | Host tier (`run.txt`) |
| --- | --- | --- | --- | --- | --- |
| `vllm_vanilla` | 615,808 tokens | 131072 | 84,493 | HTTP 200 in 0.26 s | none |
| `vllm_lmcache` | 615,808 tokens | 131072 | 85,522 | HTTP 200 in 0.26 s | L1 `160 (149.01 GiB)`, `now total is 152640 MB`; L2 1,800 GB cap |
| `tokencake` | 615,808 tokens | 131072 | 84,743 | HTTP 200 in 0.78 s | `160 (120.00 GiB)`: `--kv-offloading-size 120.00`, four `Allocating 1 CPU tensors` |
| `continuum` | 615,808 tokens | 131072 | 84,299 | HTTP 200 in 0.28 s | none (`LMCACHE=off`) |

Each logged `kv_cache_memory_bytes': 50446991360` (615,808 x 81,920 B, the profile's bytes a GPU) and `Maximum
concurrency for 131,072 tokens per request: 4.70x`, and none logged `out of memory`. CUDA graphs took 1.11 to 1.12 GiB a
rank in the three newer engines and 0.19 GiB in Continuum's. That leaves 12,365 to 13,588 MiB (12.1 to 13.3 GiB) a
GPU unused at idle.

## Kernel follow-ups: Continuum on FlashAttention 2 (kfa2lvl, kfa2, kfilvl)

**Question.** On 2026-12-08 the author set the rule for the 70B row's kernels: FA3 is not required; the attention kernel
must be at the same level across methods and systems, and FA2, FlashInfer or another kernel will do. Unpinned, vLLM
0.10.2 runs FlashAttention 2 on sm_120: it picks FlashAttention unless FlashInfer is asked for
(`vllm/platforms/cuda.py:334-364` in the fork) and version 2 on any GPU but Hopper
(`vllm/attention/utils/fa_utils.py:36-60`). FlashAttention's KV is `(2, num_blocks, block_size, heads, head_size)`,
token-major in a block (`vllm/v1/attention/backends/flash_attn.py:80-98`): the shape LMCache 0.3.6's default connector
addresses (`lmcache/v1/gpu_connector.py:177-180`), and the one FA3 gave it on the H200. Does `continuum_lmcache` pass
on it, set up as on the H200 (default connector, CPU and SSD tiers), and is FA2 level with the row's FlashInfer?

**How it ran.** `chains/chain_kernels.sh` read the GPUs' identity at 04:26:53Z (GPUs 0 to 3: the four UUIDs of
04:03:55Z, LOG.md 2026-12-08) and ran `run_tests.sh kfa2lvl kfa2 kfilvl` from 04:26:56Z to 04:36:11Z (23:26 to 23:36
ET on 12-07; output `tests_driver_kernels.log`), each test after the GPUs read under 100 MiB and port 30000 was free:
- kfa2lvl: `continuum`'s official check on FA2 (its `gpu_evicted` stage is §3.9's level measure);
- kfa2: `continuum_lmcache`'s official check on FA2, in lmc120h's environment (the overlay through `PYTHONPATH`,
  `PYTHONHASHSEED=0`);
- kfilvl: `continuum`'s official check on the profile's FlashInfer pin, through the original scripts: §3.9's
  `continuum` row again, on today's GPUs.

The FA2 tests boot through copies of Continuum's start script and the check runner, `kernels/start_server.sh` and
`kernels/run_check.sh` (diffs beside them): the baseline's folder as a fixed path, and a `TEST_ATTN` choice that sets
`VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=2 VLLM_USE_FLASHINFER_SAMPLER=0` in place of the FlashInfer
pin's two variables. No baseline script changed; each run's `command.txt` records the kernel's variables.

Beside the tests ran no other GPU job: the session's reads and edits, and agents reading files (no GPU, no CUDA) in two
workflows, the rate plan's fact check (its critic, 04:26:07Z to 04:42:01Z; journal `wf_d976af9d-e86`) and, from
04:34:10Z, a check of whether an older FlashInfer would serve this arm (`wf_b695ba3a-d37`); both journals are under
`~/.claude/projects/-home-wanhr-sglang/7e68a8df-f4a3-4b79-b1ad-e9037e631e0e/subagents/workflows/`. The chain's watcher
read the Continuum processes' memory maps every 15 s (below), and `run_tests.sh` read the GPUs' memory before each test.

TTFTs in seconds, from `tests_driver_kernels.log`:

| Test | Kernel | Verdict | cold | warm | extend | last stages | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kfa2lvl | FA2 | `PASS: 4 of 4` | 30.257 | 0.110 | 0.596 | `gpu_evicted` 4.645 | `results/20261208_042656_continuum_continuum` |
| kfa2 | FA2, LMCache | `PASS: 5 of 5` | 4.912 | 0.055 | 0.623 | `l1_cpu` 0.090, `l2_ssd` 19.266 | `results/20261208_043006_continuum_continuum_lmcache` |
| kfilvl | FlashInfer | `PASS: 4 of 4` | 4.784 | 0.056 | 0.596 | `gpu_evicted` 4.595 | `results/20261208_043414_continuum_continuum` |

- **`continuum_lmcache` passes, set up as on the H200.** The lookups hit (`LMCache hit tokens`: 0 at cold, then 20,000
  three times); warm came back equal to cold (0.0647, tolerance 0.25), and `l1_cpu` and `l2_ssd` equal to warm (0.0 at
  the check's 4 decimals, tolerance 0.02). The fills took 35 s and 93 s, as under FlashInfer with the default
  connector (34 s and 92 s, lmc120h): each of the 33 full 16,384-token fillers took 3.77 to 3.79 s (Continuum's
  `scheduler_timestamps`), against layerwise mode's 3.7 s growing to 70.8 s. No `KV cache layout to HND` line (four
  in kfilvl).
- **The SSD tier as on the H200.** `l2_ssd` took 19.266 s, 3.92 times kfa2's cold (4.912 s). The same check on the H200
  at TP 1 gave 3.92 for the 14B (5.258 s against 1.341 s, `evaluations/checks/qwen3_14b/continuum_lmcache.log`) and
  3.94 for the 30B (4.758 s against 1.209 s, `results/20261201_220945_continuum_continuum_lmcache/check_kernels.log`).
  On both boxes LMCache 0.3.6's disk tier restores slower than recomputing: the baseline as released.
- **The level.** On the same GPUs and engine, FA2 recomputes the evicted 20,000-token prompt in 4.645 s and FlashInfer
  in 4.595 s, 1.011 times; a full 16,384-token filler took 3.70 to 3.76 s on FA2 and 3.68 s on FlashInfer. With §3.9's
  other three engines (4.564 to 4.629 s, measured before the restart, on other GPUs) the row spans 4.564 to 4.645 s,
  1.018 times, inside §3.9's 1.3; kfilvl's 4.595 s matches §3.9's `continuum` 4.591 s. Decode, one request at a time:
  the 15 tokens after each stage took 30.4 to 32.6 ms a token on FA2 (kfa2lvl's three stages after cold and kfa2's
  four) and 30.0 to 31.0 ms on FlashInfer (kfilvl), derived as arrival to departure in Continuum's
  `scheduler_timestamps` minus the check's TTFT, one sample a stage; kfa2's cold stage, 35.2 ms a token, is the
  exception, its cause not established. Not measured: decode with many requests at once, where attention takes a
  larger share of each step.
- **FA2 compiles on first use.** vLLM 0.10.2's FA2 library carries code and PTX for sm_80 only (`cuobjdump` on
  `vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so` in the fork: 60 sm_80 ELF and 60 sm_80 PTX entries; `_vllm_fa3_C.abi3.so`:
  sm_80 and sm_90a ELF, no PTX), so the driver compiles FA2's PTX for sm_120 the first time it runs, into
  `~/.nv/ComputeCache`, empty before. The boot wrote nothing there (graph capture ended at 04:28:05Z); the first
  request arrived at 04:28:07Z, the cache's first file came at 04:28:33Z (13.2 MB; three files, 35.5 MB, the last at
  04:29:20Z), and the request left at 04:29:21Z: cold TTFT 30.257 s, and 43 s more for its 15 tokens. The next boot
  found the cache: kfa2's cold took 4.912 s. kfa2lvl's warm, 0.110 s against kfilvl's 0.056 s, ran after the last file;
  its cause is not established (one sample).
- **Which kernel ran.** Both FA2 runs' `command.txt` hold `VLLM_ATTENTION_BACKEND=FLASH_ATTN
  VLLM_FLASH_ATTN_VERSION=2`, their four workers each logged `Using Flash Attention backend on V1 engine`, and no log
  has `no kernel image`, which an FA3 launch would raise on sm_120. The watcher's file, `kernels_maps.txt`, is empty:
  its pattern wanted `.so` right after `c_ops` and `_vllm_fa2_C`, which the libraries' names do not have
  (`c_ops.cpython-312-x86_64-linux-gnu.so`, `_vllm_fa2_C.abi3.so`), and vLLM 0.10.2 renames its processes
  (`setproctitle`, `vllm/utils/__init__.py:3375-3389` in the fork), after which the workers' command line no longer
  has the venv's Python path the watcher searched for. The earlier watcher saw lmc120lwp's four workers in one pass
  only, at 03:01:06Z (`lmc120lwp_maps.txt`, pids 69906 to 69909, `Worker_TP0` to `Worker_TP3` in that run's log).

## Second round, 2026-12-08: the official checks on the adopted scripts, and decode with many requests at once

**Question.** After the author adopted FA2 for both Continuum arms (LOG.md, "The author's decisions of 2026-12-08"),
do the official checks pass through the changed scripts and profile alone, with nothing set in the launch shell; and
is FA2 level with FlashInfer when many long requests decode at once, at the sweep's pool and context, which the first
round did not measure?

**How it ran.** `chains/chain_decode.sh`, 05:31:29Z to 06:01:10Z (00:31 to 01:01 ET; output
`tests_driver_decode.log`), GPUs 0 to 3 at 0 MiB before it:
1. `CHECK_OUT=.../official_checks_1208 bash evaluations/scripts/check_model.sh llama3_3_70b continuum
   continuum_lmcache vllm_lmcache`: the official checks, written here (checks stay in `results/`, the author's rule of
   2026-12-08), with the 12-06 rope probes of the five engines it does not rerun copied in first, so its comparison
   spans every engine. `evaluations/checks/llama3_3_70b/` is unchanged.
2. Plain `continuum` (`POLICY=continuum`, no LMCache) booted at the sweep's pool and context (`GPU_KV_TOKENS=615808`,
   `CTX=131072`, the profile's flags), first with `CONTINUUM_ATTN_BACKEND=FLASH_ATTN2`, then `FLASHINFER`, each
   measured by `kernels/decode_level.py`: warm-ups (2 x 8,000 and 48 x 512 tokens), then five levels of N requests
   of P tokens (salt 1208, the same prompts for both kernels, no shared prefixes), each sent at once with
   `is_last_step` so nothing stays pinned; when every request has its first token the client waits 1 s and counts
   the streamed tokens for 10 s; the step is 1,000 x N / (tokens a second). Records `decode_FLASH_ATTN2.json` and
   `decode_FLASHINFER.json` (also in each run's folder).

**The checks pass** (`official_checks_1208/summary.txt`):

| System | Verdict | cold | warm | extend | last stages | Run |
| --- | --- | --- | --- | --- | --- | --- |
| `continuum` (FA2) | 4 of 4 | 4.919 | 0.089 | 0.584 | `gpu_evicted` 4.632 | `results/20261208_053130_continuum_continuum` |
| `continuum_lmcache` (FA2) | 5 of 5 | 4.906 | 0.056 | 0.599 | `l1_cpu` 0.092, `l2_ssd` 10.119 | `results/20261208_053339_continuum_continuum_lmcache` |
| `vllm_lmcache` (FlashInfer) | 5 of 5 | 4.966 | 0.072 | 1.050 | `l1_cpu` 0.257, `l2_ssd` 4.052 | `results/20261208_053746_vllm_lmcache` |

- Each run's `command.txt` holds the profile's settings (`VLLM_FLASH_ATTN_VERSION=2`, `CUDA_HOME=.../cuda-12.9`, for
  the LMCache arm the overlay's `PYTHONPATH` and `PYTHONHASHSEED=0`; for `vllm_lmcache` `--max-gpu-workers 4`), and
  `run.txt` `attention=FLASH_ATTN fa2` for both Continuum arms.
- `vllm_lmcache` with the profile's 90 GB L1 and 19,969-token prompt: `l1_cpu` served from L1 and `l2_ssd` from L2,
  both equal to warm (EXACT tolerance 0.02).
- `continuum_lmcache`'s `l2_ssd`, 10.119 s, is 2.06 times its cold; kfa2's was 19.266 s (3.92 times). One sample each;
  the stage reads the SSD after 400,000 filler tokens, so the disk's state may differ between runs.
- The rope probes agree on the top token at both lengths across all eight engines; the largest logprob difference
  is 0.0787 (`continuum` against `vllm_vanilla`, 8,000 tokens), against 0.0745 on 12-06.

**Decode** (step ms from the 10 s window; one boot and one window a level a kernel):

| Level | Requests x prompt | FA2 | FlashInfer | FA2 / FlashInfer | Largest TTFT, FA2 / FlashInfer s |
| --- | --- | --- | --- | --- | --- |
| warm-up | 2 x 8,000 | 33.90 | 31.55 | 1.074 | 3.57 / 3.53 |
| warm-up | 48 x 512 | 52.91 | 51.28 | 1.032 | 5.20 / 5.22 |
| 1 | 1 x 20,000 | 32.68 | 31.35 | 1.042 | 4.65 / 4.63 |
| 2 | 8 x 20,000 | 43.48 | 41.67 | 1.043 | 37.4 / 36.8 |
| 3 | 24 x 20,000 | 65.79 | 63.69 | 1.033 | 113.8 / 110.9 |
| 4 | 48 x 10,000 | 78.12 | 76.34 | 1.023 | 108.7 / 106.5 |
| 5 | 8 x 56,000 | 59.17 | 57.14 | 1.036 | 124.7 / 118.9 |

- **FA2 is 2.3 to 4.3 % slower a decode step at every level, and 1 to 5 % slower to prefill a level's requests**
  (the largest TTFT). The gaps are small and of one sign at all seven levels. Both boots ran the same graph mode
  (`"cudagraph_mode":1`, piecewise, so attention runs outside the graphs for both) with the same capture sizes
  (128 down to 1), the same 615,808-token pool, the same sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`) and CUDA 12.9;
  each of the four ranks logged its kernel (`Using Flash Attention backend` / `Using FlashInfer backend on V1
  engine`). The server's own counter agrees: at 48 running it logged 633.4 tokens a second (48 / 0.0758 s).
- **What it means for the row.** `continuum_lmcache` runs FA2, the only kernel its LMCache 0.3.6 connector addresses on
  this GPU (the first round; and the older-FlashInfer check below), so the arm decodes about 3 % slower than it would
  on FlashInfer, a handicap against the baseline of that size, within the author's "same level".
- **Older FlashInfer: no.** The check of whether an older FlashInfer would let this arm run on FlashInfer
  (workflow `wf_b695ba3a-d37`, 9 agents, every finding verified) found that vLLM 0.10.2 itself sets the HND layout
  for FlashInfer on any GPU of capability 10.0 or more (`vllm/platforms/cuda.py:308-314` in the fork; a `>=` test,
  `vllm/platforms/interface.py:236`) and that no environment variable or flag undoes it; and LMCache 0.3.6's default
  connector sizes its buffer from the shape, which FlashInfer's `(num_blocks, 2, block_size, heads, head_size)`
  breaks in either layout. No FlashInfer release changes either. Its report, with every claim's anchors:
  `kernels/older_flashinfer_workflow.json`.
- The review of the client and the chain (LOG.md, "The review of 2026-12-08") found two edge-case defects in the
  client (a dead server would lose the record; a stream failing inside the window would not flag its level). Neither
  occurred: both records are complete, every level valid, `error` null.

## For the author

Each item is a change these tests cannot make (a baseline script, the profile, the handoff) or a choice of
configuration; the evidence is in the sections above and in LOG.md.

1. **`continuum_lmcache`** (§3.8 "If it differs": stop for the author). LMCache 0.3.6 as released did not serve this
   arm at TP 4 under FlashInfer in either of its modes as run (tests lmc120, lmc120h, lmc120lwh, lmc120lwp):
   - **On FlashAttention 2 it does** (kfa2, after the author's kernel rule of 2026-12-08): `PASS: 5 of 5` with the
     default connector and both tiers, the rebuilt kernels and `PYTHONHASHSEED=0`, as on the H200, and FA2 is level
     with FlashInfer (section "Kernel follow-ups"). Taking it needs a change to a baseline script: Continuum's start
     script has no FA2 choice, and `baselines/common/lib.sh:22-28` accepts only `FLASH_ATTN` (FA3) and `FLASHINFER`,
     one value for all three vLLMs. Whether plain `continuum` moves to FA2 too (one kernel for both Continuum arms)
     is the author's call. The launch settings at the end of this item stay; the FlashInfer findings below remain
     the record of why FlashInfer does not serve this arm.
   - Its PyPI wheel has no sm_120 kernels. The rebuild in `lmcache036_sm120/` runs; using it in the sweep changes a
     frozen version, a deviation the author must accept (`EVAL_PLAN.md:556-559`) and record in `baselines/FROZEN.md`
     (`EVAL_PLAN.md:1737-1739`); here it is an overlay outside the frozen venv, through `PYTHONPATH`.
   - At TP above 1 its lookups find nothing unless `PYTHONHASHSEED` is the same in every process; `PYTHONHASHSEED=0`
     in the launch environment fixes that, as LMCache's own comment says (`token_database.py:63-64`).
   - The default connector then restores wrong KV: warm DIFFERs from cold by 0.4375, and `l1_cpu` and `l2_ssd` DIFFER
     from that warm by 0.7578 and 0.711 (a stage is compared with the earlier one that has the same cached count,
     `baselines/common/check_server.py:186-191`; their distance from cold was not reported). The plan's blocker,
     confirmed.
   - The layerwise mode, the handoff §2's option, as run (`save_unfull_chunk: True` and a 200 GB disk tier,
     `server.log:92` of both runs): it restores whole blocks from the CPU tier equal to warm at the check's
     resolution, but a part-filled last block wrongly (warm from cold 0.5281, `l1_cpu` from that warm 0.6343), kills
     the engine on a restore from the SSD, and fills 4.7 and 14 times slower, each filler slower than the one before
     (3.7 s to 70.8 s for 16,384 tokens). §2's "address both layouts" holds for the blocks and their K and V halves,
     not inside a block.
   - Not run: the layerwise mode with whole chunks only and no disk tier, which the launch can set. With
     `LMCACHE_SAVE_UNFULL_CHUNK=False` LMCache stores, looks up and loads whole 256-token chunks only
     (`lmcache/v1/config.py:268-272`, `lmcache/v1/token_database.py:197-201`,
     `lmcache/integration/vllm/vllm_v1_adapter.py:622-628`), so by the kernel reading every block it copies is whole,
     and each prompt's last 1 to 255 tokens are recomputed. The SSD crash comes with any disk tier
     (`lmcache/v1/cache_engine.py:587`, `:600`); `SSD_CAP_GB=0` runs the CPU tier only
     (`baselines/continuum/start_server.sh:10-11`, `:52-56`), as the fork's README's "With CPU offload" does
     (`baselines/continuum/src/vllm-continuum/README.md:85-90`). The plan gives every system an SSD budget of about
     1.8 TB (`EVAL_PLAN.md:427-431`), so no disk tier is a deviation for the author, and the slower fills would stay
     unless the disk tier caused them. A check of it would hold its `l1_cpu` restore to 0.02 only if both caches hold
     one count: with a 19,969-token prompt, 19,968 (derived, as in item 8).
   - Also not run: a token-major FlashInfer layout. HND is the fork's choice, not the GPU's: it sets it for any
     capability of 10.0 or more (`vllm/platforms/cuda.py:310-313` in the fork), and `VLLM_KV_CACHE_LAYOUT` cannot
     change that, because the fork's own setting is read first (`vllm/v1/attention/backends/utils.py:287-294`). vLLM
     0.33 keeps head-major blocks for capability 10.x only (`vllm/v1/attention/backends/flashinfer.py:729-735` in
     `baselines/vllm_lmcache/.venv`) and on these GPUs logged `Using LBNHC KV cache layout.`
     (`results/20261208_015816_vllm_lmcache/server.log:108`). With the fork's condition narrowed the same way, a
     change to frozen code, FlashInfer's blocks would be token-major, the order the layerwise kernel addresses,
     part-filled blocks included; the default connector would still address the wrong bytes, and the SSD crash and the
     slower fills would stay.

   Beside those two untested settings, the plan's choices remain (`evaluations/EVAL_PLAN.md` §3.7, and §5.8 "If it
   differs"): an LMCache fixed for this layout (a change to a frozen version, a deviation the author must accept;
   LMCache 0.5.7.post1's spec for the fork's layout,
   `lmcache/v1/gpu_connector/kv_format/specs/nl_x_nb_two_nh_bs_hs.py` in `baselines/vllm_lmcache/.venv`, is what a
   port into 0.3.6 would follow, and it has not run on this box: `vllm_lmcache` detected
   `EngineKVFormat.NL_X_NB_BS_NH_CS`, `results/20261208_015816_vllm_lmcache/lmcache_server.log:62`), dropping the
   arm's 70B runs, or the whole row on Triton attention after measuring each engine's prefill under it. On the last:
   vLLM 0.10.2's Triton backend allocates FlashAttention's shape, `(2, num_blocks, block_size, heads, head_size)`,
   token-major in a block (it has no stride order of its own: `vllm/v1/attention/backends/triton_attn.py:177-185`,
   `vllm/v1/worker/gpu_model_runner.py:3428-3435` in the fork), which is what the default connector assumes; untested
   here, and `baselines/common/lib.sh:22-28` accepts only `FLASH_ATTN` and `FLASHINFER`. Unless the arm is dropped,
   its launch needs `PYTHONPATH=/home/wanhr/.local/lmcache036_sm120_overlay` and `PYTHONHASHSEED=0` (and
   `LMCACHE_USE_LAYERWISE=True` in the layerwise mode). No script the launcher reads sets them, and a run folder would
   not record them: `command.txt` holds only the start script's own variables (`baselines/common/lib.sh:59`); in these
   tests only `run_tests.sh` and the driver logs name them (`tests_driver_followup.log:1`, `:20`). Without the seed
   the arm runs with every lookup at `LMCache hit tokens: 0` and no error (lmc120). Where the sweep sets them, and how
   each run records them, is the author's decision, as for `CUDA_HOME` (item 6).
2. **`CHECK_LMCACHE_L1_GB`** in `evaluations/models/llama3_3_70b.env`: at 60 the official check's `l1_cpu` stage is a
   second SSD stage, because LMCache evicts at 0.80 of L1. About 71 or more reaches L1, and 90 passed (test l1); under
   about 164 the `l2_ssd` stage's filler still pushes the prompt out of L1 (derived). The comments beside the value
   state the rule without the 0.80 (`llama3_3_70b.env:31`, "must hold the l1_cpu stage's 170,000 tokens, 55.7 GB";
   `evaluations/scripts/check_model.sh:33-35`). By the 0.80 rule the 14B's 30 GB is too small (it needs more than
   35.2 GB: 171,776 tokens x 163,840 B / 0.80), so its check on the H200 never reached L1 either, while the 30B's
   30 GB is enough (98,304 B a token). Raising the 70B's value changes only the check. Then either the official check
   runs again with it (test l1 took 01:58:16Z to 02:09:03Z), or test l1 stands as its record; until one is chosen,
   LOG.md §3.8's "L1 tier is not checked" holds.
3. **§3.9's `--wait-s`**: 10 s is shorter than this box's 30 s fill, so TokenCake never saves; 60 passed with the
   signals and found 0 without them (test w60). The handoff's command (`--wait-s 10`) and its "If it differs" line,
   which reads 0 cached as a TP 4 failure ("its preservation does not work at TP 4 in this release ...; stop for the
   author"), would change with it; its pass line holds as written. Then either §3.9's session check runs again with 60
   (both w60 runs took 02:09:03Z to 02:14:06Z), or test w60 stands as its record; until one is chosen, that line stops
   the step.
4. **LMCache's server threads at TP 4** (`vllm_lmcache`). LMCache 0.5.7's cache server runs STORE and RETRIEVE on an
   affinity pool of `--max-gpu-workers` threads, default 1 (`max_gpu_workers: int = 1`,
   `lmcache/v1/multiprocess/config.py:45`), and LOOKUP on a second pool of one (`max_cpu_workers: int = 1`, `:49`).
   The four ranks are four clients (`4 distinct key(s) now bound`, all to `worker slot 0 of 1`), and it warns, in the
   official run and in test l1: `AffinityThreadPool: affinity_key=... wrapped onto worker slot 0 (only 1 workers)`,
   `so it shares a thread with an earlier key and their tasks are serialized`. At TP 1 (the H200 box) there was one
   client. What it costs, by test l1's `lmcache_server.log`: at the L1 restore the four ranks' retrieves ran one after
   another, `Retrieved 19968 tokens in 0.071 seconds` four times from 02:06:41.023Z to 02:06:41.237Z (`:195-199`),
   0.285 s of the 0.373 s TTFT; at the SSD restore they took 0.184 s, after an L2 read of 4,830.1 ms (`:408`, 1.35
   GB/s), the rate of the H200's check with one client (3.27 GB in 2,433.0 ms,
   `results/20261202_062634_vllm_lmcache/lmcache_server.log:92`). So more workers could shorten an L1 restore by up to
   about 0.2 s, and not the SSD restore. `start_server.sh` has no knob for it, so a change edits the baseline's
   script: a TP adaptation or tuning, the author's call. Untested.

   Separately, `vllm_lmcache`'s extend took 1.875 s here and 1.853 s in the official check, against 0.595 to 0.653 s
   for the other engines at TP 4 (LOG.md §3.9), with nothing retrieved from LMCache (the 8 `Retrieved` lines of test
   l1's log are the two tier stages'). On the H200 at TP 1 it took 0.181 s, against `vllm_vanilla`'s 0.172 s
   (`evaluations/checks/qwen3_14b/`). vLLM logged LMCache lookups averaging 429.673 ms over the first requests
   (`server.log:652`, 02:05:55Z) and up to 2,318.7 ms during the fills; on the H200, 102.592 to 650.971 ms
   (`results/20261202_062634_vllm_lmcache/server.log:215`, `:255`). The cause is not established; if it holds in the
   sweep, each later turn of a `vllm_lmcache` session carries about 1.2 s the other baselines do not.
5. **TokenCake's CPU tier cap**, for the sweep's host tier (to be discussed): `CPU_GIB_MAX=120` comes from one pinned
   allocation that succeeded at 122 GiB and failed at 130 and 149 GiB on the H200 host at TP 1
   (`baselines/tokencake/start_server.sh:29-33`). At TP 4 each rank pins a quarter of `--kv-offloading-size`
   (`vllm/v1/kv_offload/cpu/spec.py:32-49` in TokenCake's fork; `Allocating 1 CPU tensors...` once a worker), so
   120 GiB is four 30 GiB tensors here, and this box's limit is unmeasured. The knob is an environment variable
   (`CPU_GIB_MAX`); no file needs to change.
6. **`CUDA_HOME` for Continuum in the sweep** (LOG.md §3.8, the CUDA 12.9 deviation): the sweep's Continuum launches
   need it (vLLM 0.10.2's cascade attention can build a FlashInfer module at run time); where the sweep sets it per
   system is open.
7. **The sweep's pool** (test pool): `vllm_vanilla`, `vllm_lmcache`, `tokencake` and `continuum` without LMCache boot
   at 615,808 tokens and 131,072 context at TP 4, with 12.1 to 13.3 GiB a GPU free at idle; nothing to decide for them
   unless the sweep's load says otherwise. `continuum_lmcache` did not boot there: its LMCache allocates a CPU tier in
   each of the four workers (the handoff's sweep line `HOST_GB=40 SSD_CAP_GB=450`, 160 GB in all), untested at this
   pool and waiting on item 1. TokenCake's host tier is then 120 GiB against 160 GB (149 GiB) for the others, the
   deviation its script records (item 5).
8. **The tolerance of `vllm_lmcache`'s tier stages** (the handoff's §3.8 goal: "restores cached prefixes bit-exactly
   from each of its tiers"). Its restores are held to warm at 0.25 and never to GPU-computed KV at 0.02 (test l1;
   LOG.md §3.8): LMCache restores 19,968 tokens where vLLM's GPU cache holds 19,984, so the counts never match
   (`baselines/common/check_server.py:186-190`). Either accept 0.25 for this arm, or change the check's prompt so both
   caches hold one count: at 19,969 tokens both hold 19,968, 78 chunks of 256 and 1,248 blocks of 16 (derived,
   untested). `continuum_lmcache` restores 19,999 tokens, the warm count, and is held to 0.02.
9. **A GPU id in every run folder** (`EVAL_PLAN.md:438-442`: each run logs its GPU UUID, and a cell that a restart
   moves to another unit reruns there). No run folder records one: `run.txt` has no such field, and no launcher reads
   one (`grep -il uuid` over `baselines/common/*.sh`, `baselines/*/start_server.sh`,
   `evaluations/scripts/check_model.sh` and `scripts/start_server.sh` finds only TokenCake's request ids). The 12-08
   restart's change of unit was found by a reading taken by hand (LOG.md, 2026-12-08). Recording the four UUIDs in
   each run's `run.txt` changes a baseline script: the author's decision, before the sweep.

## The rebuilt LMCache kernels (`lmcache036_sm120/`)

`lmcache036_sm120/build.sh` (host, CPU only, about 2 min) rebuilds LMCache 0.3.6's `c_ops` extension for sm_120 and
puts it in an overlay, `/home/wanhr/.local/lmcache036_sm120_overlay/lmcache`: a copy of Continuum's installed
`lmcache` package with only `c_ops.cpython-312-x86_64-linux-gnu.so` replaced. Nothing in `baselines/continuum/.venv`
changes; a launch picks the overlay up only when `PYTHONPATH` names it.

- Source: PyPI's `lmcache-0.3.6.tar.gz` (1,056,639 B; its URL from `https://pypi.org/pypi/lmcache/0.3.6/json`),
  checked before it is opened against the sha256 PyPI lists for it,
  `04c55aacfaf7a5d20d86822d7729c897128d5fd4c1bc4f6aced5d3a198653c94` (`build.sh:11`, the value the 12-06 review read
  from PyPI's file list); nothing of the archive is executed (no `setup.py`).
- Build: `build_c_ops.py` calls `torch.utils.cpp_extension.load` with the eight sources and the one flag of the
  sdist's `setup.py` (`cuda_extension()`: `pybind.cpp`, `mem_kernels.cu`, `cal_cdf.cu`, `ac_enc.cu`, `ac_dec.cu`,
  `pos_kernels.cu`, `mem_alloc.cpp`, `utils.cpp`; `-D_GLIBCXX_USE_CXX11_ABI=1`, its default, which matches the venv's
  torch 2.8.0+cu128), against the venv's torch, with CUDA 12.9's `nvcc` (`/home/wanhr/.local/cuda-12.9`, LOG.md §3.8),
  `TORCH_CUDA_ARCH_LIST=12.0` and no GPU (`CUDA_VISIBLE_DEVICES=`). One addition: the include folders of the venv's
  `nvidia-cublas`, `nvidia-cusparse` and `nvidia-cusolver` wheels, which torch's CUDA headers include and the 12.9
  redistributables (nvcc, cudart, cccl) lack. `build.log`: `[9/9]`, `BUILD OK in 86 s`. `build.sh` ran once, at
  01:54:38Z; its `cuobjdump` line then pointed into `/home/wanhr/.local/cuda-12.9`, which the 12.9 redistributables do
  not fill, so that run printed `No such file or directory` and an empty `cubins:` line. At 01:56:27Z, after
  `build.log` (01:56:11Z), the line was pointed at `/usr/local/cuda/bin/cuobjdump` (13.4): the `build.sh` here is that
  edited one.
- Checks (`check.sh`, output `check.txt`, run again on 2026-12-08 at 03:35:16Z, CPU only): the rebuilt library (sha256
  `6f11854de42c970c4773ac800de9e6de2762182ca9361a29cd2f77f873afa0c8`, the overlay's `c_ops`, which the tests loaded)
  holds cubins for `sm_120` only (5, no PTX); the wheel's
  (`2d7a83345a34035be67e94609661db712265d479df447b317aa0aa86535a04ce`) holds 5 each for sm_70, 75, 80, 86, 89, 90 and
  100, no PTX (`cuobjdump --list-elf`, `--list-ptx`). Both import beside the venv's torch with no GPU visible, with
  the same 15 functions (`alloc_pinned_numa_ptr` ... `single_layer_kv_transfer`). The overlay's other 179 files are
  byte-identical to the venv's package, which has 116 more, all under `__pycache__`. The first checks ran from the
  session at 01:56:27Z, 01:56:35Z and 02:02:26Z, with the same results.
