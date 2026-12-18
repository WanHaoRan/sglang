# Llama 3.3 70B on 4x RTX PRO 6000: handoff to the next box

Written 2026-12-16, about 21:30Z, on the Vast.ai box (4x RTX PRO 6000 Workstation; "the Vast box" below). It is for
the person or session that sets up the next box. It covers:

- §1: what is wrong with the Vast box.
- §2: what was tested and verified there, and what of it carries over.
- §3: what must happen before that box is released.
- §4: the steps on the next box.
- §5: the decisions taken and the ones still open.
- §6 and §7: traps, and where things are.

The narrative with every measurement is `evaluations/rtx70b/LOG.md`, section "2026-12-16: the 4x RTX PRO 6000 Vast.ai
box". The plan all this serves is `evaluations/RTX_70B_HANDOFF.md`, cited below as "handoff §N"; §4 follows it wherever
the box does not differ. Times are UTC.

## 0. The short version

**The issue is the drive, and only the drive.**
- **The drive.** The Vast box's only disk is a consumer 4 TB NVMe (FIKWOT FX991), which is also its root filesystem.
- **Its write cliff.** It takes writes at 2.4 to 5.7 GB/s into a write cache. Past the cache, it writes at 0.06 to
  0.7 GB/s for as long as writes continue (measured, §1). The cache held between about 60 GB and 250 GB, depending on
  how long the drive had rested.
- **Why that decides the results.** A 1-hour run's disk tier writes far more than that, since prefill alone makes about
  1 GB/s of KV (derived, §1). So on that box every disk tier is write-bound, and the methods' numbers would measure the
  drive.
- **One baseline already stalled.** In a 10-minute check, `vllm_lmcache` served 1.14 requests/s at 27.0 s TTFT with
  its disk tier. With the disk tier off and all else equal, it served 2.12 requests/s at 1.26 s.
- **Everything else passed.** The five methods boot, serve and fit at the planned sizes (the gate's PASS, §2).
- **Nothing was measured for the rate evaluation.** It was stopped before its calibration booted (21:09:56Z), at the
  author's request.

**What the next box needs** (§1): the same GPUs and host memory, and a drive that sustains O_DIRECT writes of 2 GB/s or
more past its first several hundred GB. The H200 box's volume did about 2 GB/s, flat for an hour. §4.2 checks this
before anything else.

| Step | What | Takes | GPUs |
|---|---|---|---|
| §3.1 | On the Vast box: commit and push the branch (done 2026-12-16) | 10 min | idle |
| §4.1 | Inventory; go or no-go on the box | 10 min | idle |
| §4.2 | The drive's acceptance test; go or no-go on the drive | 10 to 35 min | idle |
| §4.3 | The checkout, the engine copies, the traces, the box's script copies | 15 min | idle |
| §4.4 | The SGLang runtime: docker, or main's image natively | 15 to 45 min | idle |
| §4.5 | The weights, 132 GiB | 25 min or more | idle |
| §4.6 | The baselines' environments | 25 min | idle |
| §4.7 | NCCL's transport and the exactness check | 25 min | busy |
| §4.8 | The checks, eight systems | 1 h | busy |
| §4.9 | The GPU pool | 15 min | busy |
| §4.10 | The check at H = 400 and the gate | 1.5 h | busy |
| §4.11 | Calibration: `unified` at caps 24, 12 and 48 | 3.5 to 4 h | busy |
| §4.12 | The rates and the sweep (handoff §5.2 to §5.5) | about 30 h a column | busy |

§4.3 to §4.6 can overlap (downloads and builds). Run §4.2 before them, while the drive is still empty and idle.

## 1. The issue: the Vast box's drive

This section exists so that the next box is chosen, and accepted, on its drive. By its end the reader knows what the
Vast drive did, what that does to the comparison, and what to require of the next one.

**The drive.**
- Model: FIKWOT FX991 4TB (firmware Y1125B00), PCIe 4.0 x4, a consumer drive. It is the box's only disk.
- Layout: the container's root is an overlay on the host's XFS on this drive, under a 2,048 GiB project quota. That
  root holds the weights, the image, the venvs and `/mnt/ssd` (measured 2026-12-16, LOG.md "Inventory" and "The disk").
- Limits: TRIM and mounts are out of reach, because the box is an unprivileged container.

**What it did.** All page-file tests use 5 MiB O_DIRECT files, the SGLang L3's layout at TP 4, with four writers unless
noted. Scripts and logs are in `evaluations/rtx70b/setup/disk_bench/`. Everything was measured 2026-12-16.

| Time | Drive before | Test | Write GB/s | Read GB/s | Log |
|---|---|---|---|---|---|
| 17:00 | downloads running | `dd`, 4 GiB in 4 MiB blocks | 3.4 | 3.9 | LOG.md "The disk tier's folder" |
| 18:52 | after the checks | 4 x 400 files, 8.4 GB | 5.71 | 3.09 | `results/pool_probe_70b_vast4x_20261216/run.log` |
| 18:53 | right after | 16 x 100 files | 0.49 | 5.49 | same |
| 19:03 | about 10 min idle | 4 x 3,000 files, 62.9 GB | 5.06 | 4.64 | same |
| 19:04 | right after | 8 x 1,500 files, 62.9 GB | 0.23 (268 s) | 4.93 | same |
| 19:10 | 3 min idle | 4.2 GB | 0.08 | 5.53 | same |
| 19:13 to 19:19 | idle; a 0.52 GB burst every 3 min | | 0.07, 4.40, 3.82 | | `recovery.log` |
| 19:20 | 11 min idle | 4 x 2,400 files, 50.3 GB | 5.44 | 4.28 | `cache_size_1920.log` |
| 21:15 | 27 min idle | `sustained.py 120 4 180` | 4.36 for the first 50 GB, 3.18 from 100 GB | 3.89 | `sustained_vast4x_20261216.log` |
| 21:18 | 2 min after | `sustained.py 600 4 600` | 2.4 to 4.2 up to 129 GB, then 0.06 to 0.72; from 100 GB 0.34; 293.5 GB in 600 s | 4.48 | `sustained_vast4x_20261216_b.log` |

What the table shows:
- Bursts go in at 2.4 to 5.7 GB/s.
- The fast region's size depends on the drive's state. It was about 60 GB at 19:03, after the afternoon's checks. At
  21:15 it was about 250 GB, the two `sustained.py` runs together, after 27 min idle.
- Past it, writes run at 0.06 to 0.7 GB/s for as long as they continue (9 min at 21:19 to 21:28). About 10 min idle
  restores it.
- Reads stay at 3 to 5.5 GB/s throughout.
- Not heat: the sensors read 41 C and 61 C, against limits of 85 C and 92 C.
- So a test that stops early, such as the 21:15 run at 120 GB, passes this drive.

**What it does to the comparison.**
- **The volume written.** With P2P, prefill makes about 1 GB/s of KV. That is derived: about 3,000 tokens/s times
  327,680 B a token (80 layers x 8 KV heads x 128 x K and V x 2 B). The four disk-tier methods write it to the drive
  (`unified`, `sglang_hicache`, `vllm_lmcache`, `continuum_lmcache`; TokenCake has no disk tier). Within 10 minutes,
  LMCache's disk tier already held 170 GB (`vllm_lmcache`) and 165 GB (`continuum_lmcache`; measured, the check at H).
  An hour's run writes far past any cache state above (estimate).
- **The check at H.** This was 10 min at cap 48, K = 72, 0.125 sessions a second. The window from 300 to 600 s gave the
  numbers below (`closed_loop.py`; measured 2026-12-16; the tiers were not yet full, so these are for planning only).

| Method | Requests a second | TTFT (s) | Decode (ms a token) |
|---|---|---|---|
| `tokencake` (no disk tier) | 2.03 | 1.04 | 162 |
| `unified` | 1.95 | 1.09 | 174 |
| `sglang_hicache` | 1.92 | 1.13 | 183 |
| `continuum_lmcache` | 1.63 | 1.15 | 231 |
| `vllm_lmcache` | 1.14 | 27.03 | 90 |
| `vllm_lmcache`, disk tier off (`SSD_CAP_GB=0`) | 2.12 | 1.26 | 154 |

- **The diagnostic.** The last row is the check at H for `vllm_lmcache` with only the disk tier removed
  (`results/calib_70b_vast4x_20261216/diag_nol2/`, 20:49 to 21:04).
  - Without the disk tier, vLLM logged no stall: in 0 of 45 ten-second lines did at most 1 request run while others
    waited.
  - With the disk tier, it stalled in 10 of 48 lines, with 22.8 requests on average deferred on LMCache's lookups and
    loads.
  - So LMCache's server holds lookups and loads behind its slow disk writes. On the H200 box's volume the same method
    stalled in 4 of 363 lines (rate 0.125, 14B).
- **The other three disk-tier methods** kept TTFT near 1.1 s for those 10 minutes, but only because the drive's cache
  had not yet filled. Over an hour, each is write-bound too (estimate).
- **The rest before each arm** (`DISK_SETTLE_S`, §2) gives every arm the same starting state. It does nothing within a
  run.

**The H200 box's drive, for comparison.**
- What it is: a 2.27 TiB attached cloud volume (ext4).
- Its rate: 1.88 GiB/s in each direction, by `dd` O_DIRECT with 4 MiB blocks at 100 % utilization (`RUNBOOK.md` §2.2,
  measured 2026-09-21).
- Under load: reads plus writes together ran at 2.0 to 2.1 GB/s, flat for over an hour
  (`results/campaign34/DECISIONS.md`; `PAPER_INTRO.md`). In main's 14B usercap run, `unified` read 1.55 GB/s and wrote
  0.24 GB/s.
- So the published numbers' disk tier was read-bound; the Vast box's was write-bound.

**What the next box needs.**

| Requirement | Why | Checked by |
|---|---|---|
| Sustained O_DIRECT writes of 2 GB/s or more past the first 100 GB of a 1 TB test, never under 1 GB/s for 10 s; reads 2 GB/s or more | the H200 box's volume did about 2 GB/s; prefill makes about 1 GB/s of KV, and reads share the drive | §4.2 |
| Free space on the disk tier's filesystem: B + 160 GiB (1,760 GiB at B = 1,600; 1,960 GiB at main's 1,800) | every disk tier gets B (§2); the 160 GiB covers SGLang's cleaner between passes and the run folders | §4.1 |
| Preferably a disk of its own for `/mnt/ssd` | on the Vast box the root overlay shared the drive with the weights and the image | §4.1 |
| 4x RTX PRO 6000 Blackwell, 97,887 MiB each | the GPU pool of 720,000 tokens was measured on them | §4.1, §4.9 |
| A host memory limit of about 454 GB or more (the cgroup's `memory.max`, or the RAM on a VM) | at H = 400 GB a method held at most 420.9 GB, 33.2 GB under the Vast box's limit of 454.1 GB | §4.1, §4.10 |
| Docker that can run containers | main's evaluations run SGLang in a container (the author: use docker where main does); without it, §4.4's native path | §4.1 |
| GPUs that allow P2P (`NCCL_P2P_LEVEL=SYS` at least) | without it NCCL goes through host memory and prefill is 4 times slower | §4.7 |

## 2. What was tested and verified on the Vast box

Everything below was measured on the Vast box on 2026-12-16 unless marked. "Next box" says what to do with each item:
- **carries over**: code or a decision; nothing to redo.
- **redo**: the same procedure, expected to give the same result.
- **re-measure**: the result depends on the box, and the Vast value is a prior.

**The checkout.** Branch `8xrtx6000pro` (HEAD `47915e2a45`) with `origin/main` `9425b9f29c` merged by `git merge
--no-commit --no-ff`. No conflict is left, and nothing is committed (LOG.md "The checkout").
- Next box: carries over through §3.1's commit.

**The traces.** Their sha256 equal `REPRODUCE.md`'s pins: `freeinference_swebench` `4d318b19...`, `openhands_gaia`
`13481902...` and `terminal_bench_v2` `faadb62a...`.
- Next box: redo the check (§4.3).

**The engine copies.** Their tree ids equal `ENGINES.txt`'s: `ce2c4b15...` (`engine_main1f68_20261201`), `5629141e...`
(`engine_fa3fix_20261122`) and `1fbd29be...` (`engine_tp_20261206`, which is `47915e2a45:python`). That holds once the
git-ignored `python/sglang/kernels/ops/moe/trtllm_lora_temp/data/` is restored from each copy's commit.
- Next box: redo (§4.3).

**The weights.** `meta-llama/Llama-3.3-70B-Instruct` at the official revision `6f6073b423013f6a7d4d9f39144961bfbfbc386b`,
132 GiB.
- The official repo is gated and no token was used. All 36 files came from the public mirror
  `yejingfu/Llama-3.3-70B-Instruct` and were byte-checked against the official tree's hashes
  (`setup/fetch_llama33_mirror.log`).
- Next box: redo (§4.5).

**The SGLang runtime.** Docker cannot run on the Vast box: it is an unprivileged container, and `unshare` is refused.
Main's image was used instead, by digest (image id `be0a84d5...`), unpacked and run natively behind a `docker` stand-in.
- Same as main's container: its 361 packages equal main's container's freeze, and `/usr/local/cuda-13.0` is byte for
  byte the image's.
- The host's instead: the kernel, glibc 2.39-0ubuntu8.13, the NVIDIA driver 620.73.04, and memlock 8 MiB. CUDA's pinned
  memory works under that memlock; `mlock` itself fails (LOG.md "Docker cannot run here").
- Next box: redo, with docker if it can run (§4.4).

**The baselines' environments.** Four venvs, each equal to its lock (uv 0.12.17, CPython 3.12.14).
- TokenCake at `1901ebf`; Continuum at `316a587` with its patch.
- For Continuum, CUDA 12.9's redistributables and LMCache 0.3.6's `c_ops` rebuilt for sm_120 (LOG.md "The baselines'
  environments").
- Next box: redo (§4.6).

**NCCL** (LOG.md "NCCL"; `setup/nccl_bench/`). The four GPUs meet only at the CPU (`PHB`), so NCCL's defaults pick its
SHM transport through host memory.
- At the defaults: 4.2 to 5.0 GB/s of bus bandwidth. An 8,192-token chunk's 160 all-reduces take 7.2 s, so prefill is
  bound by the all-reduces (a cold 20,000-token prompt: 29.6 s).
- With `NCCL_P2P_LEVEL=SYS`: P2P, 1.72 s a chunk, and a decode step's all-reduce takes 0.10 ms instead of 0.38. The same
  holds in all four environments.
- Exactness with it: 0 mismatched elements of 18,513,903,616 in each environment.
- Next box: re-measure; the topology decides (§4.7).

**The checks, with P2P** (`results/checks_70b_vast4x_20261216_p2p/summary.txt`). All eight systems PASS (check and
probe). The largest rope-probe logprob difference between engines is 0.0667 (the first RTX box: 0.0787). TTFT in seconds:

| System | Cold | Warm | Extend | Tiers |
|---|---|---|---|---|
| `ours` | 7.032 | 0.086 | 0.915 | host 0.249, ssd 19.065 |
| `hicache` | 14.912 | 0.083 | 0.910 | host 0.212, ssd 14.404 |
| `sglang_vanilla` | 10.056 | 0.080 | 0.904 | gpu_evicted 6.816 |
| `vllm_vanilla` | 7.248 | 0.075 | 0.864 | gpu_evicted 6.762 |
| `vllm_lmcache` | 7.425 | 0.084 | 5.177 | l1_cpu 0.296, l2_ssd 19.337 |
| `continuum_lmcache` | 7.472 | 0.068 | 0.850 | l1_cpu 0.197, l2_ssd 23.663 |
| `tokencake` | 7.806 | 0.093 | 0.861 | gpu_evicted 6.766 |

- The disk stages' 14 to 24 s are the drive again: the fillers' writes had not landed when the checked prompt came back.
- Next box: redo (§4.8); the disk stages should come down there.

**The level row** (handoff §3.9). Recomputing an evicted 20,000-token prompt took 6.816 s (`sglang_vanilla`), 6.762
(`vllm_vanilla`), 6.788 (`continuum`) and 6.766 (`tokencake`). That is within 1.008x, against the bound of 1.3x.
- Next box: redo, as part of §4.8.

**TokenCake's preservation at TP 4.** Turn 1 found 20,000 of 20,528 prompt tokens in CPU memory with `--wait-s 60`. This
was the first RTX box, 2026-12-08 (LOG.md:400-403); it was not rerun on the Vast box.
- Next box: carries over (code); rerunning it is optional.

**The GPU pool: 720,000 tokens a GPU for every method** (`GPU_KV_TOKENS` in `evaluations/models/llama3_3_70b.env`).
- Size: 16.9 % over the 616,128 tokens SGLang sized at main's `--mem-fraction-static 0.85`. SGLang gets 0.94.
- Free at idle: `vllm_lmcache` 4,394 MiB, `continuum_lmcache` 5,073, `tokencake` 4,809. SGLang has about 2.95 GiB after
  its graphs (LOG.md "The GPU pool: 720,000 tokens"; `results/pool_probe_70b_vast4x_20261216/`).
- Under load: at most 95,324 MiB of 97,887 (LOG.md "The check at H = 400";
  `results/calib_70b_vast4x_20261216/check_h400/gpu_sglang_hicache.tsv` and `gpu_unified.tsv`).
- Next box: re-measure if the GPUs or the driver differ; otherwise a short probe (§4.9).

**The host tier: H = 400 GB for every method, under the cgroup's 454.1 GB** (`results/calib_70b_vast4x_20261216/`,
`chain.log`, `check_h400/`). The gate passed at 20:49:02Z and again at 21:06:20Z:

| Method | Requests, errors | Held memory at most | Least headroom | A GPU at most (MiB) |
|---|---|---|---|---|
| `tokencake` | 1,060, 0 | 290.9 GB | 163.3 GB | 93,992 |
| `vllm_lmcache` | 713, 0 | 416.7 GB | 37.4 GB | 94,917 |
| `continuum_lmcache` | 898, 0 | 416.6 GB | 37.6 GB | 93,896 |
| `sglang_hicache` | 1,012, 0 | 420.9 GB | 33.2 GB | 95,324 |
| `unified` | 1,020, 0 | 420.9 GB | 33.2 GB | 95,324 |

- No OOM kill. Every tier allocated in full: SGLang 4 of 4 pools of 100 GB; TokenCake 256 GiB on 4 of 4 ranks; no LMCache
  allocation or pinning failure.
- Next box: redo (§4.10).

**TokenCake's tier.** Unpatched, its per-rank CPU tier takes power-of-two sizes.
- 64 GiB a rank, 256 GiB in all (274.9 GB), is the closest to 400 GB that fits; 128 GiB a rank would be 549.8 GB.
- The author's decision: "just use the closest available size". The staged exact-size patch is not used.
- Next box: carries over.

**The SGLang host-pool check against the page cache.**
- At H = 400 both SGLang arms first refused to boot: "Requesting 100.00 GB but only have 70.13 GB free". The engines'
  check counts the cgroup's page cache as used, and here that held the 145 GB of weights just read.
- `baselines/common/run_baselines.sh` now drops the weights' pages once every rank has loaded them
  (`posix_fadvise(DONTNEED)`; 157 GB to 16 GB in use). Then 4 of 4 pools of 100 GB were allocated. It acts only where
  the cgroup has a memory limit (LOG.md "The check at H = 400").
- Next box: carries over.

**The SSD budget: B = 1,600 GiB for every disk tier.** This was set by the Vast box's quota; main used 1,800.
- `vllm_lmcache` gets `SSD_CAP_GB=1600`, and `continuum_lmcache` 400 a worker.
- SGLang's L3 gets it through `L3_BUDGET_GIB`, which sets the cleaner's marks (LOG.md "The SSD budget"). At 292 GiB in
  use they were 92.344 and 83.663, in the `sglang_hicache` check's driver log:
  `results/calib_70b_vast4x_20261216/check_h400/sglang_hicache/70B_FreeInference/points/n48_s0/driver_sglang_hicache_1216_201505.log:4`.
- Next box: decide (§5).

**The rest before each arm.** `DISK_SETTLE_S` and `DISK_SETTLE_PROBE` in `run_baselines.sh` rest the drive, then require
a 2.1 GB burst to write at 3 GB/s or more. Tested (LOG.md "The disk").
- Next box: optional on a drive that passes §4.2.

**A first rate scale** (derived; planning only). Main's rule gives c = X_max / 57.5 sessions a second. With about 2
requests a second at cap 48 in the check's window, c is about 0.035. On the next box the calibration's X_max decides.

## 3. Before the Vast box is released

This section exists because the Vast box's work is not in git. By its end, the branch on GitHub holds it, and releasing
the box loses only what §4 rebuilds.

### 3.1 Commit and push the branch

**Status:** done 2026-12-16, by Claude at the author's request ("push everything we did on this box to the rtx
branch"): the merge commit whose parents are 47915e2a45 and 9425b9f29c, on `origin/8xrtx6000pro` (LOG.md "The commit
and push")
**Goal:** carry the Vast box's work to the next box. It exists only in this working tree: the merge with main, the
launcher's fixes, the setup scripts, the check records and LOG.md.
**Runs on:** host (the Vast box), as `wanhr`, in `/home/wanhr/sglang`; the author runs it (the standing rule: the author
does git)
**Touches:** `agent_cache/evaluations/rtx70b/LOG.md:733` (an address replaced), the git index, one merge commit on
`8xrtx6000pro`, the remote branch `origin/8xrtx6000pro`
**Takes:** about 10 min; GPUs idle

```bash
# host (Vast box): before any commit, the H200 box's address on LOG.md:733 becomes a placeholder (the standing rule)
cd /home/wanhr/sglang && sed -i -E "733s/([0-9]{1,3}\.){3}[0-9]{1,3}/[the H200 box's address]/g" agent_cache/evaluations/rtx70b/LOG.md && echo "addresses left on line 733: $(sed -n 733p agent_cache/evaluations/rtx70b/LOG.md | grep -cE '([0-9]{1,3}\.){3}[0-9]{1,3}')"
```
-> prints `addresses left on line 733: 0`.
- This fixes the tip only. The address stays in the branch's history, on line 733 of LOG.md in commit 47915e2a45,
  committed 2026-12-12 and on GitHub. Only a history rewrite and a force push would take it out: the author's
  decision. GitHub keeps an old commit reachable by its id until its support purges it.

```bash
# host (Vast box): stage the merge and the box's files, plus the *.out records that the ignore rules skip
cd /home/wanhr/sglang && git add -A agent_cache .claude && git add -f agent_cache/evaluations/rtx70b/setup/baseline_envs_vast4x_20261216/*.out agent_cache/evaluations/rtx70b/setup/nccl_bench/*.out agent_cache/evaluations/rtx70b/setup/pool_tp4_vast4x_20261216.out && echo "staged files: $(git diff --cached --name-only | wc -l)"
```
-> prints `staged files: ` and about 2,800 (estimate: 2,761 changed or new at 21:30Z, plus the five `.out` files).

```bash
# host (Vast box): every public-range IPv4-like string the commit adds, outside the lock, freeze and build logs
cd /home/wanhr/sglang && git diff --cached --name-only | grep -vE 'requirements\.lock|freeze|baseline_envs_.*\.log|\.lock$' | tr '\n' '\0' | xargs -0 grep -IhoE '(^|[^0-9.=-])([0-9]{1,3}\.){3}[0-9]{1,3}\b' 2>/dev/null | grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' | grep -vE '^(127\.|0\.0\.0\.0$|10\.|172\.(1[6-9]|2[0-9]|3[01])\.|192\.168\.)' | sort -u
```
-> pass: prints only `9.14.0.64`, cuDNN's version. Tested at 21:3xZ over every changed or new file: before the redaction
it also printed the H200 box's address, and nothing else.
- The private ranges it skips are container-internal addresses in NCCL's and vLLM's logs, such as Docker's
  `172.17.0.x`. Main's committed logs carry the same kind.
- Any other address: find it with `git grep --cached -n '<it>'`, replace it as above, and `git add` that file again.

```bash
# host (Vast box): the merge commit (parents: this branch and main's 9425b9f29c), then the push
cd /home/wanhr/sglang && git commit -q -m "70B on the 4x RTX PRO 6000 Vast box: main merged, setup, checks at H = 400, the drive" && git push origin 8xrtx6000pro && git log -1 --format='parents: %P'
```
-> the push ends `8xrtx6000pro -> 8xrtx6000pro`, then `parents: 47915e2a45... 9425b9f29c...`.

**Expected result:** `git status --short` prints nothing, and `git log origin/8xrtx6000pro -1` is the merge commit.
**If it differs:**
- `git commit` stops on unmerged paths: none were left at 21:30Z (`git diff --name-only --diff-filter=U` printed
  nothing). Resolve any that appear.
- The push is rejected: the remote branch moved. Run `git pull --no-rebase origin 8xrtx6000pro`, then push again.
**Expected lessons:**
- What is not committed goes with the box.
- §4 rebuilds the rest, which is not in git: the unpacked image (48 GB), the weights (132 GiB), the venvs, and the
  engine copies' ignored data folders.

## 4. Steps on the next box

This section brings the next box from bare to the sweep. Each step says how to tell whether the box behaves like the
Vast box, and where it may not. By its end the calibration has run and the rate points are written.

The paths assume the user `wanhr` and the checkout at `/home/wanhr/sglang`, as on both RTX boxes; the scripts use
absolute paths. `<BOX>` is a short lower-case name for the next box with its date, such as `vast4xb_20261220`. It names
the box's folders (§4.3) and logs; use the same one throughout.

### 4.1 Inventory, and go or no-go on the box

**Status:** not started
**Goal:** know, before any setup, whether the box meets §1's requirements: GPUs, memory limit, drive and docker. A box
that fails is then rejected in minutes.
**Runs on:** host, as `wanhr` (sudo where shown)
**Touches:** read-only, except `/mnt/ssd`, created empty if missing
**Takes:** 10 min; GPUs idle

```bash
# host: the GPUs (four RTX PRO 6000 Blackwell, 97,887 MiB each), what is on them, and their PCIe topology
nvidia-smi --query-gpu=index,name,memory.total,memory.used,pci.bus_id,uuid --format=csv,noheader; nvidia-smi topo -m | head -6
```
-> four lines `... RTX PRO 6000 Blackwell ..., 97887 MiB, 1 MiB, ...`. Record the UUIDs. In the topology matrix, `PIX`
or `PXB` between GPUs means a PCIe switch, and P2P is likely NCCL's default. `NODE`, `PHB` or `SYS` means §4.7's setting
is likely needed, as on the Vast box. Memory in use on an idle box means a provider's service: see the next block.

```bash
# host: a provider's SGLang service that autostarts (the Vast box had one, loading a model on all four GPUs)
grep -H 'autostart' /etc/supervisor/conf.d/sglang.conf 2> /dev/null || echo "no sglang service"; echo "SGLANG_MODEL lines in /etc/environment: $(grep -c SGLANG_MODEL /etc/environment 2> /dev/null)"
```
-> pass: `no sglang service`, or `.../sglang.conf:autostart=false`. Vast's other supervisor services (caddy, cron, the
portal) autostart harmlessly.
- If it says `autostart=true`, do as on the Vast box (LOG.md "Inventory"). Keep a copy: `sudo cp -p
  /etc/supervisor/conf.d/sglang.conf /etc/supervisor/conf.d/.sglang.conf.orig`. Set `autostart=false` in it, then run
  `sudo supervisorctl update sglang`. On the Vast box, `supervisorctl` was `/opt/sys-venv/shim/supervisorctl`.
- Every GPU must then show 1 MiB.

```bash
# host: the memory ceiling: the cgroup's limit if there is one, else the RAM
echo "cgroup memory.max: $(cat /sys/fs/cgroup/memory.max 2> /dev/null || echo none)"; echo "RAM bytes: $(awk '/MemTotal/ {printf "%d", $2 * 1024}' /proc/meminfo)"; echo "/dev/shm bytes: $(df -B1 --output=size /dev/shm | tail -1)"
```
-> pass: the limit, or the RAM where the limit is `max` or `none`, is 454,000,000,000 or more (the Vast box:
454,118,342,656). Lower than that: H = 400 does not keep the Vast box's 33 GB of headroom. Ask the author whether to lower
H for all five.

```bash
# host: the drive behind /mnt/ssd: its device, whether it is the root's, its model, and the free space
sudo mkdir -p /mnt/ssd && echo "ssd: $(findmnt -n -o SOURCE,FSTYPE -T /mnt/ssd)" && echo "root: $(findmnt -n -o SOURCE,FSTYPE -T /)" && echo "free GiB: $(df -B1G --output=avail /mnt/ssd | tail -1)" && echo "nvme models: $(cat /sys/class/nvme/nvme*/model 2> /dev/null | tr -s ' ' | paste -sd',' -)"
```
-> record all four. The Vast box printed `ssd: overlay overlay`, `root: overlay overlay` (one disk for both), `free GiB:
1757` and `nvme models: FIKWOT FX991 4TB`: that is the pattern to avoid.
- **The model.** A datacenter NVMe or a provisioned cloud volume is what is wanted. A consumer model is suspect; §4.2
  decides either way.
- **Free space.** Pass: 1,760 GiB or more for B = 1,600, or 1,960 GiB for main's 1,800 (§5). A disk shared with the root
  also holds the weights, the image and the venvs: about 230 GiB more (estimate).
- **A separate disk.** Mounting and formatting it are handoff §3.3. `L3_DEVICE` (§4.4) must then name it.

```bash
# host: can this box run containers? (the Vast box could not: an unprivileged container, unshare refused)
sudo unshare --mount --pid --fork true && echo "namespaces: ok" || echo "namespaces: refused"; echo "$(grep CapEff /proc/self/status)"
```
-> `namespaces: ok`: docker can run, and §4.4 takes main's docker path. `namespaces: refused`: §4.4's native path.

**Expected result:** four RTX PRO 6000 Blackwell GPUs at 97,887 MiB and 1 MiB in use, a memory ceiling of 454 GB or
more, and a drive with the free space above. That is a go for §4.2.
**If it differs:**
- Another GPU model or size: the GPU pool and every number in §2 must be measured again; tell the author before going on.
- Less memory: as above.
**Expected lessons:** the Vast box looked right on paper (4 TB NVMe, 440 GB RAM). Its drive's model and its cgroup's
limit, not its listing, decided what it could do.

### 4.2 The drive's acceptance test

**Status:** not started
**Goal:** accept or reject the box on its drive (§1), and decide whether each arm rests the drive first (`SETTLE`, §5).
**Runs on:** host, as `wanhr`; `/mnt/ssd/baselines` must exist and be writable (`sudo mkdir -p /mnt/ssd/baselines && sudo
chown wanhr:wanhr /mnt/ssd/baselines`)
**Touches:** writes, reads back and deletes up to 1,000 GB of page files in `/mnt/ssd/baselines/disk_bench_sustained/`;
writes `evaluations/rtx70b/setup/disk_bench/sustained_<BOX>.log`
**Takes:** about 10 min on a 2 GB/s drive, 30 min at most; GPUs idle. Run it with nothing else writing to the drive.

```bash
# host: write 5 MiB O_DIRECT page files with 4 writers until 1,000 GB or 30 min, read them back, delete them
cd /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/disk_bench && python3 -I sustained.py 1000 4 1800 | tee sustained_<BOX>.log
```
-> a line every 10 s (`... GB/s  total ... GB`). Then `WRITE ... first 50 GB a GB/s; 50 to 100 GB b GB/s; from 100 GB c
GB/s; slowest 10 s from 100 GB d GB/s`, then `READ ... GB/s`.
- **Pass:** c of 2 or more, d of 1 or more, and READ of 2 or more, with the run reaching 1,000 GB.
- **Fail:** c under 1. This is the Vast box's problem; reject the box.
- **Between:** c from 1 to 2. Usable but tight; ask the author.
- To stop it: Ctrl-C, then `rm -rf /mnt/ssd/baselines/disk_bench_sustained`.

**Expected result:** a datacenter NVMe or a provisioned volume has no knee. Its 10 s lines stay within about 20 % of one
another from start to end (estimate). The H200 box's volume ran at about 2 GB/s.
**If it differs:**
- `STOP: ... free`: free space first (§4.1).
- A knee late in the run, say after 500 GB: the drive has a large write cache. Run again after 15 min idle with `2000 4
  2700` and judge it on that run. A 1-hour run's disk tier writes about 1 TB or more (estimate).
**Expected lessons:**
- The Vast drive passed a 120 GB run (3.18 GB/s from 100 GB) and failed the run after it (0.06 to 0.7 GB/s past
  129 GB). Only a test longer than the drive's cache says anything.
- On a pass with no knee, the rest before each arm buys nothing: `SETTLE=no` matches main's runs and saves 10 min an arm,
  about 4 h a column (§5).

### 4.3 The checkout, the engine copies, the traces, the box's script copies

**Status:** not started
**Goal:**
- the branch with main merged;
- three engine copies whose tree ids equal `ENGINES.txt`'s;
- the traces at `REPRODUCE.md`'s sha256;
- copies of the box-named scripts, so the next box's logs and records do not overwrite the Vast box's.
**Runs on:** host, as `wanhr`
**Touches:**
- `/home/wanhr/sglang` (the clone);
- the ignored `trtllm_lora_temp/data/` folder in each of `agent_cache/frozen/engine_*`;
- new folders `evaluations/rtx70b/setup/{baseline_envs,lmcache036_sm120,nccl_bench,pool_probe}_<BOX>/` and
  `results/calib_70b_<BOX>/`.
**Takes:** 15 min; GPUs idle

```bash
# host: the branch, as §3.1 pushed it (<REMOTE>: the output of `git -C /home/wanhr/sglang remote get-url origin` on the Vast box)
git clone -b 8xrtx6000pro <REMOTE> /home/wanhr/sglang && git -C /home/wanhr/sglang log -1 --format='head: %h, parents: %p'
```
-> `head: <the merge commit>, parents: 47915e2a45 9425b9f29c` (short forms).

```bash
# host: restore the git-ignored data folder each engine copy lacks, from the copy's commit; print each tree id
cd /home/wanhr/sglang && for spec in engine_main1f68_20261201:1f68567e937674018752d908026b594da12c476b engine_fa3fix_20261122:a7791bd20ec7cd6594440a8f3ee1488bf3187cb1 engine_tp_20261206:47915e2a45; do N=${spec%%:*}; C=${spec#*:}; git archive $C python/sglang/kernels/ops/moe/trtllm_lora_temp/data | tar -x -C agent_cache/frozen/$N && echo "$N: tree $(/usr/bin/python3 -B agent_cache/evaluations/scripts/tree_id.py agent_cache/frozen/$N/python)"; done
```
-> three lines with trees `ce2c4b15...`, `5629141e...` and `1fbd29be...`, the ids `agent_cache/evaluations/ENGINES.txt`
pins. Before the restore, the first two gave `2a2e9bff...` and `c3caa5dd...` on the Vast box.

```bash
# host: the three traces against REPRODUCE.md's pins
cd /home/wanhr/sglang/agent_cache && for t in freeinference_swebench openhands_gaia terminal_bench_v2; do s=$(sha256sum data/eval/$t.programs.jsonl.gz | cut -c1-64); echo "$t: $(grep -c "$s" evaluations/REPRODUCE.md) pin(s) match ${s:0:8}"; done
```
-> three lines `...: 1 pin(s) match`, with `4d318b19`, `13481902` and `faadb62a`.

```bash
# host: the next box's own copies of the box-named scripts (B in GiB and SETTLE from §4.2 and §5; here B 1600, settle no)
bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/new_box_copies.sh <BOX> 1600 no
```
-> `copies for <BOX>: ok (B 1600 GiB, settle no): ...`, listing the five folders. It refuses to overwrite a copy, and
says why on any other `STOP`.

**Expected result:** the merge commit checked out, the three tree ids and the three trace pins as above, and five new
folders.
**If it differs:**
- A tree id differs: the restore did not run, or the copy was edited. `git status agent_cache/frozen` shows what.
- A trace differs: the clone is not the pushed branch.
**Expected lessons:** the engine copies are tracked but their `trtllm_lora_temp/data/` is git-ignored, so every fresh
clone lacks it until restored. The tree id is what catches it. `evaluations/ENGINES.txt` comes from main, where the
copies are not tracked: its rebuild recipe skips a folder that exists, so on this branch the restore above is the step.

### 4.4 The SGLang runtime: docker, or main's image natively

**Status:** not started
**Goal:** the container `sglang_hicache` that main's scripts call (`docker exec sglang_hicache ...`), with main's image,
main's kernel and this box's two settings (`NCCL_P2P_LEVEL`, `L3_DEVICE`).
**Runs on:** host, as `wanhr` with sudo
**Touches:**
- the docker path: a container `sglang_hicache`;
- the native path: `/opt/sglang_image` (about 48 GB), the links `/opt/sglang`, `/sgl-workspace/sglang` and
  `/root/.cache/huggingface` (existing ones are moved aside, not deleted), and `/usr/local/bin/docker`.
**Takes:** docker: 15 min plus the image pull; native: about 45 min (measured on the Vast box: fetch 21 min, unpack
257 s); GPUs idle

**The docker path**, when §4.1 printed `namespaces: ok`: handoff §3.4 creates the container, then RUNBOOK §2.3 installs
main's kernel. Create it with `-e NCCL_P2P_LEVEL=SYS` (§4.7; `chain.sh` checks it). If `/mnt/ssd` is a disk of its own,
also pass `-e L3_DEVICE=<the device>`. Without it, `scripts/start_server.sh:132-134` expects `/dev/vdc`, the H200 box's.
Then run the last two blocks below.

**The native path**, when §4.1 printed `namespaces: refused`, as on the Vast box (LOG.md "Docker cannot run here"):

```bash
# host: fetch main's image by digest from Docker Hub, every blob checked against its digest (about 20 min, 15.4 GB)
sudo mkdir -p /opt/sglang_image && sudo chown wanhr:wanhr /opt/sglang_image && cd /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup && WORKERS=4 /usr/bin/python3 -I fetch_image_rootfs.py /opt/sglang_image > fetch_image_rootfs_<BOX>.log 2>&1; tail -1 fetch_image_rootfs_<BOX>.log | cut -c1-80
```
-> `DONE: image sha256:be0a84d5e00e5235bd65414817c4ec1b78e9b1938ff929ac010df8d7bd4d0e88 ...`, the id
`evaluations/env/container.txt` names.

```bash
# host: apply the 70 layers as docker's layer store would, as root (about 5 min)
cd /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup && sudo /usr/bin/python3 -I unpack_image_rootfs.py /opt/sglang_image > unpack_image_rootfs_<BOX>.log 2>&1; tail -1 unpack_image_rootfs_<BOX>.log
```
-> `DONE: 70 layers in ... s, 353384 files, 46018 dirs, 9055 symlinks, 98 hardlinks, 5848 whiteouts, 1 xattrs, 0
xattr_skipped, 0 devices`.

```bash
# host: the container's bind mounts become links, and /opt/sglang the image's venv; a real folder there is moved aside
for pair in /opt/sglang:/opt/sglang_image/rootfs/opt/sglang /sgl-workspace/sglang:/home/wanhr/sglang /root/.cache/huggingface:/home/wanhr/.cache/huggingface; do L=${pair%%:*}; D=${pair#*:}; if sudo test -e "$L" && ! sudo test -L "$L"; then sudo mv "$L" "$L.moved_<BOX>"; fi; sudo mkdir -p "$(dirname "$L")" "$D" && sudo ln -sfn "$D" "$L" && echo "$L -> $(sudo readlink "$L")"; done
```
-> three lines: `/opt/sglang -> /opt/sglang_image/rootfs/opt/sglang`, `/sgl-workspace/sglang -> /home/wanhr/sglang` and
`/root/.cache/huggingface -> /home/wanhr/.cache/huggingface`.

```bash
# host: the venv runs the image's own interpreter, not the host's (two files of the unpacked image change)
R=/opt/sglang_image/rootfs; V=$R/opt/sglang; sudo ln -sfn $R/usr/bin/python3.12 $V/bin/python3 && sudo sed -i "s|^home = /usr/bin\$|home = $R/usr/bin|; s|^executable = /usr/bin/python3.12\$|executable = $R/usr/bin/python3.12|" $V/pyvenv.cfg && diff /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_native/pyvenv.cfg.image $V/pyvenv.cfg
```
-> the diff shows exactly two lines changed, `home` and `executable`, both now under `/opt/sglang_image/rootfs/usr/bin`.

```bash
# host: `docker` becomes the stand-in that plays the container sglang_hicache (setup/docker_native/docker)
sudo ln -sfn /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_native/docker /usr/local/bin/docker && hash -r && docker ps --format '{{.Names}} {{.Status}}'
```
-> `sglang_hicache Up ...`.
- The stand-in takes the container's environment from `setup/docker_native/container.env`. That file holds
  `NCCL_P2P_LEVEL=SYS`, `L3_DEVICE=overlay` and `HF_HUB_OFFLINE=1`.
- If `/mnt/ssd` is a disk of its own, set `L3_DEVICE` there to its device. That edits a tracked file: record it in
  LOG.md.

**Both paths:**

```bash
# container: sglang_hicache: main's kernel (RUNBOOK §2.3), then the packages against main's container's freeze
docker exec -i sglang_hicache pip install --no-deps --require-hashes -r /sgl-workspace/sglang/agent_cache/evaluations/env/sglang_kernel.lock | tail -1; docker exec sglang_hicache pip list --format=freeze | diff - /home/wanhr/sglang/agent_cache/evaluations/env/sglang_container_freeze.txt && echo "freeze: equal"
```
-> `freeze: equal`.

```bash
# container: sglang_hicache: torch sees the four GPUs, and a 32 GiB pinned tensor works under this box's memlock
docker exec sglang_hicache python3 -c "import torch; print('gpus:', torch.cuda.device_count()); x = torch.empty(32 << 30, dtype=torch.uint8, pin_memory=True); print('pinned GiB:', x.numel() >> 30)"
```
-> `gpus: 4`, then `pinned GiB: 32` (32 s on the Vast box, under its 8 MiB memlock).

**Expected result:** `docker ps` lists `sglang_hicache` as Up, the freeze is equal, and both lines above print.
**If it differs:**
- `fetch` fails on a digest: the download was corrupt. Run it again; it checks every blob.
- The freeze differs: the kernel lock did not install. Read pip's output.
**Expected lessons:** the native path reproduces main's container's userland exactly. It keeps the host's kernel,
driver and glibc, and no namespaces; LOG.md lists every difference.

### 4.5 The weights

**Status:** not started
**Goal:** `meta-llama/Llama-3.3-70B-Instruct` at revision `6f6073b423013f6a7d4d9f39144961bfbfbc386b`, byte-checked, in
the HF cache that `/root/.cache/huggingface` links to.
**Runs on:** host, as `wanhr`; or in the container, on the docker path
**Touches:** `/home/wanhr/.cache/huggingface/hub` (132 GiB); `evaluations/rtx70b/setup/fetch_llama33_mirror_<BOX>.log`
**Takes:** about 25 min at the Vast box's bandwidth (measured 16:3x to 16:58Z); GPUs idle

With an HF token for the gated repo, use handoff §3.5. The token never goes into a file, a log or a recorded command
line. Without one, use the public mirror, every file checked against the official tree's hashes:

```bash
# host: the 36 files at the official revision from the mirror, each checked before it is linked in (native path: the image's python)
mkdir -p /home/wanhr/.cache/huggingface/hub && cd /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup && env -u HF_HOME HF_HUB_DISABLE_TELEMETRY=1 WORKERS=6 /opt/sglang/bin/python3 -I fetch_llama33_mirror.py /home/wanhr/.cache/huggingface/hub > fetch_llama33_mirror_<BOX>.log 2>&1; tail -1 fetch_llama33_mirror_<BOX>.log | cut -c1-110
```
-> `DONE: 36 files of meta-llama/Llama-3.3-70B-Instruct at 6f6073b423013f6a7d4d9f39144961bfbfbc386b ...`. On the docker
path, run the same script in the container (`docker exec -e WORKERS=6 sglang_hicache python3 -I
/sgl-workspace/sglang/agent_cache/evaluations/rtx70b/setup/fetch_llama33_mirror.py /root/.cache/huggingface/hub`).

**Expected result:** the `DONE` line, and `du -sh
/home/wanhr/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct` near 132G.
**If it differs:** a hash mismatch: the script deletes that file and stops. Run it again; if it repeats, the mirror
changed. Compare its commit with `bea369abb868b7e648dbc51e437231616155072c` (LOG.md "The weights").
**Expected lessons:** the mirror is trusted only through the official hashes (`llama33_official_manifest.json`).

### 4.6 The baselines' environments

**Status:** not started
**Goal:** the four venvs of main's `setup.sh` scripts, equal to their locks, plus Continuum's CUDA 12.9 and its LMCache
`c_ops` for sm_120.
**Runs on:** host, as `wanhr`
**Touches:**
- `~/.local/bin/uv`;
- `agent_cache/baselines/*/.venv`;
- `/home/wanhr/.local/cuda-12.9` and `/home/wanhr/.local/lmcache036_sm120_overlay`;
- logs in `setup/baseline_envs_<BOX>/` and `setup/lmcache036_sm120_<BOX>/`.
**Takes:** about 25 min (measured on the Vast box: 18 min for the venvs, 83 s for `c_ops`); GPUs idle

```bash
# host: uv 0.12.17, main's version (evaluations/env/host.md), into ~/.local/bin
cd /tmp && curl -LsSf https://astral.sh/uv/0.12.17/install.sh -o uv_install_0.12.17.sh && env UV_NO_MODIFY_PATH=1 sh uv_install_0.12.17.sh > /dev/null && ~/.local/bin/uv --version
```
-> `uv 0.12.17 (...)`.

```bash
# host: the four venvs, one at a time, by main's setup.sh scripts, with a provider's uv and venv variables cleared (about 20 min)
cd /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup && bash baseline_envs_<BOX>/build_all.sh > baseline_envs_<BOX>/build_all.out 2>&1; cat baseline_envs_<BOX>/build_all.out
```
-> the Vast box's lines, in order:
- `vllm_lmcache rc=0 ...: vllm 0.33.0 lmcache 0.5.7.post1 torch 2.14.0+cu130 cuda available True`
- `vllm_vanilla rc=0 ...: vllm 0.33.0 torch 2.14.0+cu130 cuda available True`
- `tokencake rc=0 ...: vllm 0.22.0 torch 2.11.0+cu130 tokencake ok`
- `continuum rc=0 ...: vllm 0.10.2+precompiled lmcache 0.3.6 torch 2.8.0+cu128 pin threshold 2.0 s`
- then `ALL BUILT`.

```bash
# host: CUDA 12.9's redistributables for Continuum's kernels (nvcc 12.9.86, cudart 12.9.79, cccl 12.9.27, each checked)
bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/cuda129_redist.sh | tail -4
```
-> on the first run `unpacked cuda_cccl-... (sha256 matches the 12.9.1 manifest)`; then, on every run, `Cuda compilation
tools, release 12.9, V12.9.86`, `Build cuda_12.9.r12.9/compiler.36037853_0` and `export
CUDA_HOME=/home/wanhr/.local/cuda-12.9 ...` (measured on the Vast box). A rerun skips the download.

```bash
# host: LMCache 0.3.6's c_ops rebuilt for sm_120, as an overlay of Continuum's lmcache package (about 2 min, CPU only)
bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/lmcache036_sm120_<BOX>/build.sh | tail -2; grep -c 'BUILD OK' /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/lmcache036_sm120_<BOX>/build.log
```
-> an `overlay: /home/wanhr/.local/lmcache036_sm120_overlay/lmcache (c_ops sha256 ...)` line, then `1`. The Vast box's
`c_ops` was `568b4640beb4bab8...`. A rebuild may differ in its bytes, because the build folder's path is embedded
(estimate).

**Expected result:** four `rc=0` lines, `ALL BUILT`, CUDA 12.9 unpacked, and `BUILD OK`.
**If it differs:** `build_all.sh` stops at once on a box that exports a provider's `UV_PYTHON_INSTALL_DIR` or
`VIRTUAL_ENV`. It clears them itself; a shell that sets others shows in the venv's log in `baseline_envs_<BOX>/`.
**Expected lessons:** the venvs come from the tracked locks, so they match across boxes. What does not carry over is
the provider's environment, which the build must clear.

### 4.7 NCCL's transport and the exactness check

**Status:** not started
**Goal:** the all-reduce transport each method's environment gets on this box. Then whether `NCCL_P2P_LEVEL=SYS`, the
Vast box's setting for all five, is still needed, and still exact.
**Runs on:** host, as `wanhr`; GPUs 0 to 3 idle
**Touches:** logs in `evaluations/rtx70b/setup/nccl_bench_<BOX>/`
**Takes:** about 25 min (the Vast box: 9 min for the defaults, about 3 min an environment for each check); GPUs busy

```bash
# host: the 70B's all-reduce sizes in each environment, at NCCL's defaults and with P2P off (about 10 min)
bash -c 'bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_<BOX>/run_all.sh > /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_<BOX>/run_all.out 2>&1'; grep -E '^===|allreduce|via' /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_<BOX>/run_all.out | head -40
```
-> for each environment and setting: its transport (`via SHM/...` or `via P2P/...`) and the all-reduce times. On the
Vast box the defaults gave SHM, with 160 all-reduces of 128 MiB in 7.2 s.

```bash
# host: the same with NCCL_P2P_LEVEL=SYS, in the four environments
for e in sglang_image vllm_lmcache tokencake continuum; do bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_<BOX>/run_tune.sh $e p2p_sys 2>&1 | grep -E '^===|allreduce|via' | head -6; done
```
-> `via P2P/...` in each, and 160 all-reduces in about 1.7 s (the Vast box: 1.717 to 1.725 s).

```bash
# host: exactness with NCCL_P2P_LEVEL=SYS: every rank checks every all-reduce's sum, in the four environments
cd /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_<BOX> && docker exec -e NCCL_P2P_LEVEL=SYS sglang_hicache python3 -I /sgl-workspace/sglang/agent_cache/evaluations/rtx70b/setup/nccl_bench_<BOX>/allreduce_check.py 29802 > check_sglang_image_p2p_sys.log 2>&1; port=29803; for e in vllm_lmcache tokencake continuum; do timeout 900 env -u VIRTUAL_ENV -u HF_HOME NCCL_P2P_LEVEL=SYS CUDA_VISIBLE_DEVICES=0,1,2,3 /home/wanhr/sglang/agent_cache/baselines/$e/.venv/bin/python -I allreduce_check.py $port > check_${e}_p2p_sys.log 2>&1; port=$((port + 1)); done; grep -h 'CHECK' check_*_p2p_sys.log
```
-> four lines `CHECK PASS: 0 mismatched of 18513903616 elements`.

**Expected result:** with `NCCL_P2P_LEVEL=SYS`, P2P in all four environments, about 1.7 s or less for the 160, and four
`CHECK PASS`. Keep `NCCL_P2P_LEVEL=SYS` for all five, as on the Vast box. Where the defaults already pick P2P, it changes
nothing.
**If it differs:**
- A `CHECK FAIL`: P2P corrupts sums on this box. Do not use it; tell the author. Under SHM, prefill is about 4 times
  slower.
- SHM even with the setting: P2P is blocked (IOMMU or ACS). Record it; the author decides.
**Expected lessons:** on PCIe-only RTX PRO 6000s, custom all-reduce is off (more than two PCIe GPUs). NCCL's transport
alone sets prefill's speed, so it is measured per box.

### 4.8 The checks, eight systems

**Status:** not started
**Goal:** the eight systems' correctness checks and rope probes at TP 4 (handoff §3.8), with this box's NCCL setting.
They also give the level row (handoff §3.9).
**Runs on:** host, as `wanhr`; launches through `bash -c` (zsh would run the job at nice 5)
**Touches:** `results/checks_70b_<BOX>/` (logs, `summary.txt`) and a run folder each under `results/`
**Takes:** about 1 h (the Vast box: 17:51 to 18:52Z); GPUs busy

```bash
# host: the eight check boots with P2P, ours on engine_tp_20261206 (about 1 h)
OUT=/home/wanhr/sglang/agent_cache/results/checks_70b_<BOX> && mkdir -p $OUT && bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS OURS_ENGINE=engine_tp_20261206 CHECK_OUT='"$OUT"' setsid nohup bash evaluations/scripts/check_model.sh llama3_3_70b ours hicache sglang_vanilla vllm_vanilla vllm_lmcache continuum continuum_lmcache tokencake > '"$OUT"'/check_model.log 2>&1 < /dev/null &'
```
-> prints nothing. Watch with `tail -f /home/wanhr/sglang/agent_cache/results/checks_70b_<BOX>/check_model.log`. It is
done when `summary.txt` there ends with `ALL CHECKS ENDED`. To stop it: `pkill -f "[c]heck_model.sh"`, then both stop
scripts of handoff §5.3.

**Expected result:**
- eight lines `<system>: PASS (check and probe; run ...)` in `summary.txt`;
- a largest rope difference near 0.07;
- TTFTs near §2's table, the disk stages shorter on a better drive;
- the four `gpu_evicted` times within 1.3x of one another.
**If it differs:**
- A FAIL: its line names the run folder, and the check's JSON names the stage.
- The `gpu_evicted` times differ by more than 1.3x: stop for the author (handoff §3.9).
**Expected lessons:** with the disk tier now fast, the `ssd` and `l2_ssd` stages say what a restore from the disk costs.
On the Vast box they measured the drive's backlog.

### 4.9 The GPU pool

**Status:** not started
**Goal:** confirm that P = 720,000 tokens a GPU boots with a margin for every method on this box's GPUs and driver.
**Runs on:** host, as `wanhr`; the GPUs idle at the start
**Touches:** `results/pool_probe_70b_<BOX>/<method>_720000/`
**Takes:** about 15 min; GPUs busy

```bash
# host: each vLLM-based method boots alone at P tokens; its idle memory per GPU (not a measured run)
cd /home/wanhr/sglang/agent_cache && for m in vllm_lmcache continuum_lmcache tokencake; do env -u HF_HOME -u VIRTUAL_ENV HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS bash evaluations/rtx70b/setup/pool_probe_<BOX>/pool_probe.sh $m 720000 | grep -E '^[0-3], |boot rc'; sleep 5; done
```
-> for each method, `boot rc=0` and four lines `<gpu>, <used> MiB, <free> MiB, 97887 MiB`. On the Vast box free was
4,394 (`vllm_lmcache`), 5,073 (`continuum_lmcache`) and 4,809 MiB (`tokencake`).

**Expected result:** free memory of about 4,000 MiB or more on every GPU for each method. SGLang's margin shows under
load in §4.10: at most 95,324 MiB of 97,887 on the Vast box.
**If it differs:** a boot fails, or a GPU keeps under 3,000 MiB free. Then lower `GPU_KV_TOKENS` in
`evaluations/models/llama3_3_70b.env` for all five, before any point is written; the profile is pinned by points. Record
it.
**Expected lessons:** the pool is the author's "use up the GPU memory", the same for all five. Its size is whatever the
tightest method boots and serves with.

### 4.10 The check at H = 400 and the gate

**Status:** not started
**Goal:** each method booted with the sweep's sizes, and serving 10 min under the box's memory limit:
- H = 400 GB of host tier;
- TokenCake's tier at 372.53 GiB (400 GB), pinned as 4 x 128 GiB = 549.8 GB (§5);
- B of disk tier;
- P of GPU pool;
- on a box of two NUMA nodes, the host tiers on node 0, the GPUs' node, as far as node 0 has room (§5, NUMA).
Then the gate verdict.
**Runs on:** host, as `wanhr`; `chain.sh` checks its own preconditions (no other driver, idle GPUs, the container up,
the environment). On `vast4xb_20261217` it runs on node 0's CPUs: launched elsewhere, it starts itself again under
`taskset`.
**Touches:** `results/calib_70b_<BOX>/check_h400/` (a point and runs each method), `chain.log`, the memory and GPU samples;
on `vast4xb_20261217` also `check_h400/iomon_<method>.log` (the drive's rates, each line dated), and our page cache
under `/home/wanhr`, `/opt/sglang_image` and `/workspace`, dropped before each boot (§5, NUMA)
**Takes:** about 1.5 h (each method 16 to 18 min on the Vast box); GPUs busy

```bash
# host: the five check boots at the sweep's sizes, TokenCake first, 10 min of arrivals each, then the gate
bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS setsid nohup bash results/calib_70b_<BOX>/chain.sh >> results/calib_70b_<BOX>/chain.log 2>&1 < /dev/null &'
```
-> prints nothing. Watch with `tail -f /home/wanhr/sglang/agent_cache/results/calib_70b_<BOX>/chain.log`. It is done at
`check: PASS` (or FAIL) and `chain end`. To stop it, end the chain's whole session:
`pkill -TERM -s "$(pgrep -of '[c]hain\.sh')"`. Killing only `run_baselines.sh` would let the chain start the next method.
Then run both stop scripts of handoff §5.3. LOG.md "Rate evaluation stopped" did the same.

**Expected result:** `check: PASS`, with the gate's per-method lines near §2's H table:
- `DONE` with `errors 0` for all five;
- 4 of 4 SGLang pools of 100 GB;
- TokenCake's `CPU KV: 372.53 GiB` and 4 of 4 ranks allocating;
- least headroom 30 GB or more;
- each GPU more than 512 MiB under its total;
- held up by at least 380 GB for `vllm_lmcache` as for SGLang and Continuum: LMCache pins its whole L1 in the
  background from the boot on, used or not (measured: 85,888 MB in 10 s on this box, 01:57Z,
  `results/20261217_015719_vllm_lmcache/lmcache_server.log`; 381,504 MB in about 4 min on the Vast box);
- `O_DIRECT lines 4 of 4` for each SGLang arm and for `continuum_lmcache` (with `buffered-read warnings 0`), `1 of 1`
  for `vllm_lmcache`, `no disk tier` for TokenCake (measured in this box's checks, 2026-12-17: 4, 4, 4 and 1);
- `bound: LAUNCH 1, boot 1` for each method; anon + shmem up by at least 380 GB on node 0 (TokenCake 522 GB) and by
  under 10 GB on node 1. Otherwise the line says `not all on node 0`: recorded, not a FAIL (§5, NUMA).
Each driver log has three `node memory ...` lines. Before the boot, node 0 should have about 670 to 710 GB free
(estimate: 473.5 GB free at 02:54:51Z, measured, with 234.8 GB of our page cache there, which the launcher drops).
**If it differs:**
- An SGLang arm stops with "Not enough host memory": its driver log lacks `weight cache: dropped`, so the launcher is
  not the branch's.
- An OOM kill, or headroom under 20 GB: H does not fit this box. Ask the author whether to lower H for all five.
- `not all on node 0`, most likely TokenCake's 549.8 GB: node 0 was short when the tier was pinned. The driver log's
  `node memory before the boot` line gives node 0's free memory then; a `node room: WARNING` line there means our page
  cache stayed on node 0. Record the numbers in LOG.md; no question to the author, no stop, no rerun (§5, NUMA).
- `not bound to node 0`: the point lacks `HOST_TIER_NODE=0`, or the launcher ran on other CPUs. The run does not count.
- A `STOP ... STAGE FAILED <method>: no room made on node 0` line in the point's `launcher.log`: our anon + shmem on
  node 0 stayed at 40 GB or more for 10 min after the last arm (a server left running), or the page cache drop or the
  weights' read failed. The driver log's `node room:` line says which.
- The gate reads one method's numbers wrong: read that method's driver log and `memory_<method>.tsv`.
**Expected lessons:** this is the first time the methods hold their full host tiers on this box. A method that fits only
for 10 minutes may still grow over an hour; the calibration's memory samples (`h400/memory_n<cap>.tsv`) are the check.

### 4.11 Calibration: `unified` at caps 24, 12 and 48

**Status:** not started
**Goal:** `unified`'s highest throughput X_max at H = 400, and from it main's rule:
- N* = X_max x cycle, at the largest cap whose TTFT is under 1 s;
- CAP = 1.85 N*, rounded to a multiple of 8, at most 64;
- c = X_max / 57.5 sessions a second.
These set the cap and the rate scale of the sweep (EVAL_PLAN §4.16.3 to §4.16.5).
**Runs on:** host, as `wanhr`
**Touches:** `results/calib_70b_<BOX>/h400/` (three points and their runs), `chain.log`; on `vast4xb_20261217` also
`h400/iomon_n<cap>.log`, and our page cache under `/home/wanhr`, `/opt/sglang_image` and `/workspace`, dropped before
each boot (§5, NUMA)
**Takes:** about 1.2 h a cap (1 h of arrivals plus the boot; plus 10 min where settle is yes); 3.5 to 4 h; GPUs busy; no
`nvidia-smi` while it runs

```bash
# host: unified at caps 24, 12 and 48, an hour each at 0.125 sessions a second (K = 461), after the gate again
bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS METHODS=none setsid nohup bash results/calib_70b_<BOX>/chain.sh 24 12 48 >> results/calib_70b_<BOX>/chain.log 2>&1 < /dev/null &'
```
-> prints nothing. `chain.log` shows `check: PASS`, then `cap 24 start` and the launcher's lines. Each driver log shows
`weight cache: dropped`, three `node memory ...` lines with `cpus 0-63,128-191`, and `disk settle: ...` where settle is
yes. In `h400/memory_n<cap>.tsv`, `shmem_n0` rises about 400 GB at the boot and `shmem_n1` stays flat.

```bash
# host, vast4xb_20261217: where unified's tier landed in each cap's run, from its memory samples (columns 12 and 13, our shmem on node 0 and node 1, GB); read-only
cd /home/wanhr/sglang/agent_cache && for f in results/calib_70b_vast4xb_20261217/h400/memory_n*.tsv; do awk -F'\t' -v f="$f" 'NR > 1 && NF >= 17 {if (!n++) {lo0 = $12; lo1 = $13}; if ($12 < lo0) lo0 = $12; if ($12 - lo0 > r0) r0 = $12 - lo0; if ($13 < lo1) lo1 = $13; if ($13 - lo1 > r1) r1 = $13 - lo1} END {printf "%s: shmem rose %.1f GB on node 0, %.1f GB on node 1, over %d samples\n", f, r0, r1, n}' "$f"; done
```
-> one line a cap. Pass: node 0 up about 400 GB (estimate: four pools of 100 GB) and node 1 up under 10 GB. Else the
tier spilled: record both numbers in LOG.md before `calib_rule.py`'s c sets the grid for all five (§5, NUMA).

```bash
# host: the calibration's table and main's rule (X_max, N*, CAP, c), once the three caps have finished
cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 python3 -B results/calib_70b_<BOX>/calib_rule.py 400
```
-> one block per cap: `== cap <n>: <requests> requests`, its windows' X and TTFT, and the late test, which ends with the
SSD reads refused host room and `-> passes: True` or `False`. Then `rule (EVAL_PLAN.md 4.16.3): X_max ...` and
`c = ... sessions a second`. Pass: the rule line without `PROVISIONAL` and no `not applied`.

**Expected result:** three `DONE` lines with `errors 0`, and c near the Vast box's estimate of 0.035 or above (estimate;
a faster drive lifts `unified`'s X if the disk tier was what limited it).
**If it differs:**
- `PROVISIONAL` on the rule line: X still rises at the highest cap. Add caps 64 (and 96, 128) with the same command
  (`chain.sh 64`).
- `not applied`: a cap did not finish; its `unified` driver log says why.
- A late test with 5 % or more of 25 or more read events refused: §5's open item 4. Show the author before §4.12.
**Expected lessons:** c comes from our method's ceiling, so the grid in §4.12 is relative to what `unified` sustains.
The baselines then saturate below it.

### 4.12 The rates and the sweep

**Status:** not started
**Goal:** the author's goal for the rate evaluation: rates at which the methods saturate in the middle of the range, so
the design's advantage shows. Five rates, each method once a rate, for SWE-bench, then GAIA and Terminal-Bench v2.
**Runs on:** host, as `wanhr`
**Touches:**
- `evaluations/rate/r<tag>/70B_<cell>/points/n<CAP>_s0/` (written once, then records);
- their run folders;
- `evaluations/rate/runner_70B.log`;
- on `vast4xb_20261217` also `evaluations/rate/memory_70B_vast4xb_20261217.tsv` (the cgroup's memory by node, every
  60 s), `evaluations/rate/iomon_70B_vast4xb_20261217.log` (the drive's rates every 10 s, each line dated), and our page
  cache under `/home/wanhr`, `/opt/sglang_image` and `/workspace`, dropped before each boot (§5, NUMA).
**Takes:** about 1.2 h a run, 25 runs a column, about 30 h a column; GPUs busy

The order:
1. **The top rate first, with all five methods**, at about 1.25c to 1.5c. Its runs double as each baseline's saturation
   pilot: λ_m = X_m / 57.5, from the run's window.
2. **The other four rates**, set so the baselines' λ_m fall mid-grid and `unified`'s near the top. For example, about
   0.25, 0.5, 0.75 and 1.0 times c (estimate; decide with the pilots' numbers).
3. Before launching, apply the surface-known-issues rule to §5's open items.

**Each benchmark loads differently at the same arrival rate.**
- Main's c divides by 57.5 requests a session: SWE-bench, seed 0's first 288 sessions (`calib_rule.py:49`).
- The other traces average fewer: GAIA 21.4 requests a session (26,525 over 1,237) and Terminal-Bench v2 28.0 (36,695
  over 1,310). These are derived from `data/eval/*.programs.jsonl.gz.stats.json`. Their prompts also differ: on average
  36.9k tokens a request for GAIA, 24.1k for Terminal-Bench.
- Main ran all three benchmarks at the same five rates and chose only the cap per benchmark (`rate/README.md`).
- So one grid for all three would put each benchmark's saturation at a different place. To have the methods saturate
  mid-range in each, as the author's goal asks, run each benchmark's top-rate pilot and set its grid from its own numbers
  (§5, open item 5).

K for a rate comes from the arrival rule: seeded `random.Random("0:arrivals")`, counting arrivals before 3,600 s
(`calib_rule.py`'s `arrivals()`). For example:

| Rate | 0.005 | 0.0075 | 0.01 | 0.0125 | 0.015 | 0.0175 | 0.02 | 0.025 | 0.03 | 0.035 | 0.04 | 0.045 | 0.05 | 0.06 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K | 15 | 22 | 30 | 49 | 55 | 62 | 72 | 99 | 121 | 135 | 149 | 168 | 186 | 223 |

```bash
# host: write the points, one a rate; tag = the rate's digits after "0." (0150 = 0.0150); B and SETTLE as §4.3 used; HOST_TIER_NODE=0 on vast4xb_20261217 (two NUMA nodes; §5, NUMA), left out on a box of one node
cd /home/wanhr/sglang/agent_cache && HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no bash evaluations/rtx70b/setup/sweep/write_points.sh swe-bench <CAP> <tag>:<K> <tag>:<K>
```
-> one `... written` and one `... ok (rate ..., K ..., order ...)` line a point. Each point's method order is shuffled
by its name, as main's.

```bash
# host, vast4xb_20261217: the sweep over the points, one launcher on node 0's CPUs once §4.10's gate passes; each point runs its five methods (handoff §5.3 for progress)
bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS setsid nohup bash evaluations/rtx70b/setup/sweep_vast4xb_20261217/sweep_70B.sh evaluations/rate/r<tag>/70B_FreeInference/points/n<CAP>_s0 >> evaluations/rate/runner_70B.log 2>&1 < /dev/null &'
```
-> prints nothing. `runner_70B.log` shows the gate's lines, `check: PASS`, then `sweep: <n> points, on CPUs
0-63,128-191`. Each method adds a `LAUNCH` line and then `DONE ... errors 0` to the point's `launcher.log`. Point paths
are relative to `agent_cache/` or absolute. To stop it: `pkill -TERM -s "$(pgrep -of '[s]weep_70B\.sh')"`, then both
stop scripts of handoff §5.3. Launched by hand on such a point, `run_baselines.sh` stops unless it runs on node 0's CPUs.

```bash
# host, a box of one NUMA node (points without HOST_TIER_NODE): the sweep over the points with one launcher, as before
bash -c 'cd /home/wanhr/sglang/agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR -u UV_PYTHON_PREFERENCE -u UV_LINK_MODE HF_HUB_OFFLINE=1 NCCL_P2P_LEVEL=SYS setsid nohup bash baselines/common/run_baselines.sh "$PWD/evaluations/rate/r<tag>/70B_FreeInference/points/n<CAP>_s0" >> evaluations/rate/runner_70B.log 2>&1 < /dev/null &'
```
-> prints nothing. Each method adds a `LAUNCH` line and then `DONE ... errors 0` to the point's `launcher.log`. Give
point paths as `"$PWD/..."`: a relative path resolves under `results/`.

**Expected result:** 25 `DONE` lines with `errors 0` a column. Main's 14B result is the pattern (`rate/README.md`):
- at the lowest rate no method fills its slots and the five tie;
- from about c, `unified` keeps its slots full;
- the baselines fill theirs at lower rates.
**If it differs:** handoff §5.3's list: a `STOP` line, an edited pinned input, a boot failing only with full pools.
**Expected lessons:** where each method's curve bends on a model whose recompute costs 7 s for 20,000 tokens. Then
handoff §5.4 (summaries, table, figures) and §5.5 (hand back), and the same for `gaia` and `terminal-bench`.

## 5. Decisions taken, and the ones still open

This section is the list that the surface-known-issues rule reads before §4.10 to §4.12 launch. A decided item is stated
once and not asked again. An open item is asked before the runs it touches.

**Decided:**
- **H.** 400 GB of host tier across the four ranks for every method (the author, 2026-12-16).
- **TokenCake.** Unpatched. On the Vast box at 256 GiB (274.9 GB), its closest allocatable size there (the author:
  "just use the closest available size"). On `vast4xb_20261217` its tier is 372.53 GiB (400 GB), pinned as 4 x 128 GiB
  = 549.8 GB (the author, 2026-12-17, about 01:40Z: "Go with unpatched, raise the cap to 400GB. Wasting 150GB host
  memory doesn't bother me").
- **NUMA.** On a box of two NUMA nodes, the host tiers on node 0, the GPUs' node (the author, 2026-12-17, about 01:55Z:
  "For NUMA placement, lets do (b)"). The container allows no memory bind, only `taskset` (LOG.md, 2026-12-17), so the
  drivers (`chain.sh`, `sweep_70B.sh`, `pool_probe.sh`) run on node 0's CPUs, and each point's `HOST_TIER_NODE=0` makes
  `run_baselines.sh` check that bind, drop our page cache and read the weights back onto node 1 before each boot, the
  same for all five. The memory samples' columns 10 to 17 and each driver log's `node memory ...` lines record where
  each tier lands. A tier that does not fit on node 0 splits across the two nodes and is used as it is (the author,
  about 03:23Z, on TokenCake: "if it doesn't fit on node 0, we just use whatever we have for it, the host memory for
  it may split across two numa nodes, no need to confirm again with me"), and a spill during a run is recorded, not
  rerun and not a reason to stop ("If that happens, that happens, it's OK"; LOG.md). The gate marks a spill and does
  not fail it.
- **The GPU pool.** Fill the GPUs, the same for all five (the author, about 17:26Z: "You can use up the GPU memory"). P =
  720,000 on the Vast box.
- **Parallelism.** TP 4. No EP: Llama 3.3 70B is dense.
- **NCCL.** `NCCL_P2P_LEVEL=SYS` for all five (measured on the Vast box; §4.7 measures it again).
- **The runtime.** Docker where main uses it (the author); the native image only where docker cannot run.
- **The disk tier.** It stays, on a drive that sustains writes. The author, about 21:07Z: "I will move to a better box
  if possible, with almost everything the same but better SSD". Then, about 21:09Z: stop the rate evaluation until the
  SSD issue is fixed.
- **Continuum's attention.** FlashAttention 2 (2026-12-08, handoff).
- **The Vast box's numbers.** None is used for the rate evaluation. Its calibration never ran; its checks are setup
  evidence only.

**Open; ask before the runs they touch:**
1. **B on the next box.** Keep 1,600 GiB, which the Vast box's checks used, or return to main's 1,800 GiB (1,960 GiB free
   needed). It goes into `new_box_copies.sh` (§4.3) and `write_points.sh` (§4.12), the same for all five.
2. **The rest before each arm.** `SETTLE=no` on a drive that passes §4.2 with no knee (main's runs had none; saves about
   4 h a column), else `SETTLE=yes`.
3. **The rate grid.** After §4.11 and the top-rate pilot (§4.12).
4. **`unified`'s SSD reads refused host room.** A known limitation of our arm on the 70B. On the first RTX box with 40 GB
   a rank, 56 % (cap 24) and 76 % (cap 48) of its SSD read dispatches were refused (LOG.md:105). Main's stage-1 stop rule
   applies (LOG.md:711): a slowing plateau with 5 % or more of 25 or more read events refused. `calib_rule.py` prints
   the share; read it at §4.11.
5. **One rate grid for all three benchmarks, or one per benchmark.** Main used one grid. GAIA and Terminal-Bench
   sessions carry 21.4 and 28.0 requests against SWE-bench's 57.5, so "saturate in the middle" likely needs a grid per
   benchmark, each from its own top-rate pilot (§4.12). Each benchmark's cap is chosen per benchmark either way, as main
   did.

## 6. Traps

- **Absolute paths.** The scripts assume the user `wanhr` and the checkout at `/home/wanhr/sglang`. (§4)
- **zsh's nice.** zsh runs `&` jobs at nice 5, so launch with `bash -c '... setsid nohup ... &'`. (§4.8, §4.10 to §4.12)
- **Provider variables.** A provider's `HF_HOME`, `VIRTUAL_ENV` and `UV_*` break the venvs and the HF cache. Unset them
  in the launching shell, and set `HF_HUB_OFFLINE=1`. (§4.6, §4.8 to §4.12)
- **A provider's service.** A provider's own SGLang service can autostart and fill the GPUs. (§4.1)
- **The host-pool check.** The engines' check counts the cgroup's page cache, and the launcher's weight-cache drop
  answers it. An SGLang boot outside `run_baselines.sh` at H = 400 fails as before. (§2, §4.10)
- **NUMA.** Unbound, about three quarters of a 120 GB SGLang pool landed on node 1 (LOG.md, 2026-12-17). With all four
  GPUs copying at once, node 1's memory is 15 % slower to the GPUs and 22 % slower from them. A point with
  `HOST_TIER_NODE=0` stops `run_baselines.sh` unless it runs on node 0's CPUs: launch through `chain.sh` or
  `sweep_70B.sh`, which bind themselves. The cgroup is the whole container: our other jobs during a boot (greps over
  `agent_cache`, analysis) fill node 0's page cache or count as ours on node 1, so keep them off during boots, above
  all TokenCake's. (§4.10 to §4.12)
- **Relative point paths.** Given to `run_baselines.sh`, they resolve under `results/`. (§4.12)
- **`nvidia-smi`.** Not during a measured run; checks and probes may use it. (§4.11, §4.12)
- **The 10-minute checks.** They do not fill the tiers: they test fit, not speed. (§4.10)
- **Short drive tests.** One that stops inside the drive's cache passes a bad drive. (§4.2)
- **Many-writer disk tests.** On a consumer drive they only wear it. (§4.2)
- **Script logs.** Logs written beside a script overwrite the Vast box's records; use the `<BOX>` copies. (§4.3)
- **`hash()` seeds.** Seeds taken from Python's `hash()` differ per process, so a multi-process test must use fixed
  seeds (`allreduce_check.py` was fixed so). (§4.7)
- **Records.** A launched point's `settings.env`, `queue.txt` and pinned scripts are records; a wrong point is moved
  aside and written again. (§4.12)
- **Box addresses and host names.** A box's address in LOG.md or a log is replaced before any commit, and so is its
  host name, which NCCL writes at the start of every line. Use `host`, main's convention
  (`evaluations/host_activity/README.md`): `sed -i "s/$(hostname)/host/g"` on the logs that carry it. Interleaved
  writes leave pieces of the name, so `grep` for its first and last six characters. The H200 box's address is still
  in commit 47915e2a45. (§3.1, §4.7)
- **FROZEN.md's drift check.** On this branch `sha256sum -c baselines/frozen.sha256` (from `agent_cache/`) prints 7
  FAILED by design, for the launcher files this branch patches: `scripts/start_server.sh`, `baselines/common/lib.sh`,
  `baselines/common/run_baselines.sh` and the `start_server.sh` of `vllm_vanilla`, `vllm_lmcache`, `tokencake` and
  `continuum` (`evaluations/rtx70b/launcher.patch`, LOG.md). `frozen.sha256` itself is main's. Any other FAILED is a
  real change. (§4.3)
- **Main's points.** Main's 34 committed points pin main's launcher scripts, so on this branch each fails 6 pins
  (the files above but `run_baselines.sh`), and REPRODUCE.md §4's rerun test cannot pass. Check or rerun them on
  main. (§4.3)

## 7. Layout and hygiene

**The narrative.** `evaluations/rtx70b/LOG.md`. Append a section for the next box, in UTC; never rewrite earlier entries.

**The Vast box's records** (keep as they are):
- `results/checks_70b_vast4x_20261216/` and `results/checks_70b_vast4x_20261216_p2p/`;
- `results/pool_probe_70b_vast4x_20261216/`;
- `results/calib_70b_vast4x_20261216/`: `check_h400/`, `diag_nol2/` and `h400/` (the stopped cap-24 point), with its
  `README.md`;
- the scripts and logs in `evaluations/rtx70b/setup/`, including `disk_bench/`. In `nccl_bench/*.log` the box's host
  name is replaced by `host` (§6).

**The next box's records.**
- The `<BOX>` copies and logs (§4.3);
- `results/checks_70b_<BOX>/` and `results/calib_70b_<BOX>/`;
- the sweep's points in `evaluations/rate/r<tag>/70B_*/`, with `evaluations/rate/runner_70B.log`;
- `README_70B.md` (handoff §5.4).

**Not in git, rebuilt on each box:** `/opt/sglang_image`, the weights, the venvs, `/home/wanhr/.local/cuda-12.9`, the
LMCache overlay, the engine copies' `trtllm_lora_temp/data/`, and `/mnt/ssd`.

**Before any commit:** no box's address or host name in a committed file (§3.1's scan, and §6 "Box addresses and host
names"), and no token anywhere. The author does git, or Claude at the author's request.
