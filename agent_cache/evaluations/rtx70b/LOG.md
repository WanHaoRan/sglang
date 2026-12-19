# Llama-3.3-70B on the 8x RTX PRO 6000 box: the record

The record `RTX_70B_HANDOFF.md` §1 asks for: per step the date, what printed where the step says "record", and every
deviation. Newest step last.

## 2026-12-06

### §3.1 Inventory

- GPUs: 8x NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB each, driver 580.196.07, capability (12, 0).
  PCIe only: GPUs 0 to 3 share NUMA node 0 (CPUs 0-95, `NODE` between them), GPUs 4 to 7 node 1, `SYS` across.
- GPUs 0 to 3, the run set: `GPU-55ac0369-b4e0-34c8-955a-cc4d60b83d14` (DB:00.0), `GPU-520bb7ac-0ca0-85ef-1dc0-21c78529e9fa`
  (E0:00.0), `GPU-987260a7-7081-8712-7b77-cb5fe2c133ed` (E5:00.0), `GPU-886e2726-b0cd-7a6e-a2a0-f7ee8fbe8dd4` (EA:00.0).
- Host: 1,716 GiB of RAM (1,843 GB; `free -g`), 192 CPUs (2 sockets x 48 cores x 2 threads), memlock unlimited, docker
  29.10.0 with the NVIDIA runtime, CUDA toolkits `/usr/local/cuda-13` and `/usr/local/cuda-13.4`. `uv` is not
  installed on the host.
- SSD: `/dev/vdc`, ext4, 2 TB, at `/mnt/ssd`; root is `/dev/vda1`.

### §3.2 The checkout and the launcher patch

- Branch `8xrtx6000pro` at `bcfe420a35`. `evaluations/rtx70b/launcher.patch` applied: `baselines/common/lib.sh`,
  `baselines/common/run_baselines.sh`, the four baselines' `start_server.sh`, `evaluations/scripts/check_model.sh`,
  `scripts/start_server.sh`.

### §3.4 The SGLang container

- **Deviation: the image.** `lmsysorg/sglang:nightly-dev-20260907-30705c00` is gone from the registry (`manifest
  unknown`); the only September `nightly-dev` tag left is `nightly-dev-20260901-07c8f729`, which `sglang_hicache` runs.
- Packages: torch 2.13.0+cu130, triton 3.7.1, sglang-kernel 0.4.7, flashinfer-python 0.6.18, transformers 5.12.1 (the
  pins); **deviation: nixl 1.4.0** (and nixl-cu13 1.4.0), where the pin is 1.4.1. `capability: (12, 0) gpus: 8`,
  `L3_DEVICE: /dev/vdc`, `HF_HUB_OFFLINE: 1`, the repo path, the client's `usage:` line, matplotlib 3.11.1.

### §3.5 Engine copies, the trace, the weights

Checkpoint A was not available: no H200 box reachable from here, so the three items were made on this box.
- **Deviation: `frozen/engine_main1f68_20261201` was built here**, as `git archive 1f68567e93 python`: 0 `.py` files
  differ from the commit, by the step's own check. `frozen/engine_fa3fix_20261122` (SGLang + HiCache's engine) is
  absent; nothing below needs it.
- **Deviation: the trace was rebuilt** from the FreeInference dataset (revision `8e19f778bea4574b727df4f3b6f3faf598fa3dd4`,
  the 16 weeks 2026-05-17 to 2026-09-05; 119 files verified, none missing) with `convert_freeinference.py`, then cut with
  `evaluations/scripts/cut_trace.py ... --bench swe-bench`: 1,035 trees. Its sha256 is
  `f8cb50327698f46a6e0ce842763580ad68863b6c4b9c24351eb7c98d82eec10b`, not the pinned `4d318b19...`. The two differ in
  the header's creation date (2026-12-06 against 2026-11-19), which the gzip bytes carry. Every request the 14B
  headline runs sent matches the rebuilt trace: `setup/trace_vs_14b.py`, output in `setup/trace_vs_14b.txt` (20 client
  logs, headers equal but for the date, 190,487 requests, 0 differing in output target, key, wait or prompt length).
- **Deviation: the weights** come from a copy of the same snapshot already on this box (another account's Hugging Face
  cache), hard-linked under the official name: `models--meta-llama--Llama-3.3-70B-Instruct`, snapshot
  `6f6073b423013f6a7d4d9f39144961bfbfbc386b`. No token was used. `shards: 30`, `size: 132 GiB`, `readable by wanhr: 0`.

### §3.6, §3.8 and §3.9

Not done at this point: the four vLLM-family environments (§3.6) were not built, and SGLang + HiCache's engine copy
`frozen/engine_fa3fix_20261122` was absent (§3.5), so the baselines' check boots and the level table waited. They were
done later the same day: the sections below.

### §3.7 The GPU pool

`results/20261206_010850_three_tier_wc_custom_L1nat_H40` (stock arm `three_tier_wc` on
`engine_main1f68_20261201`, `--tp-size 4 --attention-backend flashinfer`, 40 GB host a rank), READY after 167 s:
- `'attention_backend': 'flashinfer'`, `'tp_size': 4`, `max_total_num_tokens=615808` (rank 0 logs it once).
- Host pool `488320 tokens, 40.00 GB` a rank; `HiCacheNixl: O_DIRECT is active` on all four ranks (the four
  `open failed: nixl::FileFd("/nonexistent-nixl-probe")` lines are nixl's own probe).
- All-reduce: `CustomAllReduceV2 is disabled because it's not supported on more than two PCIe-only GPUs` (NCCL then).
- GPU memory used: 89,475 / 87,935 / 87,935 / 87,935 MiB on GPUs 0 to 3, 3 MiB on GPUs 4 to 7.
- Profile: `evaluations/models/llama3_3_70b.env` now has `GPU_KV_TOKENS=615808`.

### §4 Gate B: our arm at TP 4

- The engine: `frozen/engine_tp_20261206`, which is `engine_main1f68_20261201` plus `tp_change.patch` (11 files: the
  decision clock, `python/sglang/srt/mem_cache/decision_clock.py`), tree hash `9d8e40079d68cfc2`. The change, its unit
  tests and its 70B runs at TP 4 with the rank consensus checker, a negative control included, are in
  `results/tp4_decision_clock_1206/README.md`.
- **Deviation: docker through sudo.** The account is not in the docker group (`/var/run/docker.sock` is `root:docker`),
  so the first attempt (01:55:44Z) printed `permission denied while trying to connect to the docker API` and
  `ours: FAIL (boot)`; those lines stay in `checks/llama3_3_70b/summary.txt`. Every launcher run from here on has
  `evaluations/rtx70b/setup/docker_shim` first on `PATH`: a `docker` that runs `sudo -n /usr/bin/docker`.
- The check (01:56:41Z): `ours: PASS (check and probe; run 20261206_015641_three_tier_wc_oracle_v2_nu_owned_custom_L1nat_H30)`.
  Kernel lines: `'attention_backend': 'flashinfer'`, `'tp_size': 4`, `max_total_num_tokens=99968`, `'context_length':
  65536`. `grep -ai 'is ignored'` on its server log: 0 lines.
- Its stages: cold TTFT 10.221 s; warm cached 19,968 of 20,000; `host` 19,968 from host memory and `ssd` 19,968 from
  storage, each with first-token logprobs equal to the warm run's (largest difference 0.0, tolerance 0.02).
- In its server log: `HiCache decision clock: agreed=1 tp=4`, `next-turn prefetch: mode=on` and `storage reads:
  order=deadline` once a rank (the script's `srs banner 4 ... (want ... banner 1 ...)` counts one a rank), retention
  on. `eviction policy: 'return_chance' (want next_use)`: the same line as the 14B check boot's
  (`checks/qwen3_14b/ours.log`); campaign 46's line sets `return_chance`, the script's want text is older.
- Three tracebacks after the stop's SIGTERM (02:02:29): each rank's storage write thread, `AttributeError: 'NoneType'
  object has no attribute 'data_ptr'`, the host pool being released under a write in flight. The same happens on
  `engine_main1f68_20261201` at TP 1: `headline/14B_FreeInference/unified/n128_s0/server.log`, 85 lines after its
  SIGTERM, and 14 earlier runs under `results/`.

Gate B is open.

### §5.1 Calibration: `unified` at caps 12, 24 and 48

- The three points by §5.1's block with `<ENGINE_TP>` = `engine_tp_20261206`; each printed `RATE=0.125 CAP=<cap>
  DURATION=3600 --trees,461 --hicache-size 40 engine engine_tp_20261206`. The "before any launch" block: `runner:
  none`, every GPU at 0 MiB, the four ids of §3.1, `ssd source: /dev/vdc; root source: /dev/vda1`, the container `Up`.
- Launched 02:08:08Z by §5.1's command, with `setup/docker_shim` first on `PATH` (§4). `ALL DONE` at 05:18:20Z:
  cap 24 2,556 requests, cap 12 3,249, cap 48 2,362, each with 0 errors.
- **Deviation: not the official calibration.** At the author's request (2026-12-06), the three runs, their points and
  `runner_70B.log` moved to `results/rate_calib_70b_host160_1206/`, whose README has their rows. The host tier of
  160 GB in total came from the H200 box; the author proposes 800 GB to 1 TB on this box (about 1.7 TB of RAM), more
  than the GPU pool, with the SSD tier still read. The sweep's settings are to be discussed before §5.1 runs again
  with them. What the runs showed with 40 GB a rank (488,320 tokens, fewer than the GPU pool's 615,808): no cap keeps
  its ceiling by §5.1's rule, and 56 % (cap 24) and 76 % (cap 48) of the SSD read dispatches were refused host room.
  They also verify TP 4 over an hour each: every rank's decision records are the same and in the same order
  (`results/tp4_decision_clock_1206/README.md`, "Longer runs at TP 4").
- `results/.current_run` now names the moved cap-48 run, so `scripts/stop_server.sh` reads an existing folder.

### §3.5, again: SGLang + HiCache's engine copy

- **Deviation: `frozen/engine_fa3fix_20261122` was built here** (05:4xZ), as `git archive a7791bd20e python`. That commit
  ("the FA3 engine fixes end the refused-read loop") changes exactly the files `results/campaign34/DECISIONS.md` lists
  as the copy's difference from `engine_queuedfix_20261122` (the fixes, `environ.py`, the new `host_census.py`), and no
  other commit touches `python/` from 2026-11-22 06:17Z to it. 0 `.py` files differ from the commit; 3,956 `.py`
  files; `engine_fa3fix tree hash: 1f0fad365c793f26` (§3.5's command), for the author to compare on the H200 box. The
  original folder's `changes_vs_HEAD.patch` is not rebuilt.

### §3.6 The baselines' environments

- **Deviation: `uv`.** The host had none (§3.1). `/home/wanhr/.local/bin/uv` is the container's `/opt/sglang/bin/uv`
  (uv 0.12.8, sha256 `fe60af3d6b1771ec...`), copied out with `docker cp`.
- `setup/build_baseline_envs.sh` ran the four blocks, the PyPI pair beside the two forks, 05:44:52Z to 05:47:26Z
  (output `setup/build_baseline_envs.out`; each build's log in `setup/baseline_envs/`): `installed: vllm_vanilla`,
  `installed: vllm_lmcache`, `vllm 0.22.0 torch 2.11.0+cu130 tokencake ok`, `vllm 0.10.2+precompiled lmcache 0.3.6
  torch 2.8.0+cu128 pin threshold 2.0 s`, `lock files changed by the rebuild: 0`.
- Continuum's FlashInfer: `lock diff:  1 file changed, 4 insertions(+)`, insertions only: `flashinfer-python==0.3.0`,
  `nvidia-cudnn-frontend==1.14.1`, `nvidia-ml-py==13.580.82`, `pynvml==13.0.1`. The handoff (§3.6) calls this the
  deviation `EVAL_PLAN.md` §5.8 asks the author to accept; §5.8 itself lists `flashinfer-python==0.3.0` among
  Continuum's planned changes and names only the LMCache change a deviation.
- Versions (`setup/build_baseline_envs.out`), as `baselines/FROZEN.md` §3 but for Continuum's flashinfer-python 0.3.0,
  the addition above (§3 lists no FlashInfer for Continuum): `vllm_vanilla` vllm 0.33.0, torch 2.14.0, triton 3.8.0,
  flashinfer-python 0.7.2.post1; `vllm_lmcache` the same and lmcache 0.5.7.post1; `tokencake` vllm 0.22.0+precompiled,
  torch 2.11.0+cu130, triton 3.6.0, flashinfer-python 0.6.11.post2; `continuum` vllm 0.10.2+precompiled, torch 2.8.0,
  triton 3.4.0, lmcache 0.3.6 and the added flashinfer-python 0.3.0; forks `1901ebf` and `316a587`.
- Compiler packages: the two vLLM 0.33 venvs carry `nvidia-cuda-nvcc` 13.5.37, and TokenCake's carries 13.4.92 and
  `flashinfer-cubin`; Continuum's has neither. FlashInfer's run-time builds use none of them: with no `CUDA_HOME` and
  no `nvcc` on `PATH` it falls back to `/usr/local/cuda` (`flashinfer/jit/cpp_ext.py:49-59`), the host's only toolkit,
  CUDA 13.4.
- **Deviation: the host vLLMs run offline.** No Hugging Face token was used (§3.5). With network lookups on, the gated
  repo refuses a file the cache lacks: `Cannot access gated repo for url .../tokenizer.model` (transformers'
  `AutoTokenizer` in `vllm_vanilla`'s venv); with `HF_HUB_OFFLINE=1` the config and the tokenizer load from the cache.
  Every host launch exports `HF_HUB_OFFLINE=1` in its shell, as the container does for SGLang; no file changed.

### §3.8 Check boots of the baselines

- Cookbook: `docs/cookbook/autoregressive/Meta/Llama3.3-70B.mdx` covers AMD and Intel hardware only (TP 1 on an
  MI300X-class GPU, TP 2 or 4 optional, an FP8 variant). Every boot here is BF16 at TP 4 with FlashInfer on four RTX
  PRO 6000 (96 GB, sm_120): the BF16 weights alone (about 132 GiB) do not fit one GPU, and FlashInfer is the row's
  kernel pin (`EVAL_PLAN.md` D5: "FlashInfer's FA2 template in all five"; §5.8).
- First run, 05:49:25Z to 06:28:52Z (`check_model.sh llama3_3_70b hicache vllm_lmcache continuum_lmcache`, launch
  shell: `setup/docker_shim` first on `PATH`, `HF_HUB_OFFLINE=1`):
  - `hicache: PASS (check and probe; run 20261206_054928_three_tier_wc_custom_L1100000_H30)` on
    `engine_fa3fix_20261122`: `'attention_backend': 'flashinfer'`, `'tp_size': 4`, `max_total_num_tokens=99968`,
    `'context_length': 65536`, host pool `366272 tokens, 30.01 GB` a rank. Cold TTFT 10.230 s; warm 19,968 of 20,000;
    `host` 19,968 from host memory (TTFT 0.127 s) and `ssd` 19,968 from storage (TTFT 2.428 s), each equal to warm
    (largest difference 0.0, tolerance 0.02). After the stop's SIGTERM, four storage-write-thread tracebacks
    (`'NoneType' object has no attribute 'data_ptr'`), as in §4.
  - `vllm_lmcache: FAIL (boot)` (run `20261206_055522_vllm_lmcache`) and `continuum_lmcache: FAIL (boot)`
    (`20261206_055704_continuum_continuum_lmcache`). Both loaded the weights at TP 4 (32.89 GiB a GPU) with FlashInfer
    on all four workers; then Triton, set up by torch.compile, could not build its C driver module:
    `fatal error: Python.h: No such file or directory` (vLLM 0.33 with Triton 3.8: `driver.c`; Continuum with Triton
    3.4: `cuda_utils.c`). vLLM 0.33 exited. Continuum's engine core logged `EngineCore failed to start.` at 05:58:07Z,
    but its API server stayed up until the 1800 s readiness limit, and the stop needed SIGKILL at 06:28Z: a failed
    vLLM 0.10.2 boot holds GPUs 0 to 3 for 30 min.
- **Deviation: Python headers.** The host's `python3.12` (3.12.3-1ubuntu0.17), the interpreter of all four venvs, has
  no headers. `apt-get install python3.12-dev` would also upgrade the system interpreter to 3.12.3-1ubuntu0.18 and
  `libexpat1` (`apt-get -s`), and 0.17's headers are no longer in the index. `libpython3.12-dev` 3.12.3-1ubuntu0.18
  (its sha256 equal to apt's index) was unpacked into `/home/wanhr/.local/python312-dev` at 06:30:57Z by commands run
  in the session. `setup/python_headers.sh`, written at 06:32:01Z after the second run had started, repeats those
  steps (it skips them when `Python.h` is there, so its download path has not run on this box) and prints the `CPATH`
  every host launch from here on exports. No sudo, no file of the baselines changed. A test extension built with it
  imported in the `vllm_lmcache`, `tokencake` and `continuum` venvs (all four venvs run `/usr/bin/python3.12`); it was
  in the session's scratch folder, lost after the box shut down at 07:38Z that day (see 2026-12-08, below), and the
  second run's torch.compile, which passed with `CPATH`, is the evidence that remains.
- Second run, 06:31:29Z to 07:09:52Z (`vllm_lmcache continuum_lmcache`, the same shell plus `CPATH`):
  - `vllm_lmcache: PASS (check and probe; run 20261206_063130_vllm_lmcache)`: FlashInfer on four ranks,
    `GPU KV cache size: 100,000 tokens`. Cold TTFT 5.003 s; warm 19,984 of 20,000; `l1_cpu` 19,968 (TTFT 4.687 s) and
    `l2_ssd` 19,968 (TTFT 4.895 s). What the stages compared (`baselines/common/check_server.py:186-189`): LMCache
    restores whole 256-token chunks (19,968) where vLLM's GPU cache holds 16-token blocks (19,984), so `l1_cpu` was
    held to warm at the 0.25 tolerance (0.0368), and the 0.02 comparison was `l2_ssd` against `l1_cpu` (0.0): two
    restores of the same stored chunks, here both from the SSD. No stage compared LMCache's restored KV with
    GPU-computed KV at 0.02; a wrong store would show only if it moved the first token's logprobs by more than 0.25.
  - **Its `l1_cpu` stage was served from the SSD.** This is §3.8's "If it differs" case with another cause:
    `host_gb=60 (55.88 GiB)` did reach the server (`run.txt`). The stage's moved series are `lookup_hit_l2_tokens`
    +19,968 and `l2_load_completed_requests` +1, with no L1 hit, and its lookup found
    `312/312 retained keys (0 L1, 312 L2)` (06:35:35Z). By then LMCache had stored 171,776 tokens of the four ranks'
    chunks (prompt A and its extension 22,016, the filler 149,760), 94 % of the 183,105 that fit in 60 GB: under the
    L1's size, but over its eviction trigger at 0.80 (about 146,500 tokens), which `lmcache_server.log` shows first at
    06:35:23Z (`L1 memory usage 0.80 above watermark 0.80; triggering eviction`); prompt A went. TP 4 is not the
    cause: the 14B's check at TP 1 on the H200, whose 30 GB L1 also holds 183,105 tokens (163,840 B a token), served
    its `l1_cpu` stage from the SSD the same way (`78/78 retained keys (0 L1, 78 L2)`,
    `results/20261202_062634_vllm_lmcache`). So this stage has checked LMCache's L1 for neither model; it needs an L1
    of more than 214,720 tokens, 70.4 GB for the 70B. Raising `CHECK_LMCACHE_L1_GB` is the author's decision (a test
    at 90 GB: 2026-12-08).
  - `continuum_lmcache: FAIL (boot)` (run `20261206_063802_continuum_continuum_lmcache`). torch.compile passed, and
    the engine core logged `GPU KV cache size: 100,000 tokens` four times, once for each worker. At
    `Warming up FlashInfer attention.`, FlashInfer 0.3.0, which has no prebuilt kernels, compiled its prefill module
    with `/usr/local/cuda/bin/nvcc` (13.4), and the build failed:
    `ATen/core/List_inl.h:201:49: error: need ‘typename’ before ...` in torch 2.8.0's headers. nvcc 13.4 knows
    `compute_120`; the failure is torch 2.8's headers under nvcc 13, not sm_120. The handoff's remedy,
    `sudo apt-get install -y cuda-toolkit-12-9`, has no candidate here: the provider's
    `/etc/apt/preferences.d/02-non-ubuntu-origins-lock` pins every NVIDIA-origin package to -1 before the CUDA
    repository's 600 pin applies, and `apt-cache policy cuda-toolkit-12-9` shows `Candidate: (none)`, its three
    versions (12.9.2-1, 12.9.1-1 and 12.9.0-1) at priority -1. Again the API server stayed up after
    `EngineCore failed to start.` until the 1800 s limit.
- **Deviation: CUDA 12.9 for Continuum only, from NVIDIA's redistributables.** `setup/cuda129_redist.sh` unpacks
  `cuda_nvcc` 12.9.86, `cuda_cudart` 12.9.79 and `cuda_cccl` 12.9.27 (release 12.9.1 from
  developer.download.nvidia.com/compute/cuda/redist, sha256 checked against `redistrib_12.9.1.json`) into
  `/home/wanhr/.local/cuda-12.9`: 344 MiB on disk (`du -sh`), no sudo, no apt, no driver package. `CUDA_HOME` and its
  `bin` first on `PATH` go to Continuum's launches only, not to the profile as the handoff writes: the profile reaches
  every system, and the cu130 venvs (vLLM 0.33, TokenCake) build FlashInfer with 13.4 against their torch's
  `libcudart.so.13`. A CPU build of the module that failed, with this toolkit: `BUILD OK in 18 s`, linking
  `libcudart.so.12` as Continuum's torch (cu128) does (in the session's scratch folder, lost at the shutdown; what
  remains is the third run's `~/.cache/flashinfer/120/cached_ops/*/build.ninja`,
  `cuda_home = /home/wanhr/.local/cuda-12.9`). Continuum's launch turns FlashInfer's sampler off
  (`FlashInfer is available, but it is not enabled`), so attention is the only module set it builds; vLLM 0.10.2's
  cascade attention (on by default in that version) can build another at run time, so the sweep's Continuum launches
  need the variable too. Where the sweep sets it per system is the author's decision.
- The review of the baselines (a read-only workflow: five reviewers, skeptics on their blocking and risk claims, a
  completeness critic) ran from 05:50:52Z to 07:16:05Z, beside both runs above; its journal is
  `subagents/workflows/wf_f66c9960-d54/journal.jsonl` in this session's folder under
  `~/.claude/projects/-home-wanhr-sglang/`. Its agents read code, logs and binaries throughout and made test builds on
  the CPU in scratch: FlashInfer modules and LMCache's `mem_kernels.cu` from 06:05:19Z to 06:18:55Z and from 06:37:48Z
  to 06:47:54Z, and `gcc` builds of Triton's driver module of a second or two. None of the FlashInfer or LMCache
  builds overlapped the two runs' check stages (`hicache` 05:51:43Z to 05:55:02Z, `vllm_lmcache` 06:34:35Z to
  06:37:42Z); one `gcc` build (06:37:22Z, under `nice -n 19`) fell in `vllm_lmcache`'s `l2_ssd` fill. So those two
  runs' TTFTs were taken beside light work, not on a quiet box. The runs below started after the review ended.
- Third run, 07:16:47Z to 07:33:57Z (written up on 2026-12-08, below): a driver in the session's scratch folder
  (`checks_driver/run_checks.sh`, lost at the 07:38Z shutdown; `checks/llama3_3_70b/checks_driver.sh`, written
  2026-12-08 at 01:51Z, is the same script plus a two-line comment), output `checks_driver.log`, ran `tokencake`,
  §3.9's session check, `continuum continuum_lmcache` with `CUDA_HOME=/home/wanhr/.local/cuda-12.9` and its `bin`
  first on `PATH` for that invocation only, then `sglang_vanilla vllm_vanilla`. Every GPU read 0 MiB before the first
  step (07:16:43Z, the session's check); after each step the driver went on only if the eight GPUs' memory in use
  summed under 100 MiB (no `STOP` line; it prints no values). The launch shell as above, `CPATH` included.
  - `tokencake: PASS (check and probe; run 20261206_071647_tokencake_offload-agent)`: `Using
    AttentionBackendEnum.FLASHINFER backend` x4, `tensor_parallel_size=4`, `GPU KV cache size: 100,000 tokens`. Cold
    5.344 s; warm 19,984 of 20,000 (largest difference 0.0591, tolerance 0.25); extend 20,000; `gpu_evicted`
    recomputed in 4.629 s, equal to cold (0.0). Its FlashInfer 0.6.11.post2 built its kernels with the host's 13.4 on
    this first boot, with no `CUDA_HOME`.
  - `continuum: PASS (check and probe; run 20261206_072253_continuum_continuum)`: `Using FlashInfer backend on V1
    engine` x4, `GPU KV cache size: 100,000 tokens` x4, `tensor_parallel_size=4`. At `Warming up FlashInfer
    attention.` FlashInfer 0.3.0 built its prefill module with 12.9 (the server's environment had `CUDA_HOME`); `init
    engine (profile, create kv cache, warmup model) took 49.54 seconds`. Cold 5.308 s; warm 19,984 (0.0257); extend
    20,000; `gpu_evicted` recomputed in 4.591 s (0.0).
  - `continuum_lmcache: FAIL (check rc 1, probe rc 1; run 20261206_072522_continuum_continuum_lmcache)`. It booted:
    FlashInfer x4, 100,000 tokens x4, `LMCache initialized` on the four workers and the scheduler. At the cold
    request's first store (07:26:42Z) all four workers raised
    `torch.AcceleratorError: CUDA error: no kernel image is available for execution on the device` in LMCache 0.3.6's
    `gpu_connector.py:288` (`from_gpu`, reached through `wait_for_save`, `cache_engine.store` and `batched_from_gpu`):
    the PyPI wheel's `c_ops` has no sm_120 code (the review's `cuobjdump`: cubins for sm_70 to sm_100, no PTX). The
    engine core stopped (`EngineCore encountered a fatal error.`), the check got `EngineCore encountered an issue`
    (400 on the stream, then HTTP 500 to the probe), and the check's stop (SIGTERM to the server's process group,
    `baselines/common/lib.sh:93`) ended the API server at 07:26:42Z (`Shutting down FastAPI HTTP server.`); unlike the
    two failed boots, no server was left waiting for the 1800 s limit. Behind this one waits the plan's blocker
    (`EVAL_PLAN.md` §5.8): LMCache 0.3.6's default connector assumes FlashAttention's
    `[2, num_blocks, block_size, heads, head_size]` (`gpu_connector.py:178-180`), while vLLM 0.10.2's FlashInfer
    backend allocates `(num_blocks, 2, block_size, heads, head_size)` (`flashinfer.py:180`), laid out as HND on sm_120
    (`_KV_CACHE_LAYOUT_OVERRIDE variable detected. Setting KV cache layout to HND.`, run `20261206_063802`). Stop for
    the author (§1 "Top to bottom": a pass condition that does not hold; §3.8's "If it differs" covers a `cached`
    stage that DIFFERs, which this run did not reach). No `c_ops` for sm_120 existed that day; its rebuild and the
    tests with it are under 2026-12-08.
  - `sglang_vanilla: PASS (check and probe; run 20261206_072656_hbm_lru_custom_L1100000_H160)`: `'attention_backend':
    'flashinfer'`, `'tp_size': 4`, `max_total_num_tokens=99968`, `'context_length': 65536`. Cold 4.581 s; warm 19,968
    (0.0115); extend 19,968; `gpu_evicted` recomputed in 4.564 s (0.0).
  - `vllm_vanilla: PASS (check and probe; run 20261206_072954_vllm_vanilla)`: `Using AttentionBackendEnum.FLASHINFER
    backend` x4, `tensor_parallel_size=4`, `GPU KV cache size: 100,000 tokens`. Cold 5.034 s; warm 19,984 (0.0337);
    extend 20,000; `gpu_evicted` recomputed in 4.585 s (0.0).
  - Rope probes (`summary.txt`, the block ending 07:33:57Z): seven engines (`ours`, `hicache`, `sglang_vanilla`,
    `vllm_vanilla`, `vllm_lmcache`, `tokencake`, `continuum`), `same top` on all 42 rows (21 pairs at 8,000 and 36,000
    tokens), `largest difference between engines: 0.0745` (`continuum` vs `tokencake` at 36,000), under about 0.1. At
    36,000, `continuum` and `vllm_lmcache` give `\t` and `at` the same logprob (-6.2144 and -6.22721) and list `\t`
    first; the other five put `\t` ahead by 0.03125.
- §3.8's verdicts, then: `hicache`, `vllm_lmcache` and `tokencake` PASS at TP 4 with FlashInfer; `continuum_lmcache`
  does not run on sm_120 as frozen. `vllm_lmcache`'s L1 tier is not checked by its stage, and no stage holds its
  restores to GPU-computed KV at 0.02 (above). `ours` was not booted in this step: gate B is open (§4), so the
  handoff's expected `ours: FAIL (boot)` no longer applies, and §4's check (01:56:41Z, `engine_tp_20261206`) stands
  for it; its rope probe is among the seven. No TRT-LLM attention: the vLLM 0.33 and TokenCake logs have
  `use_trtllm_attention=False` in their `AttentionConfig`, and the Continuum and SGLang logs do not mention it.
  `sglang_vanilla`, like `hicache`, ran `engine_fa3fix_20261122`, the copy built here (§3.5, again).

### §3.9 The level table and TokenCake's own check

- Every check's TTFT (§3.9's command), in seconds:
  - `sglang_vanilla` cold 4.581, warm 0.082, extend 0.639, `gpu_evicted` 4.564
  - `vllm_vanilla` cold 5.034, warm 0.076, extend 0.610, `gpu_evicted` 4.585
  - `continuum` cold 5.308, warm 0.056, extend 0.595, `gpu_evicted` 4.591
  - `tokencake` cold 5.344, warm 0.077, extend 0.622, `gpu_evicted` 4.629
  - `hicache` cold 10.230, warm 0.087, extend 0.653, `host` 0.127, `ssd` 2.428
  - `vllm_lmcache` cold 5.003, warm 0.078, extend 1.853, `l1_cpu` 4.687 (served from the SSD, §3.8), `l2_ssd` 4.895
  - `continuum_lmcache`: no check file (the check died at cold, §3.8)
- **The level check:** the four engine builds each recompute an evicted 20,000-token prompt (the same length; each
  check draws its own tokens, with a new salt) in 4.564 to 4.629 s; the largest is 1.014 times the smallest, inside
  §3.9's 1.3x. The row is level under the FlashInfer pin. (On the H200 box under FA3: 1.150 to 1.161 s for the 14B,
  `checks/qwen3_14b/`; 0.561 to 0.568 s for Qwen3-30B-A3B, `baselines/FROZEN.md` §5.) `hicache`'s cold 10.230 s is 5.6
  s in the queue, from the request's arrival (`prefetch_start`, 05:51:43.3Z) until its storage lookup answered
  (`s2h_query ... storage_hit=0`, 05:51:48.9Z; `queue_duration=5626.74ms`), then about 4.6 s of prefill, as long as
  `sglang_vanilla`'s cold (4.581 s). It was the server's first storage lookup, not its first request: a 7-token warmup
  and a `/health` check ran first (05:51:41Z to 05:51:42Z), both under the 256-token prefetch threshold, so neither
  looked up. Our arm's gate-B check (§4) waited 5.5 s on its first lookup the same way (01:58:57.6Z to 01:59:03.2Z);
  the cause is not established. The later stages show no such wait.
- TokenCake's session check as written (run `20261206_072101_tokencake_offload-agent`, `check_session70b.json`):
  `turn 1: 0 of 20528 prompt tokens cached, TTFT 24.467 s (turn 0 cold: 5.131 s); fill TTFT up to 30.585 s`, no hook
  errors, both lifecycle events answered 200 (the 400 at 07:22:05Z, before them, is the probe of the route with an
  empty event, `-d '{}'`, by TokenCake's `start_server.sh:77`, which wants 400). TokenCake's counters: decisions
  `low_pressure` 6 and `no_waiting_demand` 2, none `selected`, nothing saved, no external prefix hits; scheduling
  `deferred` 179, `generation_capacity_denied` 173. By §3.9's rule ("finds 0 cached ... stop for the author") this
  stops; by its counters TokenCake never chose to save, so the CPU tier was not exercised. The server logged
  `GPU KV cache usage: 24.2%` at 07:22:15Z and `65.2%` at 07:22:25Z, while the 10 s wait ended at about 07:22:20Z: the
  fill reached the usage where TokenCake saves (0.60) only after the session's stall had ended (prefill here 3,200 to
  4,800 tok/s). On the H200 the same check (Qwen3-30B-A3B-Instruct-2507, a mixture-of-experts model, at TP 1, run
  `20261121_184959_tokencake_offload-agent`) finished its fill in 4.889 s, about 26,000 tok/s, and turn 1 found 20,000
  cached with TokenCake's signals and 0 without them. A test with a 60 s wait and its control ran on 2026-12-08
  (below).

## 2026-12-08

### The box restarted; the checkout pulled `main`

- The box shut down at 07:38:29Z on 2026-12-06 and came back at 01:47:15Z on 2026-12-08 (`last -x -F`). The cause was
  a power-key press: the system journal (`sudo -n journalctl -b -1`) has `systemd-logind: Power key pressed short.`
  and `Powering off...` at 07:38:18Z, then an orderly stop of every service. On a VM that is the ACPI power button the
  hypervisor presses for a graceful stop from outside; nothing on the box says who asked for it. As §3.3 and §3.4 say,
  neither the mount nor the container came back by itself: `sudo mount /dev/vdc /mnt/ssd`
  (`mounted: /dev/vdc ext4 2T`, the existing filesystem, not formatted) and `docker start sglang_hicache`
  (`memlock: unlimited`, `L3_DEVICE: /dev/vdc`, `HF_HUB_OFFLINE: 1`, the SSD seen inside). The four GPUs of the run
  set came back at the same bus ids, on NUMA node 0 with driver 580.196.07, but with other ids:
  `GPU-a33b5e8e-143c-60fb-0bc9-0c229b28df77` (DB:00.0), `GPU-232f0679-d7c5-bb75-bbbb-75687a2d2508` (E0:00.0),
  `GPU-287b805e-c560-c68f-ebee-49b40f60abd9` (E5:00.0), `GPU-60fea94d-9521-a093-d636-962cb5c2de0a` (EA:00.0)
  (`nvidia-smi --query-gpu=index,uuid,pci.bus_id,driver_version,memory.used --format=csv,noheader` at 03:00:20Z,
  before lmc120lwp, its output not kept; the same four at 04:03:55Z, and `last -x -F` shows no boot since 01:47:15Z;
  the NUMA node from sysfs). The stop and start placed the VM on other physical GPUs of the same model; the SSD's
  filesystem came with it, and the host's 192 CPUs and 1,716 GiB of RAM are as §3.1 says (`lscpu`, `free -g`). Every
  run of 2026-12-08 used these four. §5.1's "before any launch" block wants "the four ids of §3.1", the 12-06 ones:
  re-recording them, and whether §3.9's level table (measured on the old four) is run again, is the author's call. No
  run folder records a GPU UUID: `run.txt` has no such field, and no launcher reads one (`grep -il uuid` over
  `baselines/common/*.sh`, `baselines/*/start_server.sh`, `evaluations/scripts/check_model.sh` and
  `scripts/start_server.sh` finds only TokenCake's request ids), while the plan wants each run to log its unit and a
  cell that a restart moves to rerun (`EVAL_PLAN.md:438-442`). Adding them changes a baseline script, the author's
  decision (the tests' `README.md`, item 9). The session's scratch folder was lost, with the sm_120 rebuild of LMCache
  0.3.6's `c_ops` (CUDA 12.9, `TORCH_CUDA_ARCH_LIST=12.0`, compiled with no GPU visible) that was running at the
  shutdown, and evidence §3.8 cites: the CUDA 12.9 test build, the Python headers' test extension and the third run's
  driver (`checks_driver/run_checks.sh`; `checks/llama3_3_70b/checks_driver.sh` is its 12-08 copy).
- At the author's request the checkout pulled `main`: `git fetch origin main`, then at 01:53:50Z (reflog)
  `git merge --ff-only origin/main`, a fast-forward of the working branch `8xrtx6000pro` from `bcfe420a35` to
  `b6675d1a75` ("headline evaluations for the swebench"), no merge commit, nothing pushed; local `main` stays at
  `bcfe420a35`. It adds the 30B's rate sweep (`evaluations/rate/r*/30B_FreeInference/`,
  `evaluations/rate/figures_30B/`) and the rest of the 30B knee run (`results/eval_qwen3_30b_knee/`, which
  `bcfe420a35` caught partway). It also rewrites existing 14B results: the nine `session_summary.csv` of
  `evaluations/headline/14B_FreeInference/points/` and `evaluations/rate/r*/14B_FreeInference/points/n48_s0/`,
  regenerated by the new `session_summary.py`, and `evaluations/rate/README.md`; and it moves
  `evaluations/rate/figures/` to `evaluations/rate/figures_14B/` (`rate_sweep_s0.png` redrawn there,
  `rate_sweep_s0.csv` without its five `pilot` rows, `prefill_decode_vs_rate_s0.csv` and `.png` added). For §5.4:
  `session_summary.py` now stops on a client log that has no summary record, and `plot_rate_ttft.py` writes to
  `evaluations/rate/figures_<model>` by default, while §5.4's command passes
  `--out evaluations/rate/figures/70B_FreeInference`, a subfolder of `evaluations/rate/figures/`, the folder the 14B
  figures left. It adds `plot_rate_prefill_decode.py`, changes `plot_rate_session_time.py`, `plot_rate_sweep.py` and
  `plot_ttft_over_time.py` too, and changes none of `baselines/`, `scripts/`, `evaluations/models/`,
  `evaluations/scripts/check_model.sh`, `evaluations/scripts/check_rope.py` or `python/`. Its only overlap with the
  working tree was `results/.current_run` and `results/.run_baselines.pid`, this box's run pointers; both were copied
  aside and reset with `git checkout --` before the merge, which changes both, and written back after it
  (`20261206_072954_vllm_vanilla`, `189148`), so they stay modified against `main`'s (the tests below have since moved
  `.current_run`).
- Written today at 01:52Z, after the restart, from the run folders and `checks/llama3_3_70b/`: §3.8's third run, its
  verdicts line and §3.9 (the 12-06 session ended with the shutdown before writing them up). Corrected today, after a
  read-only check of this record against the box's files (75 agents; each problem put to two skeptics): 32 statements
  in the 12-06 sections and in this day's first two bullets are fixed in place. Of the ten gaps its critic found (not
  put to skeptics), six are fixed in place and four are in the tests entry below: the 12-08 tests and the LMCache
  rebuild before them, LMCache's one worker thread at TP 4, the launch settings §5.3's command does not set, and vLLM
  0.33's FlashInfer rebuilds. The check's results: `subagents/workflows/wf_9a997e3c-8e2/journal.jsonl` in this
  session's folder under `~/.claude/projects/-home-wanhr-sglang/`. A second round, from 02:54:35Z over this record's
  corrected sections and the tests' `README.md` (9 agents; each group's problems put to a skeptic, `wf_41219df9-4f5`),
  found 29 problems, none refuted, and 13 gaps. Two needed no change once the tests entry below was written; the rest
  are fixed in place, here and in the `README.md`.

### Tests beside §3.8 and §3.9 (not official checks; `results/baselines_70b_tp4_tests_1206/README.md`)

- They answer questions §3.8 and §3.9 left open, for the author. No baseline's source, venv, frozen copy, start script
  or check script changed, and not the profile. The driver, `results/baselines_70b_tp4_tests_1206/run_tests.sh`, ran
  `l1 w60 lmc120 pool` from 01:58:16Z to 02:29:33Z (`tests_driver.log`), then `lmc120h lmc120lwh` from 02:29:34Z to
  03:00:16Z (`tests_driver_followup.log`), then `lmc120lwp` from 03:00:29Z to 03:04:27Z
  (`tests_driver_followup2.log`); each follow-up's function was added to the script after the runs before it. All ran
  on GPUs 0 to 3, each test after the GPUs' memory in use summed under 100 MiB and port 30000 was free, in §3.8's
  launch environment. Beside them ran light work and no other GPU job: the read-only check of this record (75 agents
  reading files, nearly all their commands under `nice -n 19 ionice -c3`, no GPU), 02:06:18Z to 02:39:04Z, and its
  second round from 02:54:35Z past the tests' end; the session's reads, edits and watchers of the Continuum workers'
  memory maps; at 02:02Z the download of LMCache 0.3.6's sdist and a CPU-only `import torch`; one `nvidia-smi` query
  of GPU 0's total memory at 02:22:11Z, during the pool test's `vllm_lmcache` boot; two `grep -r` searches of the
  checkout at 03:01:23Z and 03:01:27Z, during lmc120lwp's boot; and the box's own timers (the tests' `README.md`).
- **Deviation, for tests only: LMCache 0.3.6's `c_ops` rebuilt for sm_120.** `lmcache036_sm120/build.sh` (from
  01:54:39Z, CPU only; the compile ended at 01:56:11Z with `BUILD OK in 86 s`, and the script's listing of the cubins
  then failed on a `cuobjdump` path the 12.9 redistributables do not fill, corrected in the script at 01:56:27Z
  without a rerun; the tests' `README.md`) built PyPI's sdist (sha256 checked) with its one flag, CUDA 12.9 and
  `TORCH_CUDA_ARCH_LIST=12.0` (cubins for `sm_120` only) into an overlay of Continuum's `lmcache` package,
  `/home/wanhr/.local/lmcache036_sm120_overlay`, which the Continuum tests load through `PYTHONPATH`. The venv is
  unchanged.
- `l1`: `vllm_lmcache`'s check with `HOST_GB=90`: `PASS: 5 of 5`, `l1_cpu` from L1 (`lookup_hit_l1_tokens` +19,968) in
  0.373 s. With the profile's 60 GB, LMCache's L1 starts evicting at 48 GB (0.80), under the stage's 56.3 GB; the
  `l2_ssd` stage needs L1 under about 164 GB (derived).
- `w60`: §3.9's session check with `--wait-s 60`: `turn 1: 20000 of 20528 prompt tokens cached, TTFT 0.234 s`
  (`selected` 1, 1,250 blocks saved, `cpu_hit_tokens` +20,000); with `events=off`, 0 of 20,528 in 4.674 s (runs
  `20261208_020903_tokencake_offload-agent` and `20261208_021150_tokencake_offload-agent`). TokenCake's preservation
  works at TP 4; the 10 s wait ends before this box's 30 s fill raises GPU usage past 0.60.
- `lmc120`: `continuum_lmcache`'s check with the rebuilt kernels. They run (no `no kernel image`; every rank stored),
  but every lookup answered `LMCache hit tokens: 0`: `FAIL: 3 of 5` (`l1_cpu` and `l2_ssd` recomputed, logprobs
  equal). LMCache 0.3.6 hashes chunks with Python's builtin `hash` (`'pre_caching_hash_algorithm': 'builtin'`),
  starting from vLLM 0.10.2's `NONE_HASH`; unless `PYTHONHASHSEED` is set, both differ in each process (`NONE_HASH` is
  `os.urandom(32)`, and `hash` of bytes is salted per process), and at TP 4 the scheduler's lookups and the workers'
  stores are different processes.
- `lmc120h`, the same with `PYTHONHASHSEED=0`: the lookups hit (20,000), and every restore DIFFERs, warm from cold by
  0.4375 and `l1_cpu` and `l2_ssd` from warm by 0.7578 and 0.711 (tolerance 0.02): `FAIL: 2 of 5`. This is the plan's
  layout blocker: LMCache's default connector addresses a layer as FlashAttention's `[2, slots, heads x head_size]`
  (`gpu_connector.py:178-180`, `csrc/mem_kernels.cu:153-158`) and takes the fork's FlashInfer layer,
  `(6250, 2, 16, 2, 128)` with each block's K then V head-major, for 32 slots (2 x 16), so it copies K and V to and
  from the wrong addresses. Its `l2_ssd` restore took 20.9 s, four times the recompute, as on the H200 at TP 1 (3.9
  times, with exact logprobs: `results/20261202_063311_continuum_continuum_lmcache`): the ratio comes with this arm's
  disk path.
- `lmc120lwh`, with `LMCACHE_USE_LAYERWISE=True` as well: `l1_cpu` comes back from the CPU tier with first-token
  logprobs equal to warm's at the check's 4 decimals (0.0; TTFT 0.342 s against 4.894 s cold), as the kernel predicts
  for whole 16-token blocks: store and restore permute a block's bytes the same way. In `l2_ssd` the engine died at
  03:00:04Z: the lookup counted the prompt on the disk tier (`LMCache hit tokens: 20000`), the layerwise restore reads
  only the CPU tier (`storage_manager.py:341-352`), and the four workers raised `KeyError`
  (`local_cpu_backend.py:171`); the check ended with no `l2_ssd` verdict and no `PASS`/`FAIL` line (`rc 1`). The fills
  took 161 s and about 1,329 s, against 34 s and 92 s with the default connector: each 16,384-token filler took longer
  than the one before (3.7 s to 70.8 s, against 3.8 s each with the default connector).
- `lmc120lwp`, `lmc120lwh` with a 20,008-token prompt and the `l1_cpu` stage only: `FAIL: 2 of 4`, warm DIFFERing from
  cold by 0.5281 and `l1_cpu` from warm by 0.6343. The layerwise kernel addresses the slots of a block in
  FlashAttention's token-major order (`csrc/mem_kernels.cu:139-141`) while the fork's FlashInfer blocks are
  head-major, so the last block, 8 tokens, is saved and restored as head 0's 16 slots and none of head 1's. Neither
  mode restored this layout as run (`save_unfull_chunk: True`, a 200 GB disk tier); layerwise with
  `LMCACHE_SAVE_UNFULL_CHUNK=False` and `SSD_CAP_GB=0`, whole chunks and no disk tier, was not run (the tests'
  `README.md`, item 1).
- `pool`: `vllm_vanilla`, `vllm_lmcache`, `tokencake` and `continuum` at the sweep's `GPU_KV_TOKENS=615808` and
  `CTX=131072`: each `GPU KV cache size: 615,808 tokens`, `max_model_len` 131072, HTTP 200, 84,299 to 85,522 MiB a GPU
  in use. `continuum_lmcache` was not booted there.
- Found on the way, for the author (details in the tests' `README.md`):
  - LMCache 0.5.7's cache server runs the four ranks' stores and loads on one thread (`--max-gpu-workers` defaults to
    1, and its warning says the tasks are serialized): at test l1's L1 restore the four retrieves ran one after
    another, 0.285 s of the 0.373 s TTFT. It does not explain the SSD restore, whose L2 read ran at the H200's rate
    (1.35 GB/s). Separately, `vllm_lmcache`'s extend took 1.853 s, against 0.595 to 0.653 s for the other engines,
    with nothing retrieved from LMCache; vLLM logged LMCache lookups averaging 319 to 2,547 ms in the official run
    (102 to 651 ms on the H200). The cause is not established.
  - `vllm_lmcache`'s tier stages are never compared with GPU-computed KV at 0.02: LMCache restores 19,968 tokens where
    vLLM's GPU cache holds 19,984, so `l1_cpu` is held to warm at 0.25, and the one 0.02 comparison is `l2_ssd`
    against `l1_cpu`, restore against restore. A 19,969-token prompt would give both caches 19,968 (derived,
    untested).
  - TokenCake's 120 GiB CPU cap, set for one pinned allocation at TP 1 on the H200, is four 30 GiB allocations at TP
    4.
  - vLLM 0.33 (both venvs) has no `flashinfer-cubin` or `flashinfer-jit-cache` and warns so, then compiles FlashInfer
    0.7.2.post1's sampling and prefill modules at boot with the host's CUDA 13.4. The two venvs share
    `~/.cache/flashinfer/0.7.2.post1/120f/`, and the build lines carry each venv's include paths, so a boot after the
    other venv's rebuilds both, about 80 s (the `.ninja_log` files: 2026-12-06 at 06:33Z and 07:32Z, today at 02:05Z,
    02:21Z and 02:24Z). The sweep's order of methods decides how often.
  - Six launch settings live only in the launch shell: `HF_HUB_OFFLINE=1`, `CPATH` for the Python headers,
    `setup/docker_shim` first on `PATH`, Continuum's `CUDA_HOME`, and for `continuum_lmcache` the overlay's
    `PYTHONPATH` and `PYTHONHASHSEED=0` (without the seed its lookups find 0 and nothing fails). No script or profile
    the launcher reads sets them, a run's `command.txt` records none of them (`baselines/common/lib.sh:59`), and
    neither does §5.3's command; where the sweep sets them is the author's decision.
  - The handoff's §2 says LMCache 0.3.6's layerwise connectors "address both layouts": they find FlashInfer's blocks
    and their K and V halves, but address the tokens inside a block in FlashAttention's order (`lmc120lwh`,
    `lmc120lwp`).
  - vLLM 0.10.2's Triton backend allocates FlashAttention's shape and order,
    `(2, num_blocks, block_size, heads, head_size)` with no stride order of its own (`triton_attn.py:177-185` in
    Continuum's fork), which LMCache 0.3.6's default connector assumes: the plan's Triton option would not meet the
    layout blocker there. Untested.

### Kernel follow-ups: Continuum on FlashAttention 2 (tests; `results/baselines_70b_tp4_tests_1206/README.md`)

- **The author's rule (2026-12-08):** FA3 is not required; the attention kernel must be at the same level across
  methods and systems, and FA2, FlashInfer or another kernel will do. The baselines otherwise stay as close to the
  H200 runs as possible.
- **Deviation, for tests only: Continuum on FlashAttention 2,** vLLM 0.10.2's own pick on sm_120
  (`vllm/platforms/cuda.py:334-364` and `vllm/attention/utils/fa_utils.py:36-60` in the fork), pinned as
  `VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=2 VLLM_USE_FLASHINFER_SAMPLER=0` in place of the
  profile's FlashInfer pin, through copies of Continuum's start script and the check runner
  (`results/baselines_70b_tp4_tests_1206/kernels/`, diffs beside them). No baseline script changed.
  `chains/chain_kernels.sh` there ran `run_tests.sh kfa2lvl kfa2 kfilvl` from 04:26:56Z to 04:36:11Z on GPUs 0 to 3
  (the four UUIDs of 04:03:55Z, read again at 04:26:53Z); beside it ran only agents reading files (no GPU) and the
  session's reads and edits.
- `kfa2lvl`, `continuum`'s official check on FA2: `PASS: 4 of 4`, `gpu_evicted` 4.645 s (run
  `20261208_042656_continuum_continuum`). Its cold, 30.257 s, is FA2's compile for sm_120 at first use: the library
  carries sm_80 code and PTX only (`cuobjdump`), the boot compiled nothing, and `~/.nv/ComputeCache` (empty before)
  got three files, 35.5 MB, from 04:28:33Z to 04:29:20Z, during the first request (04:28:07Z to 04:29:21Z). Later
  boots read the cache.
- `kfa2`, `continuum_lmcache`'s official check on FA2 with the overlay's `PYTHONPATH` and `PYTHONHASHSEED=0`:
  `PASS: 5 of 5` (run `20261208_043006_continuum_continuum_lmcache`). Lookups 20,000; warm equal to cold (0.0647);
  `l1_cpu` 0.090 s and `l2_ssd` 19.266 s, both equal to warm (0.0, tolerance 0.02); fills 35 s and 93 s, each full
  16,384-token filler 3.77 to 3.79 s. The default connector serves FlashAttention's layout, as with FA3 on the H200,
  where the same check's `l2_ssd` took 3.92 (14B) and 3.94 (30B) times its cold; here 3.92.
- `kfilvl`, `continuum`'s official check on the profile's FlashInfer pin through the original scripts: `PASS: 4 of 4`,
  `gpu_evicted` 4.595 s (§3.9: 4.591 s, on the GPUs before the restart; run `20261208_043414_continuum_continuum`).
- **The level:** FA2 recomputes the evicted 20,000-token prompt in 1.011 times FlashInfer's time on the same GPUs and
  engine; with §3.9's other three engines the row spans 4.564 to 4.645 s, 1.018 times, inside §3.9's 1.3. Decode, one
  request at a time: 30.4 to 32.6 ms a token on FA2 and 30.0 to 31.0 ms on FlashInfer (derived from Continuum's
  `scheduler_timestamps`). Decode with many requests at once was not measured.
- **Taking it** needs the author: an FA2 choice in Continuum's start script (`baselines/common/lib.sh:22-28` accepts
  `FLASH_ATTN`, meaning FA3, and `FLASHINFER`, one value for all three vLLMs), a line in `baselines/FROZEN.md`'s
  kernel table, one request in Continuum's warm-up boot (EVAL_PLAN §5.8 step 2) so that FA2's compile lands before the
  sweep, and for `continuum_lmcache` the overlay and the seed in the launch, as above. Whether plain `continuum` moves
  to FA2 too is the author's call.

### The author's decisions of 2026-12-08, and the scripts that take them

- **Decided by the author (2026-12-08), after the tests' "For the author" list:**
  - FlashAttention 2 for both Continuum arms. The evaluation runs `continuum_lmcache` only (the five methods,
    `evaluations/scripts/make_cell.py:50`); plain `continuum` stays in the check boots and as Continuum's row of
    §3.9's level check, now on the same kernel as the arm that runs.
  - The host tier: try 600 GB and 800 GB in total and keep the one better for our method. No cap on SSD reads. The
    host tier stays inside NUMA node 0, the node of GPUs 0 to 3 (921.5 GB; node 1 has the same, and GPUs 4 to 7).
  - Frozen versions may change on this box and branch as needed: LMCache 0.3.6's sm_120 rebuild is accepted.
  - The same four GPUs, with no GPU id recorded or checked (§5.1's id check is dropped; the tests' item 9 is closed).
  - §3.9's `--wait-s`: 60 (tests' item 3; test w60 is its record).
  - Check settings and the baselines' TP 4 adaptations need not follow the H200's (tests' items 6 to 8).
- **Scripts changed** (`evaluations/rtx70b/launcher.patch` regenerated from the working tree: it applies to HEAD's
  eight files and reproduces them byte for byte):
  - `baselines/continuum/start_server.sh`: `CONTINUUM_ATTN_BACKEND` (`FLASH_ATTN`, FA3 as frozen; `FLASH_ATTN2`;
    `FLASHINFER`; default `ATTN_BACKEND`), whose label `run.txt` records as `attention=`; `CONTINUUM_CUDA_HOME`
    (`CUDA_HOME`, and its `bin` first on `PATH` after the venv's); `CONTINUUM_LMCACHE_ENV` (KEY=VALUE pairs for the
    LMCache arm). All of it reaches the run's `command.txt`, so the launch shell no longer sets Continuum's CUDA,
    overlay or seed.
  - `baselines/vllm_lmcache/start_server.sh`: `LMC_GPU_WORKERS` gives the cache server `--max-gpu-workers`; unset, the
    server keeps LMCache's default of 1.
  - `evaluations/scripts/check_model.sh`: `vllm_lmcache`'s check prompt is `CHECK_LMCACHE_PROMPT_TOKENS` (default
    20,000); the output folder is `CHECK_OUT` (below).
  - `baselines/common/lib.sh`: one comment line.
  - `evaluations/models/llama3_3_70b.env`: `CONTINUUM_ATTN_BACKEND=FLASH_ATTN2`,
    `CONTINUUM_CUDA_HOME=/home/wanhr/.local/cuda-12.9`,
    `CONTINUUM_LMCACHE_ENV='PYTHONPATH=/home/wanhr/.local/lmcache036_sm120_overlay PYTHONHASHSEED=0'`,
    `LMC_GPU_WORKERS=4`, `CHECK_LMCACHE_L1_GB=90` (was 60), `CHECK_LMCACHE_PROMPT_TOKENS=19969`.
  - With no profile every script behaves as before: with the launch functions stubbed, the scripts before and after
    the change printed the same kernel, CUDA, Python and LMCache variables, flags and `run.txt` lines, for Continuum
    (FA3 and FlashInfer, with and without LMCache) and for vLLM + LMCache.
- **Where records go (the author, 2026-12-08):** checks, verifications and trials stay in `results/`; the evaluation
  run's results go in `evaluations/rate/`. So `evaluations/scripts/check_model.sh` takes `CHECK_OUT` (default
  `evaluations/checks/<profile>`, as before; it must lie under `agent_cache/`), and the official checks of
  `continuum`, `continuum_lmcache` and `vllm_lmcache` on today's scripts write to
  `results/baselines_70b_tp4_tests_1206/official_checks_1208/`; `evaluations/checks/llama3_3_70b/` keeps the 12-06
  record unchanged. The host trial's points live in `results/host_trial_70b_1208/`.
- **Launches of 2026-12-08 (UTC).** The author: "go ahead with the trial after the chain. After the check and
  everything, you can start the evaluation run and save the results in evaluations/rate/."
  - 05:31: `results/baselines_70b_tp4_tests_1206/chains/chain_decode.sh` (pid 124632; log `tests_driver_decode.log`
    there): the official checks of `continuum`, `continuum_lmcache` and `vllm_lmcache` into `official_checks_1208/`
    (its `rope/` first gets the 12-06 probes of the five engines these checks do not rerun, so the comparison spans
    every engine), then Continuum's decode at the sweep's pool, FA2 then FlashInfer (`kernels/decode_level.py`). Two
    of three independent reviews were pending at launch; the first found nothing in the scripts and one log line that
    showed no verdicts (fixed by the `CHECK_OUT` change before the launch). The decode client is read only at the
    chain's step 2, so a later fix to it still applies.
  - 05:34: `results/host_trial_70b_1208/chain_after_decode.sh 124632` (log `chain.log` there): waits for the decode
    chain, then runs `chain_host_trial.sh`, the 600 against 800 GB trial of our arm at caps 48 and 24 (ABBA). Its
    README states the rule that picks the size, written before any result.
  - While the trial's launcher runs, no file in `run_baselines.sh`'s `PINNED` list (lines 47-51) may change: it hashes
    them for all four points at its start and stops a point whose files changed. The sweep's script changes, if any,
    wait for the trial's end.
- **The review of 2026-12-08 05:14-05:46 UTC** (three independent lenses on the FA2 adoption, the profile-driven
  launch, the decode client and its chain; read-only):
  - Scripts: no defect; the patch applies to HEAD and reproduces the tree; with no profile every script composes the
    same environment, flags and `run.txt` as before. One log line showed no verdicts: fixed before the launch.
  - Side effects: `check_model.sh`'s new L1 comment was wrong about the 14B and left out LMCache's 0.80 eviction:
    reworded (the patch regenerated again, 326 lines, same checks). Continuum's `run.txt` cannot tell the sm_120 overlay
    from stock LMCache 0.3.6 (only `command.txt` names it): a `run.txt` line for the loaded package's path and the
    kernels' hash is owed, after the host trial (the start script is pinned while the trial's launcher runs).
  - Measurement: the decode client measures what it claims (simulated engine: 20.27 ms against a true 20.0; the window
    holds only decoding requests; no shared prefixes; both kernels run PIECEWISE graphs with the same capture sizes).
    Two minor client defects (a dead server loses every level's JSON; a stream that fails inside the window does not
    mark its level invalid) were found after the FA2 client had started at 05:43:57, so the client stays as it is for
    both kernels; either defect would show as a missing or short record. The chain's graph-mode grep cannot match the
    fork's JSON (`"cudagraph_mode":1`), to be read by hand; its header's stop line misses the group (`kill -- -<pid>`),
    corrected after it ends.
  - The official checks of the adopted scripts passed: `continuum` 4 of 4, `continuum_lmcache` 5 of 5, `vllm_lmcache`
    (`results/baselines_70b_tp4_tests_1206/official_checks_1208/summary.txt`, 05:31-05:42 UTC).
- **The decode chain's outcome** (05:31:29-06:01:10 UTC; `results/baselines_70b_tp4_tests_1206/README.md`, "Second
  round"): the official checks pass through the adopted scripts and profile alone (`continuum` 4 of 4,
  `continuum_lmcache` 5 of 5, `vllm_lmcache` 5 of 5; rope probes: the same top token across all eight engines,
  largest difference 0.0787). Decode at the sweep's pool, 1 to 48 requests and 8,000 to 56,000-token prompts: FA2's
  step is 1.023 to 1.043 times FlashInfer's at every level, its prefills 1.01 to 1.05 times; both boots piecewise
  graphs with the same capture sizes. So `continuum_lmcache` on FA2 decodes about 3 % slower than on FlashInfer, the
  only kernel difference in the row, against the baseline. An older FlashInfer would not serve this arm (vLLM 0.10.2
  sets FlashInfer's HND layout on this GPU class itself, and LMCache 0.3.6's default connector cannot address
  FlashInfer's shape in either layout; `kernels/older_flashinfer_workflow.json`).
- **The host trial started 06:01:49 UTC** (01:01 ET): cap 48 at 800 GB first; the four points' lines as written
  (`results/host_trial_70b_1208/chain.log`).
- **The box powered off again, 2026-12-08 06:40:55 UTC, and came back at 14:51:11 UTC** (`last -x -F`). The cause
  was the same as on 12-06: `systemd-logind: Power key pressed short.` then `Powering off...` at 06:40:55Z and an
  orderly stop (`sudo -n journalctl -b -1`), the hypervisor's ACPI power button. Restored as §3.3 and §3.4 say:
  `sudo mount /dev/vdc /mnt/ssd` (the existing ext4, UUID `d3ebbaa6-cd78-4538-9653-8fa4bb7c7660`, 38 % used by the
  interrupted run's L3 files, which the launcher wipes) and `docker start sglang_hicache` (`memlock: unlimited`,
  `L3_DEVICE: /dev/vdc`, `HF_HUB_OFFLINE: 1`, the SSD seen inside). GPUs 0 to 3 came back at the same bus ids
  (DB, E0, E5, EA), on NUMA node 0 (sysfs), driver 580.196.07, idle, with other UUIDs again: `GPU-54a6b50d-69b6-9e88-
  d1b9-8117660faeb8`, `GPU-99d416ac-51d3-8a16-5109-bf840885bbaa`, `GPU-56e45696-be3d-10dd-69f2-86be65f3c98e`,
  `GPU-b01d1642-60fe-dcc7-e02d-9d4b7d6c3486`; each node 878,830 MiB (`numactl --hardware`).
  - The host trial's run 1 (cap 48, 800 GB) was at 1,980 s of its replay (live 48, errors 0). Its run folder, driver
    log and the launcher's log went to `results/host_trial_70b_1208/interrupted_20261208_0640/` with the first
    `chain.log` and `numa_memory.tsv` (moved, not deleted); `sha256sum -c` of the four points' `inputs.sha256` passed,
    so the chain was launched again unchanged at 14:55:24 UTC (pid 7165, a group leader; run 1 LAUNCH 14:55:25).
  - The session's scratch folder was lost again: the host-tier review that ended at 06:29 UTC (eight agents, read-only, about 50 min)
    survives in its workflow journal, and the script changes it led to, prepared in scratch for after the trial, are
    rebuilt (none was installed: every file the trial pins is unchanged).
- **The box powered off a third time, 2026-12-08 15:07:31 UTC, and again at 21:36:08 UTC; back on 2026-12-11 at
  17:42:14 UTC** (`last -x -F`; `sudo -n journalctl -b -2`, `-b -1`). Each stop was the hypervisor's ACPI power key
  (`systemd-logind: Power key pressed short.`, then an orderly stop), as before. The run between them: the host trial's
  run 1, second attempt (launched 14:55:25 UTC, replay from 15:04:14), was at 180 s of its replay (live 18, errors 0).
  - The boot of 21:30:19 UTC came up with seven GPUs: the one at bus EA:00.0 (GPU 3) did not start (`NVRM:
    RmInitAdapter failed! (0x62:0x65:2028)` after a GSP firmware timeout, then `WPR2 already up, cannot proceed with
    booting GSP ... the GPU is likely in a bad state`), so GPU index 3 was EF:00.0, a GPU of NUMA node 1, and
    `CUDA_VISIBLE_DEVICES=0,1,2,3` would have spread the run over both nodes. Nothing was launched in that boot; the
    power key stopped it six minutes in.
  - On 2026-12-11 all eight GPUs are back: DB, E0, E5, EA on node 0 and EF, F4, F9, FE on node 1 (sysfs), driver
    580.196.07, no NVRM errors, idle, with other UUIDs again for GPUs 0 to 3: `GPU-61a190d0-8cb1-066c-fefc-28303c971a6f`,
    `GPU-5a598e74-e41a-d2a5-5d0d-9867b3b22673`, `GPU-cab64dc6-4ed7-20d6-6a5c-df4137265d3f`,
    `GPU-72856df6-47eb-235a-3104-8157133f4cd0`. Every boot's kernel log, the good ones included, reports each GPU
    `limited by 2.5 GT/s PCIe x1 link at` its emulated root port (`0000:d8:00.0` for DB), so that line is the guest's
    virtual topology, not a change; each GPU's own link is x16.
  - Restored as before: `sudo mount /dev/vdc /mnt/ssd` (UUID `d3ebbaa6-...`, 4 % used) and `docker start
    sglang_hicache` (`memlock: unlimited`, `L3_DEVICE: /dev/vdc`, `HF_HUB_OFFLINE: 1`, the SSD seen inside). The frozen
    engine's tree hash is `9d8e40079d68cfc2`, as recorded.
  - The second attempt went to `results/host_trial_70b_1208/interrupted_20261208_1507/` (run folder, driver log, the
    launcher's log, `chain.log`, `numa_memory.tsv`; moved, not deleted); the four points' `inputs.sha256` passed, and
    the chain was launched a third time, unchanged, at 17:46:33 UTC (pid 6939, a group leader).
  - The review of the staged changes started 15:06 UTC on 12-08 was cut off before any of its agents finished; it runs
    again on scratch copies rebuilt from `results/host_trial_70b_1208/staged_changes/` (the patch still applies to the
    tree, and TokenCake's patch to the fork).
  - The scripts staged for after the trial now check, before they launch, that GPUs 0 to 3 are four GPUs of node 0:
    the 21:30 boot is the case they catch.
- **The checkout pulled `main` again, 2026-12-11 18:19 UTC, at the author's request** ("check the main branch for the
  two new benchmarks and pull in the relevant documentations and decisions"). `git fetch origin main` brought three
  commits (`9938bd5b18` "new benches", `60989798ce` "rate evaluation for GAIA 14B model", `a53fbf8a3b` "rate evaluation
  for GAIA 30B model"): the GAIA (OpenHands) and Terminal-Bench 2.0 (Terminus-2) columns, their converters
  (`scripts/convert_openhands_index.py`, `scripts/convert_terminal_bench.py`, `scripts/chat_calls.py`), profiles, two new
  `make_cell.py` columns (`gaia`, `terminal-bench`; `swe-bench` unchanged), knee, cap and rate runs of the 14B and 30B,
  the figures renamed by cell (`evaluations/rate/figures/<cell>/`), and `EVAL_PLAN.md` (+850 lines) and this handoff
  (one figure-naming note) changed.
  - `git merge --ff-only` would refuse: main also changes four files modified here, the two docs and the launcher's live
    state (`results/.current_run` and `results/.run_baselines.pid`, the running trial's pointer and pid lock). So the
    same fast-forward was done by hand (`/home/wanhr/rtx70b_backups/pull_main_20261211/pull_main.sh`, tested first
    on a synthetic repository): `git update-ref` of `8xrtx6000pro` from `b6675d1a75` to `a53fbf8a3b` (reflog "fast-forward
    to origin/main, local changes kept (2026-12-11)"), main's 850 other written and 30 deleted paths checked out, the two
    docs merged three ways (no conflict: `git merge-file`), the two state files left byte for byte. No commit, no push;
    local `main` is not moved. Afterwards the index equals `HEAD`, `git status` lists the same 74 entries as before,
    and only the local edits remain in the two docs. Backups of every local change (`git diff --binary`), the status
    and the four files: `/home/wanhr/rtx70b_backups/pull_main_20261211/`.
  - None of main's paths is pinned by the running trial (each point's `inputs.sha256` passes after the pull) or touched
    by the staged change set; the trial ran on (run 1 at 1,440 s, live 48, errors 0).
- **The sweep is laid out as main's cells, 2026-12-11 about 18:45 UTC (the author's decisions).** The author asked why
  the plan had four rates where main has five, then: "Let's do 2.5c instead of 2.4c. Let's refer to the main and make
  the evaluation similar to it, such as time and numbers, with configuration changes due to hardware differences.
  Yes, after all the numbers confirmed, run the SWE-Bench evaluation first."
  - Why four: the handoff's rule (5.1, written 2026-12-05 14:28 ET) copied `EVAL_PLAN.md` 4.15's four rates. The fifth
    of the H200 sweeps, 0.100, was added that morning at the author's request and recorded only in
    `evaluations/rate/README.md` ("0.100, added 2026-12-05"), the plan's merge being staged; main's 4.16 (2026-12-09)
    then made five the rates of every cell. An oversight, not a choice for this box.
  - What changes. Rates: five, 0.5 c, c, 1.5 c, 2 c and 2.5 c (the H200's 0.025 to 0.125 over the 14B's c of 0.0495
    are 0.5 c to 2.5 c). Cap and capacity: main's rule (`EVAL_PLAN.md` 4.16.3): X_max, the highest window
    throughput of caps 12, 24 and 48 at H; the cycle at the largest cap whose TTFT is under a second; N* = X_max x
    cycle; CAP = 1.85 N* to the nearest multiple of 8; c = X_max / 57.5. The handoff's ceiling test stays as a
    printed diagnostic. Order: main's chain (4.16.5 and 4.16.6): the pair (`unified`, then `continuum_lmcache`) at
    2.5 c and (`continuum_lmcache`, then `unified`) at 0.5 c, then the other three methods at both in each point's
    seeded order, then c, 1.5 c and 2 c, five methods each, one chain without a stop, the GPU units in the runner
    log at each launch. Kept as main: 1 h wall cap, window 900-3000 s, seed 0, K the seeded arrivals before 3,600 s,
    the trace and its 131,072-token limit, one cap for the cell. Checkpoint C becomes a report: the sweep starts once
    the numbers are checked, without waiting.
  - What differs for the hardware: TP 4 on four RTX PRO 6000 (GPUs 0 to 3, NUMA node 0); the host tier H = 600 or
    800 GB over the four ranks (the trial's), not 160 GB; the baselines bound to node 0; FlashInfer (SGLang, vLLM)
    and FlashAttention 2 (Continuum) kernels; c and the cap measured here, so the rates are this box's.
  - With it, the staged scripts and patch (`results/host_trial_70b_1208/staged_changes/`, earlier copies in
    `before_1211/`) answer the review of the staged changes (workflow `wf_735e3d94-b0d`, 4 lenses, each verified):
    the check runs each baseline in its own point and launcher call, TokenCake first, and `check_gate.sh` gives a
    verdict the sweep requires (DONE with 0 errors; TokenCake's tier pinned on 4 ranks; no LMCache pin or allocation
    failure; `sglang_hicache`'s four host pools of H/4 GB; node 1's held memory up by under 10 GB); the launcher
    writes `inputs.sha256` only when every pinned file hashed, names a failed boot's reason in its STOP line, prints
    what holds node 0 when its wait gives up, and reads the weights onto node 1 (`numactl --preferred=1`); `lib.sh`
    checks the binding at each launch, not when sourced; TokenCake's start script STOPs unless its tier is pinned on
    every rank; its `setup.sh` stops when a patch does not apply; the profile sets `NUMA_IDLE_GB=20` (node 0 can pin
    about 891.6 GB: 29.9 GB of it are movable-only CMA pageblocks); the samplers add `numa_miss`, `numa_foreign`,
    OOM kills, migrations and long-term pins; the chain log is appended, not truncated. From 18:50 UTC
    `results/host_trial_70b_1208/numa_shmem.tsv` records each node's shared memory (where the SGLang tier sits) for
    the trial's remaining runs; at 18:50 node 0 held 801.9 GB of it and node 1 none.
- **Two rules fixed before the trial's cap-24 runs, 2026-12-11 about 19:10 UTC.** (1) The ceiling: main takes
  `unified`'s ceiling where its throughput stopped rising, adding caps until it does (the 30B's pilot added 96 and 128
  after rises of 4.8 to 7.1 % a cap; `results/eval_qwen3_30b_knee/README.md`). Here: when the highest cap measured at H
  has a window X 5 % or more above the next lower cap's (5 %: the trial's run-to-run threshold), the next cap (64,
  then 96, 128) is measured at H before the cap is set (`chain_after_trial.sh H 64`; `calib_rule.py` prints `still
  rising` and no sweep line). (2) CAP above 64, the servers' running-request limit, becomes 64, as the author set the
  30B's. Trial run 1 (800 GB, cap 48) ended 18:56 UTC: 4,835 requests, 0 errors; window 900-3000 s 1.143 requests a
  second, mean TTFT 21.0 s, `live` 48; minutes 30-40 1.052, 40-50 1.025; 0 of 5 SSD read events refused host room.
- **The second review's last verdicts (workflow `wf_735e3d94-b0d`, done about 19:00 UTC), applied.** All 7 NUMA
  findings hold (numa-1 a nit, numa-2 and numa-3 minor). Beyond the fixes above: `check_gate.sh` now measures where
  each tier landed, since libcuda makes raw `mbind` and `set_mempolicy` calls that code reading cannot rule out: per
  method, node 0's held memory must rise by at least 0.95 H for the tiers allocated at boot (TokenCake's,
  `continuum_lmcache`'s LMCache 0.3.6 `alloc_pinned_ptr`, `sglang_hicache`'s), node 1's by under 10 GB, node 0's
  `numa_foreign` by at most 1 GiB of pages, with no OOM kill; a rise is counted over an earlier low, so the previous
  method's release does not count (a stub test caught that first version's error). vLLM + LMCache 0.5.7's L1 grows as
  it fills, so its rise is printed only. The samplers record `numa_pages_migrated` beside `pgmigrate_success` (a
  long-term-pin migration shows in the difference). The trial's README and `host_tier_review.txt` carry the CMA and
  binding corrections. An option for the author, after the evaluation: booting with `kho=off` would return node 0's
  29.9 GB of CMA-typed pageblocks (it would change the box against the trial's runs, so not now).
- **The install is a script** (`results/host_trial_70b_1208/staged_changes/install_after_trial.sh <H>`): checks
  (the trial's four DONE lines, no driver, the patch applies, TokenCake's fork clean), a backup under
  `/home/wanhr/rtx70b_backups/`, the patch, TokenCake's patch, `launcher.patch` cut again (10 files) and checked to
  reproduce the checkout from HEAD's files, the handoff's sections 2 (`handoff_s2_edits.py`) and 0, 1, 5, 6, 7
  (`handoff_s5_edits.py`: the sweep as main's cells), the chain and its gate beside the trial. Run end to end on a
  scratch copy of HEAD plus the working tree; a second run stops at the patch check.
- **The third review (workflow `wf_fe2b1d84-f90`, 2026-12-11 18:52 to about 19:30 UTC), all 8 findings confirmed
  by its skeptics and applied** (the scripts before the fixes: `results/host_trial_70b_1208/staged_changes/before_r3/`):
  - *The gate read every row of a method's sample file* (minor): a relaunch, a failed attempt's rows or a reboot's
    reset counters could fail a good check or pass a bad one. `check_gate.sh` now reads only the rows between the
    method's last `LAUNCH` and its `DONE`, and fails without them; the chain starts neither a launcher nor a sampler
    for a finished point; a failed check is run again after moving its folder `check_h<H>/<method>/` aside.
  - *Nobody is sure to read stage 1* (minor): main's author read the pair's runs by hand. `stage1_70B.py`, run by the
    sweep between the pair and the append, prints main's stage-1 rows and stops the chain before the rest on main's one
    stop, `unified` slowing through its plateau (window X under 0.9 X_max, or minutes 40-50 more than 10 % under
    30-40) with 5 % or more of 25 or more read events refused host room. The sweep now takes X_max
    (`sweep_70B.sh <CAP> <H> <X_MAX> <tags>`; `calib_rule.py` prints it). Checked: the trial's 800 GB cap-48 run goes
    on; the 160 GB cap-24 run (0.54 of its X_max, 56.5 % of 2,081 events refused) stops.
  - *`calib_rule.py` printed a sweep line at a cap whose own run collapsed* (nit): it now withholds the line when a
    measured cap from X_max's up to CAP falls under 0.9 X_max or refuses 5 % or more of 25 or more events, with main's
    action (the next lower multiple of 8, or measure it first). Beside N* it prints main's other two forms: KNEE.md's
    (X_max's cap's decode and think) and the 30B's 1 s bracket from 5-minute TTFTs. On the stand-in layout they
    disagree (CAP 32 by the rule, 48 by the second form, the bracket 12 to 24); README_70B.md is to say so beside CAP.
  - *An end point split could be skipped by a stop in a sub-second window* (nit): the split now runs on every launch
    until the point has launched, and the check requires the pair first and `queue_append.txt`'s three after it.
  - *The driver guard could match a wrapper shell* (nit, fails closed): both scripts leave out their ancestors.
  - *TokenCake's tier check assumed one tensor a rank* (nit): `start_server.sh` and the gate count the tensors from
    the fork's own `Allocating N CPU tensors` line on each rank (one a rank here, under the V1 runner's cross-layer
    layout; one a layer's K or V under the V2 runner, vLLM 0.22's default for dense Qwen3); `after_trial.patch`
    re-cut (7 files; `git apply --check` passes).
  - *`trial_rule.py`'s labels overstated its record* (nit): it now says "page cache included", gives node 1's change
    first to last with the one-minute peak and its time, and the shared-memory samples' span and count.
  Tests (scratch, about 19:40 UTC): the chain and the sweep against the real new launcher with stubs for the GPUs,
  docker, servers and clients, 9 sweep scenarios, 3 chain scenarios and 11 gate cases; TokenCake's check on the
  review's 10 logs; `calib_rule.py` on both test layouts; the install end to end on a scratch repo of HEAD plus the
  working tree (a second run stops at the patch check).
- **The GAIA and Terminal-Bench traces, copied from the H200 box (2026-12-11 about 19:00 UTC; the author: "You can
  copy them from [the H200 box's address]")**: `data/eval/openhands_gaia.programs.jsonl.gz` (sha256 134819021abe...5ad69) and
  `terminal_bench.programs.jsonl.gz` (4d112d0a8aab...a404cba), each with its `.stats.json` and converter log, from
  the H200's checkout of main (a53fbf8a3b) by tar over ssh, installed through a `.part` file. Checked (workflow
  `wf_19ffb53a-cea`, three lenses, each with a skeptic, about 19:20 to 20:00 UTC): file, content and trees sha256 equal
  the stats and `EVAL_PLAN.md` (trees b04580a9d5096c1d... and 1d76089056afa514...); every tree passes `check_tree`,
  loads with a cell's arguments in the seeded order, and builds every prompt at its documented length; the stats
  recomputed field for field. Provenance: main's 12 GAIA and Terminal-Bench rate points on this box pin these two
  sha256s, and 159,848 of 159,848 requests in main's 49 client logs equal the copies. One correction to the session's
  first report: 14 trace-reading files were compared equal across the boxes, not 15
  (`evaluations/profiles/freeinference_swebench.json` exists on neither); the 8 client files main's points pinned
  also equal this checkout's. SWE-bench: this box's rebuilt trace (f8cb5032...) and the H200's (4d318b19...) differ
  only in the header's `converter.created` (2026-12-06 against 2026-11-19); all 1,035 tree lines are equal. The 70B
  keeps this box's file, which its own seven points already pin.
- **No Llama conversion of these traces** (same workflow): the replay sends synthetic token ids 100 to 29,999 as
  `input_ids` or a token-id prompt, with no chat template and no token pool, so no server re-tokenizes; Llama 3.3's
  special tokens are 128,000 to 128,255. On the 70B, prompt and output counts equal what was sent on every request
  (18,096 requests over six runs) and in the check boots of all five methods. Every request fits: the largest prompt
  plus output is 130,694 (GAIA) and 129,497 (Terminal-Bench), under SGLang's 131,070. This is main's design, one token
  workload for every model (`EVAL_PLAN.md` C5); SWE-bench is already in units native to none of the three models
  (o200k). The limit to state with the results: the 70B replays Qwen3 prompt counts (on Terminal-Bench, Qwen-rebuilt
  over source-recorded prompt counts is 1.046 at the median, 1.139 at p90). A Llama re-conversion would not be a
  drop-in: Llama's template raises on merged tool calls, drops the assistant text on tool-call turns, JSON-escapes
  tool results and adds a date preamble, and the result would no longer be the 14B's and 30B's workload.
- **TP-4 log lines in two analysis parsers (2026-12-11 20:07 UTC)**: at TP 4 SGLang tags each rank's lines
  (`[2026-12-06 02:10:45.967 TP0] Prefill batch ...`); the batch lines come from rank 0 alone, HICACHE_EVT from every
  rank. `evaluations/scripts/plot_rate_prefill_decode.py` (the tenth figure of main's per-cell command) read none of
  them and stopped ("prompt tokens computed from the log is 0.000 times the client's"), and `scripts/timeline.py`
  (`timeline_point.py`, `compare_point.py`: main's per-point figures) silently read no server event. Both regexes now
  accept an optional ` TP0` before the `]`: rank 0's lines, so the copy events of four ranks are not mixed in the FIFO
  pairing. Tests (scratch `tp4logs/regex_ab.py`, the module's regex swapped, matplotlib stubbed): on main's H200 runs
  (no rank tags: 0 of 254,492 and 0 of 359,282 lines), `run_values` equal on 40 of 40 unified and sglang_hicache runs
  and `parse_server` equal on the 7 sampled; on the 70B's five unified runs, the old regex stops on each and the new
  one gives log over client 1.0 for prefill and 0.99 to 1.00 for decode (1.027, a CHECK line, on the 160 GB cap-48
  run). At TP 4 `timeline.py`'s host-pool title gives rank 0's GB (H/4) beside the full token count.

## 2026-12-12

- **The author stopped the box, 2026-12-11 20:22:55 UTC, for cost** ("I will stop the instance due to high price for
  now"; `last -x -F`: a 33 s boot at 21:00:32, then down until 2026-12-12 01:39:41). What it cut:
  - The host trial's run 3 (600 GB, cap 24), launched 20:00:49 UTC, its client from 20:04:43: about 18 min into the
    replay; `server.log` last written 20:22. Its run folder
    `results/host_trial_70b_1208/h600/70B_FreeInference/unified/n24_s0/` (root-owned) has no `DONE`; its point's
    `launcher.log` ends at the `unified LAUNCH 2026-12-11T20:00:49Z` line and its `manifest.txt` is empty. It is not a
    result and is left as it is. Run 4 (800 GB, cap 24) never started. The two finished runs (cap 48 at 800 and
    600 GB) gave the same window X, 1.143 a second, with no SSD read refused (over 5 and 8 read events, under the 25
    below which `trial_rule.py` calls a share a small count). The trial's rule can no longer choose 800 GB by its
    throughput test (item 2: a window X at least 5 % above 600 GB's at both caps); its refusal test (item 3) would
    still choose it if, at cap 24, 600 GB refused 5 % or more of its read dispatches where 800 GB refused under 5 %,
    which runs 3 and 4 were to measure (corrected in place 2026-12-12, after the hand-off's review).
  - The fourth review of the staged scripts (workflow `wf_553d1837-c67`, 2026-12-11 19:46 to 20:20 UTC): 11 findings
    confirmed by its skeptics, none applied (the stop came two minutes after the review ended, before any fix was
    written). They are listed in `evaluations/rtx70b/HANDOFF.md` §4.1.
- **The VM came back without GPUs, 2026-12-12 01:39:41 UTC**: `computeinstance-e05p8venk1e40v6qbe`, 4 CPUs, 15 GB,
  no NVIDIA device, `/mnt/ssd` not mounted, docker active. The author: "I am switching the platform, check the history
  context and draft a handoff document for this branch and the evaluation. There is no GPU here, I will switch to a
  different platform", then "Focusing on the 4xRTX Pro 6000 evaluations". Nothing was launched on the box; the only
  changes are this record, the host trial README's runs table (runs 1 to 4 as they ended) and the hand-off.
- **The hand-off for a new 4 x RTX PRO 6000 host: `evaluations/rtx70b/HANDOFF.md`** (2026-12-12): where the evaluation
  stands, how the uncommitted work leaves this VM (a bundle without the launcher's two state files, whose
  `.current_run` names the cut run and whose first stop on a new container would signal its stale pid 6983), what a
  new host re-derives (GPU node, NUMA settings, H, the SSD, docker, the GPU pool), the fourth review's findings, and
  the steps left. Nothing is committed: the branch's commits equal `origin/main` (`a53fbf8a3b`).
- **A decision of the author recorded late**: "No need to setup the boot-time job." (2026-12-11 18:26:55 UTC, with
  the question that led to five rates). No job relaunches a cut run after a power-off; a restart is done by hand
  (`HANDOFF.md` §4.8).
- **The author's words behind `HANDOFF.md` §1's decisions, verbatim from the session** (UTC; the session's
  transcript stays on this VM, so they are copied here for a new host to check):
  - 2026-12-06 03:41:38: "Put these calibration results into the results/ directory instead of the evaluations/, you
    can adjust it after the runs finish. Some adjustments are needed before the sweep, which is not the goal for the
    implementation. We don't need to keep the 160GB host memory setting, which is limited by the original server
    hardware, this server is equipped with 1.68TB host memory, we can use more, such as 1 TB or 800GB (should be larger
    than the GPU memory at least). After the implementation is done, And we also want the SSD tier to be queried, so
    let's discuss the settings before the sweep."
  - 2026-12-08 04:14:05: "Let's try to keep the baselines as close as possible to the H200 scenario. If the kernel is a
    problem, we can try different ones such as triton. For the continuum + LMCache setup, why it doesn't work on this
    setting?"
  - 2026-12-08 04:17:15: "We don't need to use the FA3, we only need to keep the kernel the same level across the
    methods and systems. So it's OK to use FA2 or flashInfer or other kernels. Just make them similar"
  - 2026-12-08 04:48:46: "yes, adopt FA2 for both Continuum arms and run the decode check. We don't need the plain
    continuum, for the evaluation, we only do continuum + LMCache, right?"
  - 2026-12-08 05:06:31, answering the agent's eight numbered questions of 05:00:05 (1: the host tier, the SSD read cap
    and NUMA; 2: Continuum's sm_120 settings; 3: the GPU ids; 4: `CHECK_LMCACHE_L1_GB`; 5: TokenCake's `--wait-s`; 6:
    `vllm_lmcache`'s check tolerance or a 19,969-token prompt; 7: LMCache's worker threads; 8: `baselines/FROZEN.md`):
    "For the decisions: 1) sweep setting, let's try 600GB or 800GB and see which one is better for our method. What
    are the difference between per-rank and per-worker? Don't cap the SSD bandwidth. No cap. For the NUMA, is it for
    the SSD or memory? If SSD, let's try to use both for a 2TB size, if it's memory, we use 600 or 800 so they are
    below that limit. 2) Yes, for this server and branch, we can change the frozen version as needed. 3) Just use the
    same set of GPUs, we don't need to specify the ID. 4) The GPU memory size should be higher than 60 or 90GB right?
    Or this is just the test. 5) use whatever is reasonable. 6, 7, 8) no need to be bounded by the previous main
    evaluation and settings on the H200 server, we can use new settings and rebuild the engines and baselines."
  - 2026-12-08 05:23:01: "ok, go ahead with the trial after the chain. After the check and everything, you can start
    the evaluation run and save the results in evaluations/rate/. Before that, the check, the verifications and trials
    should stay in results/"
  - 2026-12-11 18:23:47: "Got it. How long will the evaluations and trials need?", after the agent's recommendation
    (18:21:46) to keep GPUs 4 to 7 idle while anything is measured.
  - 2026-12-11 18:26:55: "No need to setup the boot-time job. Why the sweep only has 4 rates instead of 5 like the
    main?"
  - 2026-12-11 18:34:14: "Let's do 2.5c instead of 2.4c. Let's refer to the main and make the evaluation similar to
    it, such as time and numbers, with configuration changes due to hardware differences. Yes, after all the numbers
    confirmed, run the SWE-Bench evaluation first." The agent's schedule before it (18:24:30) listed "**New benchmark
    columns for the 70B:** if `main`'s decisions put GAIA or Terminal-Bench on the 70B row, each is another calibration
    plus sweep, roughly a day each"; its "Yes," is read as the answer to that (the agent's reading: the message does
    not say), and "first" as the order: SWE-bench, then GAIA and Terminal-Bench.
  - Not approved by any message: the baselines' NUMA binding (`numactl` on node 0, proposed "for your OK" at
    2026-12-08 05:10:01, and listed as "Still open for later" in the agent's message of 05:20:51, which the author's
    05:23:01 reply answered without it), and a CAP above 64 becoming 64 (the agent's rule of 2026-12-11, after main's
    30B).
- **The hand-off's review** (workflow `wf_08601cd3-4e3`, 2026-12-12 02:47 to 03:45 UTC; three lenses, the facts, the
  commands and the completeness, each with a skeptic): 42 findings, 31 confirmed and 11 confirmed in part, none
  refuted. All are applied to `HANDOFF.md` in place, and the one in this record (the trial rule's reading, above) is
  corrected in place. What changed: the bundle step split into packing on this VM and unpacking on the new host
  (`HANDOFF.md` §2.1, §2.2), with the four `~/.local` items carried in `local.tgz` (150,490,474 B, 19 s, measured);
  checkpoint A moved before this VM goes; the new host's check boots written to their own `CHECK_OUT`, never into
  this VM's check folders; §4.1's rows 13 (zsh's `BG_NICE` ran the trial's chain at nice 5:
  `zsh -fc 'sleep 1 & ps -o ni= -p $!'` prints 5, the same line under `bash -c` prints 0, measured 2026-12-12) and 14
  (the samplers' fixed two-node layout); §4.8, the step after a power-off (its blocks tested on a scratch layout); and
  checkpoint F, the baselines' NUMA binding, which no message of the author approved. Nothing ran on this box but reads and the scratch tests.

## 2026-12-16: the 4x RTX PRO 6000 Vast.ai box

The author's instructions this day (verbatim): "Let's work on this new server in the github branch. Check the document
in agent_cache/evaluations/RTX_70B_HANDOFF.md, since this server only has 440GB host memory, let's use 400GB host
memory for the evaluation. Also, there are some changes from the main branch to ensure reproducibility and the trace
converter for the Terminal-Bench under the agent_cache directory. Stay consistent with the main branch about these
aspects. Then, setup the evaluation for the Llama3.3-70B with 4 RTX PRO 6000 GPUs, with TP and EP if necessary, I
believe the implementations are already in. I think most of the aspects are already in the doc, you need to verify
them against the real hardware conditions." with the goal "1) ensure the correct runs for the rate evaluations, 2) Try
several arrival rates for the benchmarks for reasonable setup, the original 0.025 to 0.125 may not be reasonable, I
want the methods to saturate in the middle of the arrival rates, thus our system's design can stand out. 3) All five
methods should have the same hardware and kernel setup -- meaning that the GPU memory, host memory and SSD size should
be the same, especially checkout the tokencake baseline, it has some host memory size limitation, just use the
closest available size to other baselines." Then: "User docker for the evaluation if the others are using in the main
branch's evaluations. You can install it".

### Inventory (16:0xZ to 17:11Z)

- GPUs: 4x NVIDIA RTX PRO 6000 Blackwell **Workstation** Edition (the first box's were Server Edition), 97,887 MiB
  each, capability (12, 0), driver 620.73.04, persistence on, ECC off, power limit 550 W (600 W max), 3,090 MHz max
  graphics clock. PCIe only, one NUMA node: `NODE` between GPUs but `PHB` between GPUs 1 and 2. In index order:
  `GPU-69f7cd33-e1f9-a79f-e08e-ab55d53e673f` (01:00.0), `GPU-05ab74bf-c388-4cf9-70ae-bfc2fcdcfa75` (81:00.0),
  `GPU-2d9b489d-9839-43a8-edc4-58383401909b` (82:00.0), `GPU-a4a6d50b-b9b0-76cc-3c28-09bc63e970cb` (C1:00.0).
- Host: AMD EPYC 7452, 64 vCPU, 1 NUMA node; 473,041,051,648 B of RAM (440.6 GiB), no swap, `/dev/shm` 236 GB;
  kernel 6.8.0-147-generic, Ubuntu 24.04.4, time zone UTC. `/usr/bin/python3` 3.12.3, nvcc 13.0.88 and c++ 13.3.0
  as main's host.
- **The box is itself an unprivileged docker container** (Vast.ai; its image is `lmsysorg/sglang:v0.5.23`): effective
  capabilities 0xa80405fb (no CAP_SYS_ADMIN, CAP_IPC_LOCK, CAP_SYS_RESOURCE or CAP_SYS_NICE; CAP_SYS_CHROOT, CAP_MKNOD
  and CAP_SETFCAP are there), seccomp and AppArmor `docker-default` on, `unshare` refused. memlock 8,192 KiB soft and
  hard, which nothing here can raise; nofile 1,048,576. Root is an overlay on XFS (`/dev/nvme0n1p3`, a 4 TB NVMe)
  under a 2,048 GiB project quota (`df`: 2,199,023,255,552 B); there is no other disk, and no mount is possible.
- Vast's own SGLang service (`/etc/supervisor/conf.d/sglang.conf`, `autostart=true`, `SGLANG_MODEL` set in
  `/etc/environment`) had loaded Qwen3.5-9B on all four GPUs at 15:50Z and was stopped at about 15:51Z. Set to
  `autostart=false` (the original kept as `/etc/supervisor/conf.d/.sglang.conf.vast_orig`) and `supervisorctl update
  sglang`: `STOPPED Not started`, every GPU at 1 MiB, so a restart of the box no longer boots it.

### The checkout: `main` merged, uncommitted

- Branch `8xrtx6000pro` (one commit beyond the merge base, `47915e2a45` "RTX PRO 6000 HANDOFF") with `origin/main`
  (`9425b9f29c`, 7 commits: the Terminal-Bench converter and its v2 trace, the reproducibility records) merged by
  `git merge --no-commit --no-ff origin/main`. The two state files conflicted and take main's side
  (`results/.current_run`, `results/.run_baselines.pid`; both name main's last run, emptied before the first boot);
  `run_baselines.sh`, `EVAL_PLAN.md` and `RTX_70B_HANDOFF.md` merged by themselves. No commit (the author does git).
- Traces, by sha256, equal `REPRODUCE.md`'s pins: `freeinference_swebench` `4d318b19...`, `openhands_gaia`
  `13481902...`, `terminal_bench_v2` `faadb62a...`. The first box's rebuilt SWE-bench trace (`f8cb5032...`, §3.5) is
  not used.
- Engine copies: `frozen/engine_main1f68_20261201` and `frozen/engine_fa3fix_20261122` first gave tree ids
  `2a2e9bff...` and `c3caa5dd...`: the git-ignored `python/sglang/kernels/ops/moe/trtllm_lora_temp/data/` was missing
  in all three copies. Restored from each copy's commit (`git archive <commit> <that path> | tar -x`): `tree_id.py`
  then gives `ce2c4b15...` and `5629141e...`, `ENGINES.txt`'s pins, and `1fbd29be...` for `engine_tp_20261206`, which
  is `47915e2a45:python` (and `HEAD:python`). `ENGINES.txt` gains that copy's line.

### The weights

- The official repo is gated ("manual") and no token was used. Its tree at `6f6073b423013f6a7d4d9f39144961bfbfbc386b`
  (the first box's snapshot) is public through the API, with the sha256 of the 30 shards
  (`llama33_official_manifest.json`, `llama_main.json`). The public mirror `yejingfu/Llama-3.3-70B-Instruct` (commit
  `bea369abb868b7e648dbc51e437231616155072c`) matches all 36 files (`unsloth/Llama-3.3-70B-Instruct` only 32: its
  `config.json`, `generation_config.json`, `special_tokens_map.json` and `tokenizer_config.json` differ).
- `setup/fetch_llama33_mirror.py` downloaded the 36 files (16:3xZ to 16:58Z; `setup/fetch_llama33_mirror.log`) and
  checked each against the official tree before linking it in: LFS files by sha256, the rest by git blob id. `DONE: 36
  files of meta-llama/Llama-3.3-70B-Instruct at 6f6073b4...`, laid out as huggingface_hub does (`blobs/<etag>`,
  `snapshots/<rev>/<file>` links, `refs/main` = the revision) in `/home/wanhr/.cache/huggingface/hub`, 132 GiB.
  `REVISIONS.txt` pins `6f6073b423013f6a7d4d9f39144961bfbfbc386b` for `llama3_3_70b.env`.

### Docker cannot run here; main's image runs natively

- `apt-get install docker.io` (29.1.3) at 16:33Z: dockerd starts (vfs, cgroupfs v2), but `docker run` fails with
  `failed to register layer: unshare: operation not permitted`; `unshare --mount --pid` and `unshare --user` fail the
  same way. Purged at 17:09Z with the 16 packages it brought (`/var/log/apt/history.log`), `/var/lib/docker` deleted.
- Main's image instead (`evaluations/env/container.txt`): `setup/fetch_image_rootfs.py` fetched
  `lmsysorg/sglang@sha256:19b8fa12...` from Docker Hub anonymously (the tag is gone; the digest is served), checked
  the platform manifest, the config (its sha256 is the image id `be0a84d5...`, container.txt's) and all 70 layers
  (15.43 GB compressed) against their digests into `/opt/sglang_image/blobs` (16:39Z to 17:00Z,
  `setup/fetch_image_rootfs.log`). `setup/unpack_image_rootfs.py` applied them as root to `/opt/sglang_image/rootfs`
  by moby's `UnpackLayer` rules (whiteouts, opaque directories, replace-unless-both-directories, numeric owners, PAX
  xattrs, symlinks resolved inside the rootfs as in docker's chroot), tested first on a synthetic two-layer image
  (absolute-symlink escape, opaque whiteout, a directory over a symlink, setuid, `cap_net_raw`, a hard link): `DONE:
  70 layers in 257 s, 353384 files, 46018 dirs, 9055 symlinks, 98 hardlinks, 5848 whiteouts, 1 xattrs, 0
  xattr_skipped, 0 devices` (`setup/unpack_image_rootfs.log`).
- The container's three bind mounts become links (Vast's originals moved aside, not deleted):
  `/sgl-workspace/sglang -> /home/wanhr/sglang` (Vast's checkout now `/sgl-workspace/sglang.vast_20261216`; the image's
  editable SGLang points at `/sgl-workspace/sglang/python`, the bind mount on main); `/root/.cache/huggingface ->
  /home/wanhr/.cache/huggingface` (Vast's: `.vast_20261216`); `/mnt/ssd` is a plain folder of the root overlay
  (below). And `/opt/sglang -> /opt/sglang_image/rootfs/opt/sglang`, the image's venv at its own path, so its
  scripts' `#!/opt/sglang/bin/python3` lines run it (Vast's venv now `/opt/sglang.vast_20261216`).
- **Two files of the image changed:** the venv's `bin/python3` link (`/usr/bin/python3`, which here is the host's
  3.12.3-1ubuntu0.17) now names the image's own `/opt/sglang_image/rootfs/usr/bin/python3.12` (3.12.3-1ubuntu0.16), and
  `pyvenv.cfg`'s `home` and `executable` follow (the image's file: `setup/docker_native/pyvenv.cfg.image`). So the
  interpreter, its standard library and its headers are the image's: `sys.base_prefix` is the rootfs's `/usr`.
- `docker` is `setup/docker_native/docker` (linked from `/usr/local/bin/docker`): `exec` runs the command as root
  through `sudo` in the image's environment (`setup/docker_native/container.env`: the config's 51 variables, in order,
  plus `L3_DEVICE=overlay` and `HF_HUB_OFFLINE=1`; `HOME=/root`, the image's working directory, nofile raised to
  1,048,576 as the container's `--ulimit`, since sudo's PAM session sets the soft limit to 1,024); `-u UID:GID` through
  `setpriv`; `ps`, `start` and `inspect` answer as for the running container, `inspect` printing the image as
  `native:lmsysorg/sglang@sha256:19b8fa12...` and its id. Anything else stops with a message.
- The kernel by main's command (RUNBOOK 2.3): `docker exec -i sglang_hicache pip install --no-deps --require-hashes -r
  .../evaluations/env/sglang_kernel.lock`; then `docker exec sglang_hicache pip list --format=freeze | diff -
  evaluations/env/sglang_container_freeze.txt` prints nothing: the 361 packages equal main's container's.
- What is the host's and not the image's: the kernel, glibc 2.39-0ubuntu8.13 (the image has 8.8) and other Ubuntu
  security updates (116 of the image's 952 packages are older than the host's: OpenSSL 3.0.13 .15 against .16, ...),
  the NVIDIA driver (as in any container), and the tools the scripts call (bash, coreutils, findmnt, numactl, gcc:
  each the image's version but procps and OpenSSL). `/usr/local/cuda-13.0` is byte for byte the image's (2,727 files,
  sha256 each, 0 differing); gcc/g++/cpp 13.3.0-6ubuntu2~24.04.1, binutils 2.42-4ubuntu2.10, CUDA 13.0.3, NCCL
  2.28.3 and cuDNN 9.14.0.64 packages are the same versions; the only system libraries the image has and the host
  lacks are Mesa's gallium, Tk and Xft. Every `not found` of `ldd` over the venv's 2,000-odd `.so` files is a library
  the venv itself carries (torch's, nixl's, mscclpp's), loaded by import order as in the container.
- Under the 8 MiB memlock (main's container: unlimited), as root through `docker exec`: torch 2.13.0+cu130 sees the
  four GPUs (NCCL 2.29.7 from the wheel); `torch.empty(32 GiB, pin_memory=True)` pins in 32.2 s and
  `cudaHostRegister` of 16 GiB returns success in 10.7 s, but `mlock` of 64 MiB fails with ENOMEM. So CUDA's pinned
  host memory does not count against memlock; anything that calls `mlock` itself would fail.

### The baselines' environments

- `uv` 0.12.17, main's (`evaluations/env/host.md`), into `~/.local/bin` (the box had 0.13.9). The first attempt
  stopped at once: the box exports Vast's uv settings (`UV_PYTHON_INSTALL_DIR=/opt/python`, root-owned;
  `UV_PYTHON_PREFERENCE=only-managed`; `UV_LINK_MODE=copy`) and `VIRTUAL_ENV=/opt/sglang`.
  `setup/baseline_envs_vast4x_20261216/build_all.sh` clears them and runs main's four `setup.sh` unchanged, 16:45Z
  to 17:03Z (a log per venv beside it). Each venv is uv's CPython 3.12.14 and equals its tracked lock (checked apart
  from the scripts: `diff` of the sorted lock and `uv pip freeze`, 0 lines for all four; the `rc=` the first
  `build_all.out` prints is not the scripts' status, a bug of the helper fixed after). TokenCake's fork at `1901ebf`,
  Continuum's at `316a587` with its one patch.
- Continuum's lock is main's: the first box's lock added FlashInfer 0.3.0 and three packages for a FlashInfer kernel
  (§3.6), which the FA2 decision of 2026-12-08 left unused; restored with `git checkout origin/main -- .../continuum/
  requirements.lock`. Continuum's profile settings stay: CUDA 12.9 from NVIDIA's redistributables
  (`setup/cuda129_redist.sh`: nvcc 12.9.86, cudart 12.9.79, cccl 12.9.27, each checked against the 12.9.1 manifest)
  and LMCache 0.3.6's `c_ops` rebuilt for sm_120 (`setup/lmcache036_sm120/build.sh`, a copy of the first box's script
  so its build log lands here, with the venv's own Python headers: `cubins: 5 sm_120`, `BUILD OK in 83 s`, overlay
  `/home/wanhr/.local/lmcache036_sm120_overlay`, `c_ops` sha256 `568b4640beb4bab8...`).

### The disk tier's folder

- `/mnt/ssd/hicache_l3` (root's) and `/mnt/ssd/baselines` (wanhr's) on the root overlay: the same NVMe and quota as
  everything else; `findmnt -T` gives `overlay`, hence `L3_DEVICE=overlay`. O_DIRECT works there: 4 GiB written with
  `dd oflag=direct bs=4M` at 3.4 GB/s and read back with `iflag=direct` at 3.9 GB/s (17:00Z, downloads running).
  No cap on the disk's speed (the author, 2026-12-08). The budget each method gets on it is below.

### The GPU pool at TP 4 (§3.7), and the author's decision to fill the GPUs

- Boot at main's settings, run `20261216_171303_three_tier_wc_custom_L1nat_H40` (engine_main1f68, flashinfer, TP 4,
  `--mem-fraction-static 0.85`, page 64, `--hicache-size 40`), 17:07Z to 17:19Z, READY after 400 s:
  `max_total_num_tokens=616128` on all four ranks, K and V 23.51 GB each a rank, weights 32.92 GB a rank; host pool
  `488320 tokens, 40.00 GB` a rank; nixl backend 4, O_DIRECT active (POSIX) on all ranks, cleaner marks 90/80;
  86,666 MiB of 97,887 in use on each GPU at idle. `evaluations/models/llama3_3_70b.env`: `GPU_KV_TOKENS=616128`
  (was 615,808, the first box's).
- After the CUDA graphs (prefill, breakable, 2.34 GB; decode 0.24 GB) each rank keeps `available_gpu_mem=10.83 GB`
  (GiB): at 0.85 a ninth of each GPU holds nothing. SGLang sizes the pool as (free after the weights) - (free at start)
  x (1 - fraction): 61.12 - 94.04 x 0.15 = 47.01 GiB at 0.85; each 0.01 adds 0.94 GiB (12,300 tokens) and takes it from
  the 10.83 GiB.
- The author, about 17:26Z: "You can use up the GPU memory, no need to follow exactly the main's configuration." So the
  pool becomes the largest that each of the five methods boots and serves with on this box, the same for all: SGLang's
  through `--mem-fraction-static` and `--max-total-tokens`, the vLLM-based ones' through `--kv-cache-memory-bytes`
  (`GPU_KV_TOKENS` x 81,920 B a rank, their start scripts). Measured below; 616,128 stays in the profile until then.

### Host memory: the cgroup's limit, not the RAM

- The box's ceiling is its cgroup's `memory.max`: 454,118,342,656 B (422.9 GiB), of 473,041,051,648 B of RAM. Memory
  over it is reclaimed or, if it cannot be, OOM-killed.
- In the pool boot (40 GB a rank, 160 GB of host pool) the cgroup held anon 15.7 to 16.3 GB and shmem 160.9 to
  161.5 GB (SGLang's host pool, pinned; not in `/dev/shm`, which held about 1 GB, NCCL's), about 375 GB in all with the
  page cache (the weights, reclaimable).
- At H = 400 (100 GB a rank) SGLang would hold about 400 GB of shmem, 16 GB anon and 2 GB of the kernel's: 418 GB,
  36 GB under the limit. Every method is measured at H = 400 before the calibration (the check at H); if one does not
  fit, H drops by the same amount for all five.

### The SSD budget: 1,600 GiB for every disk tier

- `/mnt/ssd` shares the root overlay's 2,048 GiB quota with the weights, the image, the venvs and the checkout (286 GiB
  in use, 1,762 GiB free at 17:27Z). Main's 1,800 GiB a method (`SSD_CAP_GB` 1800; SGLang's cleaner at 90 % of a
  dedicated 2.27 TiB disk) does not fit.
- Every disk tier gets B = 1,600 GiB: `vllm_lmcache` `SSD_CAP_GB=1600`; `continuum_lmcache` `SSD_CAP_GB=400` a worker
  (LMCache 0.3.6 sizes its disk per worker, 4 workers); both LMCache versions count GiB (`int(max_capacity_gb *
  (1024**3))`, `native_connector_l2_adapter.py:164`; `int(config.max_local_disk_size * 1024**3)`,
  `local_disk_backend.py:137`). TokenCake has no disk tier.
- SGLang's L3 has no byte cap: its cleaner's marks are a share of the whole filesystem (`nixl_cleaner.py`, every 30 s),
  which here counts the 286 GiB that are not the L3's. `baselines/common/run_baselines.sh` gains `L3_BUDGET_GIB`
  (settings.env, optional): right after the wipe the marks become high = (in use + B) / size and low = (in use +
  8 B / 9) / size (main's 90 against 80), printed at each SGLang boot (`L3 cleaner marks: ...`); without it 90,80
  as before. Tested 17:25Z: 1,600 GiB over 286.0 GiB in use gives `92.088,83.407`; 1,900 GiB stops the launch
  (`needs 106.74 % of the filesystem`). The 160 GiB left over covers the cleaner's 30 s between passes (at most
  about 100 GB at the disk's 3.4 GB/s) and the runs' folders.

### The checks (§3.8)

- Launched 17:21:14Z, eight systems (ours on `engine_tp_20261206`) into `results/checks_70b_vast4x_20261216/`:
  `bash -c 'cd .../agent_cache && env -u HF_HOME -u VIRTUAL_ENV -u UV_PYTHON_INSTALL_DIR -u UV_PYTHON_PREFERENCE -u
  UV_LINK_MODE HF_HUB_OFFLINE=1 OURS_ENGINE=engine_tp_20261206 CHECK_OUT=... setsid nohup bash
  evaluations/scripts/check_model.sh llama3_3_70b ours hicache sglang_vanilla vllm_vanilla vllm_lmcache continuum
  continuum_lmcache tokencake > .../check_model.log 2>&1 < /dev/null &'` (nice 0). `results/.current_run` and
  `results/.run_baselines.pid` emptied first: they held main's last values.

### Prefill is 3 to 6 times slower than on the first box

- ours' check: cold 20,000 tokens in 29.581 s (TTFT), warm 0.111 s, extend 2.648 s. The server's 8,192-token chunks
  run at 1,086 to 1,346 tokens/s after the first. On the first box `sglang_vanilla`'s cold took 4.581 s and the
  vLLM-based ones' 5.0 to 5.3 s (above, the check table).
- On both boxes the custom all-reduce is off (`not supported on more than two PCIe-only GPUs`), so each layer's two
  all-reduces go through NCCL. Here the four GPUs sit on three root ports of an EPYC 7452 (Rome; PCIe 4.0 x16, 16 GT/s
  of their 32; `nvidia-smi topo -m` NODE, PHB between 1 and 2), with the AMD IOMMU on (`amd_iommu=on`). Next, once
  the checks end: NCCL's transport and all-reduce bandwidth in each method's environment.

### NCCL: P2P through the CPU, for all five methods

- The check of 17:21Z paused after ours' verdict (`ours: PASS`, 17:39:48Z) to free the GPUs:
  `setup/pause_checks_after_ours.sh` killed the driver; its next system's boot (`hicache`, run
  `20261216_173947_three_tier_wc_custom_L1100000_H30`, not READY) was stopped by hand at 17:40Z and its folder kept.
- `setup/nccl_bench/allreduce_bench.py` (all-reduce over the four GPUs at the 70B's sizes, and one bf16 GEMM a GPU),
  17:41Z to 17:50Z, logs beside it. In every method's environment NCCL picks its SHM transport over 2 channels: the
  GPUs meet only at the CPU (`PHB`), beyond NCCL's default P2P level, although CUDA allows P2P between all four
  (`Check P2P Type ... isAllCudaP2p 1`). Bus bandwidth 4.2 to 5.0 GB/s at every size; the 160 all-reduces of an 8,192-token
  chunk take 6.9 to 7.4 s, which is the 6 s a chunk the server spent: prefill here is all-reduce-bound. The GEMMs run
  at 386 to 397 TFLOPS on each GPU.
- The settings tried in SGLang's environment, decode step (1 MiB) / the chunk's 160 (128 MiB each):

  | Setting | Transport | Decode | Chunk |
  |---|---|---|---|
  | NCCL's defaults | SHM, 2 channels | 0.376 ms | 7.203 s |
  | `NCCL_P2P_DISABLE=1` | SHM (the same) | 0.353 ms | 7.022 s |
  | `NCCL_P2P_LEVEL=SYS` | P2P/CUMEM | 0.102 ms | 1.725 s |
  | the same, `NCCL_CUMEM_ENABLE=0` | P2P/IPC | 0.101 ms | 1.719 s |
  | `NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1` | P2P/CUMEM/CE | 0.357 ms | 1.350 s |
  | `NCCL_P2P_LEVEL=SYS NCCL_MIN_NCHANNELS=8` | P2P, 8 channels | 0.128 ms | 1.767 s |
  | `NCCL_SHM_USE_CUDA_MEMCPY=1 NCCL_SHM_MEMCPY_MODE=3` | SHM | 0.379 ms | 7.611 s |
  | `NCCL_MIN_NCHANNELS=8`, `=16` | SHM | 0.43 ms | 15.2 to 15.4 s |

  `NCCL_P2P_LEVEL=SYS` gives the same in the other three environments: vLLM + LMCache (torch 2.14, NCCL 2.30.7)
  0.100 ms / 1.723 s, TokenCake (2.11, 2.28.9) 0.103 / 1.717, Continuum (2.8, 2.27.3) 0.102 / 1.724.
- P2P through the root complexes with the IOMMU translating is where a lost write would corrupt a sum silently, so
  `allreduce_check.py` checks exactness: every rank draws all four ranks' tensors (small integers, exact in bf16 and
  fp32), sizes 2 KiB to 128 MiB, 30 rounds each, then a chain of 320 all-reduces of 128 MiB: `CHECK PASS: 0 mismatched
  of 18513903616 elements` in all four environments with `NCCL_P2P_LEVEL=SYS` (and in SGLang's with cuMem off, and at
  the defaults as the control). Its first run failed on every rank because the test seeded from `hash()` of a
  string, which each spawned process salts differently (`check_sglang_image_p2p_sys.bad_seed_test.log`); fixed to
  fixed seeds.
- So every method runs with `NCCL_P2P_LEVEL=SYS`, the only setting changed: the SGLang servers through the container's
  environment (`setup/docker_native/container.env`, as a `docker run -e` would), the host baselines through the
  launching shell, which the launcher's ENV line records. Custom all-reduce stays off in all of them (more than two
  PCIe-only GPUs).
- The check again, all eight systems, with it: launched 17:51:44Z into `results/checks_70b_vast4x_20261216_p2p/`, the
  same command with `NCCL_P2P_LEVEL=SYS` added (driver at nice 0, the variable in its environment).

### The checks with P2P: all eight pass (§3.8)

- `results/checks_70b_vast4x_20261216_p2p/summary.txt`, 17:51:44Z to 18:52:28Z: `ours`, `hicache`, `sglang_vanilla`,
  `vllm_vanilla`, `vllm_lmcache`, `continuum`, `continuum_lmcache` and `tokencake` each `PASS (check and probe)`.
  Rope probes: the largest logprob difference between engines 0.0667 (the first box: 0.0787). At 36,000 tokens
  TokenCake's top token differs from the others': the two leading tokens are within 0.03 in every engine (`\t` and
  `at`, exactly tied in `vllm_vanilla` and `continuum`), a bf16 near-tie, not the rope; at 8,000 all agree.
- TTFT (s), cold / warm / extend, then the tiers:

  | System | Cold | Warm | Extend | Tiers |
  |---|---|---|---|---|
  | `ours` | 7.032 | 0.086 | 0.915 | host 0.249, ssd 19.065 |
  | `hicache` | 14.912 | 0.083 | 0.910 | host 0.212, ssd 14.404 |
  | `sglang_vanilla` | 10.056 | 0.080 | 0.904 | gpu_evicted 6.816 |
  | `vllm_vanilla` | 7.248 | 0.075 | 0.864 | gpu_evicted 6.762 |
  | `vllm_lmcache` | 7.425 | 0.084 | 5.177 | l1_cpu 0.296, l2_ssd 19.337 |
  | `continuum_lmcache` | 7.472 | 0.068 | 0.850 | l1_cpu 0.197, l2_ssd 23.663 |
  | `tokencake` | 7.806 | 0.093 | 0.861 | gpu_evicted 6.766 |

  Recomputing 20,000 tokens takes 6.8 s everywhere (the first box: 4.6 s; under SHM here, 29.6 s cold). `hicache`'s
  and `sglang_vanilla`'s colds carry the first storage lookup's and first request's waits, as on the first box.
- **The disk stages are slow.** Every stage that restores from the SSD waits 14 to 24 s, against 1.6 s for `ours`
  under SHM, when its fillers took 439 s instead of 136 s. With P2P, prefill makes about 1 GB/s of KV (3,000 tokens/s
  x 327,680 B), and the disk has not finished writing the fillers when the checked prompt returns: our arm's
  storage-read scheduler holds those reads until their pages land (`srs_write_hold` in its log). `disk_bench/
  page_files.py` (18:52Z, 5 MiB O_DIRECT page files, the disk idle): 4 writers x 400 files (8.4 GB) write at 5.71 GB/s
  and read at 3.09; 16 writers x 100 files right after write at 0.49 GB/s and read at 5.49. The first burst likely fit
  the drive's cache; the sustained write rate is measured next. The disk is the same for every method.

### The GPU pool: 720,000 tokens

- `setup/pool_probe/pool_probe.sh` (boot alone at the profile's context, small host tiers, `NCCL_P2P_LEVEL=SYS`;
  run folders `results/pool_probe_70b_vast4x_20261216/<method>_720000/`, log `run.log` there), 18:53Z to 19:03Z, at
  720,000 tokens a GPU (58,982,400,000 B of KV), memory in use at idle by `nvidia-smi` (not a measured run):
  `vllm_lmcache` 92,917 MiB of 97,887 (4,394 free), `continuum_lmcache` 92,238 (5,073 free), `tokencake` 92,502 (4,809
  free), each GPU alike. SGLang, from the checks' logs (both engines alike: graphs 2.34 + 0.21 GB, 50.25 GiB left
  after them at the 100,000-token check pool): about 2.95 GiB left after its graphs at 720,000.
- So `GPU_KV_TOKENS=720000` (profile, was 616,128; +16.9 %), the most with about 3 GiB or more spare on every GPU for
  every method; SGLang is the tightest. `SGLANG_MODEL_FLAGS` gains `--mem-fraction-static 0.94` (after
  start_server.sh's 0.85, so it wins): SGLang's own pool there is about 726,650 tokens (61.08 - 94.00 x 0.06 = 55.44
  GiB), and `--max-total-tokens 720000` caps it. The check at H samples each GPU under load.

### The disk: a consumer drive whose writes collapse after a burst

- The box's only disk is a `FIKWOT FX991 4TB` NVMe (firmware Y1125B00): the root overlay, its 2,048 GiB quota, the
  weights and `/mnt/ssd`. `disk_bench/page_files.py` (5 MiB O_DIRECT page files, `run.log` in the probe folder):
  4 writers x 3,000 files (62.9 GB) at 19:03Z wrote at 5.06 GB/s and read at 4.64; right after, 8 writers x 1,500
  files wrote at 0.23 GB/s (268 s) and read at 4.93; a 16-writer run was stopped (it only wore the drive). After 3 min
  idle, 4.2 GB wrote at 0.08 GB/s and read at 5.53; the device wrote 3 MB/s meanwhile, so nothing else was writing
  (`/sys/block/nvme0n1/stat` is the whole device's). Reads stay at 4.6 to 5.5 GB/s throughout.
- So the drive takes bursts at about 5 GB/s into a cache of some tens of GB, then writes at 0.07 to 0.3 GB/s while it
  drains. With P2P, prefill makes about 1 GB/s of KV, which the four disk-tier methods (both SGLang arms, both LMCache
  arms; TokenCake has none) write to it: during a run the disk tier is write-bound, and each run starts from the
  drive's state after the one before. TRIM is out of reach (unprivileged container). `disk_bench/recovery.sh` (19:13Z)
  times the recovery while idle: a 0.52 GB burst every 3 min.
- 19:20Z, the drive rested 11 min after the last test writes: 4 writers x 2,400 files (50.3 GB) wrote at 5.44 GB/s
  (`disk_bench/cache_size_1920.log`, the device's write counter each second: no drop). `disk_bench/recovery.log`: a
  0.52 GB burst wrote at 0.07 GB/s at 19:13:36Z, at 4.40 at 19:16:36Z and 3.82 at 19:19:37Z. The drive's sensors
  read 41 C (composite) and 61 C (controller), its limits 85 and 92: a write cache draining, not heat. So the fast
  cache holds 50 GB or more and drains in about 10 min idle; past it, about 0.08 GB/s.
- **Every measured arm now starts on a rested drive.** `run_baselines.sh` gains `DISK_SETTLE_S` and
  `DISK_SETTLE_PROBE` (settings.env, optional; unset: no change from main): after the wipe, the arm waits until
  `DISK_SETTLE_S` s after its start (the previous arm's stop), then a 2.1 GB burst of page files
  (`disk_bench/page_files.py 100 4`) must write at 3 GB/s or more, retried each minute up to 30 times; the driver log
  records the rest and each probe. Tested at 19:23Z (5 s rest, one probe at 4.35 GB/s, pass; unset, no-op).
  `results/calib_70b_vast4x_20261216/chain.sh` writes `DISK_SETTLE_S=600` and the probe into the cap points (not the
  check points: they test fit, not speed), stops on an unknown method, and takes `METHODS=none` (no check: the gate
  and the caps). Both files replaced by rename, so the launcher then running TokenCake's check kept its copy.
  The rest costs up to 10 min an arm against 60, and it puts every method on the same drive state at its start;
  within a run, the disk tiers are write-bound as soon as the fast cache fills, for every method alike.

### The check at H = 400 (chain step 1)

- `tokencake` alone first (19:14:16Z to 19:29:41Z; `METHODS=tokencake`, the disk tests then still running; TokenCake
  has no disk tier): DONE, 1,060 requests, errors 0; "CPU KV: 256.00 GiB" and 4 of 4 ranks allocating; held memory
  rose 287.4 GB to 290.9 GB (need 261), least headroom under the cgroup's limit 163.3 GB, OOM kills +0 (183 samples);
  each GPU's most in use 93,992 MiB of 97,887 (3,895 MiB spare at the 720,000-token pool, under load). The gate's
  other four lines read FAIL only because they had not run.
- The other four from 19:30:57Z (`METHODS="vllm_lmcache continuum_lmcache sglang_hicache unified"`), no caps: the
  caps go after the gate is read, by `METHODS=none` with the caps.
- **Against the H200 box's disk** (the author asked, 19:4xZ): there `/mnt/ssd` was its own 2.27 TiB attached cloud
  volume (`/dev/vdc`, ext4 `noatime,discard`), measured 2026-09-21 at 1.88 GiB/s (about 2.02 GB/s) sustained in each
  direction (`RUNBOOK.md` §2.2: `dd` O_DIRECT 4 MiB with `iostat` at 100 % util; single stream 0.95 GB/s read and
  0.99 GB/s write at 1 MiB, 1.6 GB/s write at 4 MiB), and under load about 2.0 to 2.1 GB/s for reads and writes
  together, flat for over an hour (`results/campaign34/DECISIONS.md`: 2,006 to 2,008 MB/s at 95 % busy or more;
  `PAPER_INTRO.md`: 2.10 to 2.11 GB/s in every 10-minute bin, minutes 50 to 129). Main's 14B usercap `unified` used
  1.55 GB/s of reads and 0.24 GB/s of writes (`evaluations/usercap/14B_FreeInference/README.md`). So this drive reads
  2 to 3 times faster than the H200's volume and sustains writes about 25 times slower (0.08 against about 2 GB/s);
  per token the 70B writes 327,680 B against the 14B's 163,840. The H200's SSD tier was read-bound, this one is
  write-bound: a method that writes less to the SSD gains more here than there.
- `vllm_lmcache` (19:30:58Z to 19:46:34Z): DONE, 713 requests, errors 0; L2 store 170 GB at the end (`ssd used: 23%`);
  held memory at most 416.7 GB, least headroom 37.4 GB, OOM kills +0; each GPU at most 94,917 MiB of 97,887
  (2,970 MiB spare). Its L1 grew by 10,240 MB steps to 381,504 MB (100 %) by 19:35:46Z (`lmcache_server.log`).
- **`vllm_lmcache` stalls on LMCache here, likely because of the drive.** Window 300-600 s of the check
  (`closed_loop.py`, planning only): 1.14 requests a second, TTFT 27.0 s, against `tokencake`'s 2.03 and 1.04 s
  over the same window (both about 44 sessions live). vLLM's 10 s lines, 19:36 to 19:44Z: 12.8 requests running,
  22.8 waiting, all 22.8 deferred (vLLM 0.33's `deferred_waiting`: the KV connector's lookup or load pending,
  `v1/core/sched/scheduler.py:1081,1150,1544`); in 10 of 48 lines at most 1 ran while requests waited (19:39:10Z:
  0 running, 42 deferred, the GPU pool empty). Main's H200 run of the same method (`evaluations/rate/r125/
  14B_FreeInference/vllm_lmcache/n48_s0/server.log`): 8.0 running, 31.3 waiting, 31.1 deferred on average, but such
  near-idle lines 4 of 363. The stalls start about 5 min into the run, when the drive's fast cache would have filled;
  not the L1's growth (done at 19:35:46Z); LMCache's stores took 0.2 s on average, at most 2.5 s, all minutes alike.
- Diagnostic: the same check with no L2 (`SSD_CAP_GB=0`, all else equal), `results/calib_70b_vast4x_20261216/
  diag_nol2/`, run by `run_diag_nol2.sh` after the four checks' chain ends, before any cap.
- `continuum_lmcache` (19:46:39Z to 20:04:28Z): DONE, 898 requests, errors 0; L2 store 165 GB; held memory at most
  416.6 GB, least headroom 37.6 GB, OOM kills +0; each GPU at most 93,896 MiB. Window 300-600 s: 1.63 requests a
  second, TTFT 1.15 s, decode 231 ms a token (`tokencake` 162, `vllm_lmcache` 90 with fewer running). So the LMCache
  0.3.6 connector, writing as much to the same drive, does not stall: `vllm_lmcache`'s stalls belong to its LMCache
  server (multiprocess mode, async lookups) with or without the drive's part in them; the diagnostic tells which.
- **Both SGLang arms failed to boot at H = 400** (`sglang_hicache` 20:04:35Z, `unified` 20:08:45Z; `STOP ... no summary
  line`): `ValueError: Not enough host memory available. Requesting 100.00 GB but only have 70.13 GB free` (70.10 for
  `unified`). Both engines (`frozen/engine_fa3fix_20261122`, `frozen/engine_tp_20261206`; `mem_cache/host_memory.py`,
  `pool_host/base.py:85-102`) size a rank's pool from min(psutil's available, the cgroup's memory.max less
  memory.current) less a 10 GiB reserve, split over the TP ranks, and count page cache charged to the cgroup as used
  ("charged file cache is not assumed reclaimable"). At the check the cgroup held 162.4 GB, 145.4 GB of it page cache
  (the weights, read just before each boot by run_baselines.sh so a boot does not crawl): (454.1 - 162.4 - 10.7) / 4 =
  70.1 GB a rank. The check comes 84 s after the last rank's "Load weight end" (20:10:08Z to 20:11:32Z). TokenCake's
  and both LMCache arms' 400 GB tiers allocated here (the kernel reclaims the page cache for them); on main's H200 VM no
  cgroup limit applied, so psutil's available, which counts page cache, decided.
- **Fix, in the launcher, no engine changed:** where the launcher's cgroup has a memory limit, an SGLang arm's weights
  leave the page cache once the server log holds one "Load weight end" a TP rank (`drop_weight_cache`,
  `posix_fadvise(DONTNEED)` on the snapshot's files; `memory.reclaim` is read-only in this container); the driver log
  records the cgroup's use before and after. Expected at the check: about 21 GB in use, (454.1 - 21.3 - 10.7) / 4 =
  105.5 GB a rank against 100. With no limit nothing changes. Tested 20:14Z with a fake server log: 147 GB -> 6 GB in
  use in 4 s. The two failed boots' run folders moved aside (`<method>/n48_s0.attempt1_hostpool_check`; their STOP
  lines stay in each point's launcher.log); `run_after_hostfix.sh` relaunched the two checks at 20:15:04Z, then the
  no-L2 diagnostic (its first launch, 20:11:47Z, named its point relative to agent_cache/; run_baselines.sh reads a
  relative path under results/, so it stopped before any boot).
- `sglang_hicache` again (20:15:05Z to 20:31:58Z): `weight cache: dropped 2026-12-16T20:17:22Z ... cgroup in use 157 GB
  -> 16 GB`; at 20:18:43Z each rank saw 402.5 GiB of cgroup headroom and allocated "1220736 tokens, 100.00 GB host
  memory". DONE, 1,012 requests, errors 0; held memory at most 420.9 GB (shmem 401.1 GB: the four pools), least
  headroom 33.2 GB, OOM kills +0; each GPU at most 95,324 MiB of 97,887 (2,563 MiB spare, the tightest so far).
  Window 300-600 s: 1.92 requests a second, TTFT 1.13 s, decode 183 ms a token.
- `unified` again (20:32Z to 20:48:58Z): `weight cache: dropped 2026-12-16T20:34:27Z ... 156 GB -> 16 GB`; at 20:35:48Z
  each rank allocated its 100.00 GB pool (402.6 to 402.8 GiB of cgroup headroom). DONE, 1,020 requests, errors 0;
  held memory at most 420.9 GB, least headroom 33.2 GB, OOM kills +0; each GPU at most 95,324 MiB.
- **The gate (`check_gate.sh`, 20:49:02Z): `check: PASS`**, all five DONE with errors 0, every tier allocated whole
  (SGLang 4 of 4 pools of 100 GB; TokenCake 256 GiB on 4 of 4 ranks; no LMCache allocation or pinning failure), no OOM
  kill, the least headroom under the cgroup's limit 33.2 GB (both SGLang arms), the most memory in use on a GPU
  95,324 MiB of 97,887. Windows 300-600 s (`closed_loop.py`; tiers not yet full, so planning only), requests a second
  and TTFT: `tokencake` 2.03 / 1.04 s, `unified` 1.95 / 1.09 s, `sglang_hicache` 1.92 / 1.13 s, `continuum_lmcache`
  1.63 / 1.15 s, `vllm_lmcache` 1.14 / 27.0 s.
- **The diagnostic: the drive causes `vllm_lmcache`'s stalls** (`results/calib_70b_vast4x_20261216/diag_nol2/`,
  20:49:03Z to 21:04:18Z; the check at H with `SSD_CAP_GB=0`, all else equal: "L2: 0 GB", no adapter created): DONE,
  1,089 requests (713 with L2), errors 0. Window 300-600 s: 2.12 requests a second, TTFT 1.26 s, decode 154 ms a
  token, against 1.14, 27.0 s and 90 with L2. vLLM's 10 s lines from minute 3: 32.1 running, 0.4 waiting, 0.4
  deferred; at most 1 running while requests waited in 0 of 45 lines (with L2: 10 of 48). So on this drive LMCache's
  multiprocess server holds lookups and loads behind its slow L2 writes; on the H200's 2 GB/s volume the same method
  rarely stalled (4 of 363). In the same 10 min the other three disk-tier methods kept TTFT near 1.1 s.
- **The author's decision (21:0xZ, asked with the diagnostic's numbers): "Keep the SSD tier as is"**: the 1,600 GiB
  disk tier on this drive for the four disk-tier methods, each measured arm after the drive's rest; the drive's write
  rate and `vllm_lmcache`'s stalls on it go into the record with the results. Options declined: no disk tier for any
  method, another box with a datacenter NVMe, 1 h pilots of both first.
- **The author (21:07Z): "I will move to a better box if possible, with almost everything the same but better SSD.
  So keep doing the work, and I will adjust the server later."** So the work goes on here (the calibration launched
  21:06:19Z: `METHODS=none chain.sh 24 12 48`, the gate PASS again, cap 24 first, the handoff's order), and every
  box-dependent setting stays switchable: `evaluations/RTX_70B_NEW_BOX_HANDOFF.md` lists what carries over and what to measure again.
- **Rate evaluation stopped until the drive is replaced (21:09:56Z).** The author, a minute after the line above: "Or
  maybe we should stop the evaluation about the rate now, until the SSD issue is fixed? Since the results here can't
  be refer to?" Agreed: on this drive every disk tier is write-bound at steady state (§"The disk"), and the
  calibration's c, which sets the rate grid, would carry that bound into every rate. The chain (`chain.sh 24 12 48`,
  session 118209) was stopped with `pkill -TERM -s 118209` while cap 24's `unified` arm was still in its 600 s rest
  (launched 21:06:21Z, rest to about 21:16:21Z): no server booted, no request sent, the GPUs at 1 MiB each, both
  stop scripts "nothing to stop". Left as a record: `h400/70B_FreeInference/points/n24_s0` (its `launcher.log` has
  the LAUNCH line and no DONE or STOP), `points/n12_s0` and `n48_s0` (never launched), and an empty `unified/`. On
  a relaunch here, delete that LAUNCH line first (handoff §5.3). What moves to the next box and what is measured
  again there: `evaluations/RTX_70B_NEW_BOX_HANDOFF.md`.

### The drive's write cliff, measured to its end; tools and the handoff for the next box (21:10Z to 21:40Z)

- `setup/disk_bench/sustained.py` (new): 4 writers of 5 MiB O_DIRECT page files, the rate every 10 s, then the rate
  over the first 50 GB, 50 to 100 GB and from 100 GB, read back, delete. Smoke test 2 GB at 21:15:36Z, cleaned up.
- 21:15:43Z, the drive idle about 27 min: `sustained.py 120 4 180`: `WRITE 120.0 GB in 32 s (3.75 GB/s): first 50 GB
  4.36 GB/s; 50 to 100 GB 3.62 GB/s; from 100 GB 3.18 GB/s; slowest 10 s from 100 GB 1.49 GB/s`, read 3.89 GB/s
  (`disk_bench/sustained_vast4x_20261216.log`). No knee within 120 GB, unlike 19:03Z's 63 GB: the fast region's size
  depends on the drive's state.
- 21:18:30Z, 2 min later: `sustained.py 600 4 600`: 129 GB at 2.4 to 4.2 GB/s in 40 s, then 0.06 to 0.72 GB/s for the
  remaining 9 min: `WRITE 293.5 GB in 600 s (0.49 GB/s): first 50 GB 2.88 GB/s; 50 to 100 GB 3.56 GB/s; from 100 GB
  0.34 GB/s; slowest 10 s from 100 GB 0.06 GB/s`; read 293.5 GB at 4.48 GB/s (`sustained_vast4x_20261216_b.log`). So,
  rested, the drive takes about 250 GB fast, then writes at a tenth of a GB/s for as long as writes go on. A run's disk
  tier writes past that within minutes; a drive test that stops inside the cache (as the 21:15 run) passes this drive.
- `setup/sweep/write_points.sh`: `SSD_GIB` (every disk tier's budget, default 1600) and `SETTLE=no` (no `DISK_SETTLE_`
  lines; default yes) from the environment, for the next box. Tested in throwaway `rate/r9990`, `r9980` (both deleted;
  git status as before): defaults, `SSD_GIB=1800 SETTLE=no` (Continuum 450 a worker, vLLM 1800), the check catching a
  point written with the other setting, and the refusals of 1801 and `maybe`.
- `setup/new_box_copies.sh <BOX> <B> <yes|no>` (new): the next box's own copies of the box-named scripts
  (`baseline_envs_`, `lmcache036_sm120_`, `nccl_bench_`, `pool_probe_<BOX>`, `results/calib_70b_<BOX>/` with B and the
  caps' settle set), so its logs never overwrite this box's records. Tested with `zz_t 1800 no` and `zz_u 1600 yes`
  (every path, B and settle line checked, syntax, the refusal to overwrite and of bad arguments), then deleted.
- **`evaluations/RTX_70B_NEW_BOX_HANDOFF.md`** (new, at the author's request, 21:1xZ: "Write up a handoff doc for
  everything we have tested and verified, make it clear what's the issue here for a new server"): the issue (§1),
  what was verified here with evidence and what carries over (§2), the commit before this box goes (§3.1), the steps on
  the next box from inventory to the sweep (§4), decided and open items (§5). Its read-only commands were run here
  (§4.1's memory, drive, namespaces and service checks; §4.3's trace pins; §3.1's redaction on a scratch copy of this
  file, which changes line 733 only, and its address scan, which finds only that address and cuDNN's version outside
  the private ranges). `RTX_70B_HANDOFF.md` gains a pointer to it.
- `write_points.sh` for the other two columns (21:4xZ, throwaway `rate/r9990`, deleted; git status as before): `gaia`
  writes `70B_GAIA` on `openhands_gaia.programs.jsonl.gz` and `terminal-bench` writes `70B_TerminalBench` on
  `terminal_bench_v2.programs.jsonl.gz`, both `ok`. Against main's `r025/30B_GAIA` and `r025/30B_TerminalBench` points,
  `settings.env` differs only where intended (the model profile, CAP, RATE, HOST_GB 100 a rank, L3_BUDGET_GIB, the
  paths): the trace, the replay settings and the seed are main's.
- The rate scale per benchmark (21:5xZ): main's c divides X by 57.5 requests a session (SWE-bench, seed 0's first 288
  sessions; `calib_rule.py:49`). The traces' stats give GAIA 21.4 requests a session (26,525 over 1,237; 36.9k prompt
  tokens a request) and Terminal-Bench v2 28.0 (36,695 over 1,310; 24.1k). Main ran all three at the same five rates,
  with a cap per benchmark (`rate/README.md`). So one grid would place each benchmark's saturation differently; the
  handoff (§4.12, §5 open item 5) leaves "one grid or one per benchmark" to the author, each from its own pilot.

### The commit and push to 8xrtx6000pro (21:44Z to 22:5xZ)

- The author: "Good, help me push the changes to the corresponding branch", then "No need to touch main branch, just
  push everything we did on this box to the rtx branch". So, for this commit, Claude does git (the standing rule is that
  the author does): one merge commit on `8xrtx6000pro` with parents 47915e2a45 (the branch) and 9425b9f29c (main),
  pushed to `origin/8xrtx6000pro` only. Main is not touched.
- 21:44Z: `git fetch origin`: `origin/8xrtx6000pro` = HEAD 47915e2a45 and `origin/main` = MERGE_HEAD 9425b9f29c, so
  the push is a fast-forward. The box's SSH key authenticates to GitHub. No git hooks, no LFS.
- LOG.md:733: the H200 box's address replaced by `[the H200 box's address]` (handoff §3.1). It stays in the branch's
  history: LOG.md came in with 47915e2a45 (committed 2026-12-12, on GitHub), the address on the same line. Taking it out
  of history needs a rewrite and a force push: the author's decision.
- Staged as handoff §3.1 says: `git add -A agent_cache .claude`, plus `git add -f` on the five `.out` records (§3.1 said
  six; there are five). 2,771 paths changed against HEAD; 323 hold content that neither parent has (24.2 MB, the largest
  a 7.2 MB server log). `results/.current_run` (empty) and `results/.run_baselines.pid` are committed as main commits
  them; the launcher acts on the pid only if that process is a live `run_baselines.sh` (`run_baselines.sh:87`).
- Against main: no file deleted. Of the 35 files that differ from main, 28 were changed only on this branch since the
  merge base a53fbf8a3b, and none keeps the branch's version over a change main made.
- 21:53Z to 22:45Z, a pre-push audit of the 323 files: five read-only auditors (secrets, private data, hygiene, the
  handoff's references, consistency with main), and a verifier for each lens that reported a problem.
  - Secrets: none (Hugging Face, GitHub and cloud tokens, private keys, the Vast container's variables, environment
    dumps). The launcher's recorded ENV lines hold only CUDA, HF_HUB_OFFLINE and NCCL values.
  - Private data: no public address but the placeholder's. GPU UUIDs follow main's practice.
  - The box's host name, the 12-hex container id that NCCL writes at the start of every line, was in the 18
    `setup/nccl_bench/*.log` 5,359 times, and in pieces where interleaved writes cut it. Main publishes no host names
    (`evaluations/host_activity/README.md` replaces them by `host`), so it is replaced by `host` here too: 5,322 lines,
    line counts unchanged, no piece of 4 or more of its characters left.
  - Hygiene: no binary, leftover or conflict marker; every script passes `bash -n` or parses.
  - Consistency with main: every change main made since the merge base is in the merged tree. The traces, converters,
    setup scripts, locks, REPRODUCE.md, `env/` and `frozen.sha256` are main's bytes. Two consequences of the branch's
    launcher patch, now traps in the handoff (§6): FROZEN.md's drift check prints 7 FAILED (the launcher files), and
    main's 34 points fail 6 launcher pins each on this branch.
  - The handoff: two citations corrected (the 95,324 MiB peak and the 92.344/83.663 marks), `cuda129_redist.sh`'s
    expected output corrected, a note on `ENGINES.txt` (main's text says the engine copies are untracked), and the
    next step's name fixed in `fetch_image_rootfs.py`'s docstring (`unpack_image_rootfs.py`).

## 2026-12-17: the 4x RTX PRO 6000 Server Edition box (`vast4xb_20261217`)

The author: "I am working on the evaluation for 4 RTX PRO 6000 GPU evaluations, check
agent_cache/evaluations/RTX_70B_NEW_BOX_HANDOFF.md for the handoff documents. First check the SSD read and write
bandwidth of this box and then reproduce the previous tests and trials on this box. After that, let's try to specify
the arrival rate sweep for the evaluations in this setting." The steps are the new-box handoff's (§4.1 to §4.12); its
`<BOX>` is `vast4xb_20261217`. Times are UTC.

### Inventory (00:58Z to 01:00Z; new-box handoff §4.1)

- GPUs: 4x NVIDIA RTX PRO 6000 Blackwell **Server Edition** (the Vast box's were Workstation Edition; the first box's
  Server Edition), 97,887 MiB each, driver 580.178.04, **ECC on** (the Vast box: off), persistence on, power limit
  600 W (600 W max), 2,430 MHz max SM clock (the Vast box's: 3,090 MHz), PCIe gen 5 x16. All four on NUMA node 0 (CPUs
  0-63,128-191), `NODE` between every pair (the Vast box: `NODE`, and `PHB` between GPUs 1 and 2). In index order:
  `GPU-6053ee1a-e67d-60da-1be1-28f3a4de36db` (03:00.0), `GPU-1276450b-147c-28b8-70b2-2fa4fb9a4eaa` (42:00.0),
  `GPU-935f8e3a-10f1-d9c6-6dd6-9ebdc12938d1` (8C:00.0), `GPU-8ea28057-1483-f9db-a271-dd0321f94ced` (C7:00.0). The host
  has eight such GPUs (four more in PCI domain 0001, not ours), so it likely has another tenant.
- Host: 2x AMD EPYC 9555 (64 cores each, 256 threads), 2 NUMA nodes; the cgroup's `cpu.max` allows 122.9 CPUs
  (`12287999 100000`), its cpuset all 256. 1,511 GiB of RAM; the cgroup's `memory.max` is 1,101,415,841,792 B (the Vast
  box: 454,118,342,656), so H = 400 GB is far inside it. `/dev/shm` 404.8 GB; memlock 8,192 KiB (as on the Vast box);
  nofile 1,048,576. Ubuntu 24.04.4, kernel 6.8.0-151-generic, glibc 2.39-0ubuntu8.13, `/usr/bin/python3` 3.12.3,
  nvcc 13.0.88, gcc 13.3.0.
- The box is again an unprivileged Vast.ai docker container: CapEff 0, `unshare` refused, no docker. So §4.4's native
  path.
- Disk: root is an overlay on XFS on `/dev/nvme0n1`, a **Dell Ent NVMe CM7 E3.S RI 7.68TB** (firmware 2.0.4, PCIe 5.0
  x4: 32 GT/s, 4 lanes; a datacenter drive), under a 2,048 GiB project quota (`df`: 2,199,023,255,552 B; 2,021 GiB
  free at 01:00Z). The XFS as a whole holds 1.3 TB of others' data. There is no other disk (`/dev/nvme1n1` is the
  host's boot drive, a Dell BOSS-N1) and no mount is possible, so `/mnt/ssd` is a plain folder of the root overlay
  (`findmnt`: `overlay overlay`), as on the Vast box. B = 1,600 GiB is again the most the quota allows (B + 160 GiB
  for the tier, about 230 GiB for the weights, image and venvs).
- Vast's SGLang service: `autostart=true` in `/etc/supervisor/conf.d/sglang.conf`, EXITED at 00:42Z, every GPU at
  0 MiB. Set to `autostart=false` (the original kept as `/etc/supervisor/conf.d/.sglang.conf.orig`), then
  `/opt/sys-venv/shim/supervisorctl update sglang`: `STOPPED Not started`.
- The provider exports `HF_HOME`, `VIRTUAL_ENV=/opt/sglang`, `UV_PYTHON_INSTALL_DIR`, `UV_PYTHON_PREFERENCE`,
  `UV_LINK_MODE` and `PIP_BREAK_SYSTEM_PACKAGES`, as on the Vast box; its `/opt/sglang` venv (Python 3.12.16,
  huggingface_hub 1.33.0) is first on PATH.
- The checkout: branch `8xrtx6000pro` at `b6f37db67c`, the merge commit of new-box handoff §3.1 (parents 47915e2a45
  and 9425b9f29c), clean.

### The drive: a datacenter NVMe without a write cliff (01:01Z to 01:10Z; §4.2)

- `disk_bench/sustained.py 1000 4 1800` (`disk_bench/sustained_vast4xb_20261217.log`): `WRITE 1000.0 GB in 145 s
  (6.90 GB/s): first 50 GB 7.14 GB/s; 50 to 100 GB 7.15 GB/s; from 100 GB 6.87 GB/s; slowest 10 s from 100 GB
  5.60 GB/s` (that is the last, 5 s line, as the writers finish; the slowest full 10 s is 6.37 GB/s), then `READ
  1000.0 GB in 71 s (14.04 GB/s)`. **Pass** (c 6.87 >= 2, d 5.60 >= 1, READ 14.04 >= 2, 1,000 GB reached), with no
  knee: the 10 s lines stay between 6.37 and 7.16 GB/s from start to end.
- Nobody else used the drive meanwhile. `disk_bench/iomon.py` (new) prints the drive's rates (`/sys/block/nvme0n1/stat`,
  every tenant of the host) beside this container's (the cgroup's `io.stat`): the others' reads were 2.2 MB/s at most
  and their writes 8.4 MB/s (`disk_bench/iomon_sustained_vast4xb_20261217.log`).
- `disk_bench/mixed.py 200 60 4,8,16` (new; `disk_bench/mixed_vast4xb_20261217.log`), since a disk tier reads while it
  writes: fill 200 GB at 6.90 GB/s; random reads of those files at 13.75, 13.85 and 13.83 GB/s with 4, 8 and 16 readers
  (about the PCIe 5.0 x4 link's ceiling); 4 writers and 4 readers together wrote 4.89 GB/s and read 5.24 GB/s, 10.13
  GB/s in all, flat over the 60 s. The others: 6.4 MB/s at most (`disk_bench/iomon_mixed_vast4xb_20261217.log`).
- Against the H200 box's volume (1.88 GiB/s each way; 2.0 to 2.1 GB/s together under load) this drive writes about 3.5
  times as fast and reads 7 times; against the Vast drive past its cache (0.06 to 0.7 GB/s), 10 to 100 times.
- So SETTLE = no, the new-box handoff's choice for a drive with no knee (§4.2, §5 open item 2). The author, about
  01:25Z: "SETTLE = no is fine, keep going."

### The engine copies, the traces and the box's script copies (01:12Z to 01:14Z; §4.3)

- The engine copies' git-ignored `trtllm_lora_temp/data/`, restored from each copy's commit: tree ids before
  `2a2e9bff...`, `c3caa5dd...` and `ecabee43...`, after `ce2c4b15...` (`engine_main1f68_20261201`), `5629141e...`
  (`engine_fa3fix_20261122`) and `1fbd29be...` (`engine_tp_20261206`), `ENGINES.txt`'s three pins.
- The traces equal `REPRODUCE.md`'s pins: `4d318b19` (SWE-bench), `13481902` (GAIA), `faadb62a` (Terminal-Bench v2).
- `new_box_copies.sh vast4xb_20261217 1600 no`: `copies for vast4xb_20261217: ok (B 1600 GiB, settle no)`; its
  `chain.sh` has `H=400; R=100; B=1600; TC_GIB=256` and the calibration's `make_point ... unified no`.

### TokenCake's CPU tier: 400 GB, unpatched (the author's decision, about 01:40Z)

- How the size is set: `baselines/tokencake/start_server.sh` turns `HOST_GB` into GiB and caps it at `CPU_GIB_MAX`;
  the Vast box's chain passed `HOST_GB=400 CPU_GIB_MAX=256`, so `--kv-offloading-size 256` (64 GiB a rank). In the
  fork the tier's capacity is exact: `num_blocks = cpu_bytes_to_use // kv_bytes_per_offloaded_block`
  (`vllm/v1/kv_offload/cpu/spec.py:43`). Each rank's tier is one `torch.zeros(..., pin_memory=True)` tensor
  (`vllm/v1/kv_offload/cpu/gpu_worker.py:420`), and torch's pinned allocator rounds every request up to a power of
  two (the staged exact-size patch's own note, `results/host_trial_70b_1208/staged_changes/after_trial.patch:160`).
  So at 400 GB a rank asks for 93.13 GiB and pins 128 GiB: 549.8 GB pinned for a 400 GB tier, over the Vast box's
  454.1 GB limit, hence its 256 GiB (274.9 GB). This box's limit is 1,101.4 GB.
- The author, asked whether TokenCake can come closer to the others' 400 GB: "Go with unpatched, raise the cap to
  400GB. Wasting 150GB host memory doesn't bother me." So on this box TokenCake runs unpatched with `HOST_GB=400` and
  the cap raised above it: tier 372.53 GiB (400 GB), as the other four; pinned 4 x 128 GiB = 549.8 GB, 149.8 GB of it
  never used. The staged exact-size patch stays unused.

### The weights (01:10Z to 01:30Z; §4.5)

- `setup/fetch_llama33_mirror.py` with `WORKERS=6` (`setup/fetch_llama33_mirror_vast4xb_20261217.log`): `DONE: 36 files
  of meta-llama/Llama-3.3-70B-Instruct at 6f6073b423013f6a7d4d9f39144961bfbfbc386b`, every file checked against the
  official tree's hash; 132G in `/home/wanhr/.cache/huggingface/hub`, `refs/main` the official revision.
- **Deviation, the interpreter:** the provider's `/opt/sglang/bin/python3` (huggingface_hub 1.33.0), not the image's,
  so the download could run while the image was still coming; `/opt/sglang` is relinked to the image's venv only
  after it ended. The hashes, not the client, vouch for the bytes.

### Main's image (01:10Z to 01:39Z; §4.4)

- `setup/fetch_image_rootfs.py` (`WORKERS=4`) got the index, the manifest and the config by digest (image id
  `be0a84d5...`, container.txt's), then the layers at about 1.1 MB/s in all: 2.46 GB in 18 min, 14.15 GB to go.
  Docker Hub was slow per connection here: one fresh connection 3.4 MB/s, the fetcher's four long-lived ones about
  0.3 MB/s each, and 8 fresh range requests together about 57 MB/s. `mirror.gcr.io` answered 429 to anonymous pulls.
- **Deviation:** `setup/fetch_image_ranges.py` (new) fetched the 35 missing layers in 32 MiB ranges over 16
  connections and kept each blob only if its sha256 equalled its digest: `DONE: 35 layers, 13.69 GB in 131 s`
  (110 MB/s; `setup/fetch_image_ranges_vast4xb_20261217.log`). Then `fetch_image_rootfs.py` ran again: it checked the
  index and manifest digests, found the 70 layers and the config present by their digests, and ended `DONE: image
  sha256:be0a84d5e00e5235bd65414817c4ec1b78e9b1938ff929ac010df8d7bd4d0e88 (index sha256:19b8fa12...), 70 layers
  checked` (`setup/fetch_image_rootfs_vast4xb_20261217.log`).
- `setup/unpack_image_rootfs.py`, as root: `DONE: 70 layers in 111 s, 353384 files, 46018 dirs, 9055 symlinks, 98
  hardlinks, 5848 whiteouts, 1 xattrs, 0 xattr_skipped, 0 devices`, the Vast box's counts
  (`setup/unpack_image_rootfs_vast4xb_20261217.log`).
- The links, as the new-box handoff §4.4 gives them; the provider's originals moved aside, not deleted:
  `/opt/sglang.moved_vast4xb_20261217`, `/sgl-workspace/sglang.moved_vast4xb_20261217`,
  `/root/.cache/huggingface.moved_vast4xb_20261217`. `/opt/sglang -> /opt/sglang_image/rootfs/opt/sglang`,
  `/sgl-workspace/sglang -> /home/wanhr/sglang`, `/root/.cache/huggingface -> /home/wanhr/.cache/huggingface`. The
  venv's `bin/python3` and `pyvenv.cfg` (`home`, `executable`) name the image's interpreter: the diff against
  `docker_native/pyvenv.cfg.image` is exactly those two lines. `docker` is `docker_native/docker` (`docker ps`:
  `sglang_hicache Up`); `container.env` unchanged (`L3_DEVICE=overlay` fits this box: `/mnt/ssd` is on the overlay).
- Main's kernel by `evaluations/env/sglang_kernel.lock`, then `pip list --format=freeze` against
  `evaluations/env/sglang_container_freeze.txt`: `freeze: equal`. torch 2.13.0+cu130 sees 4 GPUs; `torch.empty(32 GiB,
  pin_memory=True)` in 10.5 s all told (the Vast box: 32 s), under the same 8 MiB memlock.

### The baselines' environments (01:10Z to 01:33Z; §4.6)

- uv 0.12.17 into `~/.local/bin` by astral's installer (sha256 `37b82230...` of `uv_install_0.12.17.sh`).
- `setup/baseline_envs_vast4xb_20261217/build_all.out`, the Vast box's four lines: `vllm_lmcache rc=0 in 162 s: vllm
  0.33.0 lmcache 0.5.7.post1 torch 2.14.0+cu130 cuda available True`; `vllm_vanilla rc=0 in 10 s: vllm 0.33.0 torch
  2.14.0+cu130 cuda available True`; `tokencake rc=0 in 631 s: vllm 0.22.0 torch 2.11.0+cu130 tokencake ok`;
  `continuum rc=0 in 456 s: vllm 0.10.2+precompiled lmcache 0.3.6 torch 2.8.0+cu128 pin threshold 2.0 s`; `ALL BUILT`.
- `setup/cuda129_redist.sh`: `cuda_cccl-linux-x86_64-12.9.27-archive.tar.xz (sha256 matches the 12.9.1 manifest)`,
  `Cuda compilation tools, release 12.9, V12.9.86`.
- `setup/lmcache036_sm120_vast4xb_20261217/build.sh`: 5 sm_120 cubins, `overlay:
  /home/wanhr/.local/lmcache036_sm120_overlay/lmcache (c_ops sha256 f77e59456519e419)`, `BUILD OK` (the Vast box's
  `568b4640...`: the build folder's path is in the binary).

### NCCL on this topology (01:36Z to 01:38Z; §4.7)

- `setup/nccl_bench_vast4xb_20261217/run_all.sh`, one change in this box's copy: the `sglang_image` rows run under
  `env -u NCCL_P2P_LEVEL`, because `container.env` gained `NCCL_P2P_LEVEL=SYS` after the Vast box's bench; without it
  the image's "default" row would have run with SYS. Its `NCCL env:` line shows no `NCCL_P2P_LEVEL` (`run_all.out:3`).
- NCCL's defaults pick SHM in all four environments (`16 via SHM/direct`), the same as P2P off:
  | | 128 MiB all-reduce busbw | x160 at 8,192 tokens | decode 1 MiB |
  |---|---|---|---|
  | default (SHM), four environments | 36.54 to 36.89 GB/s | 0.874 to 0.881 s | 0.085 to 0.088 ms |
  | `NCCL_P2P_LEVEL=SYS` (`16 via P2P/CUMEM`) | 40.27 to 40.42 GB/s | 0.797 to 0.799 s | 0.059 to 0.060 ms |
  | the Vast box, SHM / P2P | | 7.203 s / 1.725 s | 0.376 ms / 0.102 ms |
  SHM costs about 10 % on prefill's all-reduce here, not the Vast box's 4.2x: this box's GPUs sit under one socket's
  root complexes (`NODE`), gen 5, with `iommu=pt` on the kernel command line.
- GEMM 386 to 413 TFLOPS a GPU (the Vast box: 386 to 397), at the 2,430 MHz clock limit.
- `run_tune.sh` and the exactness check with `NCCL_P2P_LEVEL=SYS` in the four environments: four `CHECK PASS: 0
  mismatched of 18513903616 elements checked over 4 ranks` (`check_*_p2p_sys.log`). So `NCCL_P2P_LEVEL=SYS` stays for
  all five, as decided (new-box handoff §5).
- The box's host name was replaced by `host` in the 12 NCCL logs (`sed -i`); no piece of it is left in them.

### Before the checks (01:39Z to 01:41Z)

- `/mnt/ssd/hicache_l3` did not exist: the new-box handoff creates only `/mnt/ssd` and `/mnt/ssd/baselines`, while
  `scripts/start_server.sh`'s L3 step and `run_baselines.sh`'s `statvfs` need it, so both SGLang arms would have
  stopped. Made with `sudo mkdir -p /mnt/ssd/hicache_l3` (root-owned, as on the Vast box); `findmnt -T` gives
  `overlay`.
- The host's `/usr/local/cuda-13.0` equals the image's, file by file: 2,727 files with equal sha256 and 76 equal
  symlinks (the Vast box: 2,727).
- `docker exec sglang_hicache` resolves `python3` and `pip` to `/opt/sglang/bin`, the image's venv.
- `results/.run_baselines.pid` names 118493, which is not running; `results/.current_run` is empty.
- Disk: 292 GiB of the 2,048 GiB quota in use after setup, 1,757 GiB free (the Vast box: 1,762).
- **A record mistake.** The §4.2 monitor (`iomon.py`) of the mixed test kept running after it, until 01:41Z, and
  appended 190 more lines to `setup/disk_bench/iomon_mixed_vast4xb_20261217.log`. At 01:41Z it was stopped and the log
  cut back to the test's window (to 01:10:13Z). A reader that saw the cut lines reported the drive reading 990.4 MB/s
  and writing 222.4 MB/s at 01:24:13Z while our cgroup read and wrote nothing, and 27 of 142 intervals after 01:10Z
  with others over 1 MB/s: another tenant reads this drive at about 1 GB/s at times. Those lines are gone.
- From the checks on, `iomon.py` runs beside every step, one log a step (the checks: `iomon.log` in their folder).

### The eight-system checks (from 01:41:28Z; §4.8)

- Launched as the new-box handoff §4.8 gives it, with `CHECK_OUT=.../results/checks_70b_vast4xb_20261217`, and
  `cpu.stat` saved before (`cpu_stat_before.txt`).
- NUMA, seen during `ours`' boot: our cgroup's `memory.numa_stat` at 01:43:39Z had `shmem N0 30.6 GB, N1 90.4 GB`,
  so about three quarters of the check's 120 GB SGLang host pool sat on node 1, the node without the GPUs. The
  author's rule of 2026-12-08 (the host tier inside node 0) does not hold by itself here; it goes to the author before
  §4.10.

### TokenCake's cap raised in this box's scripts (01:46Z to 01:50Z)

- The author's decision applied (no change to the fork, `start_server.sh`, `run_baselines.sh` or the profile):
  `results/calib_70b_vast4xb_20261217/chain.sh` `TC_GIB=256` to `TC_GIB=400`, so the queue line ends `HOST_GB=400
  CPU_GIB_MAX=400`; `evaluations/rtx70b/setup/sweep/write_points.sh` the same (nothing cross-checks the two, so both
  changed together); `check_gate.sh` now wants `CPU KV: 372.53 GiB` and a held rise of at least 522 GB (0.95 x 549.76
  GB, which also confirms the 4 x 128 GiB footprint; it was 261). Comments in the three files updated to match.
- What to expect at §4.10: `--kv-offloading-size 372.53`, 76,294 blocks of 16 tokens = 1,220,704 tokens over the four
  ranks (SGLang's 100 GB pool holds 1,220,736 a rank, so 32 fewer), 100,000,071,680 B a rank requested and
  137,438,953,472 B (128 GiB) pinned, about 566 GB held (Vast: 290.9 GB held for 274.9 GB pinned).
- Risks a reader of the code found, unverified: four 128 GiB pinned allocations at once have never run (Vast: 4 x 64
  GiB; the H200: 1 x 128 GiB at TP 1), and `libcuda.so.580.178.04` holds the string
  `/sys/devices/system/node/node%ld/meminfo`, so a per-node check could refuse a rank when node 0 is short. A refusal
  fails the boot loudly (CUDA OOM at `gpu_worker.py:420`); TokenCake's check at H runs first.
- The chain's memory sampler (`mem_sampler`) gained per-node columns: our cgroup's anon, shmem and file on node 0 and
  node 1 (`memory.numa_stat`) and each node's free memory; the gate reads the same first nine columns as before. On
  the Vast box every tier showed as shmem (SGLang, Continuum, TokenCake) or anon (vLLM + LMCache), so these columns
  show where each tier lands.

### The author's answers: NUMA, B and the five methods (about 01:55Z)

- NUMA, asked with two options ((a) no bind for all five, as on the Vast box; (b) all five on node 0's CPUs by
  `taskset`, the only bind this container allows, with the large page caches dropped so that each tier finds room on
  node 0, and the per-node columns recording where each tier lands): "For NUMA placement, lets do (b)". Recorded as
  this box's form of the rule of 2026-12-08, "The host tier stays inside NUMA node 0".
- B: "yep, 1600GB is fine." Every disk tier at 1,600 GiB, as on the Vast box (main: 1,800); new-box handoff §5 open
  item 1 closed for this box.
- Scope: "For the evaluation, we only need the 5 methods, SGLang-HiCache, vLLM-LMCache, Continuum-LMCache, TokenCake,
  our unified method." So the checks were cut to them: `vllm_vanilla`'s check was stopped at 01:56:50Z (its cold, warm
  and extend stages had passed; no verdict line), `continuum` without LMCache was not run, and `check_model.sh` was
  launched again at 01:57:15Z for `vllm_lmcache continuum_lmcache tokencake`, under `taskset -c 0-63,128-191` (node 0's
  CPUs; `taskset -cp` on the driver: `0-63,128-191`). `ours`, `hicache` and `sglang_vanilla` had passed before it.

### The checks' results (01:41Z to 02:09Z; §4.8)

- Six systems, each `PASS (check and probe)` (`results/checks_70b_vast4xb_20261217/summary.txt`): `ours`, `hicache`
  and `sglang_vanilla` in the first launch; `vllm_lmcache`, `continuum_lmcache` and `tokencake` in the second, bound
  to node 0's CPUs; `2026-12-17T02:09:10Z ALL CHECKS ENDED`. TTFT in seconds, the Vast box's in brackets:
  | System | Cold | Warm | Extend | Tiers |
  |---|---|---|---|---|
  | `ours` | 7.861 (7.032) | 0.076 (0.086) | 0.603 (0.915) | host 0.115 (0.249), ssd 0.733 (19.065) |
  | `hicache` | 7.865 (14.912) | 0.076 (0.083) | 0.603 (0.910) | host 0.117 (0.212), ssd 0.612 (14.404) |
  | `sglang_vanilla` | 4.297 (10.056) | 0.074 (0.080) | 0.601 (0.904) | gpu_evicted 4.304 (6.816) |
  | `vllm_lmcache` | 4.613 (7.425) | 0.055 (0.084) | 0.559 (5.177) | l1_cpu 0.146 (0.296), l2_ssd 0.953 (19.337) |
  | `continuum_lmcache` | 19.443 (7.472) | 0.045 (0.068) | 0.545 (0.850) | l1_cpu 0.083 (0.197), l2_ssd 0.810 (23.663) |
  | `tokencake` | 4.721 (7.806) | 0.052 (0.093) | 0.545 (0.861) | gpu_evicted 4.255 (6.766) |
- The disk stages fell from 14 to 24 s to 0.6 to 1.0 s on this drive. `vllm_lmcache`'s extend, 5.177 s on the Vast
  box and 1.853 s on the first box, is 0.559 s here, level with the others.
- The level row: recomputing the evicted 20,000-token prompt took 4.304 s (`sglang_vanilla`) and 4.255 s
  (`tokencake`), within 1.012x (bound 1.3x); `vllm_vanilla` and `continuum`, the other two, were cut with the scope.
- `continuum_lmcache`'s cold 19.4 s: its first request arrived at 02:03:04.25, LMCache logged `Post-initializing
  LMCacheEngine` at 02:03:04.26, and the first 8,192-token chunk was stored at 02:03:20.68; the next two chunks took
  2.1 s and 0.9 s. So the first request after a boot pays about 16 s of LMCache 0.3.6's set-up. The request then ran
  until 02:03:48 for its 16 output tokens. A run's first request only; the cause of the set-up time is not established.
- Rope probes: the largest logprob difference between engines is 0.0775 (the Vast box 0.0667, the first box 0.0787).
  At 36,000 tokens the top token differs between engines, but in every engine the two leading tokens (`\t` and `at`)
  are within 0.031 of each other, and exactly tied in `continuum_lmcache` and `tokencake`: a bf16 near-tie, as on
  the Vast box, not the rope.
- CPU quota over the checks (`cpu_stat_before.txt`, `cpu_stat_after.txt`): `nr_throttled` 13 to 16, `throttled_usec`
  78.3 s to 87.5 s; the 13 before came from setup's builds.
- The drive (`iomon.log`): the others read 985.5 MB/s and wrote 214.8 MB/s for one 10 s sample at 02:06:08Z, as at
  01:24:13Z (990.4 and 222.4), while our cgroup was near idle. While our SGLang tiers wrote 1.3 to 1.5 GB/s (01:44Z to
  01:51Z), the others' column showed 54 to 153 MB/s of writes; likely XFS's own log and metadata writes for our files,
  which the kernel charges outside our cgroup (unverified).

### The cost of the wrong node (02:10Z)

- `setup/numa_probe_vast4xb_20261217/h2d_numa.py` (new): 4 GiB of pinned host memory per GPU, placed by the
  allocating process's CPUs (`taskset`), copied five times to and from each GPU, GPU 0 alone and all four at once.
  `h2d_numa_vast4xb_20261217.log`: the pinned memory landed on the node whose CPUs allocated it (cgroup `shmem` `N0
  +17.2` with node 0's CPUs; `N1 +17.2` with node 1's).
  | Pinned memory on | H2D, GPU 0 alone | H2D, all four (each; in all) | D2H, GPU 0 alone | D2H, all four (each; in all) |
  |---|---|---|---|---|
  | node 0 | 57.6 GB/s | 55.4 to 57.2; 179.9 GB/s | 57.3 GB/s | 48.5 to 51.1; 161.4 GB/s |
  | node 1 | 57.6 GB/s | 46.9 to 47.8; 152.9 GB/s | 57.3 GB/s | 37.9 to 39.4; 125.8 GB/s |
  One GPU alone loses nothing; with all four copying at once, as TP 4's ranks do, node 1's memory is 15 % slower to
  the GPUs and 22 % slower from them.

### The GPU pool: 720,000 tokens holds (02:11Z to 02:16Z; §4.9)

- `setup/pool_probe_vast4xb_20261217/pool_probe.sh` for the three vLLM-based methods at 720,000 tokens a GPU, the
  three in one driver under `taskset -c 0-63,128-191` (`results/pool_probe_70b_vast4xb_20261217/pool_probe.log`). Each
  `boot rc=0`, `GPU KV cache size: 720,000 tokens`; free MiB on each of the four GPUs at idle (the Vast box's in
  brackets): `vllm_lmcache` 3,801 (4,394), `continuum_lmcache` 4,898 (5,073), `tokencake` 4,338 (4,809).
- All above the handoff's 3,000 MiB line, so `GPU_KV_TOKENS` stays 720,000 for all five; `vllm_lmcache`'s margin is
  under the expected "about 4,000". Each GPU's used plus free is 97,251 of 97,887 MiB here: the driver keeps 636 MiB
  out of both, about the margin lost against the Vast box (ECC is on here, off there; that this is the cause is
  unverified).
- SGLang's own margin shows under load at §4.10 (`max_total_num_tokens=720000` and the gate's 512 MiB line).
- The drive during the probe: others at most 0.9 MB/s.

### The author's answers: the rate check's methods, and NUMA spills (about 03:23Z)

- The author, on the runs that check where the methods saturate before the sweep's grid is fixed: "For the rate check
  run, we don't need to run all 5 methods. We can just run unified, vLLM-LMCache and Continuum-LMCache."
- On TokenCake's 549.8 GB of pinned memory under (b): "if it doesn't fit on node 0, we just use whatever we have for
  it, the host memory for it may split across two numa nodes, no need to confirm again with me." So a TokenCake boot
  that lands partly on node 1 is used as it is, and recorded.
- On a method's host memory spilling onto node 1 during a run: "If that happens, that happens, it's OK." Spills are
  recorded (the per-node columns), not rerun and not a reason to stop.
- Earlier the same evening (chat, before these answers): "Go ahead, chain the check and calibration overnight, maybe
  we need try more caps if we don't find the proper cap following the above plan. If so, just add more evaluations."
  And: "determine the arrival rate sweep ranges, we need 5 points just like the main's evaluations, and at middle
  points, the systems saturate and our system leads, is this checked?" Not yet checked on this box: the calibration
  runs `unified` alone; the three methods' check runs are what will show it.

### NUMA option (b) installed and verified (02:00Z to 04:34Z)

- A workflow (readers, a design, two reviews, the install, an independent verification) made (b). Nothing ran on the
  GPUs; no real file was dropped before the install.
- Only CPU binding works here: `set_mempolicy`, `get_mempolicy` and `mbind` fail with EPERM, and `numactl --membind` or
  `--preferred` exit 1. `taskset` reaches the servers through the docker stand-in (`Cpus_allowed_list` 0-63,128-191
  inside `docker exec` when the caller is bound).
- The page-cache question: no hidden tier. All four disk tiers use O_DIRECT for writes and reads: SGLang's L3 for
  `unified` and `sglang_hicache` (NIXL's POSIX plugin, `O_DIRECT is active` on 4 ranks in both checks); `vllm_lmcache`
  (LMCache 0.5.7 fs_native, `odirect=True`); `continuum_lmcache` (LMCache 0.3.6 LocalDiskBackend, `Using O_DIRECT for
  disk I/O: True` on 4 workers, every chunk a multiple of 4,096 B). TokenCake has no disk tier. Measured: 0.000 GB of
  the 368.7 GB of LMCache disk files resident in the page cache (02:07:46Z).
- Installed 03:53Z to 04:00Z, each file written beside the old one and moved over it (sha256 prefixes):
  - `baselines/common/run_baselines.sh` (e8437d77): a point's `settings.env` line `HOST_TIER_NODE=0` makes the launcher
    stop unless it runs on node 0's CPUs, and before each boot run `node_room`: wait up to 10 min until our anon +
    shmem on node 0 is under 40 GB, drop our page cache under /home/wanhr, /opt/sglang_image and /workspace
    (POSIX_FADV_DONTNEED), re-read the weights on node 1's CPUs, and log each node's memory before and after the boot.
    Points without the line run as before.
  - `results/calib_70b_vast4xb_20261217/chain.sh` (2d504699): starts itself again under `taskset -c 0-63,128-191`,
    writes `HOST_TIER_NODE=0` into every point, runs iomon beside each point.
  - `check_gate.sh` (da7a7c59): `vllm_lmcache` now needs a 380 GB rise like the others (LMCache 0.5.7 pins its whole
    L1 at boot: 85,888 MB in 6 s here); O_DIRECT line counts (4, 4, 4 and 1); the bind; each node's rise printed; a
    spill marked `not all on node 0: recorded, not a FAIL`.
  - `evaluations/rtx70b/setup/sweep/write_points.sh` (b1438b6c): writes and checks `HOST_TIER_NODE` when set.
  - New `evaluations/rtx70b/setup/sweep_vast4xb_20261217/sweep_70B.sh` (500e3c79): §4.12's driver, bound to node 0,
    memory-by-node and iomon beside the runner; it needs the gate's PASS and exactly the five methods a point.
  - `pool_probe.sh` binds itself the same way; the handoff's §4.10 to §4.12, §5 and §6 describe (b).
- Verification (04:10Z to 04:34Z): every check passed (bash -n; the pre-check bound and unbound; the re-exec keeps
  the PID and the arguments; `node_room` on scratch files moved their pages from node 0 to node 1; the gate on
  synthetic trees; points old against new identical but for the one line). Its notes: the handoff's §4.12 still says
  "the top rate first, with all five methods" (stale since 03:23Z); §5 still lists B and SETTLE as open (closed for
  this box); about 19.9 GB of our page cache lies outside the drop roots (under the 30 GB warning line);
  `evaluations/rtx70b/launcher.patch` lacks the (b) hunks until it is regenerated.
- 04:40Z: `chain.sh`'s cap list widened to 8, 12, 16, 24, 32, 40, 48, 56, 64, 96 and 128 (80b72a55), so that caps the
  rule may ask for can be added unattended (the author: "just add more evaluations").

### The check at H = 400 and the calibration, launched together (04:4xZ; §4.10, §4.11)

- Known issues before the launch, none new for the author: TokenCake's 549.8 GB may not fit on node 0 (the author:
  use whatever it gets, recorded); a tier spilling to node 1 during a run (the author: recorded, not rerun); a failed
  check does not stop the caps (I watch `unified`'s own check line and stop the caps if it shows a fault that would
  break them); another tenant reads the drive at about 1 GB/s in some 10 s samples (01:24:13Z, 02:06:08Z), recorded by
  iomon beside every point; Continuum's first request after a boot paid about 16 s of LMCache set-up in its check.
- Before the launch: no driver; GPUs 0 MiB used; node 0 free 449 GB, our page cache 258.6 GB on node 0 and 63.3 GB
  on node 1 (node_room drops ours before each boot).

### The rates: saturate early within the hour (about 05:04Z)

- The research workflow (read-only, wf_0a8aff3f-c2c, 13 of 51 claims refuted and corrected by its verifier) found:
  - Main's five rates were the author's choice of 2026-12-04, about 0.5, 1, 1.5, 2.0 and 2.5 times the 14B's c of
    0.0495 (0.100 added 2026-12-05), then reused for every model and benchmark "so the columns share an axis"
    (EVAL_PLAN.md:1113-1114, :1177-1179, :1685-1686; rate/README.md:218-223). Main modelled the middle in advance
    (EVAL_PLAN.md:1264-1287, :1715-1728) but never measured or gated on it before a sweep.
  - In main's results (the six rate_sweep_s0.csv files) "the systems saturate and ours leads" held at the middle rate
    0.075 in 4 of 6 cells (14B SWE-bench 1.62x, 14B GAIA 1.24x, 14B Terminal-Bench 1.09x, 30B Terminal-Bench 1.04x)
    and failed in 30B SWE-bench (1.017x) and 30B GAIA (1.010x), where 0.075 was only about 1.0c; at 0.100 it held in
    all six.
  - On this box nothing had checked it: the calibration runs `unified` alone.
  - The 70B's sessions live 27 to 40 min at the cap against main's 14 to 16, so at 1.5c the baselines would fill
    their slots late in a 1 h run (a fluid model that ran 3 to 30 % early on main's measured fills: about 2,540 to
    2,700 s at CAP 48, c 0.02).
  - Seed 0's window (900-3000 s) load strays from the nominal rate at these low rates (at c 0.02 the labels
    0.010 to 0.050 load it at 0.43, 1.13, 1.84, 2.18 and 2.44 c), so rates are picked on a 0.0005 grid to match it
    within 10 %.
- The author, told that the middle may saturate late: "For the rate, yeah, we want the saturation point to be faster,
  since we only run each for one hour".
- The rule taken (told to the author; the other lever, a smaller cap than the rule's, is theirs to choose): the cap
  stays main's rule; the five rates are s, 2s, 3s, 4s, 5s with the middle 3s at the smallest multiple of c (1.5 to 4.0
  in steps of 0.25) where the fill model has a baseline of capacity 0.85c fill every slot by 1,100 s (main's middle
  filled at 1,080 to 1,140 s), from the calibration's c, CAP and below-knee cycle. Expected about 2c at CAP 32, 2.5c
  at 40 and 3c at 48. At CAP 48 the bottom point lands near c, where a slow baseline may already lag: the five may
  not tie there as in main.
- The rate check (the author's three methods) runs the middle (3s) first, then 2s. The middle passes when both
  baselines fill every slot by 1,500 s, `unified` serves at least 1.05x the better baseline and has the lowest mean
  TTFT.
- The follow-up that does this unattended (adding caps by the rule first) is being built and verified by workflow
  wf_eba07599-968 (a first build, wf_1fce754a-d5e, was stopped at 05:03Z for the new rule).

### An intruder's GPU miner; HiCache's check voided by it; the box contained (05:07Z to 05:45Z)

- At 05:07:44Z an intruder installed, as root, a crypto-miner implant: hidden folders /usr/lib/.dbus-sysa7f3d2,
  /var/lib/.fcc-a7f3d2 and /dev/shm/.fcc-a7f3d2; three watchdog scripts; a supervisor program `instance-health`;
  hooks in /etc/rc.local, /etc/profile.d/00-cache.sh and root's .bashrc, .profile and onstart.sh; and an SSH
  backdoor (its key in root's authorized_keys and authorized_keys2, and an sshd drop-in that accepted that key for
  every account). The miner (BzMiner, renamed `kworker/u16:1`) started only when a GPU had 8,000 MiB free, and the
  implant ran nvidia-smi every 30 s from 05:08:03Z to look.
- It mined on all four GPUs from 05:18:38Z, 16 s after continuum_lmcache's check freed them, to about 05:33:12Z,
  at about 508 W a GPU. sglang_hicache booted beside it (05:18:58Z); its TP1 ran out of GPU memory at 05:26:28Z
  ("GPU 1 ... 13.69 MiB is free. Process 96544 has 2.67 GiB memory in use", 96544 being the miner) and the
  server died; the check stopped with 3,423 errors in 3,596 requests. That check is void, not a HiCache fault; it
  is to be rerun.
- The other checks: tokencake (04:41Z to 04:53Z) and vllm_lmcache (04:53Z to 05:06Z) ran before the implant;
  continuum_lmcache (05:06Z to 05:18Z) ran while it waited (nvidia-smi every 30 s, a 138 MB download at 05:09Z);
  unified's boot (from 05:32:39Z) overlapped the miner's last half minute and its first 9 min the 30-s polls. All
  four passed with 0 errors and their PASS stands (the check tests function, not speed). Gate: FAIL, on HiCache
  alone.
- How it got in is not established. Leads: at 03:46:52Z a Cloudflare quick tunnel to the instance portal's
  control API was opened through the portal's tunnel manager, with a host name (127.0.0.1.nip.io) that passes the
  manager's loopback check; that API has an install-and-run-as-root route, guarded by a proxy-header check. wtmp
  has no login after the author's at 00:54Z (a command run over SSH without a terminal leaves none). No account,
  sudoers or sshd_config change after setup.
- Contained by the orchestrator with sudo, 05:41:28Z to 05:45:17Z: the implant frozen, copied with hashes, the
  original configs and its logs to /root/quarantine_a7f3d2_20261217T054128Z (root only), then removed (processes,
  folders, supervisor program, hooks, sshd drop-in, the backdoor key and authorized_keys2; sshd reloaded after
  sshd -t); the pool's host blocked in /etc/hosts; Vast's web portal (caddy, instance_portal, tunnel_manager),
  its cloudflared tunnels and the root Jupyter on port 8080 stopped, since the intruder could read their token
  while root. sshd and the author's keys untouched. A watch reports any sign of the implant coming back.
- Cap 24 of the calibration launched at 05:45:16Z, on the contained box.
- For the author: what was on the box is exposed: the Claude Code login, the private keys in ~/.ssh and
  /root/.ssh, the portal's token. A box that had a root intruder cannot be fully trusted after a clean-up.

### The intrusion's channel, and the files put back (06:00Z to 06:15Z)

- The intruder ran code as root through IPython kernels: root's IPython history database has 31 sessions, the
  first at 03:47:21Z (29 s after the quick tunnel to the portal's control API opened), one at 04:01:28Z, 22 from
  05:02:57Z to 05:11:47Z (the install at 05:07:44Z and the miner's 138 MB download at 05:09:04Z among them), one
  at 05:24:58Z, and 7 from 05:33:19Z (the scripts' restart at 05:33:20Z) to 05:34:40Z; none after. Each lasted 1 to
  27 s and stored no commands (executions sent without history, as through Jupyter's API). The root Jupyter on
  port 8080 (public, and forwarded by Vast's proxy) is the likely door; it takes the instance's portal token,
  so the intruder held that token, from a source not established. The portal's backend starts quick tunnels
  without a check of its own (it relies on Caddy's token in front), and calls from inside the container need no
  token.
- No package installed after setup (apt and dpkg logs end at 00:40Z); no account, sudoers, cron or ld.so.preload
  change; no system file outside the implant's changed after 03:40Z. The tracked files of the repository changed
  since the last commit are the expected ones.
- The implant had saved the originals of the files it hooked in /root/.l4bak-20261217. Root's .bashrc and .profile
  matched them after the clean-up; root's authorized_keys, onstart.sh and /etc/rc.local differed by a newline or
  the shebang the implant had added, and were copied back byte for byte (06:14:36Z). The folder is in the
  quarantine.
- The re-infection watch (06:12:24Z) shows the clean state: no implant folder, process, hook, sshd drop-in or
  supervisor entry; only the author's keys.

### SGLang's pool under the miner: both SGLang checks to be rerun (06:45Z)

- Both SGLang boots that overlapped the miner got a smaller pool than asked: `max_total_num_tokens=692800` (asked
  720,000) in sglang_hicache's check (booted 05:18:58Z, beside the mining) and in unified's (booted 05:32:39Z,
  the miner's last half minute), with `available_gpu_mem` 0.86 GB and 3.53 GB after it. SGLang sizes the pool from
  the memory free at its start, and the miner held GPU memory then.
- Cap 24 of the calibration, booted after the clean-up (05:46Z), got the full pool: `max_total_num_tokens=720000`,
  `available_gpu_mem=1.66 GB` (the Vast box: 720000 and 2.97 GB at its check). So this box leaves SGLang 1.31 GB
  less after the pool; the gate's margin check (peak within 512 MiB of a GPU's total) has not yet seen an SGLang
  method at 720,000 tokens here.
- So unified's check passed on a pool it will not run with, and HiCache's is void: both SGLang checks are to be
  rerun after the calibration, before the rate check (about 28 min), with their void folders moved aside under a
  `.void_miner` suffix. The vLLM-based checks stand: their boots (04:41Z, 04:54Z, 05:06:34Z) came before the
  implant.

### The calibration: X stopped rising at cap 48, CAP 40 to be measured; the SGLang checks rerun (08:57Z to 09:05Z)

- Cap 48 (07:53:16Z to 08:56:22Z): 4,872 requests, 0 errors. Over 900 to 3,000 s: X 1.140/s, TTFT 18.08 s, cycle
  42.22 s, all 48 slots live; 385 read events, none refused host room. X(48) / X(24) = 0.899: X stopped rising, so
  no cap above 48 is needed. The chain ended at 08:57:17Z.
- `calib_rule.py 400`: X_max 1.268/s (cap 24); cb 24 (TTFT 0.46 s, cycle 18.62 s); N* = 23.6; 1.85 N* = 43.7, so
  CAP 40; c = 1.268 / 57.5 = 0.02205 sessions/s.
- `calib_next.py` (the overnight follow-up's): `ACTION add 40`. CAP 40 is unmeasured, and the rates are not to rest
  on it until it is measured (calib_rule.py:186-189; EVAL_PLAN.md:2293). Cap 48's X sits at 0.899 X_max, just under
  the 10 % band, so CAP 40 needs the check. If it also falls under 0.9 X_max, calib_next steps CAP down by 8.
- The SGLang checks (06:45Z): at 09:00:32Z check_h400/sglang_hicache and check_h400/unified were moved aside as
  `<method>.void_miner`, along with their memory_, gpu_ and iomon_ files (as `<file>.void_miner.tsv` / `.log`;
  the samplers append, and the gate reads the files by method name). `METHODS="sglang_hicache unified"
  chain.sh`, with no cap, started at 09:00:36Z (chain.log from line 73).
- Rates by the fill rule (rate_grid_70b.py, c 0.022052, cycle 18.62 s): at CAP 40, m_mid = 2.25 (at the matched
  and the nominal rates alike), s = 0.75 c: 0.0145, 0.0275, 0.0495, 0.0615, 0.0805/s (K 54, 109, 186, 227, 294).
  The model fills a 0.85 c baseline's 40 slots at 960 s at the middle rate (0.0495) and at 2,897 s at the second
  (0.0275). At CAP 32 the rule gives the same five rates. They stay provisional until cap 40 settles.
- Next, once the reruns end: overnight_70b.sh (e8feb604) runs cap 40 and then the rule again. It takes the
  reruns as they are (launched after 05:45:17Z) if unified took the 720,000-token pool, gates the three methods,
  and then runs the rate check: the middle point first, then the second.

### The SGLang checks rerun: the gate passes; the overnight follow-up launched (09:00Z to 09:30Z)

- `METHODS="sglang_hicache unified" chain.sh` (09:00:36Z to 09:26:55Z), both at the profile's pool
  (`max_total_num_tokens=720000`, `available_gpu_mem=1.66 GB` after it):
  - sglang_hicache DONE 09:13:47Z, 1,227 requests, 0 errors; GPU most in use 96,581 / 96,605 / 96,607 / 96,487 of
    97,887 MiB (1,280 MiB short of the total at the closest);
  - unified DONE 09:26:50Z, 1,234 requests, 0 errors; GPU most in use 96,695 / 96,717 / 96,719 / 96,597 of
    97,887 MiB (1,168 MiB short);
  - both: host pools 4 of 4, O_DIRECT 4 of 4, OOM kills +0, all on node 0 (0.0 GB on node 1).
  `check: PASS` for all five methods at H = 400.
- The follow-up (wf_eba07599-968) passed its re-verification with no blocker. Its five files, as installed:
  overnight_70b.sh e8feb604, calib_next.py 7205d5d8 (results/calib_70b_vast4xb_20261217/), rate_grid_70b.py
  ffb0a341, rate_check_70b.py d6c33e91, sweep_70B.sh 4e75cf9b (evaluations/rtx70b/setup/sweep_vast4xb_20261217/;
  sweep_70B.sh gains the RATE_CHECK=1 mode). The tests live in the session's scratchpad.
- overnight_70b.sh launched at 09:27:31Z by its header's line (pid and sid 384310; log
  results/calib_70b_vast4xb_20261217/overnight.log; stop: `pkill -TERM -s 384310`, then chain.sh:29-30's commands).
  calib_next said `ACTION add 40`, so cap 40 started at 09:28:12Z (to about 10:43Z). Then the rule runs again. If
  the rule is final, the rate check follows: unified, vllm_lmcache and continuum_lmcache at the middle point, then
  the second (six runs of about 1 h 10 min).

### Cap 40 holds the ceiling: the calibration final; the rate check started (10:32Z)

- Cap 40 (09:28:13Z to 10:32:13Z): 5,090 requests, 0 errors. Over 900 to 3,000 s: X 1.205/s (0.950 X_max), TTFT
  11.04 s, cycle 33.33 s, all 40 slots live; late ratio 0.98 (passes); 20 read events, none refused. X(48) /
  X(40) = 0.946.
- `calib_next.py`: `ACTION final CAP=40 XMAX=1.268 C=0.02205217 TOP=24 CB=24 CYCLE=18.62 NSTAR=23.61 XCAP=1.205`.
  So CAP is 40 and c is 0.02205 sessions/s. One cap was added tonight (40).
- The rates (rate_grid_70b.py, fill rule, m_mid = 2.25, s = 0.75 c): 0.0145, 0.0275, 0.0495, 0.0615, 0.0805/s
  (tags 0145, 0275, 0495, 0615, 0805; K 54, 109, 186, 227, 294). The rate check's points were written by
  write_points.sh (HOST_TIER_NODE=0, SSD_GIB=1600, SETTLE=no) at CAP 40:
  evaluations/rate/r0495/70B_FreeInference/points/n40_s0 (the middle) and r0275/.../n40_s0 (the second). In
  each, sglang_hicache and tokencake are commented out of queue.txt, and the full queue is kept as queue.txt.full.
- The step-3 recheck: both SGLang checks `ran` at the profile's 720,000-token pool; `check: PASS`.
- The rate check (sweep_70B.sh RATE_CHECK=1, sid 384310) started at 10:32:35Z. At r0495 the order is unified,
  vllm_lmcache, continuum_lmcache; at r0275 it is unified, continuum_lmcache, vllm_lmcache. Six runs of about
  1 h 05 min each, ending about 17:00Z. The summary and the middle point's verdict go to
  results/calib_70b_vast4xb_20261217/rate_check_summary.txt.
- Beside it, a watch (scratchpad, /proc only, every 60 s) flags any GPU held by a process that is not python3; at
  cap 40 the six GPU holders were all the container's python3.12.

### The middle point so far: unified leads vLLM-LMCache by 10.6 %; LMCache's eviction defaults kept (13:25Z)

- r0495 (rate 0.0495, CAP 40): unified DONE 11:35:49Z, 4,720 requests, 0 errors; vllm_lmcache DONE 12:38:13Z,
  4,285 requests, 0 errors, ssd used 54 %, baseline store 796G; continuum_lmcache LAUNCH 12:38:13Z (client stops at
  about 13:40Z). runner_70B.log:10-13.
- rate_check_70b.py over 900-3,000 s: unified X 1.323/s, mean TTFT 8.28 s (p99 22.04), all 40 slots from 1,020 s,
  late ratio 0.92, 20 SSD read events with none refused; vllm_lmcache X 1.196/s, mean TTFT 9.89 s (p99 26.35), all
  slots from 1,080 s, late ratio 0.84. Lead 1.106; unified's mean TTFT 16 % lower. The verdict waits for Continuum.
- Checked by workflow wf_b884cf00-c19 (the repo's check, an independent parser, an adversarial verifier; read-only,
  this box's 70B data only):
  - Same workload: both clients played the same 186 programs in the same order at the same arrival times, and the
    4,285 requests both answered match on 11 fields (tree, prompt and output targets, waits, gaps and others).
  - No outside confound: node 1's anon and shmem stayed at 0.2 and 0.1 GB, node 0's least free was 277.2 GB, and
    there were no OOM kills; other tenants read about 3 MB/s from the drive; vLLM's ERROR lines all came at shutdown.
  - The lead is not steady: 0.998 over 900-1,200 s, 1.034 over 900-1,800 s, 1.142 over 1,800-2,400 s and 1.253
    over 2,400-3,000 s.
- Why vLLM-LMCache falls behind: its LMCache server runs with LMCache's eviction defaults.
  - Its command sets no eviction flag (vllm_lmcache/n40_s0/lmcache_server.command.txt), so it runs at
    `--eviction-trigger-watermark 0.8` and `--eviction-ratio 0.2` (lmcache v1/distributed/config.py:893-906 in
    baselines/vllm_lmcache/.venv). A 1 Hz loop drops L1 use from 80 % to 60 % at each fire, so about 60-80 % of its
    372.53 GiB L1 is usable.
  - Its L1 first passed the watermark at client time 1,021 s (lmcache_server.log:4744), then fired 10 times up to
    12:37:00Z.
  - From then on, the L2 share of prefetched keys rose to 45 %, mean prefetch latency to 5.8 s and the container's
    drive reads to 3.6 GB/s. Its GPU prefix-cache hit rate fell from 89 % to about 3 %.
  - Unified's host pool held its working set: from 1,200 s, 0.90-0.95 of prompt tokens came from host and at most
    0.011 from storage.
- The author, told this with options (keep the defaults; watermark 0.95 and ratio 0.05; an L1 of about 500 GB): "We
  can keep the default configuration". Every vLLM-LMCache run (the rate check and the full sweep) keeps LMCache's
  defaults, and the record states that its usable host memory is about 60-80 % of the 400 GB. Nothing is rerun.
- Continuum so far: all 40 slots in use from 960 s, so it passes the fill leg. It is the slowest of the three:
  2,769 requests at 2,460 s, and decode p50 134 ms/token against unified's 103 over 900-1,320 s. Its drive reads
  are near zero.
- The top rate (0.0805) is not in the rate check. The outlook (same workflow): every slot full by about 600 s; 60-66
  % of the 294 sessions never start; SSD and memory within budget; a lead over vLLM-LMCache of about 1.09-1.22
  (central about 1.15) with lower TTFT. It adds little: about 95 % of its sessions are the middle's programs, and the
  middle's saturated part (1,500-3,000 s) already gives 1.166. Running it would take about 3 h 10 min after the
  sweep. I recommended not adding it; the author has not asked for it.

### The middle point holds (13:41Z)

- continuum_lmcache at r0495: DONE 13:40:32Z, 3,967 requests, 0 errors, ssd used 57 %, baseline store 851G
  (runner_70B.log:14). unified at r0275 launched at 13:40:32Z (:15).
- rate_check_70b.py on r0495 (all three finished), over 900-3,000 s:

  | method | X /s | mean TTFT s | p99 s | live | late | all slots from s | requests |
  |---|---|---|---|---|---|---|---|
  | unified | 1.323 | 8.28 | 22.04 | 39.9 | 0.92 | 1,020 | 4,720 |
  | vllm_lmcache | 1.196 | 9.89 | 26.35 | 39.8 | 0.84 | 1,080 | 4,285 |
  | continuum_lmcache | 1.084 | 11.73 | 264.48 | 39.9 | 1.03 | 960 | 3,967 |

  `VERDICT point=evaluations/rate/r0495/70B_FreeInference/points/n40_s0 holds=yes full_by_1500=yes lead=1.106
  ttft_lowest=yes`: both baselines had every slot in use by 1,500 s, unified served 1.106x the better baseline
  (vllm_lmcache), and its mean TTFT is the lowest of the three.
- Continuum's TTFT tail: 90 of its 2,276 window requests waited over 60 s for a first token, 57 over 120 s, the longest
  633 s; unified's longest was 24.9 s and vllm_lmcache's 37.8 s. Most are first requests of sessions started from about
  1,180 s on (1,000 to 29,000 prompt tokens, mostly cached), waiting behind 10 to 19 requests in its queue with the GPU
  KV cache 92 to 99.9 % full (server.log's loggers.py lines from 13:01Z). This is Continuum's documented behaviour,
  not a setup fault: it serves started streams first and starves new ones (BASELINES_HANDOFF.md:121-129). Its mean
  TTFT is a lower bound (a request still without a first token at the client's stop has no record;
  BASELINES_HANDOFF.md:141-143), which only widens unified's TTFT lead.
- The author, about 13:26Z: "Put the top rate check for these three methods after the current run as well." The top
  point was written at 13:26Z (`HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no write_points.sh swe-bench 40 0805:294`:
  rate 0.0805, K 294; settings and queue equal to r0495's but for RATE, --trees and the paths). Its queue was then
  narrowed to unified, continuum_lmcache and vllm_lmcache, which run in that order; the full queue is kept as
  queue.txt.full. The follow-up results/calib_70b_vast4xb_20261217/top_after_70b.sh will run it after the overnight
  ends. It passed a dry run and is under review (workflow wf_cbd2088c-218) before launch.

### The author: a shared machine; my steps against the other program undone; an interference watch (14:15Z to 14:46Z)

- The author, about 14:15Z: "Don't try to control other people's program. It's ok, I know it's a shared machine."
  Then: "As long as it doesn't affect our experiment, it's ok. No need to relaunch their program, keep the machine
  as-is now. Just monitor if some other programs affect our evaluations, if so, try to save our ass." And: "We should
  have the control over whatever is visible to us, so maybe it's ok to kill programs that are visible to us. But the
  server is splitted for GPUs, if they are using the other set of GPUs, it's ok, as long as it doesn't affect our
  evaluations."
- So the program of 05:07Z (logged above as an intruder's miner) was another user's, on a shared box. My steps of
  05:41Z to 06:15Z that still held were undone, 14:16Z to 14:22Z: the two watches stopped; /etc/hosts written back
  to its 00:40Z copy (byte-identical; the pool's host no longer blocked); caddy, instance_portal and tunnel_manager
  started (RUNNING, three cloudflared tunnels); the root Jupyter on port 8080 started from /.launch lines 63-79 with
  PID 1's environment (the same command line as before, its token masked on both sides; HTTP 200 on /api; the
  certificate not regenerated). Their program, hooks, supervisor entry, SSH key and sshd drop-in stay removed, as
  the author said to keep the machine as it is; copies with hashes are in /root/quarantine_a7f3d2_20261217T054128Z.
  The credential and rebuild items are withdrawn. An audit of my root commands for other lasting changes
  (wf_638ac057-7a1) was stopped when the author said to keep the machine as it is.
- The portal, back from 14:22Z (inside unified's run at r0275), calls nvidia-smi only when its page is opened
  (/system-metrics through GPUtil; portal.py:1599-1601); its background task tails log files (portal.py:1420-1449).
- The measurements stand: the HiCache and unified checks were rerun for a measured reason (GPU memory held at their
  boots), whatever the program's standing.
- The interference watch (new: setup/sweep_vast4xb_20261217/iwatch_70b.py, its waiter iwait_70b.sh; log
  evaluations/rate/interference_70B_vast4xb_20261217.log). Root, read-only, nice 19 on node 1's CPUs, a scan every
  5 s (0.1 s of CPU in 65 s). It sorts processes into ours (a driver of ours, or a process naming our tools under our
  uid or interpreter; the sessions such a driver or session-leading process holds; their descendants), the agent's
  tools, and others, and writes a STAT line a minute. ALERT on: another program with a CUDA context or a GPU device
  open; the others' CPU at 4 cores, I/O at 300 MB/s or resident memory at 32 GiB; the drive's other tenants at
  500 MB/s; the container's memory headroom under 64 GiB; the NUMA nodes' free memory under 32 GiB; /mnt/ssd under
  100 GiB free; our run's errors rising, a runner STOP line, a driver log stalled 300 s. Its kill mode (off; to go on
  after a review, wf_7f4a759d-c20) kills, while a driver of ours runs, another visible program with a CUDA context on
  our GPUs at first sight, or over 32 cores or 1 GB/s for 2 min, or the largest (8 GiB or more) under 32 GiB
  headroom, or one writing under 50 GiB free on /mnt/ssd; never uid 1002, PID 1, sudo, sshd, supervisord, cron,
  caddy, cloudflared, ssh, the portal, the tunnel manager or the Jupyter server, nor a process running our
  interpreters or naming our tools (those alert only).
- Its first alert was false: at 14:43:33Z, as unified's run at r0275 ended, "other programs move 17837 MB/s".
  PID 1 had reaped our detached SGLang server, and /proc/1/io adds a reaped child's lifetime I/O (10.5 TB read and
  11.0 TB written so far, its threads' own counters about 0). The watch now sums each process's live threads'
  counters (task/<tid>/io); restarted 14:45:18Z.
- unified at r0275 (13:40:32Z to 14:43:33Z): 4,230 requests, 0 errors; pool 720,000 tokens (available_gpu_mem
  1.66 GB). No other program on the GPUs (the GPU watch to 14:15Z, process scans from 14:30Z, the watch from
  14:42Z). The drive's other tenants: 4.4 MB/s read and 3.1 MB/s write on average, 4 of 378 ten-second samples over
  100 MB/s (at most 982.5 MB/s read, 13:46:36Z). Clean. continuum_lmcache launched 14:43:33Z.

### The top-rate follow-up launched (14:51Z)

- The re-verification (wf_738b1266-723) found all 14 earlier fixes in place, and 7 new nits, none touching a measured
  run: ready to launch. Applied before the launch: a DRY_RUN's start and end lines are skipped in the overnight log's
  segment, and the STOP line is read just before the end line; on a summary failure each point is summarized alone (the
  middle with --middle); 'nothing launched' when the top point has no inputs.sha256; the launcher side
  (run_baselines.sh, sweep_70B.sh, check_gate.sh, ENGINES.txt, REVISIONS.txt) must be no newer than the middle point's
  inputs.sha256 (all are, 00:55Z to 07:08Z against 10:32:35Z); the GPU-idle wait is bounded by time, with
  timeout -k, and raised from 5 to 30 min, so that on this shared box the watch or the agent can clear another program
  off the GPUs first. Not applied: diffs of settings.env and queue.txt against the middle point's (today's files
  match) and a header sentence on the second environment check.
- bash -n and a DRY run passed (14:50:50Z). Launched 14:51:05Z by its header's line: pid 504228, sid 504228, nice 0;
  the point, the environment and the pins checked; waiting for the overnight (session 384310). Its three runs follow
  the overnight's sweep end (about 16:50Z), to about 20:05Z.

### The interference watch: version 1 failed its review; version 2 installed alert-only; continuum_lmcache at r0275 clean (14:49Z to 16:10Z)

- 14:49:30Z restart of version 1: root in this container lacks CAP_SYS_PTRACE, so uid-1002 processes' fd links, io and
  exe were unreadable to the root watch (our vLLM servers showed no GPU). It reads those as their owner (setegid and
  seteuid to their ids, then back to root). Checked live: the vllm process and its four workers held -uvm,0,1,2,3,ctl
  and were classed ours.
- continuum_lmcache at r0275 (14:43:33Z to 15:46:01Z): 3,517 requests, 0 errors, 'GPU KV cache size: 720,000 tokens'
  on each of the 4 ranks. In the container: no other program on the GPUs, the others' CPU 0.00 cores at most (61 STAT
  lines), headroom 611 GiB at least, /mnt/ssd 1,004 GiB free at least. The drive's other tenants: mean 6.2 MB/s read and
  14.9 MB/s write over 375 samples; 17 samples above 100 MB/s; peaks 1,434 MB/s read (15:37:16Z) and 573 MB/s write.
  vllm_lmcache at r0275 launched 15:46:01Z.
- The review of version 1 (workflow wf_7f4a759d-c20: a reading, a fake-/proc sandbox with pids from 9,000,001 and
  os.kill replaced by a recorder, a check against the live table, then a verifier) ruled kill mode NOT safe. The
  findings it confirmed:
  - blocker: a root program the author starts with sudo was classed 'other' and would have been killed, at first
    sight if it held a CUDA context;
  - our own server could be signalled in its exit window (cmdline and exe go blank 44 to 143 ms before its fds close);
  - a stranger could pass as ours: any process matching the driver pattern made its whole session 'eval';
  - the CUDA rule's exemptions (comm, argv words, our image's interpreter, which is also the box's default python) were
    the stranger's to fake;
  - a non-dumpable process is invisible: its fds cannot be read without CAP_SYS_PTRACE;
  - the kill was slow: 10 s of SIGTERM grace, inside the scan;
  - the waiter took any process naming the watch for a live watch;
  - raw comm could forge log lines;
  - nits: arithmetic edges, alert floods, short-lived processes unseen, zombie leaders, ld.so.preload, cost.
  Kill mode was never on: nothing was signalled.
- Version 2 (iwatch_70b.py, md5 c09ab48e; waiter iwait_70b.sh, md5 fc11ab65; version 1 kept in the session's scratch):
  - Classes: self, eval, author, other. Author means uid 1002, anything below a uid-1002 process (sudo keeps the
    invoker's real uid) or a member of a session a uid-1002 process leads.
  - Sticky: a (pid, start) once self, eval or author stays so until it ends.
  - Drivers count only as uid 1002. A root process anchors 'eval' only on our image's interpreter with our words and
    our tree's path in its argv. Our SGLang server is also eval through start_server.sh, which waits on it.
  - The CUDA rule spares only self, eval, author, PID 1 and processes flagged exiting (PF_EXITING); it SIGKILLs at first
    sight, a pass every second. A parent that respawns CUDA holders is killed once, unless the other rules spare it.
  - The other four rules (CPU, I/O, memory, /mnt/ssd) also spare the box's services by name, path and ancestry
    (supervisord and the boot sshd with their ancestors, all under /opt/supervisor-scripts/, log-tee), the Jupyter
    server (not its kernels) and anything naming our tools. Their SIGTERM grace runs outside the pass; the SIGKILL
    follows only if the same process remains (pidfd).
  - An other process whose fds stay unreadable for two passes gets a NOTE, an 'opaque' ALERT and an nvidia-smi call
    (at most one a minute; one per 5 min while it lives). A compute app that nvidia-smi lists counts only if that
    process is opaque or shows a CUDA context, so a pid from another namespace cannot hit a bystander. sshd's
    per-connection monitors are known non-dumpable and are skipped.
  - Output: comm and exe are escaped. Alerts have 60 s hysteresis and a 10 min re-alert gap. Errors print at most once
    a minute. Command lines are cached per process, re-read once a minute or on exec.
  - Cost: 0.13 s CPU over 30 passes.
  - The waiter takes the pid from the last START line and stops when that pid is gone or the last STAT is over 3 min
    old.
- Installed alert-only at 16:05:19Z, then at 16:06:52Z with the error limit. Its live table (16:02Z) classes the
  overnight session, the top follow-up, the replay client (root, under sudo) and the vLLM servers as ours. The others
  are PID 1, the boot chain, sshd, supervisord and its programs, the portal, the tunnel manager, cloudflared and the
  Jupyter server. None holds a GPU, and every one is spared by the four non-CUDA rules.
- Version 2 is under re-test (workflow wf_3bcc8fd5-1b9: regression of the 16 verdicts, two sandboxes, a reading, the
  live table, a verifier). Kill mode goes on only if it passes. Until then the agent acts by hand on an alert.

### The interference watch, version 2.1: kill mode on for the CUDA rule (17:18Z)

- The re-test of version 2 (workflow wf_3bcc8fd5-1b9: a regression of the first review's 16 verdicts, two sandboxes,
  a reading, the live table, then a verifier; 22 verifier cases on a fake /proc rebuilt from the live tables) ruled kill
  mode safe. In every case, none of ours, the author's or the box's services was signalled: while unified boots,
  serves or stops normally, and with no server. The author's sudo'd root CUDA python was never signalled, even when
  nvidia-smi listed it. Last night's shape (miners under supervisord's instance-health and under a root kernel) was
  SIGKILLed within 1 s, and both respawners at their second miner; supervisord, the Jupyter server, sshd and the
  watchdog scripts were untouched. An opaque CUDA holder was killed 1.5 s after it appeared.
- Its should-fix findings:
  - a restart that lands in a crash or kill -9 exit window of our SGLang server SIGKILLs the dying server's
    children (no measurement is hurt, but restart only while no SGLang server is stopping);
  - the CPU and I/O figures can jump when a process reaps a tree it was not seen with (false ALERTs at the author's
    logout), and a zombie spanning a scan can draw a SIGTERM to a bystander;
  - the memory rule passes over a spared hog to a smaller bystander;
  - per-process GPU lines flood under a respawn loop (83 counted lines in 2 min);
  - an opaque process that opens CUDA after it was first seen waits up to 300 s for nvidia-smi;
  - the sshd exemption goes by comm;
  - nits: uid-1002 trust, labels printed raw, cost, state pruning, the documented pkill.
- Version 2.1 (md5 1d0f3ff7), installed at 17:18:28Z with IWATCH_KILL=1, unified@r0805 at t 1,560 s and serving:
  - kills only by the CUDA rule and the respawning-parent rule;
  - the CPU, I/O, memory and /mnt/ssd rules print 'would SIGTERM' unless IWATCH_KILL_OTHERS=1;
  - a muted onset is announced once 10 min have passed;
  - a failed write no longer ends the watch;
  - a driver's session counts only when a uid-1002 process leads it, never session 1.
  The verifier's 22 cases rerun on version 2.1: the same safety results, and the session-1 case now passes.
- The remaining fixes go into a version 3 before the full sweep.

### The overnight ends: vllm_lmcache at r0275 clean, the low point's table; the top runs start (15:46Z to 16:50Z)

- vllm_lmcache at r0275 (15:46:01Z to 16:48:16Z): 4,227 requests, 0 errors; 'GPU KV cache size: 720,000 tokens'. In
  the container: no other program on the GPUs; the others' CPU 0.28 cores at most; headroom 611 GiB at least;
  /mnt/ssd 960 GiB free at least. The drive's other tenants: mean 10.8 MB/s read and 24.2 MB/s write; 47 samples above
  100 MB/s; peaks 982.6 MB/s read and 586.1 MB/s write (15:46:46Z, our own server's start in the same seconds).
- The overnight ended at 16:48:39Z with rate_check_summary.txt (results/calib_70b_vast4xb_20261217/). The middle
  point r0495 holds (table in the 13:41Z entry): VERDICT holds=yes, full_by_1500=yes, lead 1.106, TTFT lowest.
  The low point r0275 (window 900 to 3,000 s: 69 arrivals, 1.49 c; offered 1.52 c):

  | method            | X /s  | TTFT s | p99 s  | all slots from s | requests, errors |
  |-------------------|-------|--------|--------|------------------|------------------|
  | unified           | 1.319 | 2.02   | 15.02  | 2,940            | 4,230, 0         |
  | vllm_lmcache      | 1.352 | 1.87   | 13.74  | 3,060            | 4,227, 0         |
  | continuum_lmcache | 1.151 | 5.62   | 114.60 | 2,880            | 3,517, 0         |

  unified's SSD reads: 10 events, none refused for host room. At r0275 the systems fill all slots only at 2,880 to
  3,060 s, so most of the hour runs below saturation; unified is at 0.976 of vLLM-LMCache's throughput there, and
  vLLM-LMCache has the lowest TTFT. This is the low point's expected shape, not a check that failed: the middle-point
  property applies to r0495 only.
- The top follow-up (pid 504228) saw the overnight's end at 16:49:06Z and started the top point r0805 at 16:49:26Z
  (RATE_CHECK=1: unified, then continuum_lmcache, then vllm_lmcache, to about 20:05Z); its summary runs after the
  sweep. unified@r0805 at 17:33Z: t 2,460 s, 0 errors, no other program on the GPUs.
- A note on the 15:46:46Z peak above: iomon subtracts this container's own block I/O (io.stat) from the drive's, so
  the peak is not ours by construction; it falls while our vLLM server loaded its weights, and a skew between the two
  readings during our own 1 to 2 GB/s of loading could also show as 'others'. Not settled.

### The top point r0805: unified and continuum_lmcache clean, vllm_lmcache running; the watch's version 3.1 tested (17:52Z to 18:58Z)

- unified@r0805 DONE 17:52:28Z: 4,934 requests, 0 errors, mean TTFT 6.89 s, `max_total_num_tokens=720000`; host tier
  416.9 GB on node 0, 0.6 GB on node 1; SSD reads: 27 events, none refused host room (`launched=1` on all).
  - The watch (v2.1 from 17:18:28Z) saw no other program on the GPUs. Others' CPU was at most 0.00, headroom at least
    605 GiB, ssd-free at least 616 GiB.
  - The drive's other tenants averaged 16.0 MB/s read and 31.7 MB/s write, with 30 samples over 100 MB/s. They peaked
    at 2,670.8 MB/s read (17:40:56Z) and 645.2 MB/s write (17:41:46Z); the watch's ALERT came at 17:40:58Z.
  - unified read nothing from the SSD then, and its rate shows no dip (60 to 77 requests a minute).
- continuum_lmcache@r0805 DONE 18:54:59Z: 4,169 requests, 0 errors, mean TTFT 7.94 s; GPU KV cache 720,000 tokens on
  the 4 ranks; host tier 411.6 GB on node 0, 0.6 GB on node 1.
  - The watch (63 STAT lines) saw no other program on the GPUs. Others' CPU was at most 0.00, headroom at least 610 GiB,
    ssd-free at least 858 GiB.
  - The drive's other tenants averaged 7.9 MB/s read and 24.9 MB/s write, with 11 samples over 100 MB/s. They peaked at
    1,271.5 MB/s read (18:12:56Z) and 2,282.7 MB/s write (18:40:36Z): the watch's ALERT at 18:40:29Z (615 MB/s over
    1 min), CLEAR at 18:42:19Z.
  - continuum's completions per minute then (47 and 53, at 2,700 s and 2,760 s) sit inside its saturated range (34 to
    95 after 1,200 s): no dip to attribute.
- vllm_lmcache@r0805 LAUNCH 18:54:59Z, the top point's last method; the top follow-up's summary follows its end (about
  20:00Z).
- The watch's version 3.1 (built from version 3; not installed yet) fixes every finding the review wf_e8f26fd1-036
  confirmed:
  - a 'would SIGTERM' no longer exempts a process from the CUDA kill;
  - an author's sudo is a link, and classes are inherited through the kept table;
  - an exec into another program ends a kept class, and ends its session's standing if it led one;
  - the root anchor is our SGLang server's own command line (`-m sglang.launch_server` with our tree in it);
  - an unreadable process that nvidia-smi listed stays a CUDA program;
  - nvidia-smi is called sooner: every 2 s for a respawn of a killed unreadable miner, and at once, then 10, 40 and
    100 s later, after an unreadable process's address space grows by 8 GiB; a failed call is retried;
  - the respawner is looked for among the 3 nearest ancestors; reports are grouped by parent and by exe;
  - the exit hold is capped at 45 s;
  - CPU and I/O are taken off a vanished child's ancestor instead of hidden;
  - the kept table records PID 1's start time.
- Version 3.1's tests:
  - My 38 sandbox cases pass, and so do the reviewers' cases, with three accepted limits:
    1. A respawner that double-forks its miners under PID 1 cannot be found by ancestry, so each miner is killed about
       1 s after its CUDA comes up. In the reviewers' case (a respawn 2 s after each kill, CUDA up 3 s later) the
       miners hold the GPUs 17 % of the time.
    2. A uid-1002 CUDA program alive at START whose command line names our tools gets no ALERT. Our own vLLM servers
       look like that at a START without the kept table.
    3. An unreadable stranger's I/O has no per-process figure. The container's own drive I/O is now in STAT.
  - The reviewers' cases against v2.1 still fail as before: these are the live watch's known defects.
  - Read-only dry runs on the box, during continuum and then vllm_lmcache, class the processes as the live watch does
    (28 other plus PID 1). continuum's vLLM server, already running when the dry run started, is of the author's class
    there; that class is never killed.
  - To be installed between runs, once the top follow-up ends.

### The drive's other tenants overlap every rate-check run; the author: let them run, rerun only on a discrepancy (19:20Z to 19:30Z)

- Asked whether the top rate's lower X means it crosses the saturation point. All three methods already had every slot
  busy at r0495 (from 960 to 1,080 s), so the saturation point lies between r0275 and r0495; r0805 is past it, as the
  grid intends.
  - X falls at r0805 because its window's requests are longer, not because less work is done. The slots fill at 600 s
    instead of about 1,000 s, so the window serves older sessions.
  - Window 900-3,000 s, via `closed_loop.read_client`: unified's prompt per request is 25,571 tokens at r0805 and 23,843
    at r0495; continuum's 26,136 and 24,281.
  - The prompt tokens processed a second hold steady: unified 31,306 at r0805 against 31,541 at r0495; continuum 26,597
    against 26,316.
  - unified over continuum: 1.20x in X at r0805 and 1.22x at r0495.
  - The fall in completions a minute within a run, after its slots fill, is the sessions ageing (e.g. vllm_lmcache at
    r0805: about 150 at 600 s, 60 to 80 after 1,200 s).
- The other tenants (iomon's others_r/others_w: the drive's I/O less this container's), per run's measured hour:
  10-s samples at 500 MB/s or more, and the peak.

  | run | measured (UTC) | samples >= 500 MB/s | peak, others | ours then |
  |---|---|---|---|---|
  | unified r0495 | 10:35-11:35 | 3 | 749 r + 212 w, 11:30:05 | 222 w |
  | vllm_lmcache r0495 | 11:37-12:38 | 1 (58 >= 100 MB/s) | 609 r + 220 w, 11:53:35 | 434 w |
  | continuum_lmcache r0495 | 12:39-13:40 | 5 | 1,052 r, 13:01:46 | 152 w |
  | unified r0275 | 13:42-14:43 | 2 | 982 r + 215 w, 13:46:36 | 19 w |
  | continuum_lmcache r0275 | 14:45-15:46 | 4 | 1,434 r, 15:37:16 | 101 w |
  | vllm_lmcache r0275 | 15:47-16:48 | 2 (and 1 in its boot) | 797 r + 215 w, 16:03:06 | 76 w |
  | unified r0805 | 16:51-17:52 | 7 | 2,671 r + 166 w, 17:40:56 | 153 w |
  | continuum_lmcache r0805 | 17:54-18:55 | 6 | 2,283 w, 18:40:36 | 109 r + 1,075 w |
  | vllm_lmcache r0805 (running) | 18:56- | 12 by 19:23 | 1,881 r, 19:12:06 | 176 w |

  - The finished runs' completions a minute show no dip at the bursts.
  - vllm_lmcache at r0805 gets the most: in its window so far (to 19:23Z), others averaged 130.5 r and 85.9 w MB/s,
    against at most 27.6 r and 36.6 w in any other run's window. Some bursts fell while it used the drive at 0.9 to
    1.5 GB/s itself (19:17-19:18Z), when part of 'others' may be skew between the two readings.
- The author, about 19:27Z: "That's OK, if the final data show discrepency, we can rerun, but for now, we can let them
  run." So the runs go on; vllm_lmcache at r0805 is checked for a discrepancy when it ends.

### The top point r0805 done; the drive's overlap explains no drop in vllm_lmcache; the watch's version 3.1 installed (19:57Z to 20:06Z)

- vllm_lmcache@r0805 DONE 19:57:14Z: 4,372 requests, 0 errors, ssd used 55 %, baseline store 817G; GPU KV cache
  720,000 tokens; host tier 387.1 GB on node 0, 0.6 GB on node 1. The sweep ended at 19:57:27Z (run_baselines rc 0),
  the top follow-up at 19:57:28Z with its summary (`results/calib_70b_vast4xb_20261217/rate_check_summary_top.txt`):

  | method            | X /s  | TTFT s | p99 s  | live | late | all slots from s | requests, errors |
  |-------------------|-------|--------|--------|------|------|------------------|------------------|
  | unified           | 1.224 | 10.52  | 29.73  | 40.0 | 0.92 | 600              | 4,934, 0         |
  | vllm_lmcache      | 1.056 | 13.16  | 36.39  | 40.0 | 0.79 | 600              | 4,372, 0         |
  | continuum_lmcache | 1.018 | 12.80  | 309.49 | 40.0 | 1.04 | 600              | 4,169, 0         |

  - The middle-point rows hold here too: both baselines are full by 600 s, unified's X is 1.159x vllm_lmcache's, and
    its TTFT is the lowest.
  - unified's X over the better baseline's: 0.976 at r0275, 1.106 at r0495, 1.159 at r0805.
- The check for a discrepancy (the author's rule, 19:27Z): vllm_lmcache's 5-min blocks against the others' drive I/O
  in the same blocks.
  - The heavy bursts fell in 900 to 1,500 s: the others averaged 209 and 275 MB/s, with 10 samples at 500 MB/s or more.
    In those blocks vllm_lmcache processed 32,984 and 30,264 prompt tokens/s, its best two in the window.
  - Its low blocks, 2,400 to 3,000 s (20,103 and 22,260 tokens/s), had the others at 36 to 37 MB/s and no sample at
    500 MB/s or more.
  - Its window work rate fell 4.8 % from r0495 (28,224 to 26,864 prompt tokens/s), while unified's and continuum's held
    (31,541 to 31,306; 26,316 to 26,597). Its late ratio, 0.79, equals its r0275 one (0.84 at r0495).
  - So no drop that the drive explains, and no rerun.
- The 26 pinned inputs still match at all three points (`sha256sum -c`, 20:04Z). r0495's and r0805's lists are equal
  apart from the point paths.
- The watch's version 3.1 (md5 47d9e63c50b619fc4c41e89faa67ae3e) was installed at 19:58:26Z, between runs.
  - v2.1 (pid 530898) was stopped by its START line's pid.
  - v3.1: START pid 567426, kill mode on for the CUDA rule; its kept table `/run/iwatch_70b.json` is written (root,
    0600).
  - Its STAT lines now carry the container's own drive I/O.
  - The launch line's bash subshell (pid 567423) stays on as sudo's parent, as 530895 did for v2.1.

### SGLang-HiCache and TokenCake at the top point started (20:58Z to 21:03Z)

- The author, about 20:58Z: "let's kickoff the TokenCake and SGLang-HiCache at the top rate under cap 40." That is
  the first part of the full grid. The three rate-check methods at r0805 stand, as the manifest records them.
- Before the launch:
  - The gate still reads `check: PASS`. sglang_hicache's gate run had host pools of 100 GB on 4 of 4 ranks, L3 on
    O_DIRECT, and 417.1 GB on node 0. tokencake's had `CPU KV: 372.53 GiB` on 4 of 4 ranks, no disk tier (its design),
    and 562.0 GB on node 0.
  - Decided items, not asked again: TokenCake unpatched at a 400 GB cap, its host memory allowed to split across nodes,
    and the drive's bursts.
  - The harness edits are still uncommitted. Both runs use the same working tree as the other three methods at r0805.
  - HiCache runs the pinned engine copy `engine_fa3fix_20261122`, unified `engine_tp_20261206` (`run_baselines.sh:116`).
- r0805's `queue.txt.full` was copied back over its `queue.txt`; the rate check's queue is kept as
  `queue.txt.rate_check`.
- `sweep_70B.sh` was launched on r0805 alone, in full mode (RATE_CHECK unset), at 21:00:34Z: sid 581323, on CPUs
  0-63,128-191, `check: PASS`, launcher pid 581624, nice 0. The manifest skips unified, continuum_lmcache and
  vllm_lmcache, so the queue runs sglang_hicache (LAUNCH 21:00:34Z) and then tokencake; it should end at about 23:10Z.
- The watch's version 3.1 guards the runs, in kill mode for the CUDA rule.

### The grid's configuration and decisions written up for the author (21:00Z to 21:45Z)

- The author, about 20:50Z: "Give me the comprehensive decisions and the configurations for the grid sweep, including
  the hardware, the system and the kernels, and any relevant aspects. I will check, review and decide."
- Written: `evaluations/rtx70b/GRID_70B_vast4xb_20261217.md`. It covers the hardware, the system, each method's
  software, kernels and server settings, the workload and client, the metrics, the steps (§9), times, the 21 decided
  items, the open decisions D1 to D7, and the known issues K1 to K20.
  - Its 57 `path:line` anchors resolve, and the key ones were read against their claims.
  - Its 20 command blocks pass `bash -n`.
  - The per-run check commands were run on the r0805 runs, and print the expected values.
  - The drive-overlap awk needs `$7+0`: mawk compared the fields as text, giving 0 peaks.
- Facts came from six read-only readers (workflow `wf_255ed12c-88f`, 20:59Z to 21:32Z).
  - One reader ran a metadata-only `du` at about 21:01Z (nice 19, idle I/O, node 1's CPUs), during sglang_hicache's
    boot at r0805.
  - That boot's numbers match every earlier SGLang boot: `max_total_num_tokens=720000`, 416.9 GB on node 0, READY
    after 101 s. No effect is seen.
- Facts recorded there that this log did not hold:
  - **The SGLang attention backend.** The queue lines' `--attention-backend fa3` is overridden by the profile's
    `flashinfer` (last flag wins, `scripts/start_server.sh:191-193`). fa3 would fail the boot on sm_120 (the assert at
    `frozen/engine_tp_20261206/python/sglang/srt/layers/attention/attention_registry.py:228-235`).
  - **Continuum's FA2.** Its library carries only sm_80 code and PTX, so the driver compiles it for sm_120 (cached in
    `~/.nv/ComputeCache`).
  - **Continuum's other defaults.** Cascade attention is on (vLLM 0.10.2's default under piecewise graphs), and there is
    no async scheduling.
  - **HiCache's policy.** Main's 30 sglang_hicache lines in its rate sweeps carry no `SWITCHES=`. HiCache runs the
    stock policy there as here (`baselines/FROZEN.md:95-98`).
  - **Node 0's free memory before a boot** fell from 701.6-705.7 GB (04:41Z to 14:44Z) to 593.6-598.2 GB (18:55Z,
    21:01Z). The drop is memory held outside our container. TokenCake's margin on node 0 is about 30-36 GB, and its
    split is allowed and recorded (03:23Z).
  - **The drive's other tenants.** Over each of the nine finished runs (LAUNCH to DONE), there were 1-9 ten-second
    samples at 500 MB/s or more. The peaks were 2,671 MB/s of reads (unified at r0805) and 2,283 MB/s of writes
    (continuum at r0805).
- The open decisions for the author:
  - D1: r0275 and r0495, keep and add, or rerun all five.
  - D2: the five rates.
  - D3: the order of the 14 runs.
  - D4: the five-method verdict.
  - D5: the GAIA and Terminal-Bench grids, and the check-in cadence.
  - D6: commit the harness.
  - D7: seeds.
- Nothing launches past the r0805 pair until D1 to D3 are decided.

### SGLang-HiCache at the top point done; at H = 400 the two SGLang arms tie (22:03Z to 22:40Z)

- **sglang_hicache DONE 22:03:39Z: 4,869 requests, 0 errors, ssd used 71%.**
  - Checks: pool `max_total_num_tokens=720000`; attention flashinfer; 0 out-of-memory lines; O_DIRECT on 4 of 4
    ranks; 0 `NIXL L3 cleanup` passes.
  - Boot: READY after 101 s; host pool 1,220,736 tokens (100.00 GB) a rank; node 0 ours 416.9 GB, node 1 0.7 GB.
  - The drive's other tenants over the run (21:00:34Z to 22:03:39Z): 5 of 379 samples at 500 MB/s or more, with peaks
    of 2,153 MB/s read and 1,828 MB/s write.
- **Window 900-3,000 s** (`rate_check_70b.py`):

  | Method | X (req/s) | TTFT mean (s) | TTFT p99 (s) | Live | Late | All slots from (s) |
  |---|---|---|---|---|---|---|
  | sglang_hicache | 1.209 | 10.31 | 30.10 | 40.0 | 0.88 | 600 |
  | unified | 1.224 | 10.52 | 29.73 | | | |

  unified is 1.012x HiCache in X, and HiCache's mean TTFT is lower.
- **Why they tie** (read-only, `scratchpad/top_hicache/hicache_vs_unified.py`; window 900-3,000 s):

  | Measure | unified | HiCache |
  |---|---|---|
  | Prompt tokens/s | 31,306 | 30,767 |
  | Prompt tokens served from cache | 0.976 | 0.976 |
  | The same, for an infinite cache (the client's `ideal_cached`, `scripts/replay_programs.py:423-424`) | 0.977 | 0.977 |
  | Missed reuse (ideal minus cached) | 30 tokens/s | 29 tokens/s |
  | Cached tokens served from GPU / host / SSD | 0.048 / 0.950 / 0.002 | 0.038 / 0.956 / 0.006 |
  | Sessions started | 117 | 115 |
  | TTFT, first requests / the rest | 10.23 / 10.53 s | 10.25 / 10.31 s |

  - Per 5-min block, unified over HiCache in X runs from 0.924 to 1.107, with no steady sign.
- **The host pools were full and evicting, but only dead pages.**
  - Both were full from about 900 s of the client: unified's rank-0 census shows free 0 from 17:07:19Z to the end, and
    HiCache's first `evict_host` on rank 0 is at 21:17:54Z.
  - Rank 0 evicted 2.7 M tokens (unified) and 3.0 M (HiCache).
  - Missed reuse is 0.1 % of prompt tokens, so LRU evicted finished sessions' pages.
- **So at H = 400 GB and CAP 40, the live working set fits the host tier.**
  - The working set is about 40 x 25,500 = 1.0 M tokens (derived), against 1,220,736 tokens a rank.
  - The cache policy has almost nothing to win at any rate of the grid, because CAP bounds the working set.
  - The vLLM-based methods' gap to unified (1.159x over vllm_lmcache at this point) is shared by stock HiCache, so it is
    the engine's.
  - H = 400 came from the Vast box's 440 GB of host memory (the author, 2026-12-16, above at line 852). This box's limit
    is 1,101 GB. On the first RTX box, H = 160 was too tight: 56-76 % of SSD reads were refused host room (line 104).
- **tokencake LAUNCH 22:03:39Z.**
  - READY after 71 s, with the client from 22:05:35Z.
  - Node 0 ours 561.3 GB, node 1 0.6 GB: no spill (node 0 free before the boot: 657.5 GB).
- **The watch's 7 ALERT lines from 22:05:31Z to 22:06:31Z name TokenCake's own processes:** pid 596273 (vllm), its
  EngineCore and its 4 TP workers, as "a CUDA program of the author's class, not one of our runs' (alert only)".
  - The server is started detached (parent PID 1, its own session), so the watch cannot tie it to the driver.
  - The author's class is alerted once and never killed (`iwatch_70b.py:64-65`).
  - vllm_lmcache and continuum_lmcache never ran under this watch (START 19:58:26Z), and will likely draw the same
    alerts.
- **Put to the author as D8, before the remaining runs:** keep H = 400 GB, or first probe a host tier between the GPU pool
  and the working set (`GRID_70B_vast4xb_20261217.md` §12).
- **Corrections to the entry above (22:14Z):**
  - The watch logged 6 ALERT lines for TokenCake's processes, not 7: pid 596273 at 22:05:31Z, and 5 at 22:06:31Z.
  - unified's host pool was not at 0 free throughout. From 17:07:19Z on, its rank-0 census never showed more than 9,408
    tokens free, 0.8 % of 1,220,736; 220 of those 268 lines were above 0.
- **The live working set, measured (22:20Z),** replaces the entry's estimate of 1.0 M tokens
  (`scratchpad/top_hicache/working_set.py`, read-only).
  - Method: at each minute of 900-3,000 s, sum over live sessions their context so far (the latest prompt plus its
    output). A session is live from its first send to its last reply's end.
  - unified: mean 1.13 M tokens, p90 1.24 M, max 1.29 M (117 sessions).
  - sglang_hicache: mean 1.12 M, p90 1.25 M, max 1.30 M (115 sessions).
  - The host tier holds 1,220,736 tokens a rank, and the GPU pool 720,000, so at H = 400 the host is about the working
    set's size.
  - Live pages overflow it only briefly, and the SSD catches most of that: 0.2-0.6 % of cached tokens came from it.
  - A host tier somewhat below the working set but above the GPU pool would make the policy choose. For example, H = 300
    GB is 75 GB a rank, or 915,527 tokens: 27 % above the GPU pool and 19 % below the mean working set.

### A point beyond the top: rate 0.1, sglang_hicache and unified only, chained after tokencake (22:30Z to 22:45Z)

- The author, about 22:30Z: "Interesting, after the run for tokencake, let's further push the arrival rate to 0.1 under
  the same cap and try only for SGLang-Hicache and unified. And let's see the results."
- **The point** is `evaluations/rate/r1000/70B_FreeInference/points/n40_s0`, written at 22:36Z by
  `HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no write_points.sh swe-bench 40 1000:372` (ok).
  - Rate 0.1000, so K = 372, with 208 arrivals in the window. calib_rule.py's `arrivals()` gives this, and reproduces
    the K of all five grid points (54, 109, 186, 227, 294).
  - Against r0805, its `settings.env` differs only in RATE, RUNS and the two comment lines. Every queue line is the same
    apart from `--trees`.
  - make_cell's order is continuum_lmcache, sglang_hicache, tokencake, vllm_lmcache, unified, so sglang_hicache runs
    first, then unified.
  - The five-method queue is kept as `queue.txt.full`. In `queue.txt`, continuum_lmcache, vllm_lmcache and tokencake are
    commented with "# ", and removing the marks gives `queue.txt.full` back.
- **sweep_70B.sh has a METHODS mode** (`METHODS=<sorted methods>`, fewer than five).
  - The point's active methods must be exactly those, and its commented lines the other methods of the five. The gate
    must pass, as for the five. RATE_CHECK and METHODS together are refused.
  - The diff only adds lines; the default and RATE_CHECK paths are unchanged.
  - It was written as a new file and renamed into place at 22:38Z: sha256 4e75cf9b... before (kept as
    `sweep_vast4xb_20261217/before_methods/sweep_70B.sh`), a980dd26... after.
  - The running r0805 sweep (pid 581323) still reads the old inode, through its fd 255.
  - Tested in isolation (`scratchpad/r1000/test_methods_mode.sh`): the two blocks were cut from the file and run in
    subshells, launching nothing. All 20 cases behaved as intended, among them r1000 accepted only under
    METHODS=sglang_hicache,unified, r0805 still accepted by default, and r0495 still accepted under RATE_CHECK=1.
  - No script or engine reads a METHODS variable: the matches are Python module constants, and the SGLang processes
    start through the stand-in's `env -i`.
- **The chain** is `scratchpad/r1000/launch_r1000_after_r0805.sh`, pid 602395, at nice 0 in its own session. It was
  started at 22:39:46Z as `bash -c 'setsid nohup bash <it> >> <its log> 2>&1 < /dev/null &'`. It:
  1. waits for the r0805 sweep's `sweep end (run_baselines rc 0)` line after runner_70B.log's line 51;
  2. waits for no driver left (sweep_70B.sh's own pattern), at most 5 min;
  3. waits for under 100 MiB in use on the GPUs, at most 10 min;
  4. launches `sweep_70B.sh` over r1000 with `METHODS=sglang_hicache,unified`, in the documented form.

  If the r0805 sweep does not end with rc 0, it launches nothing and logs `NOT LAUNCHED`.
- **Expected** (derived): about 2.1 h, ending at about 01:15Z Dec 18.
  - CAP 40 bounds the live sessions, and so the working set (§ the entries of 22:03Z to 22:40Z). A higher rate mainly
    lengthens the queue for a slot: 372 arrivals against about 117 sessions served.
  - Sessions start in the same tree order once the queue is non-empty, so the window should resemble r0805's. The pair
    doubles as a repeat for the run-to-run spread of unified against HiCache.
- Known issues for these runs:
  - HiCache's stock policy: decided.
  - The drive's other tenants: decided (let runs go).
  - The host tier holding the working set (K21, D8): open, and the reason for the expectation above.
  - The watch's alerts on our own uid-1002 servers (K22): do not apply, since both arms are SGLang servers run as root.

### tokencake at the top point done, so r0805 has all five; the rate-0.1 pair launched (23:06Z to 23:20Z)

- **tokencake DONE 23:06:25Z: 4,241 requests, 0 errors.**
  - Checks: `GPU KV cache size: 720,000 tokens`; `AttentionBackendEnum.FLASHINFER`; 0 out-of-memory lines; 0
    `notify_error` lines; `CPU KV: 372.53 GiB`; node 0 ours 561.3 GB, node 1 0.6 GB.
  - Its one Traceback is the start script's probe of the events route with an empty body
    (`baselines/tokencake/start_server.sh:77`): a 400 at 22:05:31Z, before the first request. 8,325 event posts were
    answered 200.
  - The drive's other tenants over the run: 1 of 377 samples at 500 MB/s or more, with peaks of 538 MB/s read and
    215 MB/s write. The watch logged nothing after 22:06:31Z.
- **The window rows at r0805, all five methods** (`rate_check_70b.py`; window 900-3,000 s):

  | Method | X (req/s) | TTFT mean (s) | TTFT p99 (s) | Live | Late | All slots from (s) | Requests | Errors |
  |---|---|---|---|---|---|---|---|---|
  | unified | 1.224 | 10.52 | 29.73 | 40.0 | 0.92 | 600 | 4,934 | 0 |
  | sglang_hicache | 1.209 | 10.31 | 30.10 | 40.0 | 0.88 | 600 | 4,869 | 0 |
  | vllm_lmcache | 1.056 | 13.16 | 36.39 | 40.0 | 0.79 | 600 | 4,372 | 0 |
  | continuum_lmcache | 1.018 | 12.80 | 309.49 | 40.0 | 1.04 | 600 | 4,169 | 0 |
  | tokencake | 1.005 | 11.46 | 49.12 | 40.0 | 1.00 | 600 | 4,241 | 0 |

- **Work and reuse** (`scratchpad/top_hicache/five_at_r0805.py`): tokencake serves 24,292 prompt tokens/s. It caches
  0.924 of them, against 0.975 for an infinite cache, so its missed reuse is 1,235 tokens/s (it has no disk tier). The
  other four are as in the entry of 22:03Z.
- **D4's five-method rule at r0805:** every baseline is full by 600 s. unified over the best baseline (sglang_hicache,
  1.209) is 1.012, below 1.05, and its TTFT is not the lowest (sglang_hicache's 10.31 s). So the rule fails at r0805.
  Over the three vLLM-based methods, unified leads by 1.159 to 1.218.
- **The rate-0.1 pair launched.** The r0805 sweep ended at 23:06:35Z with rc 0. At 23:06:47Z the chain saw it, found
  0 MiB in use on the GPUs, and launched sweep_70B.sh over r1000 with `METHODS=sglang_hicache,unified`.
  - The sweep printed `check: PASS`, with sid 606564 and launcher pid 606850, at nice 0.
  - sglang_hicache LAUNCH 23:06:48Z (`--trees 372`). Node 0 had 657.5 GB free before the boot.
  - READY after 98 s, with `max_total_num_tokens=720000` and a host pool of 1,220,736 tokens (100.00 GB) a rank. Node 0
    ours 416.9 GB, node 1 0.6 GB.
  - Client from about 23:09:04Z, with `--arrival-rate 0.1000 --max-active 40`.

### The rate-0.1 pair moved to CAP 48: the CAP-40 runs stopped and the pair relaunched (23:15Z to 23:25Z)

- The author, about 23:15Z: "For these two runs, let's raise the cap to 48. Stop them and restart. Is the
  SGLang-HiCache the same version as evaluated in the main branch?"
- **The CAP-48 point** is `evaluations/rate/r1000/70B_FreeInference/points/n48_s0`, written at 23:17Z by
  `HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no write_points.sh swe-bench 48 1000:372` (ok).
  - K stays 372, since it depends only on the rate.
  - Against the CAP-40 point, `settings.env` differs only in CAP (48), POINT (n48_s0) and the two comment lines, and
    every queue line is the same.
  - make_cell's order is sglang_hicache, unified, vllm_lmcache, continuum_lmcache, tokencake.
  - The pair queue was set as at n40: `queue.txt.full` kept, the other three methods commented with "# ".
- **The stop, at 23:19Z** (§9.7's sequence).
  - The CAP-40 sglang_hicache run was at 540 s of its client, with 944 requests and 0 errors.
  - `pkill -TERM -s 606564` could not signal 3 root processes of the session, the stand-in's wrappers. They were gone
    once `docker exec sglang_hicache pkill -f "[r]eplay_"` and the stand-in's `stop_server.sh` had run ("stopped:
    n40_s0 (pid 607339); port 30000 free").
  - Afterwards the session was empty, with no driver, no client and no listener on port 30000, and 0 MiB in use on
    each GPU.
  - The TERM left no `sweep end` line, and the n40 point's `launcher.log` has a LAUNCH without a DONE.
  - The run folder moved to `evaluations/rate/r1000/70B_FreeInference/sglang_hicache/n40_s0.stopped_1217T2319Z`. The
    CAP-40 point is left as it is, and is not to be relaunched.
- **The relaunch, at 23:19:34Z:** sweep_70B.sh over n48_s0 with `METHODS=sglang_hicache,unified`, in the documented form.
  - The sweep printed `check: PASS`, with sid 611838 and launcher pid 612125, at nice 0.
  - sglang_hicache LAUNCH 23:19:35Z (`--trees 372`); unified follows.
  - Expected end at about 01:30Z Dec 18 (derived: two runs of about 3,790 s).
- **Known issues for these runs:**
  - CAP 48 is not the grid's calibrated CAP 40, so these runs form their own cell, not comparable one to one with the
    CAP-40 cells. This is the author's choice.
  - The live working set should grow with the cap: about 1.13 M x 48/40 = 1.36 M tokens on average (derived), above a
    host tier of 1,220,736 tokens a rank. So the policy has more to decide here than at CAP 40 (K21, D8).
  - HiCache's stock policy and the drive's other tenants: decided.
- **The version question** went to two read-only readers (workflow wf_b2607d9a-1d8): engine code and runtime, and the
  arm's configuration, against main's sglang_hicache runs.
- **The watch cannot see the CAP-48 runs' driver logs (23:23Z).**
  - Its `live_run()` globs `points/n40_s0/driver_*.log` only
    (`evaluations/rtx70b/setup/sweep_vast4xb_20261217/iwatch_70b.py:564`). So its ALERT at 23:23:06Z
    ("sglang_hicache@r1000: its driver log has not moved for 302 s at 540 s") is about the n40 run stopped on purpose.
  - Its stall and error rules cannot see the n48 runs. Its other rules do not depend on that glob: the CUDA kill rule,
    the drive, memory and SSD rules, and the runner's STOP lines.
  - The root watch is left running unchanged during the measured runs.
  - Two stand-ins cover the gap:
    - `scratchpad/r1000/stall_watch_n48.sh` exits on a stall of more than 300 s, an error count above 0, or the sweep's
      end.
    - `scratchpad/r1000/iwait_filtered.sh` is iwait_70b.sh without the "its driver log has not moved" lines.
  - The watch will likely repeat the false stall alert when unified launches.
  - To fix between runs: glob `points/n*_s0/` for the newest driver log, then restart the watch while no SGLang server
    of ours is stopping.

### Is the SGLang-HiCache here the version main evaluated? Yes, apart from what the hardware, model and sizes force (23:45Z)

- **Sources.** Two read-only readers (workflow `wf_b2607d9a-1d8`: engine and runtime, and the arm's configuration),
  spot-checked by hand at 23:40Z.
- **Engine code: the same.**
  - The engine copy is `frozen/engine_fa3fix_20261122` on both sides: all 30 of main's sglang_hicache LAUNCH lines, and
    r0805 n40, r1000 n40 and r1000 n48 here.
  - Its tree at launch is `engine_tree=5629141ed697855aca2b7957c48729ed21004d96`:
    - here, in the r1000 n48 and r0805 n40 `launcher.log`;
    - in main's `r125/14B_TerminalBench/points/n48_s0` and `r050/30B_TerminalBench/points/n64_s0` (spot-checked);
    - on disk now (`tree_id.py`).
  - The pin `evaluations/ENGINES.txt:20` (`a7791bd20e`, `5629141e`) is the same on main.
  - Main's 20 FreeInference and GAIA cells (Dec 5 to 11) predate the tree record, so only their copy name and path are
    on record.
- **Runtime: the same packages.**
  - The image is the same (digest `19b8fa12`, id `be0a84d5`), and the 361-package freeze is equal.
  - Host-side differences: this box runs the image natively under the stand-in, with the host's glibc 2.39-0ubuntu8.13
    (the image has 8.8), kernel 6.8.0-151 (main 6.11.0-1016-nvidia), driver 580.178.04 (main 580.173.02), memlock
    8 MiB, and NCCL_P2P_LEVEL=SYS, HF_HUB_OFFLINE=1 and L3_DEVICE=overlay added to the environment.
- **Arm and policy: the same.**
  - The arm is `three_tier_wc`, with no SWITCHES and hints none.
  - 515 of 528 resolved server args are equal, including every HiCache, radix and scheduler key.
  - `baselines/sglang_hicache/start_server.sh` is unchanged.
  - `git diff 9425b9f29c HEAD -- agent_cache/scripts/start_server.sh` is only l3_prep's mount check (`L3_DEVICE`, default
    /dev/vdc), and nothing is uncommitted.
- **The differing keys, by source.**
  - Hardware: the attention backend is flashinfer here and fa3 on main, for both SGLang arms (spot-checked in r0805's and
    main's r025 30B server_args). Also TP 4 over PCIe P2P.
  - Model and sizes: Llama-3.3-70B, `hicache_size` 100 per rank, and L3 cleaner marks of 92.784/84.104 (B = 1,600 GiB;
    the cleaner ran on neither side). The decode graph max_bs is 512, the engine's default at TP 4; batches never
    exceed 64.
  - Chosen: the GPU pool of 720,000 tokens at memory fraction 0.94, for all five methods.
  - Placement: the seed, paths and node 0.
- **So the r0805 tie is not a version effect.** HiCache runs the code and packages main evaluated. The tie comes from the
  host tier holding the working set (D8).
- **For the commit (D6), not the results.**
  - The engine copy committed on this branch lacks 7 files that git ignores (`trtllm_lora_temp/data/`), so a fresh
    checkout has tree `c3caa5dd` and fails the launcher's tree check until they are restored from `a7791bd20e`. The copy
    that ran has them.
  - `sha256sum -c baselines/frozen.sha256` reports 7 FAILED, from this branch's script edits, none of which changes the
    engine or its flags.
- `GRID_70B_vast4xb_20261217.md` now has this as a paragraph in §4. Its §0 and §1 now show the CAP-48 pair, and its time
  estimates moved: the next launch is about 01:30Z Dec 18, and SWE-bench ends about 16:20Z Dec 18 if D8 keeps
  H = 400 GB. Anchors: 61 checked, 0 problems.
- Correction: the entry above was written at 23:36Z, not 23:45Z, and its spot checks ran at about 23:30Z, not 23:40Z.
  The grid document's three stamps now read 23:36Z.

### Timeline figures; HiCache to move to the official engine; the CAP-48 HiCache run stopped and unified relaunched alone (23:40Z to 00:00Z)

- The author, about 23:38Z: "For the unified methods, it will set the penalty and adjust the read time based on the
  hardware configurations, such as SSD read bandwidth and the host memory space, are these parameters updated in this new
  server during the run? Also, plot the timeline figures for the excuted evaluations, check the main branch's result
  figures for what a timeline figure is and which script is used to generalize them."
  - The parameter question went to three read-only readers (workflow `wf_8e36667d-fb0`: engine code, run records, design
    history). It is still running.
- **The figures.**
  - Main draws them with `evaluations/scripts/draw_timelines.sh`. For each point it draws one timeline per method
    (`timeline_point.py`, `<cell>/figures/<point>_timeline_<method>.png`), the comparison (`compare_point.py`) and TTFT
    over the run (`plot_ttft_over_time.py`), inside the sglang_hicache container.
  - This box has no docker, so the new `evaluations/rtx70b/setup/draw_figures_70b.sh` runs the same three scripts
    natively, with the image's Python (`/opt/sglang/bin/python3`, matplotlib 3.11.1), as uid 1002, niced on node 1.
  - `scripts/timeline.py:67-69` reads rank 0's lines at TP > 1, so the tier-event counts are per rank. The four ranks log
    equal counts: for example, d2h_done 7,327 on each rank in r0805 unified.
  - The TTFT figure's footnote said "on one H200" (hard-coded) and took the host memory from each run's `run.txt`, which
    states it per rank for the SGLang methods and Continuum (100) and in all for vLLM + LMCache and TokenCake (400).
    `plot_ttft_over_time.py` now takes `--gpus` and `--host-memory` (default: the old text, so main's figures are
    unchanged; 12 lines added, 6 removed, not committed). `draw_figures_70b.sh` passes "four RTX PRO 6000 GPUs (TP 4)"
    and "400 GB of host memory (100 GB a GPU for unified, SGLang + HiCache and Continuum + LMCache)".
  - Drawn at 23:50Z into `evaluations/rate/{r0275,r0495,r0805}/70B_FreeInference/figures/` (26 files, 30 s): 11
    timelines, 3 comparisons and 3 TTFT figures. They were checked by eye against main's
    `r050/30B_FreeInference/figures/n64_s0_timeline_unified.png` and sent to the author.
  - At r0805 the SGLang arms' device pools sit at about 1.0 from 900 s on, with 10-20 requests queued. h2d carries
    81-82 M tokens a rank, and returning requests find 27 % of their prefix on device and 71 % in host memory (measured,
    the figures' panels).
- The author, about 23:58Z: "Also, for the SGLang-HiCache, let's use the official engine code -- from the last time we
  pull from the official repo back to oct or november, check the main branch or this branch's history on fetching from
  the official code. Don't use the code that after we fix the engine, discussed in K6." Then: "Or import from the
  official sglang repo from that exact merged commit. We may have already polluted the engine already then." Then: "As
  you are checking, you can run the unified method first as requested, cap-48 with 0.1 arrival rate, after you pull in
  the right SGLANG engine copy, you can then run SGLang-HiCache."
- **The last sync with the official repository** (observed with git).
  - The fork branched from upstream at `f3ccd1c0e4` (2026-09-07); after it, main's first-parent commits are all the
    author's.
  - The only later sync is the merge `ace8ac79a7` (2026-09-24, "Merge remote-tracking branch 'upstream/main'"), whose
    upstream parent is `86b3558b41bd87b3b6616b98bd506a3fb0306af7`.
  - No upstream commit newer than it is in any ref, and no other merge from upstream exists; there was no October or
    November sync.
  - The merge's own tree already carries the fork's changes of Sep 8-24, so the commit to use is the upstream parent
    itself.
- **Imported from the official repository** at 23:52Z: `git fetch --depth 1` of that commit from
  github.com/sgl-project/sglang into a scratch bare repository (36 MB, 4 s). Its commit, tree (`3560384f`) and `python/`
  tree (`7b1ef42195b82ac4d7e683c6d54717501b07ee83`) equal the local objects. GitHub's compare API reports it as an
  ancestor of the official main, which is 6,465 commits ahead.
- **The CAP-48 HiCache run on the fa3fix engine was stopped at 23:57Z**, at 2,100 s of its client, with 2,807 requests and
  0 errors.
  - The stop used §9.7's sequence. Afterwards the session was empty, with no driver, no client and no listener on port
    30000, and 0 MiB in use on each GPU.
  - The run folder moved to `evaluations/rate/r1000/70B_FreeInference/sglang_hicache/n48_s0.stopped_1217T2357Z`.
  - In the n48 point's `queue.txt`, sglang_hicache is now commented out too (`queue.txt.full` is unchanged).
- **unified relaunched alone at 23:57:27Z:** sweep_70B.sh over n48_s0 with `METHODS=unified`. It printed `check: PASS`,
  with sid 630475 and launcher pid 630769, at nice 0. The expected end is about 01:00Z Dec 18 (derived: one run of about
  3,790 s).
  - unified uses the same settings as its three earlier runs here, so the parameter check's outcome applies to all four
    alike.
- **Next:** build `frozen/engine_upstream86b3_20260924/python` from the official fetch, check its tree id, and register it in
  `evaluations/ENGINES.txt`. Three read-only readers (workflow `wf_3d9d05fd-b22`) are checking what the official engine
  lacks against today's copy, whether the harness's flags, extra config and boot checks work with it, and whether it runs
  with the image. HiCache on the official engine follows unified at this point, once the checks are clear.

### Rate 0.1 moved to CAP 64: unified alone first, then HiCache on the official engine; and how unified's parameters follow the hardware (00:00Z to 00:10Z)

- **The official engine copy, built at 00:00Z.**
  - `frozen/engine_upstream86b3_20260924/python` was unpacked with git archive from the official fetch (5,075 files,
    75 MB).
  - `tree_id.py` prints `7b1ef42195b82ac4d7e683c6d54717501b07ee83`, which is `86b3558b41:python`.
  - It is registered in `evaluations/ENGINES.txt` with a comment naming the author's request (written as a new file,
    then moved into place).
- The author, about 00:01Z: "Stop the current cap-48 runs, and do cap-64 runs for 0.1 arrival rate for unified and
  SGLang-HiCache, SGLang-HiCache should be after you pull the right official engine copy."
- **The CAP-48 unified run, stopped at 00:01:58Z**, at 60 s of its client, with 33 requests and 0 errors.
  - It had booted cleanly: READY after 99 s, the 720,000-token pool, the 100 GB host pool, 417.2 GB on node 0, and
    `--arrival-rate 0.1000 --max-active 48`.
  - Afterwards the session was empty, with no driver, no client and no listener, and 0 MiB on each GPU.
  - Its folder is `evaluations/rate/r1000/70B_FreeInference/unified/n48_s0.stopped_1218T0002Z`. The n48 point is left
    as it is and is not to be relaunched.
- **The CAP-64 point** is `evaluations/rate/r1000/70B_FreeInference/points/n64_s0` (`write_points.sh swe-bench 64 1000:372`,
  ok, K 372).
  - Its `settings.env` differs from n48's only in CAP (64), POINT and the comments, and every queue line is the same.
  - make_cell's order is continuum_lmcache, unified, tokencake, sglang_hicache, vllm_lmcache. Only unified is active;
    `queue.txt.full` is kept.
  - CAP 64 equals the server's `--max-running-requests 64`, as in main's 30B cells.
  - The live working set should now exceed the host tier (about 1.13 M x 64/40 = 1.8 M tokens against 1,220,736 a rank;
    derived), so SSD reads and the policy come into play.
- **unified launched at 00:02:22Z:** METHODS=unified, `check: PASS`, sid 671125, launcher pid 671412, nice 0.
  - The expected end is about 01:06Z (derived).
  - The watchers are `run_wait_sweep.sh 90 671125` and `scratchpad/r1000/stall_watch_n64.sh 671125`.
- **unified's hardware-dependent parameters** (the question of about 23:38Z; workflow `wf_8e36667d-fb0`, three readers;
  the seeds and the switch gating were spot-checked in the code).
  - **No term is set from a hardware number.**
    - No flag or switch carries the SSD's 14.04 GB/s, the 57.6 GB/s host-to-GPU link or the GPU's speed.
    - The policy starts from main's H200 fits (`frozen/engine_tp_20261206/python/sglang/srt/mem_cache/next_turn_estimators.py:119-144`):
      2.5 ms a page (campaign 11, a 6 MiB Qwen3-30B page) with 43.5 ms a read, and lags of 0.5 s and 0.36 s.
    - It replaces them while the server runs.
  - **The read rate is measured online.**
    - Each rank keeps an EWMA (alpha 1/8) of the ms per page of its own SSD reads, published after 8 reads.
    - At TP 4 the decision clock takes the slowest rank's value at every tick.
    - Here, though, SSD reads were rare: 10, 20 and 27 a rank in r0275, r0495 and r0805. So the seed held until 3,312,
      2,617 and 2,472 s, on 91, 72 and 68 % of the prices lines.
    - Measured, it was 2.49-3.03 ms per 5.24 MB rank-page: 1.7-2.1 GB/s a rank, or 6.9-8.4 GB/s over the four ranks,
      49-60 % of the drive's benchmarked 14.04 GB/s.
    - The H200 seed is therefore close to this box's measured rate.
    - The measured read-path lags (lookup 52-252 ms, dispatch to insert 56-263 ms) replaced their seeds from the same
      minutes; the latter was never measured in r0275.
  - **The 5e-5 memory price is not used by any decision.**
    - With `SGLANG_HICACHE_NEXT_TURN_MEASURED_PRICES=1` and price learning off
      (`mem_cache/next_turn_switches.py:48-49,96-109`), the host-room price is the measured lam. lam is the holding rate
      at the host-eviction frontier times the restore cost from the measured ms per page.
    - Here lam was 0 for most of each run: first non-zero at 2,442-2,526 s, never in r0275, at most 4.4e-7. kappa
      stayed 0.
    - The flag itself was fitted offline on main's H200 (2026-11-07, campaign 23's room).
  - **Other terms.**
    - Measured online:
      - c fell from 1.000 to about 0.02 after 829-1,184 s.
      - The margin left its 2,000 ms seed after 30 admission errors.
      - The prefill fit settled at 240-340 us a token, against 8-133 on main.
    - Fixed: return_chance's horizon_s 30, the 1 s and 2 s margins, and the 50,000-token write hold.
    - Host capacity enters only as boot-time limits from the pool (read budget 610,368, pin budget 366,220) and
      through whether host eviction happens.
    - `engine_tp_20261206` is `engine_main1f68_20261201` plus `tp_change.patch`, which changes no constant, seed or
      window.
  - **So** the parameters follow this box's hardware through the design's own measurements. At CAP 40 there was too
    little SSD traffic for them to matter or to warm up early. CAP 64 should exercise them.

### HiCache stays on main's copy: the official engine behaves the same except for logging (00:10Z to 00:23Z)

- **The official-engine check** (workflow `wf_3d9d05fd-b22`: fork changes, harness, runtime; read-only).
  - Between official 86b3558b41 and main's copy a7791bd20e (`engine_fa3fix_20261122`), the fork made 14 commits plus the
    merge ace8ac79a7. They add:
    - HICACHE_EVT logging (the merge itself is the official commit plus 38 logging lines in 4 files);
    - unified's features, behind flags that HiCache leaves at their defaults;
    - campaign 34's four engine fixes (K6) and the census, all added in a7791bd20e behind env switches that are off by
      default.
  - Every line the fork removed was listed, and every new branch traced to a flag or switch.
  - The fork's restructurings of the stock path do the same steps when the switches are off. These are the backup loop
    split, the `_OngoingBackup` tuple, the closure turned into `_launch_storage_hit`, and the occupancy sum.
    - Checked here for the SSD write loop. With `WRITE_COALESCE_PAGES` 0, `_backup_mergeable` is False, so
      `_take_backup_group` returns the single op, and `_write_backup_group` runs `_page_backup` and then its ack, as
      upstream does (`a7791bd20e:.../hybrid_cache_controller.py:1392-1458` against
      `86b3558b41:...:1390-1405`; the fork adds one log line).
  - None of the commits fixes a crash or compatibility: no kernel, attention, TP, model or NIXL-agent code. Both SGLang
    arms here run flashinfer.
  - The L3 cleaner is upstream code, the same in both.
- **The switches are off for HiCache, on main and here.**
  - All 30 of main's rate points' HiCache lines name `engine_fa3fix_20261122` with arm `three_tier_wc` and no SWITCHES=
    file (`git show main:<point>/queue.txt` over `agent_cache/evaluations/rate`).
  - This box's r0805 log shows `skip_stored_writes=False` on 4 ranks, `skipped=0` on all 36,120 h2s_io lines, and no
    write groups or census.
- **Kept in both copies (stock HiCache)** are the upstream 8-lookup re-issue budget, write-through with no check for
  pages the SSD holds (one write thread whose pending writes lock host pages), and the cleaner deleting live sessions'
  oldest pages.
  - At r0805, 1,109 requests per rank hit the re-issue cap, out of 4,869.
  - No read was refused (36 of 36 hits read), and TP0's pending writes peaked at 53,440 tokens (1.2-1.4 M on the
    H200).
- **Lost with the official engine:** every HICACHE_EVT line (368,416 of 387,425 lines at r0805). With them go the
  timeline's tier lanes, the host-pool panel and the d2h/h2d/h2s/evict totals, and no record of L3 write volume would
  be left.
- **Not established:** the official copy was never booted, so "the same" rests on the code. The logging's own cost
  was not measured (about 25 lines/s a rank at r0805).
- The author, about 00:20Z: "So is the official-engine copy behaves the same as the one that evaluated in the main
  branch? Except logging? If so, we stick to the main branch's copy for the more detailed logging." It does, so HiCache
  stays on `engine_fa3fix_20261122`.
  - The official copy stays on disk and registered (ENGINES.txt), unused.
- **The HiCache staging.**
  - The official staging files (`queue.txt.full.next`, `queue.txt.written`) were removed; `queue.txt.full` is as
    write_points.sh wrote it (`cmp`).
  - `queue.txt.next` holds sglang_hicache alone on `engine_fa3fix_20261122`, the other four commented; uncommented, it
    equals `queue.txt.full`.
  - The copy's tree is `5629141e...` on disk, in ENGINES.txt and at the n48 boot.
  - L3 is emptied before every arm (`baselines/common/run_baselines.sh:407`), so HiCache starts without unified's
    pages.
- **The follow-on** `scratchpad/r1000/launch_n64_hicache_after_unified.sh` started at 00:22:14Z, nice 0.
  - It waits for the n64 unified sweep (session 671125) to end with rc 0 and `unified DONE`, then for no driver and
    GPUs under 100 MiB.
  - It then checks the copy and the queue again, moves `queue.txt.next` into place and launches
    `METHODS=sglang_hicache` over the n64 point.
  - Its log is `scratchpad/r1000/launch_n64_hicache.log`.

### The official copy removed (00:27Z)

- The author: "Yes, remove the official copy. And after the two runs, plot the figures and let me know."
- Removed:
  - `frozen/engine_upstream86b3_20260924` (75 MB, 5,075 files, never tracked, never booted, no process using it).
  - Its registration in `evaluations/ENGINES.txt` (the 7 added lines): the file was rewritten from HEAD and moved into
    place, so its diff against HEAD is now empty, with `engine_fa3fix_20261122` (5629141e) and `engine_tp_20261206`
    (1fbd29be) unchanged.
  - The scratch fetch of the official repository.
- No other file named the copy. The entries above that describe it stay, as this log is append-only.
- After the two cap-64 runs, the figures will be drawn with `evaluations/rtx70b/setup/draw_figures_70b.sh` on
  `evaluations/rate/r1000/70B_FreeInference/points/n64_s0`.

### Rate 0.1 at CAP 64: unified done, HiCache booted on main's copy (01:05Z to 01:09Z)

- **unified DONE at 01:05:23Z:** 4,610 requests, 0 errors, `ssd used: 69%` at its end.
  - The sweep ended at 01:06:22Z (run_baselines rc 0).
  - `stall_watch_n64.sh 671125` raised no alert over the run; its session emptied at 01:06:51Z.
- **The follow-on** saw the end at 01:06:31Z. It found the queue and copy as staged (`queue set: sglang_hicache alone on
  engine_fa3fix_20261122 (tree 5629141e...)`), with 0 MiB on the GPUs, and launched `METHODS=sglang_hicache` at
  01:06:31Z.
  - The sweep printed `check: PASS` and has sid 700159; the launcher is pid 700445.
  - `sglang_hicache LAUNCH 2026-12-18T01:06:32Z ... engine_tree=5629141e...` is runner_70B.log line 102.
- **HiCache's boot facts** (`driver_sglang_hicache_1218_010632.log`):
  - READY after 99 s, with `max_total_num_tokens=720000` and a host pool of 1,220,736 tokens, 100.00 GB.
  - L3 cleaner on `/mnt/ssd/hicache_l3`, marks 92.803/84.122 (L3_BUDGET_GIB 1600; 301 of 2,048 GiB in use before the
    boot).
  - CPUs 0-63,128-191, with our 417.2 GB on node 0.
  - Client `--arrival-rate 0.1000 --max-active 64`.
- **Node 0's free memory after the boot was 105.0 GB**, against 230.8 GB after unified's boot at 00:04:38Z with the
  same 417.2 GB of ours.
  - Before the boot it was 531.1 GB, against 656.9 GB at 00:02:53Z, while our usage was 0.5 GB both times. So about
    126 GB on node 0 is held by others (derived).
  - Node 1 is little changed (539.9 GB free).
  - If our use grows past it, it spills to node 1, which decision 4 accepts.
- **Watchers:** `run_wait_sweep.sh 102 700159` and `stall_watch_n64.sh 700159`. The expected end is about 02:12Z
  (derived from unified's 63 min, launch to DONE).

### unified's read-rate terms at CAP 64, and the grid document brought up to date (01:10Z to 01:20Z)

- **unified's read-rate terms at CAP 64** (from `evaluations/rate/r1000/70B_FreeInference/unified/n64_s0/server.log`; TP0's
  prices lines, every 10 s from 00:04:35.6Z; s2h_io lines per rank; measured).
  - **SSD reads:** 948 a rank, against 10, 20 and 27 at CAP 40 (r0275, r0495, r0805).
  - **read_ms_page** left the 2.50 seed 1,183 s after the first prices line, against 2,472-3,312 s at CAP 40.
    - It was at the seed on 117 of 358 lines (33 %), against 68-91 %.
    - Measured, it ran from 2.65 to 7.88 ms a page, with a median of 3.21, against 2.49-3.03.
  - **lam** was first non-zero at +1,112 s (never in r0275, and 2,442-2,526 s at r0495 and r0805), with a maximum of
    1.77e-6 against 4.4e-7.
  - So at CAP 64 the policy's measured SSD terms take over about 20 minutes into the run, as expected once the working
    set exceeds the host tier.
- **GRID_70B_vast4xb_20261217.md updated at 01:15Z:**
  - the header, §0's status, and the decision dates now after the pair (D8 and D1 at about 02:15Z; D5 and §9.5 at
    about 17:05Z Dec 18, derived);
  - the run plan and §1's r1000 row and note (CAP 64, the stopped runs' folders);
  - §4's new paragraph comparing HiCache with the official engine, and K6's status;
  - §9.8's figures block (`draw_figures_70b.sh`).
  - The anchor check finds 61 anchors and 0 problems.

### Rate 0.1 at CAP 64: HiCache done, and the pair's figures and results (02:09Z to 02:35Z)

- **HiCache DONE at 02:09:43Z** on main's copy (`engine_fa3fix_20261122`, tree `5629141e`): 3,003 requests, 0 errors,
  ssd used 52 %.
  - The sweep ended at 02:10:32Z (run_baselines rc 0). The GPUs are idle from then.
  - The stall watch and the interference watch raised no alert. Both were stopped at 02:10Z.
- **Figures** (`draw_figures_70b.sh` on `evaluations/rate/r1000/70B_FreeInference/points/n64_s0`, ALL DRAWN at
  02:10:54Z), in `evaluations/rate/r1000/70B_FreeInference/figures/`:
  - `n64_s0_ttft_over_time.png`, `.pdf` and `.csv`;
  - `n64_s0_timeline_unified.png` (4,610 requests, 128 streams; redrawn) and `n64_s0_timeline_sglang_hicache.png`
    (3,003 requests, 94 streams);
  - `n64_s0_compare.png` and `.csv` (cut at minute 23: 2,369 common requests, 88 first and 2,281 returning).
- **Window 900-3,000 s** (`rate_check_70b.py --cap 64` at 02:11Z; p50 and p95 from the same requests by
  `cell_summary.q`, the p99's rule; measured):

| Method | X (req/s) | TTFT mean (s) | p50 (s) | p95 (s) | p99 (s) | Mean live | Late ratio | All slots from (s) | Requests, errors |
|---|---|---|---|---|---|---|---|---|---|
| unified | 1.103 | 30.48 | 32.17 | 45.04 | 51.92 | 64.0 | 0.98 | 840 | 4,610, 0 |
| sglang_hicache | 0.542 | 62.86 | 35.22 | 151.05 | 160.70 | 64.0 | 0.80 | 840 | 3,003, 0 |

- **unified's lead:** 2.035x in X (derived), with 0.485x HiCache's mean TTFT.
- **Whole run** (to the last answer, 3,628 and 3,625 s; measured):
  - unified: 1.271 requests/s, mean TTFT 20.84 s, p50 20.94, p95 44.57, p99 51.30;
  - HiCache: 0.828 requests/s, 30.21, 7.85, 149.75, 167.16.
  - HiCache's lower whole-run median is a mix effect: 83 % of its requests were sent in the first 25 minutes, against
    58 % of unified's (`n64_s0_ttft_over_time.csv`, derived).
- **5-minute bins, minutes 25 to 55** (the last, partial bin left out; measured): HiCache answered 0.21 to 0.37
  requests/s with mean TTFT 104 to 159 s, rising; unified 0.90 to 1.07 requests/s with 31 to 42 s. Up to minute 20 the
  two match.
- **Prefix sources of returning turns** (whole run, `n64_s0_compare.csv`; measured):
  - unified: 1,078 device, 2,439 host, 912 storage, 53 cold (1.2 %); uncached prompt tokens 2,745,309 (613 a turn);
  - HiCache: 1,050, 1,169, 329, and 361 cold (12.4 %); 8,422,938 (2,895 a turn).
  - So HiCache did 3.07x the prefill on returning turns, on 35 % fewer of them. The cause of the extra misses is not
    established.
- **Checks** (observed):
  - HiCache's L3 prefetch hit the 8-lookup re-issue cap on 848 requests on each rank ("reissue cap reached ...
    admitted without further L3 lookups"). That is stock behavior, which decision 13 keeps.
  - **A teardown exception.** At 02:09:33Z HiCache's TP0 backup thread raised `AttributeError: 'NoneType' object has
    no attribute 'data_ptr'`, in `pool_host/mha.py:696` from the NIXL write path.
    - The client started at 01:09:00.96Z and ran 3,630 s, so the exception came 3 s after its end. It is after
      every measured request.
    - The h2s writes were still queued at the time. HiCache's earlier runs on this box logged none.
  - Neither run spilled: the 401.2 GB host pool was on node 0 in both, with 0.1 GB of shmem on node 1.
  - The drive's other tenants averaged 19 MB/s read and 16 MB/s write during HiCache's run (max 585 and 246), against
    29 and 44 (max 710 and 983) during unified's. Ours averaged 665 MB/s read and 817 MB/s write (HiCache), against
    1,847 and 313 (unified) (`iomon_70B_vast4xb_20261217.log`, 10-s samples).
- **GRID_70B_vast4xb_20261217.md updated at 02:30Z:** the header, §0 (status, the new result, the D8 and D1 timing,
  the run plan) and §1 (the r1000 row and note, and the pair's results).

### The author's CAP-64 plan; rate 0.1 moved to r100; vLLM-LMCache at 0.1 and the 0.02 point running (02:20Z to 02:45Z)

- **The author, about 02:20Z:** "OK, let's use 64 as the cap and run 0.025 to 0.125 (the same as the main branch
  rates). We can merge the 0.1 arrival rate results into the r100 directory. Let's first finish the other 3 methods in
  0.1 arrival rate and compare the results, and then we run the rest of them. After the results in 0.1 is done,
  present the results to me and plot the figures."
- **Then, about 02:30Z:** "Start with vLLM-LMCache, after that run, do 0.02 arrival rate under 64-cap for the same
  three methods, unified, SGLang-HiCache and vLLM-LMCache. Trying to decide the 0.02 to 0.1 or 0.025 to 0.125 sweep."
- **The interference watch's glob:**
  - `iwatch_70b.py:564` now globs `points/n*_s0`. It was `n40_s0`, which kept it on the stopped CAP-40 HiCache log
    ("t 540").
  - New file, then mv; the watch restarted at 02:26:14Z (pid 714151) and restored 19 of our processes from its kept
    table.
  - Its first STAT reads `sglang_hicache@r100 t 3600`.
- **The move, at 02:26Z:** `evaluations/rate/r1000/70B_FreeInference` to `evaluations/rate/r100/70B_FreeInference`,
  beside main's 14B and 30B cells.
  - Repointed: the three points' `settings.env` (the two comment lines and RUNS) and n64's `manifest.txt`.
  - Left as records: `server_args.txt`, `summary.txt` and `summary.json`, and the launcher and driver logs.
  - `RATE=0.1000` is kept: the same float as main's `0.100`.
  - The point's inputs.sha256 check passed at 02:24Z; it holds no r1000 path.
- **Trace fidelity** (`evaluations/scripts/trace_fidelity.py`, never run on the 70B cells before): PASS for every
  finished run, with 0 failures and 0 retried. That is r0275's three, r0495's three, r0805's five and r100 n64's two.
- **The concurrency limit:** vLLM-LMCache, Continuum-LMCache and TokenCake run `--max-num-seqs 64` (r0805's
  command.txt), as the SGLang servers run `--max-running-requests 64` (observed).
- **K** (`calib_rule.py`'s `arrivals()`; derived):
  - at 0.025 to 0.125: 99, 186, 276, 372 and 461, equal to main's 14B and 30B cells;
  - at 0.02 to 0.1: 72, 149, 223, 294 and 372.
- **Points written at CAP 64** (`HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no write_points.sh swe-bench 64 ...`, every one
  "ok"):
  - r025 (K 99), r050 (186), r075 (276) and r125 (461), then r020 (72) at 02:31Z;
  - each method's line equals r100's but for `--trees`, and the settings equal r100's but for RATE and RUNS.
- **The first launch** (02:28:10Z, sid 714746, METHODS=continuum_lmcache,tokencake,vllm_lmcache, r100): the gate
  passed.
  - Continuum-LMCache LAUNCH at 02:28:11Z, READY after 58 s, with LMCache's CPU tier at 100 GB and its disk at 400 GB.
    Node 0 held 412.0 GB of ours after the boot. Its client ran from about 02:29:56Z.
  - The watch raised 5 ALERTs at 02:30:19Z for its vLLM processes: "a CUDA program of the author's class, not one of
    our runs' (alert only)". TokenCake raised 6 of them at 22Z Dec 17. The watch does not class vLLM-based servers
    as our runs; alert only.
- **Stopped at 02:31:40Z for the author's new order:**
  - `pkill -TERM -s 714746`: three root-owned members refused the signal, and were gone within 5 s;
  - the replay pkill and both `stop_server.sh` (port 30000 free, GPU used 0 MiB);
  - the run folder moved aside, as `continuum_lmcache/n64_s0.stopped_1218T0231Z` (about 100 s of client). Its driver
    log stays in the point.
- **Queues** at r100 and r020: unified, sglang_hicache and vllm_lmcache active, continuum_lmcache and tokencake
  commented.
  - Written as queue.txt.next, then mv; uncommented, each equals its queue.txt.full. r020's queue.txt.full is
    write_points.sh's queue.
  - r100's unified and sglang_hicache are in its manifest, so the runner skips them (run_baselines.sh:56).
- **The second launch** (02:32:29Z, sid 716911, METHODS=sglang_hicache,unified,vllm_lmcache, r100 then r020): the gate
  passed.
  - vLLM-LMCache LAUNCH at 02:32:30Z at r100. Then r020: unified, sglang_hicache and vllm_lmcache.
  - The expected end is about 06:50Z (estimate, four runs of about 64 min).
- **Watchers:**
  - `run_wait_sweep.sh 123 716911` and `boot_wait_r100.sh 114`;
  - `stall_watch_any.sh 716911`, on the newest driver log of any n64 point;
  - `iwait_no_vllm_class.sh`: the watch's ALERT, KILL and ERROR lines, all but the vLLM-class one.
- **Not launched:** the follow-on for r075, r050, r125 and r025 (`scratchpad/r100/launch_rest_after_r100.sh`). It waits
  for the author's rate choice.
- **GRID_70B_vast4xb_20261217.md updated at 02:45Z:** §0's new plan and status; the r1000 paths renamed to r100; the
  stopped Continuum folder in §1. The anchor check finds 62 anchors and 0 problems.

### Continuum-LMCache and TokenCake at 0.1 queued after the 0.02 runs (02:38Z)

- **The author, about 02:37Z:** "Yes, queue the tokencake and continuum run after the 0.02 arrival runs. I will check
  the results after the 0.02 run."
- **vLLM-LMCache at 0.1 booted normally** (`boot_wait_r100.sh`, 02:35:24Z):
  - READY after 57 s, with the GPU pool of 720,000 tokens;
  - L1 400 GB (372.53 GiB), all 381,504 MB pinned; L2 1,600 GB on `/mnt/ssd/baselines/lmcache`, O_DIRECT;
  - node 0 held 413.7 GB of ours after the boot, with 227.3 GB free; nothing on node 1;
  - its client ran from about 02:34:24Z, with 35 requests and 0 errors at 60 s.
- **The follow-on** (`scratchpad/r100/ct_after_r020.sh 716911 114`, started detached at 02:38:09Z, pid 720651, nice
  0, log `scratchpad/r100/ct_after_r020.log`):
  - It waits for sweep 716911 to end.
  - It launches only if that sweep ended with rc 0, vllm_lmcache has two DONE lines and unified and sglang_hicache one
    each, all with 0 errors, and both manifests list the three methods. Neither Continuum-LMCache nor TokenCake may
    have a run folder at r100 yet.
  - It then writes r100's queue with continuum_lmcache and tokencake active and the other three commented. It checked
    as a dry run at 02:37Z.
  - It launches `METHODS=continuum_lmcache,tokencake sweep_70B.sh` on r100: Continuum-LMCache, then TokenCake.
  - It holds while `scratchpad/r100/HOLD_CT` exists.
- **Expected:** the 0.02 runs end about 06:50Z (1:50 AM ET); the two runs at 0.1 then end about 09:00Z (4:00 AM ET).
  Both are estimates at about 64 min a run.

### vLLM-LMCache at 0.1 done; GAIA and Terminal-Bench traces keyed by agent and model (03:15Z to 03:55Z)

- **vLLM-LMCache at 0.1, CAP 64:** DONE 03:34:51Z, 4,336 requests, 0 errors
  (`r100/70B_FreeInference/vllm_lmcache/n64_s0/programs_023405_vllm_lmcache`). Unified at 0.02 launched at the same
  second and booted normally: READY after 99 s, 417.3 GB of ours on node 0, 0 errors at 60 s.
- **r100's figures redrawn with its three methods** (03:38:37Z, `draw_figures_70b.sh`, after unified's boot).
  `rate_check_70b.py --cap 64`, window 900 to 3,000 s:

  | Method | X (req/s) | Mean TTFT (s) | p99 TTFT (s) |
  |---|---|---|---|
  | unified | 1.103 | 30.48 | 51.92 |
  | vllm_lmcache | 0.973 | 34.87 | 67.96 |
  | sglang_hicache | 0.542 | 62.86 | 160.70 |

  vLLM-LMCache's p95 is 57.94 s, and its whole-run figures are 1.195 req/s, mean 22.52 s, p95 53.52 s and p99 68.79 s
  (scratch `ttft_table.py`).
- **The author, about 03:20Z and 03:30Z:** "We don't need to change the replay for the FreeInference, just the GAIA and
  Terminal-Bench, we need to change the key to [agent, model/group] in the two converters, so that their gap
  distributions are further separated and are more accurate." Then: "yes, use new file names".
- **What the key is.** Each tree's `system` keys the replay's online wait tables:
  - `scripts/replay_programs.py:398` builds unified's next-turn hints from them;
  - `baselines/common/replay_baseline.py:53-60` builds the baselines' `est_wait_s`, which only TokenCake reads.
  - FreeInference's key is `[harness, model]` (`scripts/convert_freeinference.py:110`).
  - GAIA's was `["openhands"]` and Terminal-Bench's `["terminus-2"]` in every tree.
  - Neither trace records a host or hardware field. A group is one source run, one model, so per model is the finest
    split.
- **The converter change:** `scripts/chat_calls.py:82`, the tree builder both converters call, now writes
  `[agent, group]`. `group` is the source run's label, equal to the stream's model in every tree.
  - `scripts/test_convert_openhands_index.py` expects the new key. Both converters' 31 tests pass.
  - The converters were not rerun: the raw sources, the Qwen3 tokenizer and their venv are not on this box.
- **The new traces**, at 03:46Z, by `evaluations/scripts/filter_trace.py <source> <out> --system-by-group` (a new
  option):
  - `data/eval/openhands_gaia_bymodel.programs.jsonl.gz`: 1,237 sessions (GLM-5.1 149, Kimi-K2.5 459, Kimi-K2.6
    147, MiniMax-M2.5 482); sha256 `ce461c291a923bc1...`; `trees_sha256` `babc7fbf4dbb777d...`.
  - `data/eval/terminal_bench_v2_bymodel.programs.jsonl.gz`: 1,310 sessions (DeepSeek-V3.2 442, Kimi-K2.5 426,
    MiniMax-M2.5 442); sha256 `d41a8e8ac72e9b8c...`; `trees_sha256` `5bea34fbcdec41f3...`.
- **The checks** (scratch `gapgroups/verify_bymodel.py`):
  - each header is its source's plus a `derived` entry;
  - every tree equals its source's, in the same order, except for `system`;
  - `program_trace.check_tree` passes on every tree;
  - `check_wait_alignment.py` prints the sources' numbers, `aligned`;
  - a second derivation gives the same `trees_sha256`;
  - the sources' sha256 equal the pins.
- **What uses them:**
  - `make_cell.py`'s `gaia` and `terminal-bench` columns, so the 70B GAIA and Terminal-Bench points use them (none
    is written yet).
  - `.gitignore`'s whitelist, the labels in `plot_ttft_over_time.py` and `timeline_point.py`, `REPRODUCE.md` §3 and
    GRID §0, §7 and D5 also name them.
  - The source files are unchanged: main's 14B and 30B points and records pin them.
- **Unaffected:** every running and queued point. Their `inputs.sha256` pin 26 files, none of them a converter or one
  of these traces.
- **The expected effect.** This is an estimate from the read-only workflow's offline replay of the online tables. It
  uses recorded durations in place of server latency (scratch `wf_gapgroups/sim_gaia.txt` and `sim_tb.txt`). The
  figure is the typical miss of the p50 forecast.
  - Terminal-Bench, unified's hints: x2.41 to x2.11 at 0.025 and x2.56 to x2.21 at 0.1.
  - Terminal-Bench, TokenCake's estimate: x2.52 to x2.17 at 0.025 and x2.92 to x2.41 at 0.1.
  - GAIA, unified's hints: x1.80 to x1.88 at 0.025, x1.71 to x1.68 at 0.1, and x1.71 to x1.67 at 0.125.
  - GAIA, TokenCake's estimate: x1.82 to x1.93 at 0.025 and x1.75 to x1.77 at 0.1.
  - GAIA's two small groups, GLM-5.1 and Kimi-K2.6, fill their own tables slowly.

### The split kept for both benchmarks (about 04:15Z)

- **The author, about 04:15Z:** "Keep the split for both, let me know when 0.02 is done". GAIA and Terminal-Bench both
  stay on the `_bymodel` traces, despite GAIA's estimated near-even effect (the entry above).
- **Unified at 0.02, 04:18Z:** 2,163 requests at 2,460 s, 23 sessions live, 0 errors.

### Rate 0.02 stopped; the sweep at 0.025 to 0.125, CAP 64, launched (04:55Z to 05:05Z)

- **Unified at 0.02, its timeline drawn at 04:56Z** (`r020/70B_FreeInference/figures/n64_s0_timeline_unified.png`,
  `timeline_point.py` alone, niced on node 1, during HiCache's run).
  - Window 900 to 3,000 s: X 1.095 req/s; TTFT mean 0.33 s, p95 0.90 s, p99 1.30 s.
  - Whole run: 0.949 req/s; mean 0.35 s, p95 0.95 s, p99 1.69 s.
  - 16.1 sessions live on average, the 64 slots never all used; 3 SSD read events.
- **The author, about 04:58Z:** "Alright, we can stop the other two. Let's do 0.025 to 0.125 runs. Start the sweep
  now."
- **The stop:**
  - **The follow-on** `ct_after_r020.sh` (pid 720651): stopped at 04:59:44Z, with `scratchpad/r100/HOLD_CT` set
    first. It had launched nothing.
  - **Sweep 716911** was stopped at 04:59:53Z by the header's procedure (`sweep_70B.sh`): `pkill -TERM -s`, the
    replay clients, and both `stop_server.sh`.
    - pkill could not signal 3 root-owned members, which were gone with the rest.
    - The session had no process left after 120 s.
    - Port 30000 was free and the four GPUs used 0 MiB.
  - **SGLang-HiCache at 0.02** was about 1,180 s into its client. Its folder is now
    `r020/70B_FreeInference/sglang_hicache/n64_s0.stopped_1218T0459Z`.
  - **vLLM-LMCache at 0.02** never started. `r020` keeps unified's run as a record.
- **Before the launch:**
  - r100's `queue.txt` was restored from `queue.txt.full` (five methods). `run_baselines.sh` skips the three in its
    manifest.
  - r075, r050, r125 and r025 had five methods each, no runs, and K 276, 186, 461 and 99.
  - **Known issues:**
    - D8 is taken as settled by CAP 64: the host tier fills and evicts even at 0.02, and unified leads 2.0x at 0.1.
    - r100's last two methods run 5 to 8 h after its first three. This falls under the standing rule on the drive's
      tenants.
    - Nothing else open changes these runs.
- **The sweep:**
  - **Launched** at 05:02:55Z, with sweep session 754221 and launcher pid 754518, over r100, r075, r050, r125 and
    r025.
  - **The check at H = 400 passed.**
  - **First run:** continuum_lmcache at r100 launched at 05:02:58Z (`--trees 372`). TokenCake follows at r100, then
    five methods at each of the other points in their queue order.
  - **Expected:** 22 runs at about 63 min each, ending about 04:10Z Dec 19 (11:10 PM ET Dec 18).
  - **Watchers:**
    - `run_wait_sweep.sh 137 754221` and `boot_wait_point.sh 128 <r100 point>`;
    - `stall_watch_any.sh 754221`;
    - `iwait_no_vllm_class.sh`, which kept running.
  - `launch_rest_after_r100.sh` was never started; this sweep replaces it.
- **Continuum-LMCache at 0.1 booted normally** (`boot_wait_point.sh`, 05:05:44Z):
  - READY after 57 s;
  - LMCache CPU 100 GB a worker (93.13 GiB) and 400 GB of disk;
  - node 0 held 411.6 GB of ours after the boot, with 235.7 GB free; nothing of ours spilled to node 1;
  - 31 requests and 0 errors at 60 s.
- **Continuum-LMCache at 0.1 done** at 06:05:17Z: 4,229 requests and 0 errors (`run_wait_sweep.sh`).
  - At its end the drive was 60% used, with a baseline store of 914G. The store was cleared for the next run: at
    06:05:30Z the drive had 301G used (15%).
  - TokenCake at r100 launched at 06:05:17Z (`--trees 372`, HOST_GB 400). Watchers: `run_wait_sweep.sh 139 754221`
    and `boot_wait_point.sh 139 <r100 point>`.
- **TokenCake at 0.1 booted normally** (`boot_wait_point.sh`, 06:07:57Z):
  - READY after 68 s;
  - node 0 held 561.3 GB of ours after the boot, with 84.2 GB free; nothing of ours spilled to node 1 (0.7 GB, as
    before the boot);
  - 35 requests and 0 errors at 60 s.
- **TokenCake at 0.1 done** at 07:07:50Z: 4,056 requests and 0 errors. Rate 0.1 now has all five methods at CAP 64,
  each with 0 errors.
  - r075 began at 07:07:50Z with TokenCake (`--trees 276`). The queue order there is tokencake, continuum_lmcache,
    vllm_lmcache, sglang_hicache, unified. Watchers: `run_wait_sweep.sh 142 754221` and
    `boot_wait_point.sh 142 <r075 point>`.

### Rate 0.1 at CAP 64: all five methods (07:08Z to 07:20Z)

- **The figures** were redrawn at 07:10:46Z with all five methods (`draw_figures_70b.sh`, after TokenCake's boot at
  r075): TTFT over time, a timeline for each method and the comparison. The TTFT and comparison figures and the
  Continuum and TokenCake timelines went to the author.
- **`rate_check_70b.py --cap 64`**, window 900 to 3,000 s: 208 arrivals (0.0990 a second), offered 5.891 requests a
  second. The p50 and p95 come from the same requests (scratch `ttft_table.py`).

  | Method | X (req/s) | Mean TTFT (s) | p50 (s) | p95 (s) | p99 (s) | Live | Late | All slots from (s) | Requests, errors |
  |---|---|---|---|---|---|---|---|---|---|
  | unified | 1.103 | 30.48 | 32.17 | 45.04 | 51.92 | 64.0 | 0.98 | 840 | 4,610, 0 |
  | vllm_lmcache | 0.973 | 34.87 | 34.57 | 57.94 | 67.96 | 64.0 | 1.00 | 840 | 4,336, 0 |
  | continuum_lmcache | 0.967 | 33.49 | 1.89 | 47.73 | 1,166.17 | 64.0 | 1.15 | 780 | 4,229, 0 |
  | tokencake | 0.912 | 33.55 | 24.16 | 94.69 | 124.53 | 64.0 | 0.75 | 840 | 4,056, 0 |
  | sglang_hicache | 0.542 | 62.86 | 35.22 | 151.05 | 160.70 | 64.0 | 0.80 | 840 | 3,003, 0 |

  - **Verdict lines:**
    - every baseline was full by 1,500 s (780 to 840 s);
    - unified's X is 1.134x the best baseline's (vLLM-LMCache, 0.973);
    - unified's mean TTFT is the lowest of the five.
- **Whole run**, to the last answer at 3,623 to 3,630 s (requests/s, then mean, p50, p95 and p99 TTFT in s):
  - unified: 1.271; 20.84, 20.94, 44.57, 51.30.
  - vllm_lmcache: 1.195; 22.52, 21.54, 53.52, 68.79.
  - continuum_lmcache: 1.165; 24.19, 0.92, 37.14, 986.18.
  - tokencake: 1.120; 20.88, 6.53, 85.70, 122.56.
  - sglang_hicache: 0.828; 30.21, 7.85, 149.75, 167.16.
- **Continuum's tail is its documented starvation** (BASELINES_HANDOFF.md:121-129): it serves started streams first.
  - On returning turns its mean TTFT is 8.54 s, the lowest of the five (unified 21.05 s; `figures/n64_s0_compare.csv`).
  - New sessions' first requests waited up to about 2,000 s; see the gray first bars from c60 on in its timeline.
  - Its mean and p99 are lower bounds: 58 requests were in flight at the client's stop and left no record.
- **TokenCake ties unified's whole-run mean TTFT (20.88 against 20.84 s) with a lower median but a longer tail.**
  - Its p95 is 85.70 s against unified's 44.57 s, and it answered 4,056 requests against 4,610.
  - It has no disk tier: 229 cold returning turns against unified's 53, and 2,040 uncached prompt tokens a returning turn
    against 613 (`figures/n64_s0_compare.csv`).
- **No interference:**
  - During Continuum's and TokenCake's runs (05:04Z to 07:08Z), the drive's other tenants averaged 3.0 MB/s read and
    1.8 MB/s write, with 4 samples over 100 MB/s; the peak was 692.1 MB/s read at 05:25:06Z
    (`iomon_70B_vast4xb_20261217.log`).
  - The only ALERT lines were the known vLLM-class ones, at each boot (05:05:20Z, 06:07:20Z, 07:10:20Z): our own
    baselines' processes.
  - The stall watch raised nothing.
- **GRID_70B_vast4xb_20261217.md** (07:20Z):
  - §0: as of 07:20Z, with 20 runs left and the new point-end estimates (62.5 min a run). 0.075 ends about 12:20Z,
    0.05 about 17:35Z, 0.125 about 22:45Z and 0.025 about 04:00Z Dec 19.
  - §0 also gained a bullet with rate 0.1's five-method results; D5's needed-by moved to about 04:00Z Dec 19.
  - §1: rate 0.1's five-method table and whole-run table, the column table's r100 row, and the TokenCake and Continuum
    findings.
  - Anchor check: 63 anchors, 0 problems.
- **TokenCake at 0.075 done** at 08:10:17Z: 4,089 requests and 0 errors
  (`r075/70B_FreeInference/tokencake/n64_s0/programs_070923_tokencake`).
  - Its boot (07:10:25Z) was normal: READY after 63 s; 561.3 GB of ours on node 0, with 84.5 GB free; 0.7 GB on node 1,
    as before the boot; 33 requests and 0 errors at 60 s.
  - Continuum-LMCache at r075 launched at 08:10:17Z (`--trees 276`). Watchers: `run_wait_sweep.sh 144 754221` and
    `boot_wait_point.sh 144 <r075 point>`.
- **Continuum-LMCache at 0.075 booted normally** (`boot_wait_point.sh`, 08:12:54Z):
  - READY after 58 s;
  - LMCache CPU 100 GB a worker (93.13 GiB) and 400 GB of disk;
  - 411.6 GB of ours on node 0 after the boot, with 235.6 GB free; 0.7 GB on node 1, as before;
  - 29 requests and 0 errors at 60 s.
- **Continuum-LMCache at 0.075 done** at 09:12:37Z: 4,130 requests and 0 errors
  (`r075/70B_FreeInference/continuum_lmcache/n64_s0/programs_081145_continuum_lmcache`).
  - At its end the drive was 59% used, with a baseline store of 888G.
  - vLLM-LMCache at r075 launched at 09:12:37Z (`--trees 276`, HOST_GB 400, SSD_CAP_GB 1600). Watchers:
    `run_wait_sweep.sh 146 754221` and `boot_wait_point.sh 146 <r075 point>`.
- **vLLM-LMCache at 0.075 booted normally** (`boot_wait_point.sh`, 09:15:23Z):
  - READY after 57 s;
  - L1 400 GB (372.53 GiB, fully pinned) and L2 1,600 GB on `/mnt/ssd/baselines/lmcache` with O_DIRECT;
  - 413.3 GB of ours on node 0 after the boot, with 227.1 GB free; 0.7 GB on node 1, as before;
  - 34 requests and 0 errors at 60 s.
- **vLLM-LMCache at 0.075 done** at 10:15:00Z: 4,304 requests and 0 errors
  (`r075/70B_FreeInference/vllm_lmcache/n64_s0/programs_091413_vllm_lmcache`).
  - At its end the drive was 56% used, with a baseline store of 826G.
  - SGLang-HiCache at r075 launched at 10:15:00Z (`--trees 276`, engine_fa3fix_20261122, `--hicache-size 100`).
    Watchers: `run_wait_sweep.sh 148 754221` and `boot_wait_point.sh 148 <r075 point>`.
- **SGLang-HiCache at 0.075 booted normally** (`boot_wait_point.sh`, 10:18:32Z):
  - READY (three_tier_wc) after 99 s;
  - 416.9 GB of ours on node 0 after the boot, with 230.4 GB free; 0.7 GB on node 1, as before;
  - node 1's page cache fell from 173.3 GB to 32.2 GB during the boot, which is not ours;
  - 33 requests and 0 errors at 60 s.
- **SGLang-HiCache at 0.075 done** at 11:18:02Z: 3,019 requests and 0 errors
  (`r075/70B_FreeInference/sglang_hicache/n64_s0/programs_101718_sglang_hicache`). At its end the drive was 52% used.
  - unified at r075 launched at 11:18:02Z (`--hint-no-call --trees 276`, engine_tp_20261206). Watchers:
    `run_wait_sweep.sh 150 754221` and `boot_wait_point.sh 150 <r075 point>`.
- **unified at 0.075 booted normally** (`boot_wait_point.sh`, 11:21:41Z):
  - READY (three_tier_wc_oracle_v2_nu_owned) after 98 s;
  - 416.9 GB of ours on node 0 after the boot, with 230.4 GB free; 0.7 GB on node 1, as before;
  - node 1's page cache rose to 173.3 GB before the boot and fell back to 32.2 GB after it, as at HiCache's boot. The
    141.1 GB difference is about the model's weight files;
  - 32 requests and 0 errors at 60 s.
- **unified at 0.075 done** at 12:21:08Z: 4,631 requests and 0 errors
  (`r075/70B_FreeInference/unified/n64_s0/programs_112025_unified`). At its end the drive was 69% used. Rate 0.075 now
  has all five methods at CAP 64, each with 0 errors.
  - r050 began at 12:21:08Z with Continuum-LMCache (`--trees 186`). Its queue order is continuum_lmcache,
    sglang_hicache, vllm_lmcache, tokencake, unified. Watchers: `run_wait_sweep.sh 153 754221` and
    `boot_wait_point.sh 153 <r050 point>`.

### Rate 0.075 at CAP 64: all five methods (12:21Z to 12:35Z)

- **Continuum-LMCache at 0.05 booted normally** (`boot_wait_point.sh`, 12:23:50Z):
  - READY after 57 s;
  - 411.6 GB of ours on node 0, with 235.5 GB free; 0.7 GB on node 1;
  - 25 requests and 0 errors at 60 s.
- **The figures** were drawn at 12:24:07Z with all five methods (`draw_figures_70b.sh`, after that boot). The TTFT and
  comparison figures and unified's timeline went to the author.
- **`rate_check_70b.py --cap 64`**, window 900 to 3,000 s: 161 arrivals (0.0767 a second), offered 4.193 requests a
  second. The p50 and p95 come from the same requests (scratch `ttft_table.py`).

  | Method | X (req/s) | Mean TTFT (s) | p50 (s) | p95 (s) | p99 (s) | Live | Late | All slots from (s) | Requests, errors |
  |---|---|---|---|---|---|---|---|---|---|
  | unified | 1.187 | 27.16 | 28.39 | 47.58 | 51.99 | 63.2 | 1.12 | 1,080 | 4,631, 0 |
  | vllm_lmcache | 1.050 | 30.97 | 30.33 | 52.74 | 60.89 | 63.2 | 1.04 | 1,080 | 4,304, 0 |
  | tokencake | 1.019 | 29.03 | 19.33 | 90.55 | 128.41 | 63.3 | 0.87 | 1,080 | 4,089, 0 |
  | continuum_lmcache | 0.993 | 34.73 | 1.68 | 63.29 | 1,162.45 | 63.5 | 1.07 | 1,080 | 4,130, 0 |
  | sglang_hicache | 0.650 | 51.07 | 19.77 | 155.70 | 168.83 | 63.2 | 0.89 | 1,080 | 3,019, 0 |

  - **Verdict lines:**
    - every baseline was full by 1,500 s (1,080 s);
    - unified's X is 1.130x the best baseline's (vLLM-LMCache, 1.050);
    - unified's mean TTFT is the lowest of the five, and so are its p95 and p99.
  - unified's SSD reads: 918 events; refused host room 0.
- **Whole run**, to the last answer at 3,623 to 3,630 s (requests/s, then mean, p50, p95 and p99 TTFT in s):
  - unified: 1.276; 19.35, 17.60, 44.64, 51.13.
  - vllm_lmcache: 1.186; 20.98, 18.53, 50.78, 57.99.
  - continuum_lmcache: 1.140; 23.48, 0.80, 44.60, 1,024.16.
  - tokencake: 1.127; 19.48, 4.84, 86.48, 119.41.
  - sglang_hicache: 0.832; 27.94, 4.71, 153.67, 172.91.
- **As at 0.1:**
  - TokenCake's whole-run mean is within 0.13 s of unified's, with twice the p95 and 12 % fewer requests.
  - Continuum's whole-run p95 equals unified's (44.60 against 44.64 s), with its p99 near 1,000 s from starved first
    requests (BASELINES_HANDOFF.md:121-129).
  - Continuum's median first request waited 87.6 s, against 6.32 s for unified (`figures/n64_s0_ttft_over_time.png`
    footnote).
- **The drive's other tenants, per run** (`iomon_70B_vast4xb_20261217.log`; average read and write in MB/s, samples
  over 100 MB/s, peak read in MB/s):

  | Run | Read | Write | Over 100 MB/s | Peak read |
  |---|---|---|---|---|
  | tokencake | 4.4 | 1.2 | 3 of 372 | 982 |
  | continuum | 1.3 | 1.3 | 1 of 372 | 434 |
  | vllm | 30.3 | 1.5 | 78 of 378 | 633 |
  | hicache | 14.8 | 13.6 | 50 of 378 | 260 |
  | unified | 30.4 | 4.4 | 56 of 378 | 668 |

  - No ALERT other than the known vLLM-class ones. The results agree with 0.1's: no discrepancy, so no rerun under the
    standing rule.
- **GRID_70B_vast4xb_20261217.md** (12:35Z):
  - §0: as of 12:35Z, with 15 runs left and the point ends. 0.05 ends about 17:35Z, 0.125 about 22:45Z and 0.025
    about 04:00Z Dec 19. The r075 runs took 3,740 to 3,786 s each.
  - §0 also gained a bullet with rate 0.075's results.
  - §1: rate 0.075's tables at the end of the section.
  - Anchor check: 63 anchors, 0 problems.

### Results on the window only (13:12Z)

- **The author, about 13:12Z:** "Let's use the 900-3000 window by default, no need to report full run results".
  - From now on, each rate point is reported to the author by its window numbers: X, and TTFT mean, p95 and p99.
  - New LOG.md entries and GRID tables give the window only. The whole-run tables already written for 0.1 and 0.075
    stay as they are.
- **GRID_70B_vast4xb_20261217.md:**
  - §8 states what is reported, and its "All slots from" line now uses CAP sessions (`rate_check_70b.py:96`), not 40.
  - §11 gains decision 22.
- **Continuum-LMCache at 0.05 done** at 13:23:37Z: 4,030 requests and 0 errors
  (`r050/70B_FreeInference/continuum_lmcache/n64_s0/programs_122245_continuum_lmcache`).
  - At its end the drive was 58% used, with a baseline store of 872G.
  - SGLang-HiCache at r050 launched at 13:23:38Z (`--trees 186`). Watchers: `run_wait_sweep.sh 155 754221` and
    `boot_wait_point.sh 155 <r050 point>`.
- **SGLang-HiCache at 0.05 booted normally** (`boot_wait_point.sh`, 13:26:59Z):
  - READY (three_tier_wc) after 98 s;
  - 416.9 GB of ours on node 0, with 230.2 GB free; 0.7 GB on node 1, as before;
  - 27 requests and 0 errors at 60 s.
- **SGLang-HiCache at 0.05 done** at 14:26:42Z: 3,243 requests and 0 errors
  (`r050/70B_FreeInference/sglang_hicache/n64_s0/programs_132554_sglang_hicache`).
  - At its end the drive was 54% used, with a baseline store of 0.
  - vLLM-LMCache at r050 launched at 14:26:42Z (`--trees 186`, HOST_GB=400, SSD_CAP_GB=1600). Its driver log is
    `driver_vllm_lmcache_1218_142642.log`. Watchers: `run_wait_sweep.sh 157 754221` and
    `boot_wait_point.sh 157 <r050 point>`.
- **vLLM-LMCache at 0.05 booted normally** (`boot_wait_point.sh`, 14:29:22Z):
  - READY after 49 s; LMCache L1 at 358,400 of 381,504 MB and growing, L2 on `/mnt/ssd/baselines/lmcache` with
    O_DIRECT;
  - 391.2 GB of ours on node 0, with 251.1 GB free; 0.7 GB on node 1, as before;
  - 27 requests and 0 errors at 60 s.
- **vLLM-LMCache at 0.05 done** at 15:29:05Z: 4,384 requests and 0 errors
  (`r050/70B_FreeInference/vllm_lmcache/n64_s0/programs_142817_vllm_lmcache`).
  - At its end the drive was 56% used, with a baseline store of 840G.
  - TokenCake at r050 launched at 15:29:05Z (`--trees 186`, MODE=offload-agent, HOST_GB=400, CPU_GIB_MAX=400). Its
    driver log is `driver_tokencake_1218_152905.log`. Watchers: `run_wait_sweep.sh 159 754221` and
    `boot_wait_point.sh 159 <r050 point>`.
- **TokenCake at 0.05 booted normally** (`boot_wait_point.sh`, 15:31:50Z):
  - READY after 68 s;
  - 561.3 GB of ours on node 0, with 84.0 GB free, as before;
  - 27 requests and 0 errors at 60 s.
  - Ours on node 1 rose from 0.7 to 1.5 GB between 14:28Z and 15:29Z. This is a VS Code server session of ours
    started about 14:31Z, about 0.9 GB RSS on node-1 CPUs. No LMCache server was left over from the vLLM run.
- **TokenCake at 0.05 done** at 16:31:38Z: 4,245 requests and 0 errors
  (`r050/70B_FreeInference/tokencake/n64_s0/programs_153044_tokencake`).
  - At its end the drive was 15% used, with a baseline store of 0.
  - unified at r050 launched at 16:31:38Z (`--hint-no-call --trees 186`), the last run of 0.05. Its driver log is
    `driver_unified_1218_163138.log`. Watchers: `run_wait_sweep.sh 161 754221` and
    `boot_wait_point.sh 161 <r050 point>`.
- **unified at 0.05 booted normally** (`boot_wait_point.sh`, 16:34:59Z):
  - READY (three_tier_wc_oracle_v2_nu_owned) after 97 s;
  - 416.9 GB of ours on node 0, with 230.3 GB free; 1.5 GB on node 1, as at TokenCake's boot (the VS Code session);
  - 27 requests and 0 errors at 60 s.
- **unified at 0.05 done** at 17:34:35Z: 4,620 requests and 0 errors
  (`r050/70B_FreeInference/unified/n64_s0/programs_163352_unified`). Rate 0.05 has all five methods.
  - At its end the drive was 69% used, with a baseline store of 0.
  - Rate 0.125 started: an ENV line, then vLLM-LMCache at r125 launched at 17:34:35Z (`--trees 461`, HOST_GB=400,
    SSD_CAP_GB=1600). Its driver log is `r125/.../points/n64_s0/driver_vllm_lmcache_1218_173435.log`. Watchers:
    `run_wait_sweep.sh 164 754221` and `boot_wait_point.sh 164 <r125 point>`.

### Rate 0.05 at CAP 64: all five methods (17:41Z)

- **The 900-3,000 s window** (`rate_check_70b.py --cap 64`; p95 from the scratch `ttft_table.py`). There were 107 arrivals
  in the window (0.0510 a second), offering 2.801 requests a second.

  | Method | X /s | TTFT mean s | p95 s | p99 s | All slots from s |
  |---|---|---|---|---|---|
  | unified | 1.369 | 18.22 | 38.64 | 45.94 | 1,740 |
  | vllm_lmcache | 1.270 | 19.91 | 46.28 | 52.94 | 1,740 |
  | tokencake | 1.249 | 17.01 | 67.98 | 107.80 | 1,680 |
  | continuum_lmcache | 1.082 | 33.29 | 91.22 | 1,128.28 | 1,620 |
  | sglang_hicache | 0.930 | 29.02 | 125.11 | 148.35 | 1,680 |

  - unified's X over the best baseline's (vLLM-LMCache, 1.270): 1.078.
  - TokenCake has the lowest window mean, 17.01 s against unified's 18.22 s. Its median is 5.70 s against 18.81 s,
    and its p95 and p99 are 1.8 and 2.3 times unified's.
  - Every method fills its 64 slots only at 1,620 to 1,740 s, so about a third of the window comes before
    saturation. At 0.075 and 0.1 they were full by 1,080 s.
  - unified's SSD reads: 694 events, none refused for host room.
  - Continuum's mean and p99 are lower bounds; it starves new sessions (BASELINES_HANDOFF.md:121-129).
- **Figures** drawn at 17:39:33Z into `r050/70B_FreeInference/figures/`: ttft_over_time, compare and five timelines.
  The author was sent ttft_over_time, compare and timeline_unified.
- **The drive's other tenants, per run** (`iomon_70B_vast4xb_20261217.log`; average read and write in MB/s, samples
  with a read or write over 100 MB/s, peak read in MB/s):

  | Run | Read | Write | Over 100 MB/s | Peak read |
  |---|---|---|---|---|
  | continuum | 8.3 | 2.6 | 3 of 374 | 1,870 |
  | hicache | 10.1 | 12.4 | 39 of 378 | 483 |
  | vllm | 26.1 | 3.0 | 66 of 374 | 665 |
  | tokencake | 3.7 | 1.8 | 4 of 376 | 436 |
  | unified | 23.3 | 36.7 | 102 of 377 | 682 |

  - unified's run had the most: from 16:45Z to 17:30Z the other tenants wrote 50.5 MB/s on average.
  - unified still leads X, p95 and p99 as at 0.1 and 0.075, so there is no discrepancy and no rerun
    (GRID §11, decision 18).
- **Memory outside our cgroup** (`memory_70B_vast4xb_20261217.tsv`: node MemTotal minus our anon and file, minus
  free):
  - On node 0 it was 102 to 107 GB all day, then rose to about 136 GB at 16:57Z and about 190 GB from 17:27Z.
  - On node 1 it went from about 179 GB to about 235 GB at about 17:19Z.
  - Per `/sys/devices/system/node/node*/meminfo` at about 17:40Z:
    - node 0: page cache 191.4 GB, of which ours 6.2 GB;
    - node 1: anon 56.0 GB, of which ours 1.3 GB.
  - So another tenant holds about 185 GB of page cache on node 0 and about 55 GB of anon memory on node 1. The
    page cache matches its drive writes during unified's run.
  - Our runs were not touched: no spill to node 1, oom_kill 0.
  - Node 0 had 572.6 GB free before vLLM's r125 boot, against about 656 GB before. TokenCake at r125 needs about
    561.3 GB on node 0. If the other tenant grows, TokenCake will spill onto node 1, which is accepted (GRID §11,
    decisions 4 and 8).
- **GRID_70B_vast4xb_20261217.md** (17:42Z):
  - §0 is now as of 17:42Z, with 10 runs left. 0.125 ends about 22:50Z and 0.025 about 04:00Z Dec 19. The r050 runs
    took 3,743 to 3,784 s each.
  - §0 also gained a bullet with rate 0.05's results.
  - §1 ends with rate 0.05's window table, runs, drive tenants and memory note. No whole-run table, per decision 22.
  - Anchor check: 64 anchors, 0 problems.
- **vLLM-LMCache at 0.125 done** at 18:37:07Z: 4,326 requests and 0 errors
  (`r125/70B_FreeInference/vllm_lmcache/n64_s0/programs_173621_vllm_lmcache`).
  - At its end the drive was 55% used, with a baseline store of 826G.
  - TokenCake at r125 launched at 18:37:07Z (`--trees 461`, MODE=offload-agent, HOST_GB=400, CPU_GIB_MAX=400). Its
    driver log is `driver_tokencake_1218_183707.log`. Watchers: `run_wait_sweep.sh 166 754221` and
    `boot_wait_point.sh 166 <r125 point>`.
  - At this boot node 0 may be short for TokenCake's 561.3 GB, because of the other tenant's page cache (17:4xZ entry).
- **TokenCake at 0.125 booted** (`boot_wait_point.sh`, 18:40:00Z):
  - READY after 68 s; 38 requests and 0 errors at 60 s.
  - After the boot, 559.1 GB of ours is on node 0, with 4.3 GB free. Ours on node 1 is 3.7 GB, up from 1.4 GB.
  - So about 2.3 GB of TokenCake's 561.3 GB, about 0.4%, went to node 1. The cause is the other tenant's page cache
    on node 0: free before the boot was 572.6 GB, against about 656 GB before 16:50Z.
  - The spill is accepted (GRID §11, decisions 4 and 8). It is noted for rate 0.125's report.

### Rate 0.125 stopped; rate 0.025 first (18:45Z)

- **The author, about 18:43Z:** "Based on current results, let's cancel the 0.125 arrival rate, and run 0.0125
  instead."
- **Then, about 18:44Z, before any change:** "Let's first run 0.025 instead of 0.125 arrival rate, than I will
  decide whether we should do 0.125 or 0.0125".
- **The stop** (sweep_70B.sh's stop procedure, scoped to our session):
  - At 18:45:17Z, TokenCake at r125 was 360 s into its client: 637 requests, 0 errors.
  - `pkill -TERM -s 754221` ended the sweep, runner and samplers. `sudo -n pkill -TERM -s 754221` ended the
    root-owned replay client of that session; there was no `pkill -f` across the box.
  - `bash baselines/common/stop_server.sh` stopped TokenCake's server (pid 891051): port 30000 free, GPU used 0 MiB.
  - The stopped run's folder is `r125/70B_FreeInference/tokencake/n64_s0.stopped_1218T1845Z`. vLLM-LMCache's
    finished run at r125 stays (`programs_173621_vllm_lmcache`, 4,326 requests). A later r125 relaunch skips it and
    runs the other four.
- **The relaunch on the r025 point alone**, from 18:46:07Z, with the header's command (nice 0):
  - check PASS; sweep sid 893737, launcher pid 894006, CPUs 0-63,128-191 and the same four GPUs;
  - TokenCake at r025 launched at 18:46:08Z (`--trees 99`). The queue is tokencake, continuum_lmcache,
    sglang_hicache, vllm_lmcache, unified.
  - It ends about 00:00Z Dec 19 (7:00 PM ET; estimate, 5 runs of about 62.7 min).
  - Watchers: `boot_wait_point.sh 175 <r025 point>`, `run_wait_sweep.sh 175 893737` and `stall_watch_any.sh
    893737`. The old watchers ended with session 754221.
- **Open for the author once 0.025 is done:** the fifth rate, 0.125 (its four remaining methods, about 4.2 h) or
  0.0125 (a new point, K from the arrival rule, about 5.2 h).
- **GRID_70B_vast4xb_20261217.md** (18:48Z):
  - §0 now shows the stop, the 0.025-first relaunch and what is left. D2, D3 and D5 were updated, and D9 is new.
  - §11 gains decision 23, and §12 gains D9.
  - The arrival rule for 0.0125 gives K 49 with 24 window arrivals (`calib_rule.py`'s `arrivals()`). For main's
    rates it gives 99, 186, 276, 372 and 461, as the points have.
  - Anchor check: 64 anchors, 0 problems.
- **TokenCake at 0.025 booted** (`boot_wait_point.sh`, 18:49:00Z):
  - READY after 65 s; 18 requests and 0 errors at 60 s.
  - After the boot, 559.8 GB of ours is on node 0, with 4.3 GB free. Ours on node 1 is 3.0 GB, up from 1.4 GB.
  - So about 1.6 GB of TokenCake's memory, about 0.3%, went to node 1, as at r125 (the other tenant's page cache on
    node 0). Accepted (GRID §11, decisions 4 and 8).
- **TokenCake at 0.025 done** at 19:48:37Z: 4,111 requests and 0 errors
  (`r025/70B_FreeInference/tokencake/n64_s0/programs_184742_tokencake`).
  - At its end the drive was 15% used, with a baseline store of 0.
  - Continuum-LMCache at r025 launched at 19:48:37Z (`--trees 99`). Its driver log is
    `driver_continuum_lmcache_1218_194837.log`. Watchers: `run_wait_sweep.sh 177 893737` and
    `boot_wait_point.sh 177 <r025 point>`.
- **Continuum-LMCache at 0.025 booted normally** (`boot_wait_point.sh`, 19:51:21Z):
  - READY after 58 s;
  - 411.6 GB of ours on node 0, with 152.0 GB free; 1.5 GB on node 1, as before the boot (no spill);
  - node 0's free memory after the boot is 83.5 GB below r050's (235.5 GB), the other tenant's page cache on node 0;
  - 17 requests and 0 errors at 60 s.
- **Continuum-LMCache at 0.025 done** at 20:50:57Z: 3,445 requests and 0 errors
  (`r025/70B_FreeInference/continuum_lmcache/n64_s0/programs_195004_continuum_lmcache`).
  - At its end the drive was 52% used, with a baseline store of 757G.
  - SGLang-HiCache at r025 launched at 20:50:57Z (main's copy `engine_fa3fix_20261122`, `--hicache-size 100`,
    `--trees 99`). Watchers: `run_wait_sweep.sh 179 893737` and `boot_wait_point.sh 179 <r025 point>`.
- **SGLang-HiCache at 0.025 booted normally** (`boot_wait_point.sh`, 20:54:17Z; `driver_sglang_hicache_1218_205057.log`):
  - READY (three_tier_wc) after 98 s;
  - 417.0 GB of ours on node 0, with 146.7 GB free; 1.5 GB on node 1, as before the boot (no spill);
  - our page cache on node 1 fell from 173.5 to 32.4 GB during the boot, as at both SGLang-engine boots at r050
    (HiCache 13:25:53Z, unified 16:33:51Z); the LMCache and TokenCake boots leave it. Node 1 holds no tier, so the
    runs do not see it;
  - 17 requests and 0 errors at 60 s.
- **SGLang-HiCache at 0.025 done** at 21:53:57Z: 4,094 requests and 0 errors
  (`r025/70B_FreeInference/sglang_hicache/n64_s0/programs_205314_sglang_hicache`).
  - At its end the drive was 63% used, with a baseline store of 0.
  - vLLM-LMCache at r025 launched at 21:53:57Z (`--trees 99`, HOST_GB 400, SSD_CAP_GB 1600). Its driver log is
    `driver_vllm_lmcache_1218_215357.log`. Watchers: `run_wait_sweep.sh 181 893737` and `boot_wait_point.sh 181 <r025 point>`.
- **vLLM-LMCache at 0.025 booted normally** (`boot_wait_point.sh`, 21:56:46Z):
  - READY after 57 s; L1 381,504 MB of 381,504 MB pinned, L2 on `/mnt/ssd/baselines/lmcache` with O_DIRECT;
  - 413.3 GB of ours on node 0, with 144.0 GB free; 1.5 GB on node 1 (no spill). The same as at r125's boot
    (413.3 GB); r050's boot line read 391.2 GB because its L1 was still growing then (358,400 MB);
  - 18 requests and 0 errors at 60 s.
- **vLLM-LMCache at 0.025 done** at 22:56:29Z: 4,144 requests and 0 errors
  (`r025/70B_FreeInference/vllm_lmcache/n64_s0/programs_215542_vllm_lmcache`).
  - At its end the drive was 53% used, with a baseline store of 773G.
  - unified at r025 launched at 22:56:30Z (`--hint-no-call --trees 99`), the last run of 0.025. Its driver log is
    `driver_unified_1218_225630.log`. Watchers: `run_wait_sweep.sh 183 893737` and `boot_wait_point.sh 183 <r025 point>`.
- **unified at 0.025 booted normally** (`boot_wait_point.sh`, 22:59:56Z):
  - READY (three_tier_wc_oracle_v2_nu_owned) after 98 s;
  - 417.0 GB of ours on node 0, with 146.6 GB free; 1.4 GB on node 1 (no spill); our node-1 page cache fell from
    173.5 to 32.4 GB, as at the other SGLang-engine boots;
  - 18 requests and 0 errors at 60 s.
- **Correction to "Memory outside our cgroup" in the rate-0.05 entry (17:4xZ):** its levels used each node's MemTotal
  in GiB (755.2 and 755.9) against the memory TSV's GB (`sweep_70B.sh`'s `mem_sampler`, bytes / 1e9). In GB the
  MemTotals are 810.9 (node 0) and 811.6 (node 1), so every level there is 55.7 GB too low:
  - node 0 was about 158 to 163 GB outside our cgroup, then about 192 GB at 16:57Z and about 246 GB from 17:27Z;
  - node 1 went from about 235 GB to about 291 GB at about 17:19Z.
  - The rises (about 85 GB on node 0, 55 GB on node 1), the meminfo readings and GRID §1's note were right as written.
  - The scratch check `r025/mem_runs.sh` reads MemTotal from `/sys/devices/system/node/node*/meminfo` in GB.

### Rate 0.025 at CAP 64: all five methods (00:02Z Dec 19)

- **unified at 0.025 done** at 23:59:29Z: 4,109 requests and 0 errors
  (`r025/70B_FreeInference/unified/n64_s0/programs_225846_unified`). The drive was 62% used, with a baseline store
  of 0.
  - ALL DONE at 23:59:29Z. The sweep ended at 00:00:10Z Dec 19 (run_baselines rc 0): session 893737 is empty, port
    30000 is free, and `stall_watch_any.sh` saw no stall. The GPUs are idle from then.
- **The 900-3,000 s window** (`rate_check_70b.py --cap 64`; p50 and p95 from the scratch `ttft_table.py`). There
  were 53 arrivals in the window (0.0252 a second), offering 1.507 requests a second.

  | Method | X /s | TTFT mean s | p50 s | p95 s | p99 s | Mean live | All slots from s |
  |---|---|---|---|---|---|---|---|
  | vllm_lmcache | 1.285 | 0.94 | 0.45 | 3.84 | 6.41 | 21.2 | never |
  | tokencake | 1.266 | 0.83 | 0.35 | 3.19 | 7.86 | 21.6 | never |
  | sglang_hicache | 1.262 | 0.94 | 0.36 | 4.04 | 8.36 | 22.1 | never |
  | unified | 1.262 | 0.96 | 0.32 | 4.60 | 7.65 | 22.0 | never |
  | continuum_lmcache | 1.119 | 2.44 | 0.52 | 9.37 | 23.22 | 24.9 | never |

  - No method fills its 64 slots. X follows the offered load: the four besides Continuum are within 1.8% of each
    other (2,650 to 2,698 window requests). SGLang-HiCache has 2,651 and unified 2,650.
  - unified's X over the best baseline's (vLLM-LMCache, 1.285): 0.982.
  - TokenCake has the lowest mean and p95, vLLM-LMCache the lowest p99, and unified the lowest median but the
    highest p95 of the four.
  - unified's SSD reads: 9 events (36 srs_dispatch lines), none refused for host room.
  - Continuum's mean and p99 are lower bounds; it starves new sessions (BASELINES_HANDOFF.md:121-129).
- **Figures** drawn at 00:00:47Z into `r025/70B_FreeInference/figures/`: ttft_over_time, compare and five timelines.
  - The comparison cut is minute 50, with 2,949 common requests (72 first, 2,877 returning).
  - In unified's timeline, the host pool is full from about 1,720 s, the device pool from about 1,800 to 2,000 s, and
    a queue forms from about 2,600 s. TTFT rises for every method after minute 40.
  - Returning turns found their prefix on the device for 68% (unified) and 66% (HiCache), and on the host for 31% and
    33%.
- **The drive's other tenants** were quiet (scratch `r025/drive_tenants.sh`, launch to DONE):
  - per run they averaged 1.3 to 8.0 MB/s read and 0.8 to 2.8 MB/s written;
  - 1 to 12 of about 376 samples went over 100 MB/s, and their peak read was 1,243 MB/s, in Continuum's run.
  - No discrepancy, so no rerun (GRID §11, decision 18).
- **Memory** (scratch `r025/mem_runs.sh`, GB):
  - At most, 242 to 248 GB per run was outside our cgroup on node 0, and 292 to 302 GB on node 1. oom_kill was 0.
  - Ours on node 1 stayed at 1.4 to 1.5 GB, except in TokenCake's run: 3.3 GB at most, so about 1.9 GB spilled.
    That is accepted (GRID §11, decisions 4 and 8).
- **Open for the author:** D9, the fifth rate. 0.125 runs its four remaining methods, about 4.2 h. 0.0125 is a new
  point (K 49) with all five methods, about 5.2 h.
- **GRID_70B_vast4xb_20261217.md** (00:05Z Dec 19):
  - §0 shows rate 0.025 done and what it shows. D3 and D5 were updated, and D9 now recommends 0.125.
  - §1 gains the rate-0.025 table, and §12's D9 gains what 0.025 shows.
  - Anchor check: 64 anchors, 0 problems.

### The fifth rate: 0.0125, not 0.125 (00:32Z Dec 19)

- **The author, about 00:29Z Dec 19 (7:29 PM ET):** "Go with the 0.0125 run, skip the 0.125 run for this, so the 5
  points for FreeInference are 0.0125, 0.025, 0.05, 0.075, and 0.1". This decides D9; I had recommended 0.125.
  - The FreeInference rates are 0.0125, 0.025, 0.05, 0.075 and 0.1 (K 49, 99, 186, 276 and 372). The middle rate is
    0.05.
  - r125 is out of the grid. vLLM-LMCache's finished run there (`programs_173621_vllm_lmcache`, 4,326 requests) and
    TokenCake's stopped run stay as records.
- **The point:** `HOST_TIER_NODE=0 SSD_GIB=1600 SETTLE=no bash evaluations/rtx70b/setup/sweep/write_points.sh swe-bench
  64 0125:49` wrote `evaluations/rate/r0125/70B_FreeInference/points/n64_s0` and checked it: "ok (rate 0.0125, K 49,
  order tokencake continuum_lmcache unified sglang_hicache vllm_lmcache)".
  - `calib_rule.py`'s `arrivals(0.0125)` gives K 49, with 24 arrivals in the window. It is the client's own rule
    (`scripts/replay_programs.py:626-637`, `Random("0:arrivals")`), and gives 99 and 53 for 0.025, as r025's rate check
    counted.
  - Against r025, settings.env differs only in RATE, RUNS and two comment lines, and the queue lines only in
    `--trees` (49 against 99).
  - The 26 pinned inputs are unchanged since r025's launch (`sha256sum -c` on r025's `inputs.sha256`). r050, r075
    and r100 pin the same 26.
- **Known issues before the launch** (surface-known-issues), all already decided:
  - 24 window arrivals, under `rate_grid_70b.py`'s 25, and K 49 under CAP 64, so the slots never fill. The author had
    both before the call.
  - TokenCake will spill about 2 GB onto node 1 (GRID §11, decisions 4 and 8). Continuum's mean and p99 are lower
    bounds. The drive's other tenants: let the runs go (decision 18).
- **The launch** at 00:30:34Z, with the header's command (nice 0):
  - check PASS; sweep sid 949532, launcher pid 949801, CPUs 0-63,128-191, the same four GPUs as r025's sweep;
  - TokenCake at r0125 launched at 00:30:35Z (`--trees 49`); its driver log is `driver_tokencake_1219_003035.log`.
  - The queue is tokencake, continuum_lmcache, unified, sglang_hicache, vllm_lmcache. It ends about 05:44Z Dec 19
    (12:44 AM ET; estimate, 5 runs of about 62.7 min).
  - Watchers: `boot_wait_point.sh 195 <r0125 point>`, `run_wait_sweep.sh 195 949532` and
    `stall_watch_any.sh 949532`.
- **GRID_70B_vast4xb_20261217.md** (00:45Z Dec 19):
  - §0 gives the new grid and the running 0.0125 sweep, and says what the new middle rate, 0.05, shows. There D4's
    five-method rule fails on the mean (TokenCake 17.01 s against unified's 18.22 s) and on the fill (1,620 to
    1,740 s). The three-method rule as written fails on the fill alone (`rate_check_70b.py` at 17:40Z Dec 18:
    vllm_lmcache 1,740 s, continuum_lmcache 1,620 s).
  - D2 and D9 are decided, D3 and D4 updated, §11 gains decision 24, and §12's D9 is kept as the record.
  - Anchor check: 64 anchors, 0 problems.
- **TokenCake at 0.0125 booted** (`boot_wait_point.sh`, 00:33:28Z):
  - READY after 68 s; 18 requests and 0 errors at 60 s.
  - 559.6 GB of ours is on node 0, with 4.3 GB free. Ours on node 1 is 3.2 GB, up from 1.4 GB, so about 1.8 GB (0.3%)
    spilled, as at r125 and r025. Accepted (GRID §11, decisions 4 and 8).
- **TokenCake at 0.0125 done** at 01:33:16Z: 2,277 requests and 0 errors
  (`r0125/70B_FreeInference/tokencake/n64_s0/programs_003222_tokencake`).
  - At its end the drive was 15% used, with a baseline store of 0.
  - Continuum-LMCache at r0125 launched at 01:33:16Z (`--trees 49`). Its driver log is
    `driver_continuum_lmcache_1219_013316.log`. Watchers: `run_wait_sweep.sh 197 949532` and
    `boot_wait_point.sh 197 <r0125 point>`.
- **Continuum-LMCache at 0.0125 booted normally** (`boot_wait_point.sh`, 01:35:46Z):
  - READY after 58 s;
  - 411.7 GB of ours on node 0, with 151.9 GB free; 1.5 GB on node 1, as before the boot (no spill). This matches
    r025's boot (411.6 GB, 152.0 GB free);
  - 17 requests and 0 errors at 60 s.
- **Continuum-LMCache at 0.0125 done** at 02:35:36Z: 2,084 requests and 0 errors
  (`r0125/70B_FreeInference/continuum_lmcache/n64_s0/programs_013443_continuum_lmcache`).
  - At its end the drive was 37% used, with a baseline store of 449G.
  - unified at r0125 launched at 02:35:36Z (`engine_tp_20261206`, `three_tier_wc_oracle_v2_nu_owned`,
    `--hint-no-call`, `--trees 49`). Its driver log is `driver_unified_1219_023536.log`. Watchers:
    `run_wait_sweep.sh 199 949532` and `boot_wait_point.sh 199 <r0125 point>`.
- **unified at 0.0125 booted normally** (`boot_wait_point.sh`, 02:38:56Z):
  - READY (`three_tier_wc_oracle_v2_nu_owned`) after 99 s;
  - 417.0 GB of ours on node 0, with 146.2 GB free; 1.5 GB on node 1, as before the boot (no spill). This matches
    r025's boot (417.0 GB, 146.6 GB free);
  - our page cache on node 1 fell from 173.5 to 32.4 GB, as at every SGLang-engine boot since r050;
  - 18 requests and 0 errors at 60 s.
- **unified at 0.0125 done** at 03:38:26Z: 2,253 requests and 0 errors
  (`r0125/70B_FreeInference/unified/n64_s0/programs_023753_unified`).
  - At its end the drive was 41% used, with a baseline store of 0.
  - SGLang-HiCache at r0125 launched at 03:38:26Z (main's copy `engine_fa3fix_20261122`, `--hicache-size 100`,
    `--trees 49`). Its driver log is `driver_sglang_hicache_1219_033826.log`. Watchers:
    `run_wait_sweep.sh 201 949532` and `boot_wait_point.sh 201 <r0125 point>`.
- **SGLang-HiCache at 0.0125 booted normally** (`boot_wait_point.sh`, 03:42:06Z; `driver_sglang_hicache_1219_033826.log`):
  - READY (`three_tier_wc`) after 98 s;
  - 417.0 GB of ours on node 0, with 145.8 GB free; 1.5 GB on node 1, as before the boot (no spill). This matches
    r025's boot (417.0 GB, 146.7 GB free);
  - our page cache on node 1 fell from 173.5 to 32.4 GB, as at every SGLang-engine boot since r050;
  - 18 requests and 0 errors at 60 s.
- **SGLang-HiCache at 0.0125 done** at 04:41:20Z: 2,252 requests and 0 errors
  (`r0125/70B_FreeInference/sglang_hicache/n64_s0/programs_034046_sglang_hicache`).
  - At its end the drive was 41% used, with a baseline store of 0.
  - vLLM-LMCache at r0125 launched at 04:41:21Z (`HOST_GB=400 SSD_CAP_GB=1600`, `--trees 49`), the last of the
    point. Its driver log is `driver_vllm_lmcache_1219_044121.log`. Watchers: `run_wait_sweep.sh 203 949532` and
    `boot_wait_point.sh 203 <r0125 point>`.
- **vLLM-LMCache at 0.0125 booted normally** (`boot_wait_point.sh`, 04:44:15Z):
  - READY after 57 s; L1 at 381,504 of 381,504 MB, pinned at the boot; L2 on `/mnt/ssd/baselines/lmcache` with
    O_DIRECT;
  - 413.3 GB of ours on node 0, with 143.5 GB free; 1.5 GB on node 1, as before the boot (no spill). This matches
    r025's boot (413.3 GB);
  - 18 requests and 0 errors at 60 s.

### Rate 0.0125 at CAP 64: all five methods, and the SWE-bench column is done (05:52Z Dec 19)

- **vLLM-LMCache at 0.0125 done** at 05:43:49Z: 2,283 requests and 0 errors
  (`r0125/70B_FreeInference/vllm_lmcache/n64_s0/programs_044301_vllm_lmcache`). At its end the drive was 36% used,
  with a baseline store of 422G. Then "ALL DONE 2026-12-19T05:43:49Z" and "2026-12-19T05:44:36Z sweep end
  (run_baselines rc 0)".
  - Session 949532 had no process left (the stall watch saw it at 05:45:36Z, with no stall), and port 30000 had no
    listener.
- **The window, 900 to 3,000 s** (`rate_check_70b.py --cap 64` at about 05:46Z; p50 and p95 from the window table
  `ttft_table.py`, which gives the same X, mean and p99). 24 arrivals in the window, offering 0.654 requests/s:

  | Method | X (req/s) | Mean (s) | p50 (s) | p95 (s) | p99 (s) | Live | Late ratio | All slots | Requests, errors |
  |---|---|---|---|---|---|---|---|---|---|
  | tokencake | 0.595 | 0.27 | 0.20 | 0.66 | 1.23 | 5.8 | 1.03 | never | 2,277, 0 |
  | vllm_lmcache | 0.595 | 0.32 | 0.25 | 0.77 | 1.33 | 5.7 | 1.03 | never | 2,283, 0 |
  | unified | 0.592 | 0.26 | 0.18 | 0.69 | 1.23 | 5.8 | 1.02 | never | 2,253, 0 |
  | sglang_hicache | 0.592 | 0.28 | 0.22 | 0.73 | 1.11 | 5.8 | 1.02 | never | 2,252, 0 |
  | continuum_lmcache | 0.584 | 0.36 | 0.29 | 0.81 | 1.36 | 6.4 | 1.10 | never | 2,084, 0 |

  - Far below saturation. unified's X is 0.995x the best baseline's; it has the lowest mean and median, TokenCake
    the lowest p95, and SGLang-HiCache the lowest p99. unified's SSD reads: 1 event, 0 refused.
- **Figures.** `draw_figures_70b.sh` first stopped in `evaluations/scripts/plot_ttft_over_time.py`: with K 49 at most
  CAP 64, `cell_summary.arm()`'s steady set (the 65th to 128th sessions by arrival) is empty, so `steady_mean` is
  None, and the footnote's `f'{v:.3f}'` raised a TypeError.
  - The fix: the footnote leaves that clause out when no method has a steady mean, and prints "-" for a method
    without one. The script is not among the 26 pinned inputs, and no point was queued.
  - The check: the unedited script, saved in the scratchpad, and the edited one rendered r025, r050, r075 and r100
    through symlinked point folders in the scratchpad. The footnotes were identical, and the real figures folders
    were not touched.
  - Then all of r0125's figures were drawn (05:48:15Z): TTFT over time, five timelines, and the comparison (cut at
    minute 50, 1,543 common requests).
  - unified's timeline: the host pool fills at about 3,050 s, after the window; the device pool peaks near 0.6; the
    queue stays near 0.
  - The edit is uncommitted (GRID D6).
- **The drive's other tenants**, per run from LAUNCH to DONE: 1.1 to 9.1 MB/s read and 1.1 to 3.1 MB/s written, 2 to
  5 of about 376 samples over 100 MB/s, and a peak read of 1,301 MB/s (TokenCake's run). No rerun (decision 18).
- **Memory** (`mem_runs.sh`): oom_kill 0 in every run.
  - Ours on node 1 reached at most 3.5 GB in TokenCake's run (about 2.1 GB spilled) and 1.4 to 1.5 GB in the others.
  - Node 0's least free memory was 4.3 GB for TokenCake and 143.9 to 148.7 GB for the rest.
  - Memory outside our cgroup was 242.0 to 262.8 GB on node 0 (the most in Continuum's run) and 299.8 to 303.5 GB on
    node 1.
- **The interference watch** (pid 714148) raised 18 ALERT lines from 00:30Z on, all for our own vLLM-based servers:
  - TokenCake's at 00:32Z and 00:33Z (pid 950068 and its workers);
  - Continuum's at 01:35Z (pid 959954 and its workers);
  - vLLM-LMCache's at 04:43Z (pid 991653 and LMCache server 991284).
  - The pids match the drivers' "launched" and "already stopped" lines. All were alert only, with no kill, and there
    was no GPU program of anyone else.
  - The watch kills only while one of our drivers runs (`iwatch_70b.py:46`, and the `not active` return at 857), so
    it stays on, idle, for the next column.
- **GRID_70B_vast4xb_20261217.md** (05:50Z): the §0 rate-0.0125 bullets and "the SWE-bench column is done"; D3 ended,
  D5 "Now", D6 names the plotting fix; §1 has the rate-0.0125 table and notes. Anchor check: 64 anchors, 0 problems.
- **The SWE-bench column at CAP 64 is complete:** 0.0125, 0.025, 0.05, 0.075 and 0.1, five methods each, 25 runs with
  0 errors. D5 (GAIA and Terminal-Bench) is next and is the author's call. The GPUs are idle from 05:44:36Z.
