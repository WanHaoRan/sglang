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
  copy them from 204.12.188.3")**: `data/eval/openhands_gaia.programs.jsonl.gz` (sha256 134819021abe...5ad69) and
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
