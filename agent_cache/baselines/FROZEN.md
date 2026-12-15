# Baselines: the frozen configuration

Decided by the author on 2026-12-01. The backend kernels are no one's design, so every system runs the kernels our
SGLang arms run: FlashAttention 3 for attention and Triton fused MoE for the experts. Each baseline then runs one
configuration, its release at its defaults on the shared sizes, frozen for the evaluation. We do not fix or tune the
baselines. Paths are under `/home/wanhr/sglang/agent_cache/` (the box).

## 1. Kernels

| system | engine | attention | MoE | pinned by | campaign 30 ran |
|---|---|---|---|---|---|
| our arms, SGLang + HiCache, stock SGLang | SGLang, `frozen/engine_fa3fix_20261122` | FlashAttention 3 | Triton fused_moe | `--attention-backend fa3` in the queue line; MoE `auto`, which is Triton for an unquantized model (`python/sglang/srt/layers/quantization/unquant.py:979` in that copy) | the same |
| stock vLLM, vLLM + LMCache | vLLM 0.33.0 | FLASH_ATTN, version 3 | TRITON | `--attention-config '{"backend":"FLASH_ATTN","flash_attn_version":3}' --moe-backend triton` | the same: vLLM's own pick on this H200 |
| TokenCake | its vLLM 0.22.0 fork | FLASH_ATTN, version 3 | TRITON | the same two flags | FA3, but **FlashInfer CUTLASS** MoE: vLLM 0.22's own pick |
| Continuum, GPU only and + LMCache | its vLLM 0.10.2 fork | Flash Attention, version 3 | Triton fused_moe | `VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=3`; 0.10.2 has only the Triton path for an unquantized MoE on CUDA, and its venv has no FlashInfer | the same: its own pick (the version is not logged; FA3 is the H200 default and supported in its venv) |

- **Only TokenCake's kernel changed.** Every other campaign 30 arm already ran these kernels, so its record stands
  as the frozen configuration. `MOE_BACKEND=auto` restores TokenCake's campaign 30 kernel.
- **On H200 a pin fails the boot rather than fall back.** vLLM 0.33 and 0.22 raise when the named MoE backend cannot
  run (`model_executor/layers/fused_moe/oracle/unquantized.py`, `_return_or_raise`). vLLM 0.10.2 asserts that the FA
  version it is given is supported. On other GPUs a pin can fall back silently: on compute capability 10 or more,
  vLLM 0.33 turns an FA3 pin into FA4 or FA2 with only a warning (`vllm/v1/attention/backends/fa_utils.py:119-125`
  in its venv). The 70B's row on RTX PRO 6000 gets its own pins and log checks (`../evaluations/EVAL_PLAN.md` §5.8).
- **Each MoE runs its own engine's tuned H200 table** for 128 experts, N = 768: vLLM's
  `fused_moe/configs/E=128,N=768,device_name=NVIDIA_H200.json` in each vLLM build. SGLang's lookup falls back from
  Triton 3.7.1 to its `triton_3_6_0` table.
- **Left at each engine's defaults**, as they are not kernel choices:
  - torch.compile and CUDA graphs (vLLM compiles and captures piecewise graphs; SGLang captures graphs without
    torch.compile);
  - the sampler (every request is greedy, temperature 0);
  - package versions, as each release pins them (§3).

## 2. The frozen arms

`baselines/frozen_queue.txt` holds one line per system in `common/run_baselines.sh`'s format. Copy the lines a
campaign needs into its `queue.txt`. The six baseline lines are campaign 30's, unchanged in text, and the SGLang +
HiCache line is campaign 34's `hicache` server line.

| label | system | configuration |
|---|---|---|
| `hicache` | SGLang + HiCache | arm `three_tier_wc`: 160 GB write-through host pool, nixl SSD store, cleaner at 90 and 80 % |
| `sglang_vanilla` | SGLang | arm `hbm_lru`: GPU radix cache only |
| `vllm_vanilla` | vLLM 0.33.0 | GPU prefix cache only |
| `vllm_lmcache` | vLLM 0.33.0 + LMCache 0.5.7.post1 | multiprocess mode, L1 160 GB, L2 on the SSD at 1,800 GB with O_DIRECT, chunk 256 |
| `tokencake` | TokenCake `1901ebf` | `offload-agent` (scheduling and preservation), native CPU offloading, CPU tier 120 GiB |
| `continuum` | Continuum `316a587` | `--scheduling-policy continuum`, GPU only |
| `continuum_lmcache` | Continuum `316a587` + LMCache 0.3.6 | the same, with LMCache's CPU tier (160 GB) and disk tier (1,800 GB) |

Shared by every arm: the GPU KV pool of 668,096 tokens (65,676,509,184 B for vLLM), 8,192 batched tokens, 64 running
requests, a 262,144-token context, and the server on 127.0.0.1 only. Each folder's README gives the flags and why.

One stated deviation stays: TokenCake's CPU tier is 120 GiB (128.8 GB), not 160 GB. vLLM 0.22 pins the tier as one
tensor, and a larger single pinned allocation fails on this host (`tokencake/start_server.sh`). TODOS.md §2's 128 GiB
tier is not taken, because the baselines are not tuned.

## 3. Versions (2026-12-01)

| engine | packages | code |
|---|---|---|
| SGLang (container `sglang_hicache`: image `lmsysorg/sglang:nightly-dev-20260907-30705c00`, digest `sha256:19b8fa1223cc339c1eae7a5b703f1a8c2543b5b119155bf3d7efaef18f77f007`, `../evaluations/env/container.txt`) | torch 2.13.0+cu130, triton 3.7.1, sglang-kernel 0.4.7 (by hash, `../evaluations/env/sglang_kernel.lock`), flashinfer-python 0.6.18; all 361 packages in `../evaluations/env/sglang_container_freeze.txt` | `frozen/engine_fa3fix_20261122`, which is `a7791bd20e:python`, tree `5629141ed697855aca2b7957c48729ed21004d96` (`../evaluations/ENGINES.txt`) |
| vLLM 0.33.0 (`vllm_vanilla/.venv`, `vllm_lmcache/.venv`) | torch 2.14.0, triton 3.8.0, flashinfer-python 0.7.2.post1; lmcache 0.5.7.post1 in the second | PyPI |
| TokenCake (`tokencake/.venv`) | vllm 0.22.0+precompiled, torch 2.11.0+cu130 (fixed by `--torch-backend=cu130` since 2026-12-14), triton 3.6.0, flashinfer-python 0.6.11.post2 | `tokencake/src/TokenCake` at `1901ebf`, unmodified |
| Continuum (`continuum/.venv`) | vllm 0.10.2+precompiled, torch 2.8.0, triton 3.4.0, lmcache 0.3.6 | `continuum/src/vllm-continuum` at `316a587` plus `continuum/patches/0001-...` (1 file, 3 lines) |

uv 0.12.17 and CPython 3.12.14 built the four venvs (each `.venv/pyvenv.cfg`).

## 4. How the freeze holds

- **The kernels are flags, not picks** (§1), and each boot writes them into its run folder: `command.txt` has the
  flags or variables, and `run.txt` has `attention=` and `moe_backend=`. The start scripts print both kernels among
  their startup facts.
- **A campaign pins the configuration.** `common/run_baselines.sh` writes `inputs.sha256` at a folder's first launch,
  and it stops an arm if a pinned file has changed since. Since 2026-12-01 the pin also covers each system's start
  script and `client.env`, `common/stop_server.sh` and Continuum's patch: 23 files and the trace. Folders launched
  earlier keep their own lists.
- **`baselines/frozen.sha256`** holds the hashes of those 23 files, `common/run_baselines.sh` and `frozen_queue.txt`
  as frozen, and since 2026-12-14 `../evaluations/scripts/tree_id.py`, which the launcher runs (26 files). To check that nothing has drifted (host):

  ```bash
  # host: every file of the frozen configuration against its 2026-12-01 hash
  cd /home/wanhr/sglang/agent_cache && sha256sum -c baselines/frozen.sha256 | grep -vc ': OK$'
  ```
  -> prints `0`. Any other number: a file changed; `sha256sum -c baselines/frozen.sha256` names it.
- **One change since the freeze (2026-12-01, later).** The replay client gained a `first_token` record, written when
  the first token arrives, and a `--read-timeout` flag (default 3,600 s, as before) in `scripts/replay_programs.py`
  and `baselines/common/replay_baseline.py`; both test suites pass (25 and 9 tests). The request records are
  unchanged, and so is every baseline's configuration. `frozen.sha256` was regenerated for the two files.
- **Model profiles (2026-12-02), for the paper's other models.** Nothing about a system changed; the scripts learned
  to boot another model the same way on every system:
  - `common/run_baselines.sh`: a folder's `settings.env` may name `MODEL_PROFILE=evaluations/models/<model>.env`
    (model, weights, context, KV bytes per token, GPU pool, rope flags for SGLang and for vLLM). Every system then
    boots that model, the vLLMs with the pool in bytes and the profile's `VLLM_MODEL_FLAGS` in `SERVER_EXTRA`, the
    SGLang lines with `SGLANG_MODEL_FLAGS`. An sglang line must carry `--max-total-tokens` equal to the profile's pool.
    The profile is pinned in `inputs.sha256`.
  - `common/run_baselines.sh`: an sglang line may name `SWITCHES=<env file>` as its first server flag; only that arm's
    server gets those variables. Our design's switches live in `../evaluations/systems/unified.env`, copied from
    campaign 46. `settings.env` never reaches an SGLang server, so the SGLang + HiCache line (no `SWITCHES=`) keeps the
    stock policy.
  - `common/lib.sh` reads `KV_BYTES_PER_TOKEN` and stops a boot of another model that has no profile;
    `sglang_hicache/start_server.sh` and `sglang_vanilla/start_server.sh` pass `CTX` instead of a fixed 262,144.
  - Without a profile every script behaves as frozen (the Qwen3-30B-A3B defaults are unchanged), so the frozen lines
    and campaign 30's replay the same. `frozen.sha256` was regenerated for the four changed files.
  - The Qwen3-14B profile, its check boots and its smoke cell: `../evaluations/README.md`.
- **Run folders in the evaluation tree (2026-12-02).** Nothing about a system changed; only where a run is written.
  `common/run_baselines.sh` takes a folder as an absolute path too (an evaluation point). When its `settings.env` names
  `RUNS` and `POINT`, each arm's run dir is `agent_cache/$RUNS/<label>/$POINT`. For example,
  `evaluations/headline/14B_FreeInference/vllm_lmcache/n24_s0` replaces `results/<UTC>_vllm_lmcache`. The runner
  passes it as `RUN_PATH`, relative to `results/`, to `scripts/start_server.sh` and to `common/lib.sh`'s `bl_new_run`.
  Without `RUN_PATH` both name the dir as before. The runner refuses a run dir an earlier attempt left. It also checks
  that the server ran there. `frozen.sha256` was regenerated for the three changed files.
- **A point's checks before the first boot (2026-12-03).** Nothing about a system changed. For a folder whose
  `settings.env` names `RUNS` and `POINT`, `common/run_baselines.sh` now looks for a run dir an earlier attempt left
  for every unfinished arm before the first boot; it used to find one only when that arm's turn came, hours in. It also
  refuses `sglang_*` systems in such a folder, because their start scripts do not pass `RUN_PATH` on. Tested on copies
  of the pilot's cap-128 point (2026-12-03): a left `continuum_lmcache` run dir and an `sglang_hicache` line each stop
  at launch, and with every arm finished it prints `ALL DONE`. `frozen.sha256` was regenerated for this one file.
- **The launcher checks and records what each arm boots (2026-12-14).** Nothing about a system changed;
  `common/run_baselines.sh` checks more before a boot and records more.
  - An SGLang arm's engine copy must have the git tree id of its line in `../evaluations/ENGINES.txt`, computed by
    `../evaluations/scripts/tree_id.py`: `engine_main1f68_20261201` is `1f68567e93:python` and
    `engine_fa3fix_20261122` is `a7791bd20e:python`.
  - Every arm needs the HF cache's `refs/main` for its model at the revision `../evaluations/models/REVISIONS.txt`
    pins for the folder's profile (`qwen3_30b_a3b.env`'s without one), with the weights in that snapshot, and that
    snapshot must sit in the HF cache a host baseline reads (`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME` or
    `XDG_CACHE_HOME`, in huggingface_hub's order).
  - Both are checked before the first boot and again before each boot. The revision is checked after each arm too,
    since the host vLLMs resolve `main` at the Hub on every boot. A failed check is a `STOP` line, written before any
    boot (or, after an arm, in place of its `DONE`).
  - Each `LAUNCH` line gains key=value fields after `-> <driver log>`: `engine_tree=` (SGLang arms), `model_rev=`,
    `nice=` (the launcher's, which the host baselines inherit), `tz=`, `gpu=` (the GPU unit's UUID),
    `container_tz=`, and the container's image, image id and Python, torch, triton, sglang-kernel, flashinfer-python,
    nixl and transformers versions, read once per launcher start.
  - Before a launcher start's first `LAUNCH` in a folder, an `ENV` line lists the launching shell's `VLLM_`,
    `LMCACHE_`, `CUDA_`, `HF_`, `PYTORCH_`, `NCCL_` and `OMP_` variables and `XDG_CACHE_HOME`, with secret-looking names
    redacted. Each driver log gains `server nice: <n> (pid <p>)` after the boot.
  - Nice and time zone are recorded, not enforced. `inputs.sha256` lists the same files as before, so existing
    points' pins are unchanged, and a line added to either registry stops no running point. Readers of
    `launcher.log` keep working: the label stays field 1, and the last line is still `ALL DONE` or `STOP`. After a
    preemption, an `ENV` line right before the interrupted method's `LAUNCH` belongs to that attempt; delete it with
    the attempt's lines.
  - Tested 2026-12-14 on CPU, nothing booted: `bash -n`; shellcheck 0.11.0 with no new finding class; 54 checks of
    the new code in a harness, including both copies, an edited byte, a moved `refs/main` and a foreign HF cache.
    `frozen.sha256` was regenerated for this file and gained `tree_id.py`.
- **The setup scripts (2026-12-14).** Nothing about a system changed; no run reads them, and none is in
  `frozen.sha256`. The four existing venvs pass the new lock check unchanged.
  - `vllm_lmcache/setup.sh` and `vllm_vanilla/setup.sh` install `requirements.lock` exactly (`uv pip sync`) and check
    the venv against it. They resolve again and rewrite the lock only with `RESOLVE=1` or when the lock is missing;
    before, every run resolved again with no date cutoff and overwrote the lock.
  - `tokencake/setup.sh` passes `--torch-backend=cu130` instead of the README's `auto`, which picks the torch build
    from the driver (auto picked cu130 on the H200; dry-run resolutions give the same 200 packages under both).
  - `tokencake/setup.sh` and `continuum/setup.sh` no longer rewrite their locks: they end with a sorted diff of
    `uv pip freeze` against `requirements.lock` and stop on any difference.
  - All four make the venv with `uv venv --python 3.12.14`, and the two forks compare the full sha256 of their vLLM
    wheel, equal to PyPI's published digests.
- **The forks:** `git -C baselines/tokencake/src/TokenCake rev-parse --short HEAD` prints `1901ebf`, and the same for
  `baselines/continuum/src/vllm-continuum` prints `316a587`. `setup.sh` in each folder rebuilds from these commits.

## 5. Verified on the GPU

On 2026-12-01 (22:00 to 22:14 UTC, unit GPU-dfe98332), each start script booted once with small pools (GPU 100,000
tokens, context 65,536, CPU 30 GB, disk 200 GB) and ran its server check. Driver and full output:
`frozen_checks/kernel_checks.sh` and `.log`. Run folders are under `results/`.

| system | run folder | kernels in its log | check | cold, recomputed 20,000 tokens |
|---|---|---|---|---|
| stock vLLM | `20261201_220031_vllm_vanilla` | `Using AttentionBackendEnum.FLASH_ATTN backend`, `Using FlashAttention version 3`, `Using TRITON Unquantized MoE backend`, the H200 config | 4 of 4 | 0.750 s, 0.561 s |
| vLLM + LMCache | `20261201_220510_vllm_lmcache` | the same | 5 of 5 (L1 and L2 hits) | 0.755 s, - |
| TokenCake | `20261201_220805_tokencake_offload-agent` | the same | 4 of 4 | 1.320 s, 0.568 s |
| Continuum + LMCache | `20261201_220945_continuum_continuum_lmcache` | `Using Flash Attention backend on V1 engine`, the Triton fused_moe H200 config; `command.txt` has `VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_FLASH_ATTN_VERSION=3` | 5 of 5 (CPU and disk hits) | 1.209 s, - |
| stock SGLang (the wrapper) | `20261201_221210_hbm_lru_custom_L1100000_H160` | `'attention_backend': 'fa3'`, `'moe_runner_backend': 'auto'` with the Triton config fallback to `triton_3_6_0` | 4 of 4 | 0.638 s, 0.565 s |

- Every server bound to 127.0.0.1 (`--host=127.0.0.1` in each `command.txt`; `'host': '127.0.0.1'` in SGLang's).
- The cold times include each engine's first-request compile, so they are not speed measures. The recomputes are: one
  sample each.
  - TokenCake's Triton recompute (0.568 s) is now level with stock vLLM's (0.561 s). Its 2026-11-21 checks on
    FlashInfer CUTLASS took 0.681 and 0.757 s.
  - This is an observation, not the reason for the change: the kernel follows the rule in the header.
- **Not booted:**
  - GPU-only Continuum: the same script and kernel pins, without the connector.
  - The SGLang + HiCache wrapper: the same change as the stock SGLang wrapper (engine copy and `fa3` flag). Campaign
    34's `hicache` ran that engine and flag for 2 h. Its check writes to `/mnt/ssd/hicache_l3`, which held 2.0 TB of
    a store from 2026-11-27 that only the launcher's wipe should remove.
- The checks' LMCache stores (96 GB under `/mnt/ssd/baselines`, empty before) were deleted afterwards.

## 6. What this means for the record

- **Campaign 30's stock vLLM, vLLM + LMCache, both Continuum arms and stock SGLang** ran the frozen kernels, and
  campaign 34's `hicache` did too. Their records stand.
- **Campaign 30's TokenCake first ran FlashInfer CUTLASS MoE.** The author had its unchanged line rerun at the frozen
  configuration on 2026-12-01, and the rerun replaced it in campaign 30's record, figures and hand-off
  (`../results/campaign30/DECISIONS.md`, top; the first run is named in its `manifest_superseded.txt`). The rerun
  answered 8,582 requests with 0 errors; before the cut, 8,233 at 50.10 s, against 7,501 at 57.94 s.
- **The GPU unit:** the rerun ran on GPU-dfe98332, campaign 30's other baselines on GPU-42ffbe53. Its difference from
  the first run therefore holds the kernel and the unit together (`../BASELINES_HANDOFF.md` §1, caveats).
- **Campaign 31 (TraceLab)** is prepared but not launched. `../BASELINES_HANDOFF.md` §4.5 gives it campaign 30's six
  lines, the same text as here; TokenCake's runs Triton.
