# Baselines: TokenCake's kernel and CPU tier

Written 2026-12-01 after an audit of campaign 30's baseline setup (`results/campaign30/`). The author decided to keep
every baseline as deployed in campaign 30, with two exceptions, both in TokenCake: its MoE kernel (§1) and its CPU
tier (§2). §3 reruns TokenCake with them, and §4 says what stays as deployed, so it is not raised again. This file
settles two open items of BASELINES_HANDOFF.md §5: why vLLM + LMCache trails (cause found, kept as deployed, §4), and
TokenCake's tier size (§2).

Paths are under `/home/wanhr/sglang/agent_cache/` (the box) unless they start with `/`.

**Superseded later on 2026-12-01.** The author replaced §1.2's measurement and §2's larger tier with a rule: every
system runs our arms' kernels (FlashAttention 3, Triton fused MoE) in one default configuration, frozen for the
evaluation, and the baselines are not tuned (`FROZEN.md`). So §1.1 is done with Triton as the default, §1.2 and §2.1
are not run, TokenCake keeps campaign 30's 120 GiB CPU tier, and §3.1 reruns TokenCake at the frozen configuration.

## 0. The short version

| # | What | § | Takes | GPU |
|---|---|---|---|---|
| 1 | Add a `MOE_BACKEND` knob to TokenCake's start script | §1.1 | done 2026-12-01: default `triton` | no |
| 2 | Time TokenCake's recompute on Triton MoE and on its default kernel | §1.2 | not run: the kernel is set by rule | yes |
| 3 | Boot TokenCake at campaign 30's sizes with a 128 GiB CPU tier | §2.1 | not run: no tuning | yes |
| 4 | Rerun TokenCake at the frozen configuration | §3.1 | about 2 h 5 min (measured for campaign 30's arms) | yes |

## 1. TokenCake's MoE kernel

TokenCake's vLLM 0.22.0 runs this model's MoE layers on FlashInfer CUTLASS. The stock vLLM arms (vLLM 0.33.0) and
Continuum's vLLM 0.10.2 run Triton. The kernel is a version default, not part of TokenCake's design, and vLLM 0.22's
`--moe-backend triton` selects Triton without changing TokenCake's code. This section adds a knob for it, then
measures whether it makes TokenCake faster.

What the record shows:
- **The kernels, from the logs.**
  - Campaign 30's TokenCake, `results/20261124_183305_tokencake_offload-agent/server.log:23`: "Using FlashInfer
    CUTLASS Unquantized MoE backend out of potential backends: ['FlashInfer TRTLLM', 'FlashInfer CUTLASS', 'TRITON',
    ...]".
  - Stock vLLM 0.33 on the same H200, `results/20261124_142440_vllm_vanilla/server.log:27`: "Using TRITON
    Unquantized MoE backend out of potential backends: ['TRITON', 'BATCHED_TRITON', ...]".
  - GPU-only Continuum, `results/20261124_203658_continuum_continuum/server.log:19` and `:49`: FlashInfer is not
    available, and the MoE layer takes the Triton path's tuned H200 config.
- **TokenCake's server check recomputed a 20,000-token prompt slower than stock vLLM** (measured 2026-11-21, stage
  `gpu_evicted`):
  - TokenCake: 0.681 s in one check and 0.757 s in the other
    (`results/20261121_192707_tokencake_offload-agent/check_cache.json`,
    `results/20261121_184959_tokencake_offload-agent/check_server.json`);
  - stock vLLM: 0.563 s (vLLM 0.34.0, `results/20261121_171349_vllm_vanilla/check_server.json`; no stock vLLM 0.33
    check was kept);
  - the checks' cold times, 1.290 and 1.566 s, are not speed measures: each was the first request after boot and
    included a Triton JIT compile of vLLM's slot-mapping kernel, not of the MoE
    (`results/20261121_192707_tokencake_offload-agent/server.log:110`).
- **On identical cold requests in campaign 30, TokenCake was slower per computed token.** Requests of at least 8,000
  tokens, under 5 % cached, minutes 0 to 10:
  - TokenCake took 1.34 times vLLM 0.33's time (40 pairs);
  - Continuum's vLLM 0.10.2 took 1.03 to 1.08 times;
  - TokenCake's own vLLM 0.22 base, with TokenCake off, took 1.33 times in the 2026-11-21 smoke runs.

  These were measured 2026-12-01 by the audit from the runs' client records; its scripts were not kept. They put
  the slowdown in the vLLM 0.22 build, and the kernel is its likeliest cause.
- **The size of the kernel's effect is open.** vLLM's own H200 test of this switch on this model (tensor parallel
  2) found a 3.8 % throughput difference. That figure is as the audit cited it and has not been re-checked. So the
  kernel may explain only part of the gap, and §1.2 decides.

### 1.1 Add a `MOE_BACKEND` knob to TokenCake's start script

**Status:** done 2026-12-01, with one change to the plan below: the knob defaults to `triton`, and `MOE_BACKEND=auto`
restores vLLM 0.22's own pick (FlashInfer CUTLASS, campaign 30's). The script also pins FlashAttention 3, and the
stock vLLM and Continuum scripts got the same pins (`FROZEN.md`). So campaign 30's TokenCake line now runs Triton.
**Goal:** let a check or a queue line choose vLLM 0.22's MoE kernel, so §1.2 and §3.1 can boot TokenCake on Triton
without any change to TokenCake's code.
**Runs on:** host, any editor; the box's checkout after a pull, or edit it there
**Touches:** `baselines/tokencake/start_server.sh`, which no campaign's `inputs.sha256` pins
**Takes:** about 5 min (estimate); no GPU

Insert the knob just before the script's `read -r -a EXTRA <<< "${SERVER_EXTRA:-}"` line (line 49 on 2026-12-01),
after the `case` blocks, so the flag lands in `ARGS` and in the run folder's `command.txt`. Also add `MOE_BACKEND` to
the header's `Knobs (environment)` list.

```bash
# host: the two lines to add to baselines/tokencake/start_server.sh, before its SERVER_EXTRA line
# MOE_BACKEND (unset: vLLM 0.22's own choice, FlashInfer CUTLASS on this H200 | triton: the kernel vLLM 0.33 picks here)
[ -n "${MOE_BACKEND:-}" ] && ARGS+=(--moe-backend "$MOE_BACKEND")
```

**Expected result:** `bash -n /home/wanhr/sglang/agent_cache/baselines/tokencake/start_server.sh` prints nothing. A
boot with `MOE_BACKEND=triton` (§1.2) writes `--moe-backend triton` into its `command.txt`. A boot without it writes
no `--moe-backend`, as campaign 30's did.

**If it differs:** `bash -n` reports a syntax error: the lines went inside the `ARGS=( ... )` array or a `case`
block. Move them after the second `esac`.

**Expected lessons:** with the knob unset, the start script behaves as it did in campaign 30, so campaign 30's queue
line still reproduces campaign 30.

### 1.2 Time TokenCake's recompute on Triton MoE and on its default kernel

**Status:** not run. The author decided on 2026-12-01 that the kernel is aligned by rule, whatever it is worth.
**Goal:** measure, on the same day and unit, how long TokenCake recomputes a 20,000-token prompt on each kernel. The
result decides whether §3.1 changes the kernel.
**Runs on:** host, after BASELINES_HANDOFF.md §4.1 (container up, GPU and port 30000 free)
**Touches:**
- two new run folders `results/<date>_<time>_tokencake_offload-agent/`;
- `results/.current_run`, which git tracks;
- the GPU and port 30000 while each check runs.
**Takes:** about 15 min for both checks (estimate: the 2026-11-21 check took about 70 s from boot to shutdown,
measured; these run three recomputes each, and the first Triton boot compiles its kernels); GPU busy

Both checks use the small sizes of the 2026-11-21 check:
- **100,000 GPU tokens**, so the 150,000 filler tokens push each prompt out of the GPU pool;
- **a 65,536-token context**, because vLLM refuses a pool smaller than one request at its context length;
- **30 GB of CPU**, which only keeps the boot small.

The check sends no stall event, so TokenCake keeps no CPU copy and each prompt is recomputed. Three recompute stages
with distinct names give three samples per kernel. One sample is not enough: the default kernel's two checks on
2026-11-21 differed by 11 % (0.681 and 0.757 s).

```bash
# host: TokenCake on Triton MoE, small sizes: boots, runs the server check with three recomputes, stops (GPU busy about 5 min, estimate)
bash /home/wanhr/sglang/agent_cache/baselines/common/run_check.sh tokencake moe_triton GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 MOE_BACKEND=triton SERVER_EXTRA=--host=127.0.0.1 -- check_server.py --backend tokencake --prompt-tokens 20000 --block-tokens 64 --recompute-tol 0.25 --stage r1:150000:recomputed --stage r2:150000:recomputed --stage r3:150000:recomputed
```
-> ends with `PASS: 6 of 6 checks passed`. The lines before it include `ok    r1 after 150,000 filler tokens ...:
cached 0 (want 0: recomputed), TTFT <T> s ...`, one for each of r1 to r3.

```bash
# host: right after the check above: the kernel its server ran and its three recompute times
R=/home/wanhr/sglang/agent_cache/results/$(cat /home/wanhr/sglang/agent_cache/results/.current_run); echo "kernel: $(grep -o 'Using [A-Za-z ]* Unquantized MoE backend' "$R/server.log" | head -1)"; echo "recompute s: $(python3 -c "import json, sys; print([round(c['ttft'], 3) for c in json.load(open(sys.argv[1]))['checks'] if c['check'] in ('r1', 'r2', 'r3')])" "$R/check_moe_triton.json")"
```
-> `kernel: Using TRITON Unquantized MoE backend` and `recompute s: [<three values>]`. Pass: the kernel line says
TRITON.

```bash
# host: the same check on TokenCake's default kernel, for a same-day comparison (GPU busy about 5 min, estimate)
bash /home/wanhr/sglang/agent_cache/baselines/common/run_check.sh tokencake moe_default GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 SERVER_EXTRA=--host=127.0.0.1 -- check_server.py --backend tokencake --prompt-tokens 20000 --block-tokens 64 --recompute-tol 0.25 --stage r1:150000:recomputed --stage r2:150000:recomputed --stage r3:150000:recomputed
```
-> ends with `PASS: 6 of 6 checks passed`.

```bash
# host: right after the default-kernel check: its kernel and its three recompute times
R=/home/wanhr/sglang/agent_cache/results/$(cat /home/wanhr/sglang/agent_cache/results/.current_run); echo "kernel: $(grep -o 'Using [A-Za-z ]* Unquantized MoE backend' "$R/server.log" | head -1)"; echo "recompute s: $(python3 -c "import json, sys; print([round(c['ttft'], 3) for c in json.load(open(sys.argv[1]))['checks'] if c['check'] in ('r1', 'r2', 'r3')])" "$R/check_moe_default.json")"
```
-> `kernel: Using FlashInfer CUTLASS Unquantized MoE backend` and three values near 0.68 to 0.76 s (2026-11-21,
measured). Pass: the kernel line says FlashInfer CUTLASS.

Each check runs in the foreground. To stop one early, press Ctrl-C, then run
`bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh`; the server runs under setsid, so Ctrl-C alone
leaves it holding the GPU and port 30000.

**Expected result:** both checks pass. Triton's median recompute lies between stock vLLM's 0.563 s and the default
kernel's median (estimate). Triton counts as faster when its median is below the lowest of the default kernel's three
values.

**If it differs:**
- `run_check.sh` shows only the last 6 lines of the start script. After a failed boot, read
  `$R/server.log` (with `R` set as in the blocks above).
- The boot refuses with "To serve at least one request with the model's max seq len": `CTX=65536` is missing from
  the command.
- The boot refuses `--moe-backend`: list the build's choices with
  `/home/wanhr/sglang/agent_cache/baselines/tokencake/.venv/bin/vllm serve --help=moe-backend`.
- The kernel line says FlashInfer in the Triton run: `MOE_BACKEND` did not reach the server; check §1.1 and the run's
  `command.txt`.

**Expected lessons:**
- **If Triton is faster by the rule above,** part of TokenCake's campaign 30 deficit was its engine's default
  kernel, not its design. §3.1 then runs with `MOE_BACKEND=triton`.
- **If the kernels tie,** the 1.33 to 1.34 times per-token gap lies elsewhere in vLLM 0.22, and the kernel stays at
  its default.

## 2. TokenCake's CPU tier

TokenCake got a 120 GiB CPU tier (128.8 GB); every other tiered system got 160 GB (149.01 GiB).
- **Why 120 GiB.** vLLM 0.22 allocates the tier as one pinned tensor, and torch rounds a pinned request up to a power
  of two.
- **What was tested** on 2026-11-21, in TokenCake's environment (`baselines/tokencake/README.md`, "Deviation: a
  smaller CPU tier"): a single 122 GiB pinned allocation succeeds, a 130 GiB one fails, and the 149.01 GiB boot
  failed. 130 and 149 GiB ask for 256 GiB, more than the host's 196 GiB of RAM (`baselines/README.md`, Traps).
- **What was not tested:** a 128 GiB tier. It needs the same pinned allocation as the 120 GiB tier campaign 30 ran,
  and holds 6.7 % more.

Derived, from the cross-layer KV shape (41756, 4, 48, 2, 16, 128) in bf16 at
`results/20261124_183305_tokencake_offload-agent/server.log:61`:
- One 16-token block takes 4 KV heads × 48 layers × 2 (K and V) × 16 tokens × 128 × 2 B = 1,572,864 B.
- 120 GiB = 128,849,018,880 B = 81,920 blocks, which torch rounds up to 2^37 B = 137,438,953,472 B.
- 128 GiB holds floor(2^37 / 1,572,864) = 87,381 blocks = 137,438,429,184 B, which is 524,288 B under 2^37 and also
  rounds up to 2^37 B.
- 87,381 / 81,920 = 1.067.

160 GB stays out of reach without changing vLLM's allocator, which would no longer be the released code.

### 2.1 Boot TokenCake at campaign 30's sizes with a 128 GiB CPU tier

**Status:** not run. The frozen configuration keeps `CPU_GIB_MAX=120`, campaign 30's tier: no tuning of the
baselines (2026-12-01). The 120 GiB tier stays a stated deviation.
**Goal:** confirm that `CPU_GIB_MAX=128` boots with campaign 30's full GPU pool, so §3.1 can use it.
**Runs on:** host, after BASELINES_HANDOFF.md §4.1
**Touches:**
- a new run folder `results/<date>_<time>_tokencake_offload-agent/`;
- `results/.current_run`;
- while it runs, the GPU, port 30000 and 128 GiB of pinned host memory.
**Takes:** about 5 min (estimate: boot, three short checks, stop); GPU busy

```bash
# host: TokenCake at campaign 30's sizes with a 128 GiB CPU tier: boots, runs a short server check, stops
bash /home/wanhr/sglang/agent_cache/baselines/common/run_check.sh tokencake cpu128 CPU_GIB_MAX=128 SERVER_EXTRA=--host=127.0.0.1 -- check_server.py --backend tokencake --prompt-tokens 20000 --block-tokens 64 --recompute-tol 0.25
```
-> ends with `PASS: 3 of 3 checks passed`. `run_check.sh` shows only the start script's last 6 lines, so the start
script's `CPU KV: 128.00 GiB` line is cut off. Check the size with the next block.

```bash
# host: right after the check above: the CPU tier this boot asked for
R=/home/wanhr/sglang/agent_cache/results/$(cat /home/wanhr/sglang/agent_cache/results/.current_run); echo "offloading size: $(grep -o -- '--kv-offloading-size [0-9.]*' "$R/command.txt")"; echo "run.txt: $(grep '^host_gb=' "$R/run.txt")"
```
-> prints `offloading size: --kv-offloading-size 128.00` and `run.txt: host_gb=160 (128.00 GiB)`. Pass: both say 128.00.

**Expected result:** the boot succeeds with the same pinned allocation as campaign 30's (derived above), and the
check's `cold`, `warm` and `extend` stages pass.

**If it differs:** the boot fails. Run `grep -n 'out of memory' "$R/server.log"` with `R` set as in the block above.
- "CUDA error: out of memory": the allocation rounded past 2^37 B, or something else holds host memory. Run
  `free -g` to check.
- If nothing else holds memory, keep `CPU_GIB_MAX=120` in §3.1 and note it here.

**Expected lessons:** 6.7 % more CPU tier is the most this release can take on this host. Its effect is small:
about 1 to 3 s on TokenCake's mean, by the audit's model, which takes eviction age as proportional to tier size on
TokenCake's measured delivery curve (estimate). Most of the gap to the other systems' 160 GB remains, so it stays a
stated deviation in the record.

## 3. Rerun TokenCake

One run carries both settings, so the comparison gets TokenCake's best deployment of the released code. Campaign 30's
arm stays in the record as "TokenCake as deployed".

### 3.1 Rerun TokenCake at the frozen configuration

**Status:** done 2026-12-01, differently from the plan below, at the author's request: campaign 30's own `tokencake`
line was rerun inside campaign 30's folder (its manifest line moved to `manifest_superseded.txt`), on GPU-dfe98332,
22:20:51Z to 00:25:03Z, 8,582 requests answered, 0 errors. Its `command.txt` has `--moe-backend triton` and
`--kv-offloading-size 120.00`. It replaced the first run in campaign 30's record and figures: 8,233 requests before
the cut at 50.10 s, +46.57 s [+41.88, +51.27] behind `ec_full` (the first run: 7,501 at 57.94 s, +54.80 s), and
33.39 s on the 4,945 requests every arm sent (`results/campaign30/DECISIONS.md`). The run is on another unit than
campaign 30's, and the difference was not split into kernel and unit. The plan below is kept as written.

**Goal:** a campaign 30 TokenCake arm on the same users with those settings, paired with campaign 30's arms and ours.
**Runs on:** host, after BASELINES_HANDOFF.md §4.1
**Touches:**
- creates `results/<NEW>/` (defined below) and one run folder;
- wipes `/mnt/ssd/baselines` and `/mnt/ssd/hicache_l3` at the arm's boot, which destroys the previous arm's stores;
- rewrites `results/.current_run` and `results/.run_baselines.pid`, which git tracks;
- occupies the GPU and port 30000.

**Takes:** about 2 h 5 min (measured 2026-11-24 for campaign 30's arms, `LAUNCH` to `DONE`); GPU busy

`<NEW>` is the folder's name under `results/`: `campaign46`, the next free campaign number on 2026-12-01, unless one
has been taken since (`ls -d /home/wanhr/sglang/agent_cache/results/campaign4*`).

```bash
# host: a folder with campaign 30's setting and input pin, and TokenCake's line with both settings; replace <NEW>
cd /home/wanhr/sglang/agent_cache/results && mkdir <NEW> && cp campaign30/settings.env campaign30/inputs.sha256 <NEW>/ && echo "tokencake_tuned tokencake - - MODE=offload-agent MOE_BACKEND=triton CPU_GIB_MAX=128 SERVER_EXTRA=--host=127.0.0.1" > <NEW>/queue.txt && echo "queue: $(cat <NEW>/queue.txt)"
```
-> prints `queue: tokencake_tuned tokencake - - MODE=offload-agent MOE_BACKEND=triton CPU_GIB_MAX=128
SERVER_EXTRA=--host=127.0.0.1`. Pass: the line names exactly the settings that §1.2 and §2.1 support; delete either
knob otherwise. The copied pin still matches, because §1.1 changes only the start script, which no pin covers.

Then launch the folder, check its bind and pair it exactly as BASELINES_HANDOFF.md §4.4 does, with `<NEW>` and the
label `tokencake_tuned`.

The 768-user rerun (BASELINES_HANDOFF.md §5) uses different settings. If it runs first, ask the author whether
TokenCake runs there with these settings, beside the as-deployed line or instead of it. Its line there takes
`--trees,768` as the fourth column, under that folder's own settings and pin (§5).

**Expected result:**
- `results/<NEW>/launcher.log` ends with `tokencake_tuned DONE ... requests <N> errors 0`, then `ALL DONE`. `<N>` is
  the number of requests answered: campaign 30's TokenCake answered 7,854 (measured 2026-11-24,
  `results/campaign30/launcher.log:8`), and a faster TokenCake lets more users in and answers more.
- The run's `server.log` has `Using TRITON Unquantized MoE backend`.
- Its `command.txt` has `--moe-backend triton` and `--kv-offloading-size 128.00`.

**If it differs:** as BASELINES_HANDOFF.md §4.4. Record the arm's GPU unit with
`nvidia-smi --query-gpu=uuid --format=csv,noheader` (host), because the reading below depends on it.

**Expected lessons:**
- **The unit decides what the paired difference with campaign 30's `tokencake` means.**
  - On GPU-42ffbe53, campaign 30's unit, it is what the settings were worth.
  - On any other unit it also holds the unit's effect. Read it as BASELINES_HANDOFF.md §4.4's lessons say: ask the
    author whether to rerun campaign 30's unchanged `tokencake` line on that unit, or read only a difference well
    above what the unit alone can do.
- **A difference outside the pair's 95 % interval:** report TokenCake with these settings next to the as-deployed
  arm, labelled "TokenCake (Triton MoE, 128 GiB CPU)".
- **A difference inside it:** TokenCake's mean of 43.07 s on the 4,916 requests every arm sent
  (`results/compare_c30_baselines/common_requests.csv`, measured) stands as its design under this load.

## 4. Kept as deployed

The author decided on 2026-12-01 to leave everything else as deployed in campaign 30, and raised only §1 and §2.
In particular:

- **Every baseline stays as deployed in campaign 30:**
  - its released code at its own default settings;
  - the shared sizes: GPU pool bytes, 8,192 batched tokens, 64 running requests, a 160 GB host tier;
  - this setup's additions: the two LMCache disk tiers, and Continuum's one-line replay patch
    (`baselines/continuum/patches/0001-keep-the-requests-tool-when-the-reply-names-none.patch`), which keeps the
    request's tool when the synthetic reply names none.
- **vLLM + LMCache stays as deployed:** LMCache 0.5.7.post1 at its defaults, with its SSD tier. The audit traced the
  arm's slowdown after minute 35 to LMCache's SSD prefetch queue. vLLM's stats lines in
  `results/20261124_162727_vllm_lmcache/server.log` show almost every waiting request "Deferred" on its LMCache
  lookup or load: 33,284 of 33,291 waiting samples in minutes 35 to 110 (measured 2026-12-01). There is no
  `SSD_CAP_GB=0` rerun. This settles the vLLM + LMCache item of BASELINES_HANDOFF.md §5.
- **Continuum + LMCache keeps its disk tier.** Continuum's paper (arXiv 2511.02230, v4 or later, §6.3) evaluates SSD
  offloading through LMCache.
- **Continuum stays as released.** Its rule pins a finished turn for 2 s only when the tool's running mean interval
  is 2 s or less; the paper's TTL estimator is not in the release (`baselines/continuum/README.md`). It runs one
  Continuum job per stream, the only mapping the release runs unpatched.
- **The session-end signal stays.** Each system that takes hints gets it with each stream's last request:
  - our hint arms, as their end key;
  - Continuum, as `is_last_step`;
  - TokenCake, as `offload_eligible` and `reusable_prefix` (`baselines/common/backends.py:100`, `:139-142`).
