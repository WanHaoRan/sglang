# Llama-3.3-70B on the RTX PRO 6000 box: the arrival-rate sweep (hand-off)

> **2026-12-16:** the 4x RTX PRO 6000 Vast.ai box passed §3.7 and §3.8 here, and the five methods' check at H = 400,
> but its drive cannot sustain the disk tiers' writes, so the evaluation moves to another box.
> `RTX_70B_NEW_BOX_HANDOFF.md` has what was verified there and the steps for the next box; it cites this file's sections.

Written 2026-12-05 on the laptop, for an agent (or a person) with a shell on the 8 x RTX PRO 6000 box. It turns
`EVAL_PLAN.md` §5.8 (the box) and §4.15 (the arrival-rate sweep, run on Qwen3-14B in `rate/README.md`) into steps for
Llama-3.3-70B-Instruct at tensor parallel (TP) 4. Nothing in it has run on that box: every command was checked
against the scripts in this checkout, and the launcher patch was run against stub servers on the laptop (§2). Where
this file and `EVAL_PLAN.md` §5.8 differ, this file is the later one; §2 lists the differences.

Paths: the host's `/home/wanhr/sglang/agent_cache` is the container's `/sgl-workspace/sglang/agent_cache`. Commands are
bash; in zsh, start `bash` first.

## 0. The short version

Part 1 (§3) needs no decision from the author except checkpoint A. Part 2 (§5) cannot start until gate B (§4) is
open. As of 2026-12-05 gate B is closed: our engine refuses TP 4.

| # | Step | § | Runs on | Takes | GPUs 0-3 | Stops for the author |
|---|---|---|---|---|---|---|
| 1 | Inventory the box | §3.1 | host | 5 min (estimate) | idle | no NVIDIA runtime in docker |
| 2 | Check the checkout, apply the launcher patch | §3.2 | host | 5 min (estimate) | idle | no |
| 3 | The SSD at `/mnt/ssd`, its read rate | §3.3 | host | 20 min (estimate) | idle | a disk that is not blank |
| 4 | The SGLang container | §3.4 | host | 15 to 30 min (estimate: a 20 GB pull) | idle | no |
| 5 | Engine copies, the trace, the weights | §3.5 | host | 1 to 2 h (estimate: a 141 GB download) | idle | **A**: H200 access and the model token |
| 6 | The baselines' environments | §3.6 | host | 30 to 60 min (estimate) | idle | no |
| 7 | Measure the GPU pool, finish the profile | §3.7 | host, container | 15 to 45 min (estimate) | busy | no |
| 8 | Check boots of the five systems | §3.8 | host | 1.5 to 4 h (estimate) | busy | no |
| 9 | Level table and TokenCake's own check | §3.9 | host | 1 to 2 h (estimate) | busy | engines more than 1.3x apart |
| - | Gate: our arm at TP 4 | §4 | - | - | - | **B**: an engine that runs at TP 4 |
| 10 | Calibration: `unified` at caps 12, 24, 48 | §5.1 | host | about 3.5 h (estimate) | busy | **C**: the cap and the four rates |
| 11 | Write the four points | §5.2 | host | seconds | idle | no |
| 12 | The sweep: 20 runs | §5.3 | host | about 23.5 h (estimate: 1 h 10 min a run) | busy | a `STOP` line |
| 13 | Summaries, table, figures | §5.4 | host, container | 15 min (estimate) | idle | no |
| 14 | Hand back | §5.5 | host | 15 min (estimate) | idle | the end |

## 1. Rules, checkpoints and the record

This section says how to work through the rest. Read it once; the steps assume it.

- **Top to bottom.** Each step ends with a pass condition. A `STOP` line, or a pass condition that does not hold and
  that the step's "If it differs" does not cover: stop, and report what printed. Do not improvise around it.
- **What may change.** Only what a step's "Touches" names. Never the engine (`python/`), a frozen engine copy
  (`frozen/`), a baseline's source (`baselines/*/src`), a finished run's folder, or a queue line beyond the edits
  §5.1 and §5.2 give.
- **The baselines stay as released and as frozen** (the author, 2026-12-01; `baselines/FROZEN.md`). No tuning that makes
  a baseline faster or slower. The only changes for this row are the ones in §2's table.
- **No commit, no push.** The author does git. §5.5 lists what to show them.
- **Three checkpoints for the author:**
  - **A** (§3.5): access to the H200 box for three copies, and the token for the gated model.
  - **B** (§4): an engine copy in which our arm boots at TP 4.
  - **C** (§5.1): the cap and the four rates, which the author chose for the 14B as well.
- **One GPU set.** Every boot and run uses GPUs 0 to 3 (`EVAL_PLAN.md` §3.5: all runs of a cell on one unit). Nothing
  else runs on the box during a run: no second server, nothing on GPUs 4 to 7, summaries only under `nice` and
  `ionice`.
- **The record.** Append to `evaluations/rtx70b/LOG.md` (create it): the date, the step, what printed where a step says
  "record", and every deviation. The sweep's own record is `evaluations/rate/README_70B.md` (§5.3), in the form of
  `evaluations/rate/README.md`.

## 2. What was verified against the plan, and the box's state

This section is why the steps look as they do. It lists what holds in `EVAL_PLAN.md` §5.8 and §4.15, what does not,
and what the plan leaves out; then what is known about the box (nothing yet).

**Holds (checked 2026-12-05).**
- The model's sizes: 80 layers x 8 KV heads x 128 x 2 x 2 bytes = 327,680 B of KV a token (derived); 141.1 GB of
  bf16 weights; a native window of 131,072 tokens, so no rope override.
- The pool estimate: 0.85 x 102.6 GB - 141.1 / 4 GB - 1.5 GB = 50.4 GB a GPU, over 81,920 B a token a GPU = about
  616,000 tokens (derived from the plan's estimate of the reported memory). TP 2 leaves about 92,000: too small.
- The host tier: 160 GB / 327,680 B = 488,281 tokens (derived).
- K: the count of the client's seeded arrival times before the wall cap (`scripts/replay_programs.py:626-638`). The
  rule reproduces the 14B sweep's 99, 186, 276 and 461 (measured 2026-12-05 with §5.1's block).
- `kv_cache_memory_bytes` is "per GPU" and `kv_offloading_size` is "the total buffer size summed across all TP ranks"
  (`vllm/config/cache.py` at v0.10.2, v0.22.0 and v0.33.0, read 2026-12-05).
- LMCache 0.3.6's default connector assumes FlashAttention's KV layout (`lmcache/v1/gpu_connector.py:162-181`: five
  dimensions with K and V first), and vLLM 0.10.2's FlashInfer backend allocates `(num_blocks, 2, block_size, heads,
  head_size)` (`vllm/v1/attention/backends/flashinfer.py:174-180`). So the plan's Continuum + LMCache blocker is real.
  One option the plan does not list: 0.3.6's layerwise connectors address both layouts
  (`gpu_connector.py:380-391`, `:750-761`); they are a different LMCache mode and untested here.

**Does not hold, or is missing.**

| # | Finding | Evidence | What this file does |
|---|---|---|---|
| 1 | **Our arm cannot boot at TP 4.** `--hicache-storage-next-turn-prefetch on` raises unless TP = PP = 1; the load hold switches itself off with a warning; the admission pass-over and the retention switches assume one rank | `python/sglang/srt/mem_cache/next_turn_prefetch.py:597-603`; `managers/scheduler_components/prefill_load_hold.py:38-75`; `admission_pass_over.py:56`; `mem_cache/storage_retention.py:63`. The frozen copy `engine_main1f68_20261201` is commit `1f68567e93`'s tree, the same code | Gate B (§4). A bf16 70B fits no single 96 GB GPU, so TP 1 is not a way round |
| 2 | SGLang's `--hicache-size` is per rank: 160 would pin 640 GB and hold 1.95 M tokens a rank | `python/sglang/srt/mem_cache/pool_host/base.py:199-203` (the per-rank bytes a token); `sync_fixed_hicache_size` syncs pipeline ranks only | `--hicache-size 40` on the two SGLang lines (§5.1, §5.2) |
| 3 | The vLLMs' pool flag is per GPU, and the scripts pass tokens x bytes a token | `baselines/*/start_server.sh` (`KV_BYTES`) | The profile's `KV_BYTES_PER_TOKEN` is one GPU's share, 81,920 |
| 4 | Continuum's in-process LMCache builds one engine per worker, each with the full CPU and disk size | LMCache 0.3.6, `lmcache/integration/vllm/vllm_v1_adapter.py:569-581` | `HOST_GB=40 SSD_CAP_GB=450` on its line (§5.2) |
| 5 | The attention kernel of the three vLLMs cannot be set from the profile: Continuum's is a variable inside its script, and one shared flag string would give vLLM 0.10.2 a flag it does not have | `baselines/continuum/start_server.sh:41`; `run_baselines.sh:188-194` | `evaluations/rtx70b/launcher.patch`: an `ATTN_BACKEND` knob (default: FA3, as frozen), and `CONTINUUM_ATTN_BACKEND` for Continuum alone (FA2 in the 70B's profile: the author's choice of 2026-12-08, `LOG.md`) |
| 6 | Our start script accepts `/dev/vdc` only; the launcher gives the baseline store to uid 1001 | `scripts/start_server.sh:132`; `run_baselines.sh:167` | The patch: `L3_DEVICE`, and the launching user's ids |
| 7 | TokenCake's script needs no edit for TP 4: the profile's `--tensor-parallel-size 4` comes after its `1`, and the last one wins | the stub boot's command line, 2026-12-05; not yet booted on a GPU | The profile |
| 8 | The check boots' 30 GB host tier holds 91,000 tokens of the 70B, under the `l1_cpu` stage's 170,000, for the one system whose size is a total (vLLM + LMCache) | derived: 30e9 / 327,680 | The patch: `CHECK_LMCACHE_L1_GB`, 60 in the profile |
| 9 | Two runs side by side (§5.8 step 7) are not built: ports, SSD folders, the results pointer and the pid lock are global (`EVAL_PLAN.md` §5.1) | `run_baselines.sh:42-59` | One run at a time on GPUs 0 to 3. The sweep is about a day; step 7 is dropped |
| 10 | The plan's table assumes SSD reads capped at the H200 box's 0.97 GB/s; nothing implements a cap | `EVAL_PLAN.md` §3.3 (the 70B's row), §3.7 | §3.3 measures the rate; no cap is applied. The author decides whether to add one |
| 11 | The 70B's cap and rates cannot be copied from the 14B: its rates were multiples of `unified`'s measured capacity | `EVAL_PLAN.md` §4.15 ("each cell first needs two or three cap points") | §5.1 measures them |
| 12 | Three things the box needs are not in git: `frozen/engine_fa3fix_20261122`, `frozen/engine_main1f68_20261201`, `data/eval/freeinference_swebench.programs.jsonl.gz` | `git ls-files` | §3.5 |
| 13 | `plot_rate_sweep.py` is wired to the 14B cell and cap 48 | its line 60 | `plot_rate_ttft.py` now takes `--cell` and `--cap` (§5.4) |

**Who sizes what at TP 4** (the reason for findings 2 to 4):

| System | GPU pool | Host tier, 160 GB in total | SSD tier |
|---|---|---|---|
| `unified`, `sglang_hicache` | `--max-total-tokens`: tokens a rank | per rank: `--hicache-size 40` | files per rank in `/mnt/ssd/hicache_l3`; cleaner at 90 and 80 % of the filesystem |
| `vllm_lmcache` | bytes a GPU | one LMCache server for all workers: `HOST_GB=160` as written | one L2 adapter, 1,800 GB |
| `continuum_lmcache` | bytes a GPU | per worker: `HOST_GB=40` | per worker: `SSD_CAP_GB=450` |
| `tokencake` | bytes a GPU | a total over ranks: `HOST_GB=160`, capped at 120 GiB as frozen | none |

**The launcher patch** (`evaluations/rtx70b/launcher.patch`, 8 files). It is a patch, not a change on `main`, because
every launched point pins these scripts (`inputs.sha256`): changing them under the H200 box would stop its unfinished
points. Tested on the laptop 2026-12-05 against stub servers: with nothing set, the four vLLM-family scripts write the
same `command.txt`, `run.txt` and startup facts as before, byte for byte; with `ATTN_BACKEND=FLASHINFER` they pass
`--attention-config {"backend":"FLASHINFER","use_trtllm_attention":false}` (Continuum:
`VLLM_ATTENTION_BACKEND=FLASHINFER VLLM_USE_FLASHINFER_SAMPLER=0`), and any other value stops the boot.

**The model profile** (`evaluations/models/llama3_3_70b.env`) is written except for `GPU_KV_TOKENS`, which §3.7
measures. `make_cell.py` and the launcher refuse the profile until then.

**The box's state: unknown** (nothing checked; §3.1 is the command that checks it). What must be true before §3.2:

| What | Needed | Checked by |
|---|---|---|
| GPUs | 8 x RTX PRO 6000 (sm_120), about 97,900 MiB each (estimate) | §3.1 |
| Driver | branch 580 or newer (estimate: the minimum for CUDA 13.0, which the SGLang image's torch is built for) | §3.1 |
| Checkout | this repo at `/home/wanhr/sglang`, at a commit that holds this file | §3.2 |
| Login user | any; `/home/wanhr` must exist and be writable by it | §3.2 |
| Docker with the NVIDIA runtime, `uv`, `git`, `rsync`, sudo | present | §3.1 |
| Time zone | UTC, as on the H200 box: SGLang and vLLM stamp their logs in local time, and §5.4's scripts read the stamps as UTC | §3.1, set in §3.4 |
| An SSD of at least about 2.2 TB that is not the root disk (`env/host.md` item 4) | present | §3.3 |

## 3. Part 1: from the box to five check boots

At the end of this part the four baselines pass their check boots on the 70B at TP 4 with FlashInfer in every log, the
profile holds the measured pool, and our arm's boot has shown gate B on the box itself. Nothing here depends on gate
B, so it can run while the engine work is under way.

### 3.1 Inventory the box

**Status:** not started
**Goal:** know the box before touching it: the GPUs and driver, memory, disks, tools, and the four GPUs every run uses.
**Runs on:** host, read-only
**Touches:** read-only
**Takes:** 5 min (estimate); GPU idle

```bash
# host: the GPUs, their driver and how they attach (read-only)
echo "gpus: $(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tr '\n' ';')"
echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u | tr '\n' ' ')"
echo "topology (which GPUs share a NUMA node):"; nvidia-smi topo -m | head -14
```
-> pass: 8 GPUs of one kind, about 97,900 MiB each (estimate); one driver version, 580 or newer (estimate: CUDA
13.0's minimum; §3.4's `capability` line is the real test).

```bash
# host: memory, cores, the login user, the tools (read-only)
echo "ram: $(free -g | awk '/^Mem:/ {print $2 " GB total, " $7 " GB available"}')"
echo "cores: $(nproc)"
echo "user: $(id -un), uid $(id -u), gid $(id -g)"
echo "docker: $(docker info --format '{{.ServerVersion}}' 2>&1 | head -1); nvidia runtime: $(docker info 2>/dev/null | grep -c nvidia)"
echo "uv: $(uv --version 2>&1 | head -1)"
echo "cuda toolkits: $(ls -d /usr/local/cuda-* 2>/dev/null | tr '\n' ' ')"
echo "memlock: $(ulimit -l)"
echo "time zone: $(date +'%Z %z')"
```
-> pass: about 1,744 GB of RAM (the plan's figure); a docker version and `nvidia runtime` at least 1; a `uv` version.
The toolkits line may be empty for now (§3.8 says when one is needed). Record the time zone; §3.4 sets it to UTC
when it is not `+0000`.

```bash
# host: the four GPUs every boot and run uses; record these lines in evaluations/rtx70b/LOG.md
nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader -i 0,1,2,3
```
-> prints four lines `0, GPU-..., ...` to `3, ...`. Pass: four different ids.

**Expected result:** the three blocks' pass conditions, and the four UUIDs in the log.
**If it differs:** a driver older than 580: carry on to §3.4 and read its `capability` line; if torch 2.13.0+cu130
does not see the GPUs there, stop for the author: replacing a driver is not this file's business. `uv` missing: install it for the login user (its
installer needs no root). Docker without the NVIDIA runtime: stop for the author.
**Expected lessons:** GPUs 0 to 3 are used whatever the topology shows, because the launcher waits on GPU 0's memory
after each stop (`baselines/common/lib.sh`, `bl_stop`). If the topology puts GPUs 0 to 3 on two NUMA nodes, record it:
it is a property of the row, like the PCIe-only all-reduce.

### 3.2 The checkout and the launcher patch

**Status:** not started
**Goal:** the scripts' fixed paths resolve, and the eight launcher files carry this row's knobs.
**Runs on:** host
**Touches:** eight files under `agent_cache/` (uncommitted; listed by the block below); creates `evaluations/rtx70b/LOG.md`
**Takes:** 5 min (estimate); GPU idle

The scripts hard-code `/home/wanhr/sglang` (host), `/sgl-workspace/sglang` (container) and the container name
`sglang_hicache`. Keep all three; do not edit paths.

```bash
# host: the checkout the scripts expect, and its state
echo "checkout: $(ls -d /home/wanhr/sglang/agent_cache 2>&1)"
echo "commit: $(git -C /home/wanhr/sglang log -1 --format='%h %ad %s' --date=short)"
echo "this file: $(ls /home/wanhr/sglang/agent_cache/evaluations/RTX_70B_HANDOFF.md 2>&1)"
echo "changed files before the patch: $(git -C /home/wanhr/sglang status --short | grep -vc '^??')"
```
-> pass: the folder and this file exist; `changed files before the patch: 0`.

```bash
# host: apply the launcher patch (8 files); stops when it does not apply cleanly
cd /home/wanhr/sglang && git apply --check agent_cache/evaluations/rtx70b/launcher.patch \
  && git apply agent_cache/evaluations/rtx70b/launcher.patch \
  && echo "patched files: $(git status --short | grep -c '^ M')"
```
-> prints `patched files: 8`. An `error: patch failed` line: the patch is already applied (then `git status --short`
shows the 8 files as ` M`), or a patched file moved on since 2026-12-05; in the second case stop.

```bash
# host: the eight patched scripts still parse
cd /home/wanhr/sglang/agent_cache && for f in scripts/start_server.sh baselines/common/lib.sh \
    baselines/common/run_baselines.sh baselines/vllm_vanilla/start_server.sh baselines/vllm_lmcache/start_server.sh \
    baselines/tokencake/start_server.sh baselines/continuum/start_server.sh evaluations/scripts/check_model.sh; do
  bash -n "$f" && echo "parses: $f"
done
```
-> prints eight `parses:` lines.

**Expected result:** eight patched, parsing files and a `LOG.md` with §3.1's lines.
**If it differs:** the checkout is elsewhere: move or clone it to `/home/wanhr/sglang`; if the login user is not
`wanhr`, first `sudo mkdir -p /home/wanhr && sudo chown "$(id -u):$(id -g)" /home/wanhr`.
**Expected lessons:** the patch's knobs default to the frozen values, so the 14B and 30B rows are unchanged by it; the
70B's points pin the patched files in their own `inputs.sha256`. Do not edit a pinned file after §5.1's first launch.

### 3.3 The SSD at /mnt/ssd

**Status:** not started
**Goal:** one SSD, not the root disk, mounted at `/mnt/ssd` with the two store folders, and its read rate on record.
**Runs on:** host (needs sudo)
**Touches:** `<SSD_BLOCK>` (the second block formats it: destroys its contents), `/mnt/ssd`, a 20 GB test file that the
last block deletes
**Takes:** 20 min (estimate); GPU idle

`<SSD_BLOCK>` is the block device of the SSD for the runs, as the first block shows it (for example `/dev/nvme1n1`).

```bash
# host: read-only: the block devices, where / lives, and what /mnt/ssd is now
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL | grep -v loop
echo "root source: $(findmnt -n -o SOURCE -T /)"
echo "/mnt/ssd source: $(findmnt -n -o SOURCE -T /mnt/ssd 2>/dev/null || echo 'no such path')"
```
-> pick `<SSD_BLOCK>`: an NVMe of at least about 2.2 TB that is not the root source's disk (`env/host.md` item 4). If `/mnt/ssd` is already an SSD
of its own (its source differs from the root source), skip the next block.

```bash
# host: format a BLANK disk as ext4 and mount it at /mnt/ssd (destroys everything on <SSD_BLOCK>); it stops unless
# the device has no filesystem, no partition and no mount. The format flags are the H200 box's (RUNBOOK.md §2.2): no
# 5 % root reserve, inode tables and journal written now instead of during the first runs; mounted noatime
DEV=<SSD_BLOCK>
{ [ -b "$DEV" ] && [ "$(lsblk -n "$DEV" | wc -l)" = 1 ] && [ -z "$(lsblk -n -o FSTYPE,MOUNTPOINT "$DEV" | tr -d ' \n')" ] \
    || { echo "STOP: $DEV is missing, or has a filesystem, a partition or a mount: not formatting it"; false; }; } \
&& sudo mkfs.ext4 -q -F -m 0 -L ssd -E lazy_itable_init=0,lazy_journal_init=0,discard "$DEV" \
&& sudo mkdir -p /mnt/ssd && sudo mount -o noatime "$DEV" /mnt/ssd \
&& echo "mounted: $(findmnt -n -o SOURCE,FSTYPE,SIZE,OPTIONS -T /mnt/ssd)"
```
-> prints `mounted: <SSD_BLOCK> ext4 <size> rw,noatime,...`. A `STOP` line: the disk is not blank; ask the author which
disk to use. The H200 box also mounts with `discard`, but its device takes no discards (`discard_max_bytes` 0), so the
option never sent anything there; leaving it off here keeps that.

```bash
# host: the two store folders; the baselines write theirs as the login user
sudo mkdir -p /mnt/ssd/hicache_l3 /mnt/ssd/baselines && sudo chown "$(id -u):$(id -g)" /mnt/ssd/baselines
echo "ssd: $(findmnt -n -o SOURCE,FSTYPE,SIZE,AVAIL -T /mnt/ssd)"
echo "root: $(findmnt -n -o SOURCE -T /)"
```
-> pass: the `ssd` source differs from the `root` source; ext4 or xfs; at least about 2.2 TB available. On a smaller disk the SGLang cleaner can start deleting pages, which it never did on the H200: record the size and tell the author. Record the line.

```bash
# host: the SSD's format against the H200 box's (read-only): root reserve, features, lazy init, discard support
DEV=$(findmnt -n -o SOURCE -T /mnt/ssd)
DISK=$(lsblk -no PKNAME "$DEV" | head -1); [ -n "$DISK" ] || DISK=$(basename "$DEV")
echo "reserved blocks: $(sudo tune2fs -l "$DEV" | sed -n 's/^Reserved block count: *//p')"
echo "features: $(sudo tune2fs -l "$DEV" | sed -n 's/^Filesystem features: *//p')"
echo "lazy init threads: $(pgrep -xc ext4lazyinit)"
echo "discard_max_bytes: $(cat "/sys/class/block/$DISK/queue/discard_max_bytes")"
echo "mount options: $(findmnt -n -o OPTIONS -T /mnt/ssd)"
```
-> pass: `reserved blocks: 0`, and `lazy init threads: 0` before the first run (another number: the kernel is still
zeroing inode tables; wait until it prints 0). Record the other three lines. The H200 box prints (measured
2026-12-14, `evaluations/env/host.md`): features `has_journal ext_attr resize_inode dir_index filetype needs_recovery
extent 64bit flex_bg sparse_super large_file huge_file dir_nlink extra_isize metadata_csum`, `discard_max_bytes: 0`,
mount options `rw,noatime,discard`. On xfs the first two lines print nothing (tune2fs reads ext4 only). An SSD that
was already formatted (the first block skipped) and keeps a reserve: the cleaner's 90 % mark (§2's table) is then
reached about 5 points early; record it and tell the author.

```bash
# host: the SSD's sequential rates with O_DIRECT: writes a 20 GB file, reads it for 30 s, deletes it (about 2 min)
command -v fio > /dev/null || sudo apt-get install -y fio > /dev/null
fio --name=prep --filename=/mnt/ssd/fio_test --size=20G --bs=1M --rw=write --direct=1 --ioengine=libaio --iodepth=16 \
  | grep -E 'WRITE: bw=' | sed 's/^ */write: /'
fio --name=seqread --filename=/mnt/ssd/fio_test --size=20G --bs=1M --rw=read --direct=1 --ioengine=libaio --iodepth=16 \
    --runtime=30 --time_based | grep -E 'READ: bw=' | sed 's/^ */read: /'
rm -f /mnt/ssd/fio_test; echo "test file left: $(ls /mnt/ssd/fio_test 2>/dev/null | wc -l)"
```
-> prints a `write:` and a `read:` line with `bw=...` and `test file left: 0`. No pass condition: record both lines.

**Expected result:** `/mnt/ssd` on its own SSD with `hicache_l3` and `baselines` inside, and the two rates in the log.
For comparison, the H200 box's volume reads about 2 GB/s raw (measured, `EVAL_PLAN.md` §3.7; its method is not
recorded, so compare loosely).
**If it differs:** the only SSD is the root disk: stop for the author. The filesystem is far over 3 TB: carry on and
record its size; the SGLang cleaner's 90 % mark is then above LMCache's fixed 1,800 GB, which matters only if a store
passes 1,800 GB (each `DONE` line prints `ssd used` and `baseline store`). On the H200 the 14B's headline runs reached both limits: Continuum's LMCache store filled the 1.8 TB cap at cap 128, and unified's L3 held 1.92 TB at cap 96, 78 % of the disk (`env/host.md` item 4). The 70B writes 327,680 B of KV a token, twice the 14B's.
**Expected lessons:** this SSD is probably faster than the H200 box's volume, which makes reading on demand cheaper for
every system in this row. The plan assumed a cap at the H200 box's rate (§2, finding 10); none is applied, so the
rate goes into the record and the author decides. The mount does not survive a reboot unless an `/etc/fstab` line is
added; §5.3's first block checks it before every launch.

### 3.4 The SGLang container

**Status:** not started
**Goal:** one long-lived container `sglang_hicache` with the image and kernel package every SGLang number was taken
with, which sees the GPUs, the repo, the weights folder and the SSD; and the host's clock in UTC, as on the H200 box.
**Runs on:** host; inside it via `docker exec sglang_hicache ...`
**Touches:** pulls about 20 GB into docker's storage and tags it; creates the container and
`/home/wanhr/.cache/huggingface`; one `pip install` inside the container; the host's time zone when it is not UTC
**Takes:** 15 to 30 min (estimate: the pull); GPU idle

```bash
# host: pull the image by its digest (about 20 GB; skipped when present), then give it the nightly tag the steps name
IMAGE=lmsysorg/sglang@sha256:19b8fa1223cc339c1eae7a5b703f1a8c2543b5b119155bf3d7efaef18f77f007
TAG=lmsysorg/sglang:nightly-dev-20260907-30705c00
docker image inspect "$IMAGE" > /dev/null 2>&1 && echo "image: present" || { docker pull "$IMAGE" && echo "image: pulled"; }
docker tag "$IMAGE" "$TAG" && echo "image: $(docker image inspect "$TAG" --format '{{index .RepoDigests 0}}')"
```
-> prints `image: present` or the pull's progress and `image: pulled`, then
`image: lmsysorg/sglang@sha256:19b8fa1223cc339c1eae7a5b703f1a8c2543b5b119155bf3d7efaef18f77f007`. `manifest unknown`:
Docker Hub no longer holds the digest; stop for the author (no other image stands in for it).

```bash
# host: create the container; refuses when the name exists, when the tag is not the pinned digest, or when /mnt/ssd is
# on the root disk. L3_DEVICE is the SSD as the container sees it (our start script checks it); HF_HUB_OFFLINE keeps
# every boot off the network.
IMAGE=lmsysorg/sglang@sha256:19b8fa1223cc339c1eae7a5b703f1a8c2543b5b119155bf3d7efaef18f77f007
TAG=lmsysorg/sglang:nightly-dev-20260907-30705c00
ID=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null)
mkdir -p /home/wanhr/.cache/huggingface
SSD_SRC=$(docker run --rm --pull never --entrypoint findmnt -v /mnt/ssd:/mnt/ssd "$TAG" -n -o SOURCE -T /mnt/ssd | tail -1)
echo "ssd source in a container: $SSD_SRC; root source: $(findmnt -n -o SOURCE -T /)"
{ [ -n "$ID" ] && [ "$(docker image inspect -f '{{.Id}}' "$TAG" 2>/dev/null)" = "$ID" ] || { echo "STOP: $TAG is not the pinned digest"; false; }; } \
&& { [ -n "$SSD_SRC" ] && [ "$SSD_SRC" != "$(findmnt -n -o SOURCE -T /)" ] || { echo "STOP: /mnt/ssd is on the root disk"; false; }; } \
&& { ! docker inspect sglang_hicache > /dev/null 2>&1 || { echo "STOP: sglang_hicache exists; docker start it, never recreate"; false; }; } \
&& docker run -itd --pull never --name sglang_hicache \
     --gpus all --ipc=host --network=host --privileged \
     --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
     -v /home/wanhr/sglang:/sgl-workspace/sglang \
     -v /home/wanhr/.cache/huggingface:/root/.cache/huggingface \
     -v /mnt/ssd:/mnt/ssd:rshared \
     -e L3_DEVICE="$SSD_SRC" -e HF_HUB_OFFLINE=1 \
     "$TAG" /bin/zsh \
&& echo "created: $(docker ps --format '{{.Names}} {{.Status}}' | grep sglang_hicache)"
```
-> prints the two sources, a container id, then `created: sglang_hicache Up ...`. Flags as the H200 box's container
(`RUNBOOK.md` §2.3) plus the two `-e`.

```bash
# host: the kernel package the frozen engines need, PyPI's sglang-kernel 0.4.7 wheel checked against its sha256
docker exec sglang_hicache pip install --no-deps --require-hashes \
    -r /sgl-workspace/sglang/agent_cache/evaluations/env/sglang_kernel.lock 2>&1 \
  | grep -E '^(Successfully installed|Requirement already satisfied|ERROR)'
```
-> prints `Successfully installed sglang-kernel-0.4.7`. `ERROR: THESE PACKAGES DO NOT MATCH THE HASHES ...`: nothing
was installed; stop for the author. Never install it by name alone (the engine's boot error suggests `pip install
sglang-kernel --force-reinstall`): that brings the newest kernel and its dependencies.

```bash
# host: the host's time zone to UTC when it is not (the baselines run on the host and stamp their logs in its zone)
[ "$(date +%z)" = +0000 ] && echo "host zone: already $(date +'%Z %z')" \
  || { sudo timedatectl set-timezone Etc/UTC && echo "host zone: now $(date +'%Z %z')"; }
```
-> prints `host zone: already UTC +0000` or `host zone: now UTC +0000`. Record which in the log.

```bash
# host: what the container holds and sees
docker exec sglang_hicache pip list --format=freeze | diff - /home/wanhr/sglang/agent_cache/evaluations/env/sglang_container_freeze.txt \
  && echo "packages: equal to the H200 box's container"
docker exec sglang_hicache bash -c 'pip list 2>/dev/null | grep -iE "^(torch|triton|sglang-kernel|flashinfer-python|nixl[a-z0-9-]*|transformers) "'
docker exec sglang_hicache python3 -c "import torch; print('capability:', torch.cuda.get_device_capability(0), 'gpus:', torch.cuda.device_count())"
docker exec sglang_hicache bash -c 'echo "memlock: $(ulimit -l)"; echo "L3_DEVICE: $L3_DEVICE"; echo "HF_HUB_OFFLINE: $HF_HUB_OFFLINE"; echo "zone: $(date +"%Z %z")"; echo "repo: $(ls -d /sgl-workspace/sglang/agent_cache)"; echo "client: $(python3 -B /sgl-workspace/sglang/agent_cache/scripts/replay_programs.py --help | head -1 | cut -c1-40)"; echo "matplotlib: $(python3 -c "import matplotlib; print(matplotlib.__version__)" 2>&1 | tail -1)"'
```
-> pass: `packages: equal to the H200 box's container` (all 361 packages); torch 2.13.0+cu130, triton 3.7.1,
sglang-kernel 0.4.7, flashinfer-python 0.6.18, nixl 1.4.1, transformers 5.12.1 (`baselines/FROZEN.md` §3,
`evaluations/env/container.txt`); `capability: (12, 0) gpus: 8`; `memlock: unlimited`; `L3_DEVICE` equal to the SSD
source; `HF_HUB_OFFLINE: 1`; `zone: UTC +0000`; the repo path; a `usage:` line; `matplotlib: 3.11.1`.

**Expected result:** the five blocks' pass conditions.
**If it differs:** a `<` or `>` line from the package check, or another version of one of the six packages: stop; the
image and the kernel are the pin, do not upgrade inside it. `gpus: 0` or a CUDA error: the driver (§3.1).
**Expected lessons:** the bind mount replaces only the Python package; the compiled kernels come from the image and
the one kernel wheel, which is why both are pinned, the image by digest and the wheel by hash. After a reboot
`docker start sglang_hicache` brings it back; never recreate it, or the first boots pay the kernel compiles again.

### 3.5 Engine copies, the trace, the weights

**Status:** not started; checkpoint A
**Goal:** the three things git does not hold, and the gated model, are on the box and are the right bytes.
**Runs on:** host; the download inside the container
**Touches:** `agent_cache/frozen/` (two folders), `agent_cache/data/eval/` (one file),
`/home/wanhr/.cache/huggingface` (about 141 GB), `/tmp/e1f68` (a scratch tree)
**Takes:** 1 to 2 h (estimate: the download); GPU idle

Checkpoint A, two things from the author:
- `<H200_HOST>`: an ssh name of the H200 box this box can reach (or the three items delivered another way).
- The Hugging Face token of an account that has accepted Llama 3.3's licence. The author sets it in the shell with
  `read -rs HF_TOKEN && export HF_TOKEN`. Never print it, never write it to a file.

```bash
# host: copy the two frozen engine copies and the trace from the H200 box
H200=<H200_HOST>
mkdir -p /home/wanhr/sglang/agent_cache/frozen /home/wanhr/sglang/agent_cache/data/eval
rsync -a "$H200:/home/wanhr/sglang/agent_cache/frozen/engine_fa3fix_20261122" \
         "$H200:/home/wanhr/sglang/agent_cache/frozen/engine_main1f68_20261201" /home/wanhr/sglang/agent_cache/frozen/
rsync -a "$H200:/home/wanhr/sglang/agent_cache/data/eval/freeinference_swebench.programs.jsonl.gz" \
         /home/wanhr/sglang/agent_cache/data/eval/
echo "engines: $(ls /home/wanhr/sglang/agent_cache/frozen | tr '\n' ' ')"
```
-> prints `engines: engine_fa3fix_20261122 engine_main1f68_20261201`.

```bash
# host: the trace against the hash the 14B sweep pinned; the newer engine against its commit; the older one's hash
cd /home/wanhr/sglang/agent_cache
echo "trace: $(sha256sum data/eval/freeinference_swebench.programs.jsonl.gz | cut -c1-64)"
echo "want:  4d318b19a461d7b54153276e38ff36a64d0dc20401744ca175c8de1cc7d99ac6"
rm -rf /tmp/e1f68 && mkdir -p /tmp/e1f68 && git -C /home/wanhr/sglang archive 1f68567e93 python | tar -x -C /tmp/e1f68
echo "engine_main1f68: .py files differing from commit 1f68567e93: $(diff -rq -x __pycache__ /tmp/e1f68/python frozen/engine_main1f68_20261201/python | grep -c '\.py')"
echo "engine_fa3fix tree hash: $(cd frozen/engine_fa3fix_20261122 && find python -type f -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)"
```
-> pass: the two trace lines are equal (the hash is in every 14B rate point's `inputs.sha256`); `0` differing `.py`
files (`results/campaign46/README.txt:4` says the copy is that commit's `python/`; not re-checked on the laptop).
Record the last line; the author compares it with the same command on the H200 box.

```bash
# host: download the weights inside the container (141.1 GB; needs HF_TOKEN in this shell; about 1 h, estimate)
[ -n "${HF_TOKEN:-}" ] || echo "STOP: HF_TOKEN is not set in this shell (checkpoint A)"
[ -n "${HF_TOKEN:-}" ] && docker exec -e HF_HUB_OFFLINE=0 -e HF_TOKEN="$HF_TOKEN" sglang_hicache python3 -c "
from huggingface_hub import snapshot_download
print('snapshot:', snapshot_download('meta-llama/Llama-3.3-70B-Instruct', ignore_patterns=['original/*']))"
```
-> prints `snapshot: /root/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/<hash>`. Watch
it from another shell with `du -sh /home/wanhr/.cache/huggingface/hub`. Interrupted: run it again; it resumes.

```bash
# host: the weights as the launcher will read them
S=/home/wanhr/.cache/huggingface/hub/models--meta-llama--Llama-3.3-70B-Instruct/snapshots
echo "shards: $(ls "$S"/*/model-*.safetensors | wc -l)"
echo "size: $(du -cL --block-size=1G "$S"/*/model-*.safetensors | tail -1 | cut -f1) GiB"
echo "readable by $(id -un): $(for f in "$S"/*/model-*.safetensors; do [ -r "$f" ] || echo no; done | sort -u | grep -c no)"
```
-> pass: `shards: 30`, `size: 132 GiB` (141.1 GB, derived), `readable by ...: 0`.

**Expected result:** the four blocks' pass conditions.
**If it differs:** the trace hash differs: stop; a different trace is a different experiment. `.py` files differ from
the commit: use the H200 box's copy as it is (it is what the 14B rows ran) and record the differing files. A 401 or
"gated repo" error: the token's account has not accepted the licence.
**Expected lessons:** both SGLang lines need both engine copies (`unified` runs `engine_main1f68_20261201`,
`sglang_hicache` runs `engine_fa3fix_20261122`); the launcher stops at its first check if either is missing.

Enter the printed `<hash>` in place of `-` on the `llama3_3_70b.env` line of `evaluations/models/REVISIONS.txt`. The
launcher refuses a profile without a pinned revision (`STOP: ...: .../REVISIONS.txt pins no revision for
evaluations/models/llama3_3_70b.env (got '-')`). The copies rsynced from the H200 box must match
`evaluations/ENGINES.txt`; check with `python3 -B evaluations/scripts/tree_id.py frozen/<copy>/python`.

### 3.6 The baselines' environments

**Status:** not started
**Goal:** the four vLLM-family environments at the frozen versions, plus FlashInfer 0.3.0 in Continuum's.
**Runs on:** host
**Touches:** `baselines/{vllm_vanilla,vllm_lmcache,tokencake,continuum}/.venv` (about 8 to 9 GB each), `src/` and
`wheels/` under TokenCake and Continuum (all git-ignored); `baselines/continuum/requirements.lock` (one added
package: a recorded deviation)
**Takes:** 30 to 60 min (estimate); GPU idle

```bash
# host: the two PyPI environments, installed from their lock files; each script then checks its venv against its lock
cd /home/wanhr/sglang/agent_cache/baselines && for s in vllm_vanilla vllm_lmcache; do
  echo "$s: $(bash "$s/setup.sh" 2>&1 | tail -1)"
done
```
-> prints `vllm_vanilla: vllm 0.33.0 torch 2.14.0... cuda available True` and `vllm_lmcache: vllm 0.33.0 lmcache
0.5.7.post1 torch 2.14.0... cuda available True`. A `STOP: .venv differs from requirements.lock` line: stop and report
what `bash <system>/setup.sh` prints above it.

```bash
# host: the two forks at their pinned commits (each script clones, builds, and stops when the venv differs from its
# requirements.lock; neither rewrites the lock)
cd /home/wanhr/sglang/agent_cache/baselines && bash tokencake/setup.sh 2>&1 | tail -2 && bash continuum/setup.sh 2>&1 | tail -2
echo "lock files changed by the rebuild: $(git -C /home/wanhr/sglang status --short -- agent_cache/baselines | grep -c 'requirements.lock')"
```
-> each script ends with a version line (`... tokencake ok`; `vllm 0.10.2 lmcache 0.3.6 torch 2.8.0 pin threshold
...`). Pass: those two lines, and `lock files changed by the rebuild: 0`.

```bash
# host: Continuum's environment gains FlashInfer 0.3.0, the release vLLM 0.10.2 expects, resolved as of its day
cd /home/wanhr/sglang/agent_cache/baselines/continuum \
  && uv pip install -q --python .venv/bin/python --exclude-newer 2025-09-16T00:00:00Z flashinfer-python==0.3.0 \
  && uv pip freeze --python .venv/bin/python > requirements.lock \
  && echo "lock diff: $(git -C /home/wanhr/sglang diff --stat -- agent_cache/baselines/continuum/requirements.lock | tail -1)"
```
-> prints `lock diff: 1 file changed, N insertions(+)`. Pass: insertions only (FlashInfer and what it brought).
Record the added lines (`git diff` of that file).

```bash
# host: the versions and the forks' commits
cd /home/wanhr/sglang/agent_cache/baselines && for s in vllm_vanilla vllm_lmcache tokencake continuum; do
  echo "$s: $("$s/.venv/bin/python" -c "
import importlib.metadata as m
def v(p):
    try: return m.version(p)
    except Exception: return '-'
print(' '.join(f'{p}={v(p)}' for p in ('vllm', 'torch', 'triton', 'flashinfer-python', 'lmcache')))")"
done
echo "tokencake fork: $(git -C tokencake/src/TokenCake rev-parse --short HEAD); continuum fork: $(git -C continuum/src/vllm-continuum rev-parse --short HEAD)"
```
-> pass (`baselines/FROZEN.md` §3): `vllm_vanilla` and `vllm_lmcache` vllm 0.33.0, torch 2.14.0, triton 3.8.0,
flashinfer-python 0.7.2.post1, and lmcache 0.5.7.post1 in the second; `tokencake` vllm 0.22.0 (a `+precompiled`
suffix is fine), torch 2.11.0+cu130, triton 3.6.0, flashinfer-python 0.6.11.post2; `continuum` vllm 0.10.2, torch
2.8.0, triton 3.4.0, flashinfer-python 0.3.0, lmcache 0.3.6; forks `1901ebf` and `316a587`.

**Expected result:** the four blocks' pass conditions.
**If it differs:** a `STOP: .venv differs from requirements.lock` line from a fork's script: stop and report the
lines above it (`<` the lock, `>` the venv); the lock is unchanged. TokenCake's torch is the `+cu130` build whatever
the driver (`tokencake/setup.sh` passes `--torch-backend=cu130`); a driver older than 580 cannot run it (§3.1).
FlashInfer 0.3.0 does not install as of 2025-09-16: stop; the plan's pin (`EVAL_PLAN.md` §3.7) is then wrong.
**Expected lessons:** the versions are the freeze. The one change, FlashInfer in Continuum's environment, is the
deviation `EVAL_PLAN.md` §5.8 asks the author to accept; §5.5 reports it.

### 3.7 Measure the GPU pool and finish the profile

**Status:** not started
**Goal:** the pool our engine profiles at TP 4, written into the profile, so all five systems get the same GPU memory.
**Runs on:** host, with the server in the container; GPUs 0 to 3
**Touches:** one run folder `results/<UTC>_three_tier_wc_custom_L1nat_H40`; `/mnt/ssd/hicache_l3`;
`evaluations/models/llama3_3_70b.env` (one line)
**Takes:** 15 to 45 min (estimate: the first boot compiles kernels for sm_120); GPUs busy

```bash
# host: boot the stock tiering arm on the 70B at TP 4 with no pool pinned, to read the pool it profiles
# (waits up to 40 min; watch: tail -f /home/wanhr/sglang/agent_cache/results/$(cat /home/wanhr/sglang/agent_cache/results/.current_run)/server.log)
docker exec -e HOST_GB=40 -e MODEL=meta-llama/Llama-3.3-70B-Instruct -e CTX=131072 -e KV_DTYPE=auto -e TEMPLATE= \
  -e L3_CLEANER_PCT=90,80 -e ENGINE_PYTHONPATH=/sgl-workspace/sglang/agent_cache/frozen/engine_main1f68_20261201/python \
  -e SERVER_EXTRA='--tp-size 4 --attention-backend flashinfer --host 127.0.0.1' \
  sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/start_server.sh three_tier_wc NAT160
```
-> prints `READY: three_tier_wc after <N>s`, then labelled facts. Pass: `device pool: max_total_num_tokens=<POOL>`
with `<POOL>` between 560,000 and 660,000 (the plan's estimate is about 616,000); a `host pool:` of about 488,300 tokens (derived:
40 GB at 81,920 B a token a rank; the script's `want 40 GB` is one rank's share of the 160 GB); `nixl backend: 1` or
more.

```bash
# host: the kernel, the TP size and the GPUs it took; then stop it
R=/home/wanhr/sglang/agent_cache/results/$(cat /home/wanhr/sglang/agent_cache/results/.current_run)
echo "attention: $(grep -ao "'attention_backend': '[a-z0-9_]*'" "$R/server.log" | sort -u | tr '\n' ' ')"
echo "tp: $(grep -ao "'tp_size': [0-9]*" "$R/server.log" | sort -u | tr '\n' ' ')"
echo "pool per rank: $(grep -aoE 'max_total_num_tokens=[0-9]+' "$R/server.log" | sort | uniq -c | tr '\n' ';')"
echo "direct I/O warnings: $(grep -aic 'direct' "$R/server.log")"
echo "all-reduce lines: $(grep -ai 'all.\?reduce' "$R/server.log" | cut -c1-160 | sort -u | head -3 | tr '\n' ';')"
echo "gpu memory used MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh | tail -1
```
-> pass: `'attention_backend': 'flashinfer'`; `'tp_size': 4`; one pool value on every rank; GPUs 0 to 3 at about 85 %
of their memory and GPUs 4 to 7 near 0. Record the `direct I/O warnings` lines if the count is not 0 (read them: a
fallback to buffered I/O would let the page cache serve SSD reads) and the all-reduce lines.

```bash
# host: write the measured pool into the profile (replace <POOL> with the number the first block printed)
cd /home/wanhr/sglang/agent_cache && sed -i 's/^GPU_KV_TOKENS=.*/GPU_KV_TOKENS=<POOL>/' evaluations/models/llama3_3_70b.env \
  && echo "profile: $(grep '^GPU_KV_TOKENS=' evaluations/models/llama3_3_70b.env)"
```
-> prints `profile: GPU_KV_TOKENS=<POOL>`.

**Expected result:** a pool near 616,000 tokens on all four ranks, FlashInfer, TP 4, and the profile complete.
**If it differs:** the boot dies with an unsupported-architecture or missing-kernel error: SGLang's own kernels have no
sm_120 build in this image; stop for the author. A pool under 560,000: check `gpu memory used` before the boot (another
process on GPUs 0 to 3) and the driver's reported memory (§3.1); record it and carry on: the measured value is the
rule. `STOP: /mnt/ssd/hicache_l3 is not on ...`: the container's `L3_DEVICE` is not the mount's source (§3.4).
**Expected lessons:** the stock arm boots at TP 4 on the engine copy that our arm cannot use at TP 4 (§4): tensor
parallelism itself works; only our policy code is single-rank. Every system is pinned to this one number: SGLang in
tokens a rank, the vLLMs in bytes a GPU (`<POOL>` x 81,920).

### 3.8 Check boots of the five systems

**Status:** not started
**Goal:** each system boots the 70B at TP 4 with FlashInfer, restores cached prefixes bit-exactly from each of its
tiers, and its log names its kernel; and our arm's boot shows gate B.
**Runs on:** host (the launcher boots SGLang in the container, the baselines on the host); GPUs 0 to 3
**Touches:** `evaluations/checks/llama3_3_70b/`, one run folder a boot under `results/`, `/mnt/ssd` (wiped first)
**Takes:** 1.5 to 4 h (estimate: about 15 min a system once its kernels are compiled; a first boot can take 35 min,
as TokenCake's did on the H200 box, `baselines/tokencake/README.md:50`); GPUs busy

```bash
# host: check boots of the four baselines, then our arm (which is expected to fail at boot: gate B)
cd /home/wanhr/sglang/agent_cache && mkdir -p evaluations/checks/llama3_3_70b \
  && setsid nohup bash evaluations/scripts/check_model.sh llama3_3_70b hicache vllm_lmcache continuum_lmcache tokencake ours \
       > evaluations/checks/llama3_3_70b/check_model.log 2>&1 < /dev/null &
```
-> prints nothing. Watch: `tail -f /home/wanhr/sglang/agent_cache/evaluations/checks/llama3_3_70b/check_model.log`.
Done when that log ends `ALL CHECKS ENDED`. Stop it: the commands in `check_model.sh`'s header.

```bash
# host: the verdicts, then each system's kernel, TP size and pool as its server logged them
cd /home/wanhr/sglang/agent_cache/evaluations/checks/llama3_3_70b && cat summary.txt
for s in hicache vllm_lmcache continuum_lmcache tokencake; do
  echo "== $s: $(sed -n '/--- kernels and context/,$p' "$s.log" | grep -aE 'attention|FLASHINFER|FlashInfer|tp_size|tensor_parallel|KV cache size|max_total_num_tokens' | tr -s ' ' | tr '\n' ';')"
done
```
-> pass: `hicache`, `vllm_lmcache`, `continuum_lmcache` and `tokencake` each `PASS (check and probe; ...)`; `ours:
FAIL (boot)`. Kernels (`EVAL_PLAN.md` §5.8): SGLang `'attention_backend': 'flashinfer'` and `'tp_size': 4`; vLLM 0.33
and TokenCake `Using AttentionBackendEnum.FLASHINFER backend`; Continuum `Using FlashInfer backend on V1 engine`; all
three `tensor_parallel_size=4` or `'tensor_parallel_size': 4` (if a version logs neither, its run's `command.txt` has
`--tensor-parallel-size 4`). Pools: `GPU KV cache size: 100,000 tokens` (within one 16-token block) for the three
vLLMs (as the 14B's check boots logged, `evaluations/checks/qwen3_14b/`), `max_total_num_tokens=99968` for SGLang
(100,000 page-aligned): this is the proof that the per-GPU bytes are right.

```bash
# host: the reason our arm's boot failed, from the server log of its run (the newest folder of that arm)
cd /home/wanhr/sglang/agent_cache && R=$(ls -dt results/*_three_tier_wc_oracle_v2_nu_owned_* | head -1) \
  && echo "run: $R" && echo "reason: $(grep -a 'next-turn-prefetch on needs' "$R/server.log" | head -1 | cut -c1-200)"
```
-> prints `run: results/<UTC>_three_tier_wc_oracle_v2_nu_owned_custom_L1nat_H30` and `reason: ... ValueError:
--hicache-storage-next-turn-prefetch on needs TP = PP = 1 without DP attention`. That line is gate B (§4). An empty
reason, or another one: a different problem; report the log's last 40 lines.

**Expected result:** four PASS lines with FlashInfer and TP 4 in each log, and `ours: FAIL (boot)` with the line above.
At the end of `summary.txt`, the probes at 8,000 and 36,000 tokens compared across engines: `same top` on every pair
and a `largest difference between engines` under about 0.1 (the 14B's was 0.0674, measured 2026-12-02; this model has
no rope override, so there is no control and no PASS line).
**If it differs:**
- A baseline's line says `FAIL (boot)` and its log ends `not ready after 1800s`: a first boot compiling kernels. Run
  that system alone, `bash evaluations/scripts/check_model.sh llama3_3_70b <system>`; the compile cache is warm then.
- A vLLM boot log names `nvcc`, `CUDA_HOME` or `compute_120`: FlashInfer's run-time compile has no toolkit that knows
  sm_120. Install the toolkit only, never a driver package (`sudo apt-get install -y cuda-toolkit-12-9`; the plan:
  12.9 or newer for TokenCake, 12.8 or 12.9 for Continuum), then add `CUDA_HOME=/usr/local/cuda-12.9` and
  `PATH=/usr/local/cuda-12.9/bin:$PATH` as two lines at the end of `evaluations/models/llama3_3_70b.env`, and rerun
  that system.
- A boot rejects `use_trtllm_attention`: that vLLM version has no such key. Stop; the pin needs another spelling for
  it, which is the author's call (the log must show no TRT-LLM attention either way).
- `continuum_lmcache` boots, but a `cached` stage says the logprobs DIFFER: the plan's blocker, LMCache 0.3.6 copying
  KV to the wrong addresses under FlashInfer's layout. Stop for the author with `continuum_lmcache.log`. The options
  are the plan's (§5.8 "If it differs": a ported LMCache, dropping that arm for the 70B, or Triton attention for the
  whole row) and the one in §2 (0.3.6's layerwise mode).
- `GPU KV cache size` is 25,000 or 400,000 tokens: the per-GPU bytes are wrong by the TP size; check the profile's
  `KV_BYTES_PER_TOKEN=81920`.
- `vllm_lmcache` passes, but the moved series in its log show no `lookup_hit_l1`: its L1 stage was served from disk;
  check that the profile's `CHECK_LMCACHE_L1_GB=60` reached it (`host_gb=60` in that run's `run.txt`).
**Expected lessons:** the checks compare first-token logprobs of a restored prefix against a warm run to 0.02
(`baselines/common/check_server.py`, `EXACT_TOL`), so a wrong copy on any one rank fails a `cached` stage: a boot
alone proves nothing about tiers at TP 4.

### 3.9 The level table and TokenCake's own check

**Status:** not started
**Goal:** each engine's recompute time under the common kernel, to see whether the row is level; and TokenCake's CPU
preservation working across four ranks.
**Runs on:** host; GPUs 0 to 3
**Touches:** `evaluations/checks/llama3_3_70b/` (three more logs), run folders under `results/`
**Takes:** 1 to 2 h (estimate: four boots); GPUs busy

```bash
# host: the three engines without lower tiers, whose checks recompute an evicted 20,000-token prompt (about 45 min)
cd /home/wanhr/sglang/agent_cache && setsid nohup bash evaluations/scripts/check_model.sh llama3_3_70b sglang_vanilla vllm_vanilla continuum \
     >> evaluations/checks/llama3_3_70b/check_model.log 2>&1 < /dev/null &
```
-> prints nothing; done when the log ends `ALL CHECKS ENDED` again. Pass: three more `PASS` lines in `summary.txt`.

```bash
# host: every check's TTFT per system (cold includes first-request compiles; the recomputed stage is the speed measure)
cd /home/wanhr/sglang/agent_cache && for s in sglang_vanilla vllm_vanilla continuum tokencake hicache vllm_lmcache continuum_lmcache; do
  r=$(grep -a -- '--- run dir: ' "evaluations/checks/llama3_3_70b/$s.log" | tail -1 | awk '{print $NF}')
  echo "$s: $(python3 -c "import json, sys; print([(c['check'], round(c['ttft'], 3)) for c in json.load(open(sys.argv[1]))['checks']])" "results/$r/check_llama3_3_70b.json" 2>&1 | tail -1)"
done
```
-> prints one list a system, e.g. `[('cold', ...), ('warm', ...), ('extend', ...), ('gpu_evicted', ...)]`. Record
all seven lines. The level check is the `gpu_evicted` time of `sglang_vanilla`, `vllm_vanilla`, `continuum` and
`tokencake`: the four engine builds recomputing the same 20,000 tokens.

```bash
# host: TokenCake's preservation at TP 4: a session's prefix saved to CPU memory on a stall, found by its next turn
# (--wait-s 60: this box's fill takes about 30 s, and at 10 TokenCake never saves; the author's choice of 2026-12-08)
cd /home/wanhr/sglang/agent_cache && ( set -a; . evaluations/models/llama3_3_70b.env; set +a
  bash baselines/common/run_check.sh tokencake session70b GPU_KV_TOKENS=100000 CTX=65536 HOST_GB=30 \
    "SERVER_EXTRA=--host=127.0.0.1 $VLLM_MODEL_FLAGS" -- check_session.py --backend tokencake --prompt-tokens 20000 \
    --fill 8x16000 --wait-s 60 --metrics http://127.0.0.1:30000/metrics ) 2>&1 | tail -8
```
-> prints `turn 1: <n> of <m> prompt tokens cached, TTFT ... s` and the moved series. Pass: about 20,000 of about
20,500 cached, with `cpu_hit_tokens` or `external_prefix_cache_hits_total` up by about 20,000 (on the H200 box at TP 1:
20,000 of 20,528, `baselines/tokencake/README.md:58-63`, measured 2026-11-21).

**Expected result:** four recompute times within about 1.3x of each other (estimate; on the H200 box under FA3 they
were 0.561 to 0.568 s, `baselines/FROZEN.md` §5), and TokenCake's turn 1 served from CPU memory.
**If it differs:** the recompute times differ by more than 1.3x: record them and stop for the author before Part 2;
the row is then not level under its kernels (FlashInfer; FlashAttention 2 for Continuum), and the paper must say so or the row moves to another kernel
(`EVAL_PLAN.md` §5.8, step 6). TokenCake's turn 1 finds 0 cached: its preservation does not work at TP 4 in this
release (upstream validated TP 1 only, `EVAL_PLAN.md` §3.7); stop for the author.
**Expected lessons:** each engine runs its own kernel build (FlashInfer 0.6.18, 0.7.2.post1 and 0.6.11.post2; for
Continuum, vLLM 0.10.2's FlashAttention 2 since 2026-12-08), so "the same kernel" is a level, not one binary; this table is the evidence for or against calling the row level.

## 4. The gate before Part 2: our arm at TP 4

**Status:** closed (2026-12-05); checkpoint B
**Goal:** an engine copy on which our arm, `three_tier_wc_oracle_v2_nu_owned` with `evaluations/systems/unified.env`,
boots and passes its check at TP 4, so the sweep has its fifth method and its calibration.
**Runs on:** not this file's work: an engine change, by the author
**Touches:** none here; the author delivers a folder `agent_cache/frozen/<ENGINE_TP>` (the engine's `python/` tree)
**Takes:** engine work of days plus its validation (estimate; not scoped here); then about 20 min for the block below

Why it is closed: our design decides from a clock and from I/O completions that each TP rank sees on its own, and the
ranks must run identical batches. So the prefetcher refuses to start (`next_turn_prefetch.py:597-603`), the load hold
turns itself off (`prefill_load_hold.py:38-75`), and the admission pass-over and the retention switches assume one
rank (`admission_pass_over.py:56`, `storage_retention.py:63`). Stock HiCache agrees its per-rank state through
all-reduce, which is why §3.7's arm boots. Do not patch these guards to get a boot: with the guards removed the ranks
diverge, and the run hangs or computes on mismatched caches.

Without `unified` there is no calibration (§5.1 measures `unified`'s capacity) and no sweep. Stop here, report Part 1
(§5.5's list as far as it applies), and wait.

When the author delivers `<ENGINE_TP>`, it needs its own line in `evaluations/ENGINES.txt` (copy, commit,
`git rev-parse <commit>:python`) before its first launch, or the launcher stops at its first check:

```bash
# host: our arm's check boot on the delivered engine copy (replace <ENGINE_TP> with the folder's name; about 20 min)
cd /home/wanhr/sglang/agent_cache && [ -d "frozen/<ENGINE_TP>/python" ] \
  && OURS_ENGINE=<ENGINE_TP> bash evaluations/scripts/check_model.sh llama3_3_70b ours 2>&1 | tail -6
grep -a '^ours:' evaluations/checks/llama3_3_70b/summary.txt | tail -1
```
-> pass: `ours: PASS (check and probe; run ...)`.

**Expected result:** `ours: PASS`, with `'attention_backend': 'flashinfer'`, `'tp_size': 4` and
`max_total_num_tokens=99968` among its kernel lines in `evaluations/checks/llama3_3_70b/ours.log`, and no line
saying a switch was ignored (`grep -ai 'is ignored' results/<its run>/server.log` prints nothing).
**If it differs:** `FAIL`: report `ours.log`; the engine is the author's.
**Expected lessons:** at TP 1 the delivered engine must still behave as `engine_main1f68_20261201` (the author's
validation, on the H200 box); otherwise the 70B's `unified` is a different system from the 14B's.

## 5. Part 2: calibration and the sweep

This part repeats `EVAL_PLAN.md` §4.15 on the 70B: find the cap and `unified`'s capacity, write four rates around
that capacity, run the five methods at each, and summarize. Every setting is the 14B sweep's except the model
profile, the cap, the rates with their K, and the TP sizing of §2.

### 5.1 Calibration: unified at three caps

**Status:** not started; needs gate B open; ends at checkpoint C
**Goal:** the largest cap at which `unified` keeps its throughput with every slot in use, and its capacity there in
sessions a second.
**Runs on:** host; GPUs 0 to 3
**Touches:** new folder `evaluations/rate_calib/70B_FreeInference/` (three points, three runs),
`evaluations/rate/runner_70B.log`, `/mnt/ssd` (wiped before each run)
**Takes:** 3 runs, about 3.5 h (estimate: 1 h 10 min a run); GPUs busy

The three runs offer sessions at 0.125 a second, far above any capacity the 70B can have (the 14B's is 0.05), so
every slot fills within minutes and each run is the closed loop at its cap. Caps 12, 24 and 48 are the plan's first
three for the 70B (`EVAL_PLAN.md` §3.3). K = 461, the arrivals before 3,600 s at that rate.

```bash
# host: the K rule, tested on the 14B sweep's four rates (replay_programs.py:626-638)
python3 -c "
import random, sys
for rate in map(float, sys.argv[1:]):
    rng, t, k, w = random.Random('0:arrivals'), 0.0, 0, 0
    while t < 3600:
        k += 1; w += 900 <= t < 3000
        t += rng.expovariate(rate)
    print(f'rate {rate:.3f}: K = {k}, arrivals in the window = {w}')" 0.025 0.050 0.075 0.125
```
-> prints K = 99, 186, 276 and 461 with 53, 107, 161 and 256 arrivals in the window (measured 2026-12-05). Keep this
block: §5.1's last step runs it with the 70B's rates.

```bash
# host: write the three calibration points (unified only), set the rate, add the per-rank host tier, name the engine
cd /home/wanhr/sglang/agent_cache && for cap in 12 24 48; do
  pt=evaluations/rate_calib/70B_FreeInference/points/n${cap}_s0
  python3 -B evaluations/scripts/make_cell.py --model llama3_3_70b --column swe-bench --cap "$cap" --seed 0 \
      --study rate_calib --sessions 461 --wall-s 3600 --systems unified --order fixed \
    && sed -i 's/^RATE=.*/RATE=0.125/' "$pt/settings.env" \
    && sed -i -E '/ sglang /s/$/ --hicache-size 40/; /^unified /s/engine_main1f68_20261201/<ENGINE_TP>/' "$pt/queue.txt" \
    && echo "$pt: $(grep -E '^(RATE|CAP|DURATION)=' "$pt/settings.env" | tr '\n' ' ')$(grep -o -- '--trees,[0-9]*' "$pt/queue.txt") $(grep -o -- '--hicache-size 40' "$pt/queue.txt") engine $(awk '{print $6}' "$pt/queue.txt")"
done
```
-> prints three lines, e.g. `.../n24_s0: RATE=0.125 CAP=24 DURATION=3600 --trees,461 --hicache-size 40 engine
<ENGINE_TP>`. Pass: each cap once, the rate 0.125, never 0.65.

```bash
# host: before any launch: no runner, GPUs 0 to 3 idle, the SSD mounted, the container up (no GPU id check: the
# author, 2026-12-08, uses the same four GPUs without naming their ids)
echo "runner: $(pgrep -af '[r]un_baselines.sh|[c]heck_model.sh' || echo none)"
echo "gpu memory used MiB: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
echo "ssd source: $(findmnt -n -o SOURCE -T /mnt/ssd); root source: $(findmnt -n -o SOURCE -T /)"
echo "container: $(docker ps --format '{{.Names}} {{.Status}}' | grep sglang_hicache || echo 'NOT RUNNING: docker start sglang_hicache')"
```
-> pass: `runner: none`; every GPU under 2,000 MiB; the SSD source differs from the root's; the container `Up`.

```bash
# host: launch the three calibration runs, cap 24 first (about 3.5 h; GPUs busy)
R=/home/wanhr/sglang/agent_cache/evaluations
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/rate_calib/70B_FreeInference/points/n24_s0 $R/rate_calib/70B_FreeInference/points/n12_s0 \
  $R/rate_calib/70B_FreeInference/points/n48_s0 >> $R/rate/runner_70B.log 2>&1 < /dev/null &
```
-> prints nothing. Within a few minutes `points/n24_s0/launcher.log` holds a `unified LAUNCH` line; a `STOP` line in
`runner_70B.log` names what the launcher's checks refused. Progress and stopping: §5.3's blocks, with
`rate_calib/70B_FreeInference` for the folders.

```bash
# host: each calibration run: the window, its two late parts, and the SSD reads refused host room
cd /home/wanhr/sglang/agent_cache && C=evaluations/rate_calib/70B_FreeInference && for cap in 12 24 48; do
  U=$C/unified/n${cap}_s0; echo "== cap $cap"
  nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py --client "$(ls $U/programs_*/client.jsonl)" \
    --window 900-3000 --window 1800-2400 --window 2400-3000
  echo "read dispatches: $(grep -ac 'srs_dispatch' $U/server.log); refused host room: $(grep -a 'srs_dispatch' $U/server.log | grep -c 'launched=0')"
done
```
-> per cap three rows (`X /s` is the requests answered a second, `TTFT` its mean, `live` the sessions in service)
and one line. Record all of it.

**The rule for the cap and the rates** (the 14B's, `EVAL_PLAN.md` §4.15 "Why 48" and §4.15.2's first row):
1. A cap keeps its ceiling when, with `live` equal to the cap in both late rows, the second row's `X /s` is at least
   0.9 of the first, and under 5 % of the read dispatches were refused host room.
2. `<CAP>` is the largest cap that keeps its ceiling and whose window `X /s` is at least 0.9 of the best window
   `X /s` among the three.
3. Capacity c = that cap's window `X /s` / 57.5, in sessions a second. 57.5 is the trace's requests a session (seed
   0's first 288 sessions, `EVAL_PLAN.md` §4.15; the same trace and context limit here).
4. The four rates are 0.5 c, 1.0 c, 1.5 c and 2.4 c, each rounded to three decimals. A rate's tag is its
   thousandths in three digits (0.017 is `017`). Run the K block above with the four rates for their K.

**Expected result:** three `DONE` lines with `errors 0`; a table of the three caps; a proposed `<CAP>`, c, four rates
and their K, written into `evaluations/rate/README_70B.md` with the three runs' rows. Then checkpoint C: report the
table and the proposal, and wait for the author's cap and rates.
**If it differs:**
- No cap keeps its ceiling: report the table; the options are lower caps (8, 16) or the author's reading of the rows.
- All three keep it and `X /s` still rises at 48: the ceiling is above 48; propose a fourth point at cap 96.
- The lowest rate has fewer than 25 arrivals in the window: say so at the checkpoint. A mean over so few sessions is
  noisy; the options are a 2 h wall cap for the sweep or three rates.
- A `STOP` line: the driver log it names says why. After an interruption delete that method's run folder
  (`evaluations/rate_calib/70B_FreeInference/unified/n<cap>_s0`), its driver log and its `launcher.log` lines, note
  it, and launch the same command again.
**Expected lessons:** the 14B's cap came from a 20-run cap sweep; here three runs of one method stand in for it, so the
cap rests on `unified` alone. Whether the baselines have already lost throughput at `<CAP>` shows only in the sweep.

### 5.2 Write the four points

**Status:** not started; needs checkpoint C
**Goal:** one point folder a rate: the five methods' frozen lines, the chosen cap, seed 0, a 1 h wall cap, exactly the
sessions that arrive before it, and the TP sizing.
**Runs on:** host, CPU only
**Touches:** new folders `evaluations/rate/r<tag>/70B_FreeInference/` (four); nothing existing changes
**Takes:** seconds; GPU idle

`<CAP>` is the cap from checkpoint C. `<T1>:<K1>` to `<T4>:<K4>` are the four rates' tags and K from §5.1 (for
example `009:26 017:61 026:104 042:156`, what the K block prints for 0.009, 0.017, 0.026 and 0.042). `<ENGINE_TP>` is the engine folder of §4.

```bash
# host: write the four points, set each rate, add the TP sizing (§2's table) and the engine
cd /home/wanhr/sglang/agent_cache && for p in <T1>:<K1> <T2>:<K2> <T3>:<K3> <T4>:<K4>; do
  tag=${p%%:*}; k=${p##*:}; pt=evaluations/rate/r$tag/70B_FreeInference/points/n<CAP>_s0
  python3 -B evaluations/scripts/make_cell.py --model llama3_3_70b --column swe-bench --cap <CAP> --seed 0 \
      --study "rate/r$tag" --sessions "$k" --wall-s 3600 \
    && sed -i "s/^RATE=.*/RATE=0.$tag/" "$pt/settings.env" \
    && sed -i -E '/ sglang /s/$/ --hicache-size 40/; /^continuum_lmcache /s/$/ HOST_GB=40 SSD_CAP_GB=450/; /^unified /s/engine_main1f68_20261201/<ENGINE_TP>/' "$pt/queue.txt"
done
```
-> prints one line a point, `<point>: 5 methods (...), K = <K>, wall cap 3600 s; runs in ...`. A `STOP: ... queue.txt
exists` line: that point was written before and is left as it is.

```bash
# host: check the four points before any launch
cd /home/wanhr/sglang/agent_cache && for d in evaluations/rate/r*/70B_FreeInference/points/n<CAP>_s0; do
  echo "$d: $(grep -E '^(RATE|CAP|DURATION|SEED|HOST_GB)=' "$d/settings.env" | tr '\n' ' ')trees $(grep -o -- '--trees,[0-9]*' "$d/queue.txt" | sort -u | tr '\n' ' ')methods $(grep -vc '^#' "$d/queue.txt") hicache-size-40 $(grep -c -- '--hicache-size 40$' "$d/queue.txt") continuum [$(grep '^continuum_lmcache ' "$d/queue.txt" | grep -o 'HOST_GB=40 SSD_CAP_GB=450')] unified-engine $(awk '$1 == "unified" {print $6}' "$d/queue.txt")"
done
```
-> prints four lines. Pass on each: `RATE` equals the folder's tag, `CAP=<CAP>`, `DURATION=3600`, `SEED=0`,
`HOST_GB=160`, one `--trees` value equal to that rate's K, `methods 5`, `hicache-size-40 2`, `continuum [HOST_GB=40
SSD_CAP_GB=450]`, `unified-engine <ENGINE_TP>`.

**Expected result:** the four lines above.
**If it differs:** `RATE=0.65`: `make_cell.py` stopped before the first `sed` (its `STOP` line says why). `STOP: ...
sets no GPU_KV_TOKENS`: §3.7's last block was skipped. `hicache-size-40` is not 2: the `unified` line did not end
where the `sed` expects; read `queue.txt`, fix by hand before the launch, and record it.
**Expected lessons:** the nominal rate is a label; the analysis counts the arrivals in the window. The three `sed`
edits are this row's only departures from the frozen lines, and each point's `launcher.log` records the lines as run.

### 5.3 The sweep

**Status:** not started; needs §5.2
**Goal:** the five methods at each of the four rates on the same sessions at the same times.
**Runs on:** host (the launcher boots SGLang in the container and the baselines on the host); GPUs 0 to 3
**Touches:** the four point folders (launcher.log, manifest.txt, inputs.sha256, driver logs); 20 run folders
`evaluations/rate/r<tag>/70B_FreeInference/<method>/n<CAP>_s0/`; `evaluations/rate/runner_70B.log`;
`evaluations/rate/README_70B.md`; `/mnt/ssd` (wiped before each method)
**Takes:** 20 runs, about 23.5 h (estimate: 1 h 10 min a run; the 14B's took 1 h 4 min, measured); GPUs busy

Run §5.1's "before any launch" block first; its pass conditions hold here too. Then create
`evaluations/rate/README_70B.md` with the sweep's settings (model, cap, rates and K, the four GPU ids, the SSD's read
rate of §3.3, the engine folder) and a status table, as `evaluations/rate/README.md` has.

```bash
# host: launch the sweep: the two middle rates first, then the highest and the lowest (about 23.5 h; GPUs busy)
R=/home/wanhr/sglang/agent_cache/evaluations/rate
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/r<T2>/70B_FreeInference/points/n<CAP>_s0 $R/r<T3>/70B_FreeInference/points/n<CAP>_s0 \
  $R/r<T4>/70B_FreeInference/points/n<CAP>_s0 $R/r<T1>/70B_FreeInference/points/n<CAP>_s0 >> $R/runner_70B.log 2>&1 < /dev/null &
```
-> prints nothing. Within a few minutes the first point's `launcher.log` holds a `LAUNCH` line.

```bash
# host: progress: the rates launched, each method's LAUNCH and DONE (or STOP), and the running client's last minute
R=/home/wanhr/sglang/agent_cache/evaluations/rate
echo "rates launched: $(grep -ho 'RATE=[0-9.]*' $R/r*/70B_FreeInference/points/n*_s0/launcher.log | sort | uniq -c | tr '\n' ' ')"
cut -c1-72 $R/r*/70B_FreeInference/points/n*_s0/launcher.log
echo "last minute: $(grep -h '^\[' "$(ls -t $R/r*/70B_FreeInference/points/n*_s0/driver_*.log | head -1)" | tail -1)"
```
-> pass: only the four rates, never 0.65. A method's `DONE` line ends `errors 0`. The last minute reads `[1800 s]
live <n>, in flight <m>, requests ...` (empty while a server boots): `live` is the sessions in service.

```bash
# host: stop the sweep; then delete the interrupted method's run folder before a relaunch (evaluations/README.md §2.5)
pkill -f "[r]un_baselines.sh"; docker exec sglang_hicache pkill -f "[r]eplay_"
bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh | tail -1
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh | tail -1
```
-> the stop scripts print `stopped: ...; port 30000 free`, or that nothing was running.

**Expected result:** 20 `DONE` lines with `errors 0`, then `ALL DONE`. From the 14B's result (measured,
`rate/README.md`): at the lowest rate no method fills its slots and the five tie; at and above c `unified`'s `live`
reaches `<CAP>` and stays; the baselines fill their slots at lower rates.
**If it differs:**
- A `STOP` line: the driver log it names says why. Delete that method's run folder, its driver log and its
  `launcher.log` lines, note it in `README_70B.md`, and run the same launch command again; the launcher skips the
  methods in `manifest.txt`.
- `STOP ... the trace or a script changed since this folder's first launch`: a pinned file was edited after the
  launch (the patch, the profile, the switches). Undo the edit; never re-pin a launched point.
- Another GPU id than §3.1's in the "before any launch" block: the box changed under the sweep; record it and tell
  the author.
- A baseline's boot fails only here, with full pools: read its driver log. Out of host memory at 160 GB: check §2's
  table against that run's `run.txt` before anything else.
**Expected lessons:** where each system's line bends on a model whose recompute is several times dearer than the
14B's and whose host tier holds half the tokens.

### 5.4 Summaries, the table and the figures

**Status:** not started; needs §5.3
**Goal:** per run, what it served in the window; per rate, the paired comparison; across rates, TTFT against the
arrival rate and against throughput.
**Runs on:** host, CPU only (keep `nice` and `ionice` while a run is going); figures in the container as the host user
**Touches:** each point's `cell_summary.csv` and `session_summary.csv`; each rate folder's `figures/` and
`trace_fidelity_s0.csv`; `evaluations/rate/figures/70B_FreeInference/`
**Takes:** about a minute a point (measured for the 14B); GPU idle

```bash
# host: each rate's tables: sessions and requests per method, then every session timed from its arrival
cd /home/wanhr/sglang/agent_cache && for d in evaluations/rate/r*/70B_FreeInference/points/n<CAP>_s0; do
  echo "== $d"
  nice -n 19 ionice -c3 python3 -B evaluations/scripts/cell_summary.py "$d" --csv
  nice -n 19 ionice -c3 python3 -B evaluations/scripts/session_summary.py "$d" --csv
done
```
-> `cell_summary.py` prints one row a method and a `WALL CAP: [...]` line. Pass: 0 errors, and no `NOT CLEAN` or
`CHECK` line. The `WALL CAP` line is expected: every run of the sweep ends at its wall cap.

```bash
# host: every run's window (requests sent from 900 to 3,000 s): requests answered a second, TTFT, sessions in service
cd /home/wanhr/sglang/agent_cache && for d in evaluations/rate/r*/70B_FreeInference/points/n<CAP>_s0; do
  while read -r label run prog; do
    echo "== $(grep '^RATE=' "$d/settings.env") $label"
    nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py --client "results/$run/$prog/client.jsonl" --window 900-3000
  done < "$d/manifest.txt"
done
```
-> per run a header and one row. Record the 20 rows in `README_70B.md`.

```bash
# host: every run checked against its trace (writes <rate folder>/trace_fidelity_s0.csv)
cd /home/wanhr/sglang/agent_cache && for c in evaluations/rate/r*/70B_FreeInference; do
  echo "== $c"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py "$c" --csv
done
```
-> one row a run. Pass: `PASS` on every row (only the wall cap ended sessions short).

```bash
# host: the sweep's table and its two figures, drawn in the container as the host user (replace <CAP>)
for x in rate throughput; do
  docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
    /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_rate_ttft.py --x "$x" --cell 70B_FreeInference --cap <CAP> \
    --out evaluations/rate/figures/70B_FreeInference | tail -2
done
```
-> prints the table's rows, then `wrote .../70B_FreeInference_ttft_vs_rate_s0.png, .pdf and .csv` (and
`70B_FreeInference_ttft_vs_throughput_s0`; since 2026-12-09 every figure's name starts with its cell). The CSV
has a row a run: the arrivals a second, K, requests answered and output tokens a second, TTFT mean and p50 to p99,
when all slots first filled, and the sessions waiting at the window's end. Add `--stat p99` for the tail figure.

```bash
# host: one rate's TTFT over the run, one line per method (replace <TAG> and <CAP>; repeat per rate)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
  /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_ttft_over_time.py evaluations/rate/r<TAG>/70B_FreeInference/points/n<CAP>_s0
```
-> prints `wrote .../figures/n<CAP>_s0_ttft_over_time.png, .pdf and .csv`.

**Expected result:** 20 clean rows, 20 `PASS` rows, the sweep's CSV and two figures.
**If it differs:** a window row disagrees with its `cell_summary.py` row: they cover different requests (the window
against the whole run). `trace_fidelity.py` fails a run: read its first failure before using that run.
`plot_rate_ttft.py` prints `left out: ...`: a point lacks a method; `--partial` draws what is there.
**Expected lessons:** TTFT leaves out a session's wait for a slot, so the CSV's `waiting_at_window_end` goes beside
every TTFT number, as in the 14B's figures.

### 5.5 Hand back

**Status:** not started
**Goal:** the author can read the result and decide what enters the paper and the repo.
**Runs on:** host
**Touches:** `evaluations/rtx70b/LOG.md`, `evaluations/rate/README_70B.md`
**Takes:** 15 min (estimate); GPU idle

```bash
# host: what changed in the checkout, for the author's commit
cd /home/wanhr/sglang && git status --short | cut -c1-120 | head -60
echo "tracked files changed: $(git status --short | grep -c '^ M'); new paths: $(git status --short | grep -c '^??')"
```
-> prints the eight patched files, the profile, Continuum's lock, and the new folders. Do not commit.

Report to the author, with file paths:
- Part 1: §3.1's inventory and the four GPU ids; the SSD's rates; §3.7's pool; §3.8's seven verdicts and kernel
  lines; §3.9's level table and TokenCake's turn 1.
- Part 2: §5.1's table and the chosen cap and rates; the sweep's CSV and figures; the 20 window rows.
- Every deviation in `LOG.md`: Continuum's added FlashInfer (its `requirements.lock` diff), any toolkit installed, any
  rerun, anything a step's "If it differs" was used for.
- What the author still owes the record: a second kernel table and a change entry in `baselines/FROZEN.md` §4 and §5
  for this row (the patch, the knobs' defaults, the per-row values), with `baselines/frozen.sha256` regenerated when
  the patch is merged.

**Expected result:** the report above, and nothing committed.
**If it differs:** none.
**Expected lessons:** the 70B's row runs another kernel family, another SSD and tensor parallelism; the paper states
all three beside its numbers (`EVAL_PLAN.md` §3.7).

## 6. Traps

One line each, with the step it protects.

- `EVAL_PLAN.md` §5.8 says TP 4 boots in all five; our arm does not (§4). Do not remove the guards.
- `HOST_GB` means a total for two systems and a per-rank or per-worker size for three (§2's table, §5.2).
- `KV_BYTES_PER_TOKEN` in the 70B's profile is one GPU's share, not the model's 327,680 (§3.7, §3.8).
- A first boot of each engine on this box compiles kernels and can outlast the scripts' wait; rerun it (§3.8).
- A launched point is a record: never edit its `settings.env`, `queue.txt` or a pinned script afterwards (§3.2, §5.3).
- `check_model.sh` and the launcher refuse to run together, and both wipe `/mnt/ssd` (§3.8, §5.1).
- The launcher waits on GPU 0's memory after a stop; keep every run on GPUs 0 to 3 (§3.1).
- The check boots call the two SGLang systems `ours` and `hicache`; the sweep's method labels are `unified` and
  `sglang_hicache`, and `sglang_hicache` is also the container's name (§3.8, §5.2).
- `plot_rate_sweep.py` and `rate_sweep_estimate.py` are wired to the 14B cell; use `plot_rate_ttft.py --cell --cap`
  (§5.4). `plot_ttft_over_time.py --footnote` says "one H200": do not pass `--footnote` here.
- The mount at `/mnt/ssd` and the container do not come back by themselves after a reboot (§3.3, §3.4, §5.1's block).
- A failed SGLang boot suggests `pip install sglang-kernel --force-reinstall`: never run it; reinstall from
  `evaluations/env/sglang_kernel.lock` (§3.4).
- A host clock outside UTC moves every server event §5.4's scripts place in a run's window; §3.4 sets the zone.
- The token of §3.5 never goes into a file, a log or a command line that is recorded.

## 7. Layout and hygiene

Where things go, and what the author reverts or commits.

| Path under `agent_cache/` | What | In git |
|---|---|---|
| `evaluations/RTX_70B_HANDOFF.md` | this file | yes |
| `evaluations/rtx70b/launcher.patch` | the launcher patch (§2) | yes |
| `evaluations/rtx70b/LOG.md` | the box's record (§1) | the author's call |
| `evaluations/models/llama3_3_70b.env` | the profile; `GPU_KV_TOKENS` from §3.7 | yes |
| `evaluations/checks/llama3_3_70b/` | check boots (§3.8, §3.9, §4) | as `checks/qwen3_14b/` |
| `evaluations/rate_calib/70B_FreeInference/` | the calibration cell (§5.1) | as the rate folders |
| `evaluations/rate/r<tag>/70B_FreeInference/` | the sweep's points and runs (§5.2, §5.3) | as the 14B's |
| `evaluations/rate/README_70B.md`, `runner_70B.log`, `figures/70B_FreeInference/` | the sweep's record, log and figures | as the 14B's |
| `frozen/`, `data/`, `baselines/*/.venv`, `src/`, `wheels/` | copies and builds (§3.5, §3.6) | no |

- The eight patched files stay uncommitted on the box until the author merges the patch; on `main` it must land
  between studies on the H200 box, since a launched point there pins the old files.
- Run folders hold large `server.log` files; `agent_cache/.gitignore` and `scripts/restore_large_files.sh` say how the
  repo stores those over 25 MB.
