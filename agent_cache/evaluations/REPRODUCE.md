# Reproducing the evaluation from a git clone

How a clone of this repository reruns the evaluation's runs and derives its tables and figures again. Written
2026-12-14 from the reproducibility audit of that day; each step says what it was tested on.

**What reproduces exactly, and what does not.** A rerun replays the same trace with the same scripts, engine copies,
weights, switches and settings, and each point's `inputs.sha256` proves it (§4). Its numbers agree only within
run-to-run spread, which no repeat has measured yet. Tables and CSVs derived from the committed records match byte for
byte; PNGs match by eye (their text rendering depends on the fonts).

**Paths.** The launch path names this box's paths: the clone at `/home/wanhr/sglang`, the HF cache at
`/home/wanhr/.cache/huggingface`, the container `sglang_hicache` and the SSD at `/mnt/ssd` (`env/host.md`, "What a
rerun needs from its host"). Put the clone there, or bind-mount it there. A clone elsewhere on a box that also holds
`/home/wanhr/sglang` would check its pins against that other tree and write its runs there. Use a full clone: the
engine copies are rebuilt from two commits (§2).

## 0. The short version

| # | Step | § | Runs on | Takes |
|---|---|---|---|---|
| 1 | Check the host; build the container, the baselines' venvs and the weights; warm the caches | §1 | host | hours, mostly downloads and warm-up |
| 2 | Rebuild the two engine copies from git | §2 | host | under a minute |
| 3 | Check the traces, which are tracked in git | §3 | host | seconds |
| 4 | Rerun a point | §4 | host and GPU | about 5.4 h a point |
| 5 | Derive the tables and figures | §5 | host and the container | minutes |
| 6 | Read what each run recorded | §6 | host | seconds |

## 1. Environment

This section rebuilds the software every run under `evaluations/` ran in, and states what the host must provide. At its
end the container `sglang_hicache` equals the evaluation's (the image by digest, sglang-kernel by hash), the three
host-run baselines' venvs equal their tracked locks, both models are on disk at the revisions every run loaded, and the
compile caches are warm. The records are in `evaluations/env/`: `container.txt` (the image and the container),
`sglang_container_freeze.txt` (its 361 packages), `sglang_kernel.lock` (the one package installed after the image),
`converters.lock` (the trace converters' venv) and `host.md` (the host, and what a rerun needs from it). Paths are the
H200 box's: the host's `/home/wanhr/sglang/agent_cache` is the container's `/sgl-workspace/sglang/agent_cache`.

### E1 The host

**Status:** the H200 box read 2026-12-14 (`evaluations/env/host.md`); its package logs show no driver, CUDA, compiler
or kernel change since 2026-09-21
**Goal:** know before any step whether this host can rerun the points as they ran.
**Runs on:** host, read-only
**Touches:** read-only
**Takes:** about 10 s (estimate); GPU idle

Run the block under "Facts" in `evaluations/env/host.md` and compare its lines with the H200's output printed below it.

**Expected result:** the eleven items of `host.md`'s "What a rerun needs from its host". In short:
- the checkout at `/home/wanhr/sglang` and the HF cache at `/home/wanhr/.cache/huggingface`, as real directories or
  bind mounts (uv resolves a symlink, and the forks' lock check in §E3 then stops);
- an H200 and a driver of branch 580 or newer;
- `/mnt/ssd`: ext4 on `/dev/vdc`, made as in `RUNBOOK.md` §2.2 (`-m 0`, no lazy init), at least about 2.2 TB (derived
  in `host.md`), used by the two stores only;
- `memlock` unlimited for the launching user, who is uid 1001; 160 GB of host memory it can pin;
- a CUDA 13.0 toolkit at `/usr/local/cuda` and a `c++` (FlashInfer's JIT in two baseline venvs);
- the host and the container in UTC (`date +%z` prints `+0000` in both);
- uv 0.12.17 (§E3);
- docker with the NVIDIA container toolkit, and the launching user in the `docker` group (`RUNBOOK.md` §2.1);
- default ACLs giving the launching user rwX on the checkout and the HF cache (`host.md` item 11), so it can delete
  the root-owned run folders the container writes.

**If it differs:** another SSD device or uid: `evaluations/rtx70b/launcher.patch` adds `L3_DEVICE` and the launching
user's ids, but it edits pinned scripts, so a point launched with it pins other hashes (`baselines/FROZEN.md` §4). A
host in another zone: `sudo timedatectl set-timezone Etc/UTC` before any run. A smaller SSD: the SGLang L3 cleaner can
start deleting pages, which it never did in the evaluation.
**Expected lessons:** most host facts only explain a difference afterwards. Four change results or stop a run: the
SSD's size and format (the cleaner's marks are percentages of the filesystem), the time zone (every script that reads
server logs takes their stamps as UTC), the paths (pinned in every point's `inputs.sha256` and in the fork locks), and
the GPU (every pool in `evaluations/models/*.env` was measured on the H200).

### E2 The SGLang container

**Status:** the evaluation's `sglang_hicache` was created 2026-09-21 and got sglang-kernel 0.4.7 on 2026-10-01;
`RUNBOOK.md` §2.3 rebuilds it by digest and hash (written 2026-12-14 from that container; its read-only blocks and
guards were run then, the pull, `docker run` and install were not)
**Goal:** the container that ran `unified`, `sglang_hicache`, every method's replay client and every figure: the image
`lmsysorg/sglang:nightly-dev-20260907-30705c00` by its digest, plus PyPI's sglang-kernel 0.4.7 wheel by its sha256,
with the three bind mounts of `evaluations/env/container.txt`.
**Runs on:** host
**Touches:** docker's storage (the pull) and one tag; the new container; one `pip install` inside it;
`/home/wanhr/.cache/huggingface` (created when missing)
**Takes:** 10-30 min (estimate: a ~20 GB pull); GPU idle

Run `RUNBOOK.md` §2.3's first five blocks in order: pull by digest and tag; create the container; install the kernel by
hash; compare the packages; check both clocks. Then this check:

```bash
# host: the container against the evaluation's records (read-only): its packages, its image, both clocks
docker exec -i sglang_hicache pip list --format=freeze \
  | diff - /home/wanhr/sglang/agent_cache/evaluations/env/sglang_container_freeze.txt \
  && echo "packages: equal to evaluations/env/sglang_container_freeze.txt"
echo "image digests: $(docker image inspect -f '{{join .RepoDigests " "}}' "$(docker inspect -f '{{.Image}}' sglang_hicache)")"
echo "zones: host $(date +%z), container $(docker exec -i sglang_hicache date +%z)"
```
-> prints `packages: equal to evaluations/env/sglang_container_freeze.txt`, `image digests:
lmsysorg/sglang@sha256:19b8fa1223cc339c1eae7a5b703f1a8c2543b5b119155bf3d7efaef18f77f007` and `zones: host +0000,
container +0000` (measured 2026-12-14 on the H200 box's container). Pass: all three.

**Expected result:** the three lines above.
**If it differs:** a `<` or `>` line: a package differs from the evaluation's container. `sglang-kernel==0.4.6.post1`
is the image's own: the kernel block did not run, and both frozen engines refuse to boot below 0.4.7
(`python/sglang/srt/entrypoints/engine.py:1843-1847`, the same lines in each copy). Never reinstall the kernel by name
as that boot error suggests: it installs the newest kernel and its dependencies. The pull fails with `manifest
unknown`: Docker Hub no longer serves the digest. Nothing tracked rebuilds the image exactly (`docker/Dockerfile` at
`30705c004` installs unpinned packages), and no archive of it is kept (2026-12-14).
**Expected lessons:** the runs import their SGLang code from the engine copies under `frozen/` (each run's
`ENGINE_PYTHONPATH`), not from the image or this checkout's `python/`. The image and the one wheel supply every
compiled package: torch 2.13.0+cu130, triton 3.7.1, flashinfer 0.6.18, nixl 1.4.1, and sglang-kernel 0.4.7 with the
`triton_kernels` files it replaces. The freeze cannot see `triton_kernels` (it has no dist-info); the wheel's hash
pins it.

### E3 The baselines' environments

**Status:** the four venvs on the H200 box equal their tracked locks (2026-12-14, the scripts' own check). The scripts
changed that day: they install from the lock or check against it, and never rewrite it. They have not been run since;
a scratch venv synced from `vllm_lmcache`'s lock equals it, and dry-run resolutions of TokenCake's and Continuum's
pins give exactly their locks (2026-12-14)
**Goal:** the three host-run baselines of the five methods (`vllm_lmcache`, `tokencake`, `continuum_lmcache`) in venvs
equal to their `requirements.lock`.
**Runs on:** host, as the user who will start `run_baselines.sh`
**Touches:** `baselines/{vllm_lmcache,tokencake,continuum}/.venv`, and `src/` and `wheels/` under the two forks (all
git-ignored); `~/.local/bin/uv` when uv 0.12.17 is missing
**Takes:** 1-2 min a system on a warm uv cache (the systems' READMEs); 10-60 min on a cold one (estimate: the three
venvs hold 24 GB on the H200 box, measured 2026-12-14); GPU idle

```bash
# host: uv 0.12.17, which built every baseline venv (installs into ~/.local/bin; skipped when that version is there)
uv --version 2>/dev/null | grep -q '^uv 0\.12\.17 ' || curl -LsSf https://astral.sh/uv/0.12.17/install.sh | sh
echo "uv: $(uv --version)"
```
-> prints `uv: uv 0.12.17 (x86_64-unknown-linux-gnu)`. `command not found` after an install: open a new shell, so that
`~/.local/bin` is on `PATH`.

```bash
# host: the three venvs; each script stops with a STOP line when its venv differs from its tracked lock
cd /home/wanhr/sglang/agent_cache/baselines && for s in vllm_lmcache tokencake continuum; do
  echo "$s: $(bash "$s/setup.sh" 2>&1 | tail -1)"
done
```
-> prints `vllm_lmcache: vllm 0.33.0 lmcache 0.5.7.post1 torch 2.14.0+cu130 cuda available True`, `tokencake: vllm
0.22.0 torch 2.11.0+cu130 tokencake ok` and `continuum: vllm 0.10.2+precompiled lmcache 0.3.6 torch 2.8.0+cu128 pin
threshold 2.0 s` (derived from the H200 venvs' files, 2026-12-14). Pass: three version lines and no `STOP`.

**Expected result:** the two blocks' pass conditions.
**If it differs:** `STOP: .venv differs from requirements.lock`: run that system's `setup.sh` alone and read the `<`
(lock) and `>` (venv) lines above the STOP; the lock is never rewritten. A difference only in an `-e file:///...` line:
the checkout is not at `/home/wanhr/sglang`, or is reached through a symlink. `STOP: ... does not match PyPI's
digest`: the downloaded vLLM wheel is not the one the fork was built on. A resolution error: PyPI or the PyTorch index
no longer serves a pinned file, and nothing stands in for it. `RESOLVE=1` makes the two vLLM scripts resolve again and
rewrite their locks: never for a rerun.
**Expected lessons:** `vllm_lmcache` installs its 226 pinned versions as written. The forks resolve again under their
date cutoffs (`--exclude-newer`), and the check proves the result equals the lock, which also holds each fork's
checkout (its `-e` line) and TokenCake's `+cu130` torch, now chosen by `--torch-backend=cu130` instead of the driver.
FlashInfer in the `vllm_lmcache` and `tokencake` venvs compiles its sampling kernels at the first boot with the host's
`/usr/local/cuda` and `c++` (§E1). `vllm_vanilla/setup.sh` builds stock vLLM the same way; it is not one of the five
methods.

### E4 The models, by revision

**Status:** on the H200 box each model has one snapshot, the revision `evaluations/models/REVISIONS.txt` pins, and
`refs/main` names it; the Hub's `main` was still both revisions on 2026-12-14
**Goal:** the weights, configs and tokenizers every run loaded: `Qwen/Qwen3-14B` at
`40c069824f4251a91eefaf281ebe4c544efd3e18` and `Qwen/Qwen3-30B-A3B-Instruct-2507` at
`0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`.
**Runs on:** host; the downloads inside the container, which binds the host's HF cache
**Touches:** `/home/wanhr/.cache/huggingface/hub` (28 GB and 57 GB, measured 2026-12-14; the evaluation's downloads
were made on the host and are user-owned; a download in the container writes root-owned files, which `env/host.md`
item 11's ACLs keep usable); both models' `refs/main`
**Takes:** 10-60 min (estimate: 85 GB from the Hub); GPU idle

Download each model at its pinned revision and point `refs/main` at it, which a download by commit id does not do
(the same recipe is in the header of `evaluations/models/REVISIONS.txt`):

```bash
# host: download Qwen3-14B at its pinned revision and point refs/main at it (evaluations/models/REVISIONS.txt)
docker exec -e REPO=Qwen/Qwen3-14B -e REV=40c069824f4251a91eefaf281ebe4c544efd3e18 sglang_hicache python3 -c "
import os
from huggingface_hub import snapshot_download
path = snapshot_download(os.environ['REPO'], revision=os.environ['REV'])
ref = os.path.join(os.path.dirname(os.path.dirname(path)), 'refs', 'main')
os.makedirs(os.path.dirname(ref), exist_ok=True)
open(ref, 'w').write(os.environ['REV'])
print('snapshot:', path, 'refs/main:', open(ref).read())"
```
-> prints the snapshot's path and `refs/main: 40c069824f4251a91eefaf281ebe4c544efd3e18`. Then run it again with
`REPO=Qwen/Qwen3-30B-A3B-Instruct-2507` and `REV=0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`. The recipe was tested
offline on a one-file fake repository (2026-12-14), not against the Hub. Then check:

```bash
# host: each model's refs/main and its snapshots (read-only)
H=/home/wanhr/.cache/huggingface/hub
for m in Qwen--Qwen3-14B Qwen--Qwen3-30B-A3B-Instruct-2507; do
  echo "$m: refs/main $(cat "$H/models--$m/refs/main" 2>/dev/null || echo missing), snapshots $(ls "$H/models--$m/snapshots" 2>/dev/null | tr '\n' ' ')"
done
```
-> prints `Qwen--Qwen3-14B: refs/main 40c069824f4251a91eefaf281ebe4c544efd3e18, snapshots
40c069824f4251a91eefaf281ebe4c544efd3e18` and `Qwen--Qwen3-30B-A3B-Instruct-2507: refs/main
0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe, snapshots 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe` (measured 2026-12-14).
Pass: on each line `refs/main` is the revision `REVISIONS.txt` pins, and it is the only snapshot.

**Expected result:** the two lines above.
**If it differs:** `refs/main missing`: the download ran without `REVISIONS.txt`'s `refs/main` step. A second snapshot,
or `refs/main` naming another revision: a boot or a download resolved a newer `main` at the Hub (this step's Expected
lessons). `baselines/common/run_baselines.sh` also stops before a boot when `refs/main` is not the pinned revision.
**Expected lessons:** no server is given a revision. SGLang finds its snapshot through `refs/main`, and the
vLLM-family servers on the host ask the Hub what `main` is on every boot and rewrite `refs/main` (`REVISIONS.txt`'s
header). While the Hub's `main` stays at these revisions nothing changes; once it moves, a server started online can
fetch newer files. Then keep every server off the Hub: create the container with `-e HF_HUB_OFFLINE=1` added to
`RUNBOOK.md` §2.3's `RUN_ARGS` (as `RTX_70B_HANDOFF.md` §3.4 does), and `export HF_HUB_OFFLINE=1` in the shell that
starts `run_baselines.sh`.

### E5 Warm caches before the first measured point

**Status:** every published run started on warm compile caches filled by earlier boots; a new container or host has
none
**Goal:** keep first-use compiles out of the first measured run. Rebuild the engine copies first (§2): the check
boots run them.
**Runs on:** host
**Touches:** the compile caches: `/root/.cache/sglang` in the container (64 MB on the H200 box), and on the host
`~/.cache/vllm/torch_compile_cache` (2.5 GB) and `~/.cache/flashinfer` (524 MB), all measured 2026-12-14;
`evaluations/checks/<profile>/` (rewritten); wipes `/mnt/ssd/hicache_l3` and `/mnt/ssd/baselines`
**Takes:** 17 min for seven systems on warm caches (measured 2026-12-02, `evaluations/checks/qwen3_14b/summary.txt`);
longer on cold ones, while the compiles run (estimate: the script's header gives 5-8 min a system); GPU busy

The replay clients ran with no warm-up (`"warmup":"none"` in each `client.jsonl` header), and `run_baselines.sh`
sends nothing before the replay. The vLLM-family servers load compiled graphs at boot ("Directly load AOT compilation
from path ...", line 52 of `rate/r100/14B_FreeInference/vllm_lmcache/n48_s0/server.log`), so a cold cache makes their
boots longer. SGLang's kernels compile at first use, so on a fresh container the first run's first long prefills pay
for them: 9.0 s once on the A100 (`RUNBOOK.md` §2.3), never measured on the H200.

```bash
# host: boot every system once on each model, send its checks (one a 36,000-token prompt), stop it (up to about 1 h
# a model; watch: tail -f /home/wanhr/sglang/agent_cache/evaluations/checks/<profile>/check_model.log)
bash /home/wanhr/sglang/agent_cache/evaluations/scripts/check_model.sh qwen3_14b
bash /home/wanhr/sglang/agent_cache/evaluations/scripts/check_model.sh qwen3_30b_a3b
```
-> each run appends to `evaluations/checks/<profile>/summary.txt` one `PASS` or `FAIL` line a system and ends with
`ALL CHECKS ENDED`. Pass: a `PASS` line for every system. Stop it as the script's header says.

**Expected result:** eight `PASS` lines a model; the three caches above are filled.
**If it differs:** a `FAIL` line: read `evaluations/checks/<profile>/<system>.log` before any measured run. The 30B
has no check folder yet: this script has run on the 14B only (2026-12-02); the 30B's check boots were
`baselines/frozen_checks/kernel_checks.sh` (2026-12-01, `baselines/FROZEN.md` §5).
**Expected lessons:** the 14B's check boots (2026-12-02 06:07-06:35 UTC) also preceded its first measured run (18:31
UTC that day), so this repeats what the evaluation did. The files it rewrites under `evaluations/checks/` show in
`git status` and can be compared with the committed ones.

### E6 Tables and figures

**Status:** for the SWE-bench rate figures, all nine CSVs re-derived byte for byte and three of the ten PNGs differed
only in text rendering (`rate/README.md`, "SWE-bench, moved")
**Goal:** re-derive the tables and figures in the environment that drew them, and know which bytes must match.
**Runs on:** host for the tables; container `sglang_hicache`, as the host user, for the figures
**Touches:** the output files each script names (most take `--out`)
**Takes:** seconds to minutes; GPU idle

The tables run on the host's Python 3.12.3 with the standard library only (`evaluations/scripts/trace_fidelity.py`
stubs `aiohttp`). The figures run in the container as the host user, so the files they write are not root-owned:

```bash
# host: the figure stack, through the prefix every figure command uses (read-only)
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache \
  python3 -c 'import matplotlib, numpy; print("matplotlib", matplotlib.__version__, "numpy", numpy.__version__, "backend", matplotlib.get_backend())'
```
-> prints `matplotlib 3.11.1 numpy 2.3.5 backend agg` (measured 2026-12-14). Pass: those three versions.

**Expected result:** every CSV equal to the committed one byte for byte; every PNG equal by eye.
**If it differs:** a CSV differs: an input differs (a run folder, a trace or a script), not the environment. Only a PNG
differs: another matplotlib or font renders its text; compare it by eye.
**Expected lessons:** the CSVs are the reproduction target. A PNG's bytes depend on the drawing environment
(`evaluations/env/container.txt`: matplotlib 3.11.1, its bundled DejaVu Sans, the Agg backend). Git ignores the PDFs.

### E7 The trace converters' environment

**Status:** the venv that built the GAIA and Terminal-Bench traces on 2026-12-08 is frozen in
`evaluations/env/converters.lock` (20 packages; uv 0.12.17, CPython 3.12.14); a scratch venv synced from it equals it
(2026-12-14)
**Goal:** rebuild the converters' venv, only to re-derive those traces. A rerun needs only the trace bytes, which line 1
of every point's `inputs.sha256` pins.
**Runs on:** host
**Touches:** `/home/wanhr/agent_cache_dev/venv_lmc`
**Takes:** seconds to a minute (measured 2026-12-14 on a warm uv cache); GPU idle

`EVAL_PLAN.md` §4.16.1 builds it (its first block) and checks it (`transformers: 4.57.0`).

**Expected result:** that step's pass lines.
**If it differs:** see `EVAL_PLAN.md` §4.16.1.
**Expected lessons:** the converters' output depends on the tokenizer and chat template, whose sha256s each trace's
header records, and on these library versions, which the header does not.

## 2. The engine copies

The evaluation boots two SGLang engine copies, each the `python/` folder of one commit on `main`
(`evaluations/ENGINES.txt` holds the same three fields for the launcher's check):

| Engine copy | Booted by | Commit (its `python/` is the copy) | `python/` tree id |
|---|---|---|---|
| `engine_main1f68_20261201` | `unified` | `1f68567e937674018752d908026b594da12c476b` (2026-11-27, "new design") | `ce2c4b1582e0870efcfc215f53e393ff70801c2e` |
| `engine_fa3fix_20261122` | `sglang_hicache` | `a7791bd20ec7cd6594440a8f3ee1488bf3187cb1` (2026-11-23, the FA3 engine fixes) | `5629141ed697855aca2b7957c48729ed21004d96` |

Keep both commits in `main`'s history: the block below rebuilds the copies from them.

**Goal:** rebuild the two SGLang engine copies the evaluation boots, byte for byte, so the launcher's check passes.
**Runs on:** host, in a full clone (not `--depth 1`)
**Touches:** writes `agent_cache/frozen/engine_main1f68_20261201/python` and `agent_cache/frozen/engine_fa3fix_20261122/python` (git-ignored); a copy that exists is left alone
**Takes:** under a minute (estimate); GPU idle

```bash
# host: rebuild both copies from their commits (evaluations/ENGINES.txt) and print each one's git tree id
cd /home/wanhr/sglang/agent_cache && for N in engine_main1f68_20261201 engine_fa3fix_20261122; do
  C=$(awk -v n="$N" '$1 == n {print $2}' evaluations/ENGINES.txt)
  [ -n "$C" ] && [ ! -e "frozen/$N" ] && mkdir -p "frozen/$N" \
    && git -C /home/wanhr/sglang archive "$C" python | tar -x -C "frozen/$N" \
    && echo "$N: $(python3 -B evaluations/scripts/tree_id.py "frozen/$N/python")"
done
```
-> prints `engine_main1f68_20261201: ce2c4b1582e0870efcfc215f53e393ff70801c2e` and `engine_fa3fix_20261122: 5629141ed697855aca2b7957c48729ed21004d96`, the third fields of `evaluations/ENGINES.txt` (measured 2026-12-14: rebuilt in a scratch folder, in bash and zsh). A copy that already exists prints nothing; check it with `python3 -B evaluations/scripts/tree_id.py frozen/<copy>/python`.
**If it differs:** delete that `frozen/<copy>` and rebuild it. `git archive` must run at the repository's root: from a subfolder it archives only that subfolder, and the id printed is git's empty tree `4b825dc642cb6eb9a060e54bf8d69288fbee4904`.
**Expected lessons:** the launcher computes the same id before every SGLang boot and stops on any other. `__pycache__` and `*.pyc` are skipped, so the bytecode the first boot writes does not change the id.

## 3. Traces

Every point replays one of the traces below, and line 1 of its `inputs.sha256` pins that trace's file sha256. The
files and their `.stats.json` are tracked in place under `agent_cache/data/eval/`, so a clone replays exactly what
the runs replayed and needs no download. A trace rebuilt from its source has the same tree lines but another file
hash: the header carries the build's date (and, for GAIA and Terminal-Bench, the tokenizer's folder), and the gzip
header carries the build's time. So a rebuild is checked by `trees_sha256`, and a rerun uses the tracked file.

| Trace, under `agent_cache/data/eval/` | Points | Sessions | File sha256, the points' pin | `trees_sha256` |
|---|---|---|---|---|
| `freeinference_swebench.programs.jsonl.gz` (7,490,610 B) | 14: `headline/14B_FreeInference/` (4), `rate/r*/14B_FreeInference/` and `rate/r*/30B_FreeInference/` (10) | 1,035 | `4d318b19a461d7b54153276e38ff36a64d0dc20401744ca175c8de1cc7d99ac6` | `5eb17d841cefdc98214fff85dd55ef746f0af6b057b8e0c5adfbb0b4f80fd286` |
| `openhands_gaia.programs.jsonl.gz` (7,858,418 B) | 10: `rate/r*/14B_GAIA/` and `rate/r*/30B_GAIA/` | 1,237 | `134819021abe231b8759183deae47d55338d2fcfc3eacab2e3f72573c585ad69` | `b04580a9d5096c1d700267ee4a7e1d6e3f3e3f09ceb5d40f7776fb120ad953b7` |
| `terminal_bench_v2.programs.jsonl.gz` (6,601,764 B) | 10: `rate/r*/14B_TerminalBench/` and `rate/r*/30B_TerminalBench/`, the rerun of 2026-12-14 | 1,310 | `faadb62a0edd27398836305cffac0670a73087fdefd924eaa3d11ede20753323` | `9ed5200aea632a36a693a4445b6b309d59441948474a01e8cbdf76aca13b8ebf` |
| `openhands_gaia_bymodel.programs.jsonl.gz` (8,030,646 B) | none yet; `make_cell.py`'s `gaia` column since 2026-12-18, for the 70B points | 1,237 | `ce461c291a923bc19ce3cbdb3f8c98468e02272891ad62df08de62aa5ddd5fe7` | `babc7fbf4dbb777d1ce56cc3a0f43b2af9b969ebf6a8d5190815b138cf5838ee` |
| `terminal_bench_v2_bymodel.programs.jsonl.gz` (6,662,958 B) | none yet; `make_cell.py`'s `terminal-bench` column since 2026-12-18, for the 70B points | 1,310 | `d41a8e8ac72e9b8c6fe4a9e5dd6effd85f9cce25b919a8ed60f04058032237e6` | `5bea34fbcdec41f38a70d3b3531fbba89c7651b27dc649ab691cc88495097452` |
| `terminal_bench.programs.jsonl.gz` (6,601,646 B), v1 | 10: the 50 superseded runs, now under `results/eval_tb_v1_20261214/` | 1,310 | `4d112d0a8aab9150b8f67e62ffea0deec7b5037b4f389507a1ddb7050a404cba` | `1d76089056afa514879ebe036af417c727744891ecbded50db0e6f5b56f57865` |

How each was built (the commands and their expected output are where each item points):
- **FreeInference SWE-bench.** Source: the 16 weekly folders of the FreeInference Agentic Trace
  (`harvardMadsys/freeinference_agentic_trace` on Hugging Face), fetched from `main` on 2026-11-18 and 2026-11-19.
  The dataset commit was not recorded, so `agent_cache/scripts/fetch_freeinference.sh` pins the 16 manifests by
  sha256; each manifest pins its day files' content, which the converter checks. Converted on 2026-11-19 by
  `scripts/convert_freeinference.py` at commit `ec73ba863e` into `data/converted/freeinference_16w.programs.jsonl.gz`
  (12,002 sessions, `trees_sha256` `0014f33dc4bb60ca5ec01f695d1fae1ff511690ade60f97a9a38e25b2ca8876b`; 662 MB, not
  tracked). Then cut to the `eval:swe-bench` harness on 2026-12-02 by `evaluations/scripts/cut_trace.py`
  (`evaluations/README.md` §2.3).
- **GAIA.** Source: the run archives of four models (MiniMax-M2.5, Kimi-K2.5, Kimi-K2.6, GLM-5.1) in the OpenHands
  Index, downloaded from `results.eval.all-hands.dev` and pinned by their sha256. Converted on 2026-12-08 by
  `scripts/convert_openhands_index.py` and `scripts/chat_calls.py` at commit `9938bd5b18`, in the venv of
  `evaluations/env/converters.lock`. The build used Qwen3-30B-A3B-Instruct-2507's tokenizer and chat template
  (snapshot `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`) and the duration constants of `evaluations/columns/lmcache.md`
  §2 (`EVAL_PLAN.md` §4.16.1).
- **Terminal-Bench 2.0.** Source: each trial's `agent/trajectory.json` and `result.json` from three Terminus-2 runs
  (MiniMax-M2.5, Kimi-K2.5, DeepSeek-V3.2) in `harborframework/terminal-bench-2-leaderboard` on Hugging Face, at
  dataset commit `572b2614be2c0cb2527e14f5b1e4026f1072e6c1` (2,667 files). Converted on 2026-12-08 by
  `scripts/convert_terminal_bench.py` and `scripts/chat_calls.py` at commit `9938bd5b18`, with the same venv, tokenizer
  and constants (`EVAL_PLAN.md` §4.16.1, which also pins each run's `files_sha256`). That build, v1, played each
  command's run time one request early; v2 was rebuilt on 2026-12-14 from the same files by the fixed converter, with
  only the output name changed, and only its waits moved (`evaluations/rate/README.md`, "The Terminal-Bench trace fix
  and rerun"; `evaluations/scripts/compare_trace_waits.py`, `check_wait_alignment.py`).
- **The `_bymodel` traces.** `openhands_gaia` and `terminal_bench_v2` with each session's `system`, the key of the
  replay's online wait tables, set to `[agent, group]`: one table per source run (model) in place of one per agent, as
  FreeInference keys by harness and model. Derived on 2026-12-18 by `evaluations/scripts/filter_trace.py
  <source> <out> --system-by-group`; the sessions, their order, waits, durations and blocks are the source's.
  `scripts/chat_calls.py` writes this `system` since the same day, so a conversion from the raw files gives it
  directly. A rebuild by the same command has the table's `trees_sha256`.

The traces hold no message text, only ids, model names, tool keys (at most 56 characters), token counts, block ids,
waits and durations. All their lines are ASCII.

### Checks

```bash
# host: every point's trace against its pin, the pin's line matched by its path under agent_cache/ (seconds)
cd /home/wanhr/sglang/agent_cache && python3 -B -c "
import collections, glob, hashlib
ok, bad = collections.Counter(), []
for p in sorted(glob.glob('evaluations/**/points/*/inputs.sha256', recursive=True)):
    want, name = open(p).readline().split(maxsplit=1)
    rel = name.strip().split('/agent_cache/', 1)[-1]
    with open(rel, 'rb') as f:
        ok.update([rel]) if hashlib.file_digest(f, 'sha256').hexdigest() == want else bad.append(p)
print('points per trace:', dict(sorted(ok.items())))
print('mismatches:', len(bad), bad)"
```
-> Pass, exactly, once the Terminal-Bench rerun's points exist (the v1 points moved to `results/`):
`points per trace: {'data/eval/freeinference_swebench.programs.jsonl.gz': 14, 'data/eval/openhands_gaia.programs.jsonl.gz': 10, 'data/eval/terminal_bench_v2.programs.jsonl.gz': 10}`
`mismatches: 0 []`

```bash
# host: the tree lines' hash of the tracked traces (CPU only, about 3 s)
cd /home/wanhr/sglang/agent_cache && python3 -B -c "
import sys; sys.path.insert(0, 'scripts'); import chat_calls
for t in ('freeinference_swebench', 'openhands_gaia', 'terminal_bench_v2', 'openhands_gaia_bymodel',
          'terminal_bench_v2_bymodel', 'terminal_bench'):
    print(t + ': trees_sha256', chat_calls.trees_sha256('data/eval/' + t + '.programs.jsonl.gz'))"
```
-> six lines, each with its trace's `trees_sha256` from the table. To check a rebuilt trace, put its path in place
of the tracked one.

`evaluations/scripts/cell_summary.py` and `plot_rate_sweep.py` also check a point's trace against its pin before they
read it, wherever the clone sits. The pin names the box's absolute path, and they match it by its path under
`agent_cache/`.

### Licences

- **FreeInference Agentic Trace:** CC BY 4.0 (its dataset card; `scripts/convert_freeinference.py:5`). The tracked
  cut is a derived work. It may be shared with attribution, a link to the licence and a note of the changes: converted
  to program traces, with only the `eval:swe-bench` sessions kept.
- **Terminal-Bench 2.0 leaderboard** (`harborframework/terminal-bench-2-leaderboard`): Apache-2.0
  (`scripts/convert_terminal_bench.py:7`; `evaluations/research/traces_models_20261202.json`). The derived trace may be
  shared with a copy of the licence and a notice that it was converted.
- **OpenHands Index GAIA archives:** the archives state no licence (`scripts/convert_openhands_index.py:9`;
  `EVAL_PLAN.md` §3.2). The author decided on 2026-12-14 that this needs no action: `openhands_gaia.programs.jsonl.gz` is
  tracked with the other traces. It holds no message text.
- The tokenizer and chat template that built the GAIA and Terminal-Bench traces are not in them. The traces hold only
  their sha256 and the token counts and block ids they produced.

Every trace can also be checked for how its waits line up with the tool keys, without the raw data:

```bash
# host: each trace's waits against the previous reply's tool and the request's own (CPU only, about 1 min)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/check_wait_alignment.py \
  data/eval/freeinference_swebench.programs.jsonl.gz data/eval/openhands_gaia.programs.jsonl.gz \
  data/eval/terminal_bench_v2.programs.jsonl.gz data/eval/openhands_gaia_bymodel.programs.jsonl.gz \
  data/eval/terminal_bench_v2_bymodel.programs.jsonl.gz
```
-> one line a trace, each ending `aligned`, and exit status 0. The v1 Terminal-Bench trace reads `SHIFTED`.

## 4. Rerun a point

**Goal:** run one committed point again, in a clone, with exactly the inputs it ran with.
**Runs on:** host, as the user who starts the launcher (the SGLang servers boot in `sglang_hicache`, the other
baselines on the host); one run at a time
**Touches:** in the clone only: the point's five run folders and its launch records (deleted first, then written);
`/mnt/ssd` (wiped before each method)
**Takes:** about 63 min a method on the 14B and 64 on the 30B (measured), five a point; GPU busy

A committed point's `manifest.txt` lists every method as done, so the launcher runs nothing on it as it stands. Delete
the point's runs and launch records, then launch it:

```bash
# host, in the clone: rerun one committed point (here 30B GAIA at 0.100; about 5.4 h)
cd /home/wanhr/sglang/agent_cache && P=evaluations/rate/r100/30B_GAIA/points/n64_s0
C=$(dirname "$(dirname "$P")"); N=$(basename "$P")
rm -rf "$C"/{unified,sglang_hicache,vllm_lmcache,continuum_lmcache,tokencake}/"$N" \
  "$P"/{launcher.log,manifest.txt,inputs.sha256} "$P"/driver_*.log
setsid nohup bash baselines/common/run_baselines.sh "$PWD/$P" >> "$P/runner.out" 2>&1 < /dev/null &
```
-> prints nothing. Within a minute `$P/launcher.log` holds an `ENV` line and the first method's `LAUNCH` line.

Run this from zsh, the box's login shell, as the evaluation's launches were: zsh starts a job with `&` at nice 5 (its
`BG_NICE` option), which the host-run baselines inherit, while the SGLang servers start through `docker exec` at nice
0. From bash, which adds nothing, start the line with `nice -n 5`; from zsh, do not, or the launcher runs at 10. The author kept this for
the Terminal-Bench rerun of 2026-12-14, for consistency (`host_activity/README.md`). Each `LAUNCH` line records it.

**Expected result:** each method ends in `DONE ... errors 0`, the point in `ALL DONE`, and
`git diff --exit-code -- "$P/inputs.sha256"` prints nothing: the rerun replayed the same trace and ran the same scripts,
start scripts, profile and switches. `evaluations/scripts/trace_fidelity.py` passes on every method (§5).
**If it differs:** a `STOP` line names what failed: an engine copy's tree id (§2), a model revision (§1 E4), a pinned
input that changed, or a run folder an earlier attempt left. Fix it and launch again; finished methods are skipped.
After a preemption, delete the interrupted method's run folder, its driver log and its `launcher.log` lines (and the
`ENV` line right before its `LAUNCH`), then launch again.
**Expected lessons:** `inputs.sha256` proves the inputs are the same. The numbers agree only within run-to-run spread,
which no repeat has measured yet (`README.md`, the note on spread), so judge a rerun against it with care.

A new point comes from `evaluations/scripts/make_cell.py` (`EVAL_PLAN.md` §4.15.1, §4.16.4), then `RATE=` in its
`settings.env`; `run_baselines.sh` runs it the same way. A new Terminal-Bench point replays the v2 trace.

## 5. Deriving tables and figures

While the Terminal-Bench rerun of 2026-12-14 runs, the two Terminal-Bench cells under `evaluations/rate/` hold its
points, finished or not, and the 50 runs on the v1 trace are in `results/eval_tb_v1_20261214/`. So until it
finishes, D.1 to D.3 cover 24 points and four cells (each Terminal-Bench point without a finished run prints a
traceback or `no finished run, skipped`), and the counts below that name 34 points or six cells hold again after it.

Every table and figure under `evaluations/` is derived from the committed run records (each run's `client.jsonl` and
server logs, each point's `manifest.txt`), the traces in `data/eval/` and the tracked scripts. No step needs the GPU.
Run these steps in a clone: they rewrite the committed tables and figures in place, so `git status --short
agent_cache/evaluations` afterwards lists every file that came out different. On a box whose files must stay as
committed, draw into a scratch folder instead (`--out` of the two draw scripts) or run the table scripts on copies of
the point folders, as the check of 2026-12-14 did. At the end of this section every table and figure is derived again,
and the reader knows which ones differ.

Box state these steps need:
- the clone at `/home/wanhr/sglang`, and the container `sglang_hicache` with the clone mounted at
  `/sgl-workspace/sglang` (Python 3.12.3, matplotlib 3.11.1, numpy 2.3.5);
- Python 3.12 on the host: the tables draw each run's arrivals again from CPython's seeded `random`
  (`evaluations/README.md` §3);
- the traces of `data/eval/`, equal to line 1 of each point's `inputs.sha256`: `cell_summary.py`, `session_summary.py`,
  `trace_fidelity.py`, `plot_rate_sweep.py` and `plot_rate_session_time.py` read them, and `cell_summary.py` and
  `plot_rate_sweep.py` stop when one differs from its pin.

### D.1 Every point's and cell's tables

**Status:** checked 2026-12-14 on copies of the point folders: all 80 files equal the committed ones byte for byte
**Goal:** the tables the READMEs quote: `cell_summary.csv` of the 34 points, `session_summary.csv` of the 14 SWE-bench
points, `trace_fidelity_s0.csv` of the 31 cells (the headline cell and the 30 folders
`evaluations/rate/r<rate>/<cell>/`), and the headline cell's `closed_loop_s0.csv`.
**Runs on:** host, CPU only
**Touches:** rewrites those 80 files in place
**Takes:** about 2 min (measured 2026-12-14)

```bash
# host: every point's tables, each cell's trace check, the headline cell's closed loop (rewrites 80 CSVs in place)
cd /home/wanhr/sglang/agent_cache && bash -c '
for P in evaluations/headline/*/points/n*_s0 evaluations/rate/r*/*/points/n*_s0; do
  nice -n 19 python3 -B evaluations/scripts/cell_summary.py $P --csv
  if [ -f $P/session_summary.csv ]; then nice -n 19 python3 -B evaluations/scripts/session_summary.py $P --csv; fi
done
for C in evaluations/headline/14B_FreeInference evaluations/rate/r*/*; do
  nice -n 19 python3 -B evaluations/scripts/trace_fidelity.py $C --seed 0 --csv
done
nice -n 19 python3 -B evaluations/scripts/closed_loop.py evaluations/headline/14B_FreeInference --csv'
```
-> per point a `cell_summary.py` table; 32 of the 34 end with `WALL CAP: [...] finished fewer than K sessions before
the wall cap (load, not an error)` (all but the headline's caps 24 and 48); no `NOT CLEAN` or `CHECK` line; the
`trace_fidelity.py` tables hold 170 rows, each `PASS`. Then `git status --short agent_cache/evaluations` lists none of
the 80 files.

**Expected result:** no table changes (measured 2026-12-14: 80 of 80 equal).
**If it differs:** `STOP: <file> changed since <point> was launched`: a trace or `scripts/replay_programs.py` or
`scripts/program_trace.py` differs from the point's `inputs.sha256`; restore the pinned file. `trace_fidelity.py`
failing every run: another Python drew other arrivals (`evaluations/README.md` §3).
**Expected lessons:** the tables are a function of the records, the traces and the scripts alone; a difference here is
a changed input, not noise.

### D.2 The rate sweeps' figures

**Status:** checked 2026-12-14, drawn with `--out` into a scratch folder: the six cells' 54 CSVs and 60 PNGs equal
byte for byte
**Goal:** each rate cell's ten figures across the rates, `evaluations/rate/figures/<cell>/`.
**Runs on:** host; the scripts run in the container `sglang_hicache`, as the host user
**Touches:** rewrites `evaluations/rate/figures/<cell>/` (9 CSVs, 10 PNGs and 10 PDFs a cell; git ignores the PDFs)
**Takes:** about 4 min for the six cells (measured 2026-12-14)

```bash
# host: the six cells' figures, drawn in the container (each cell with the cap of its points' names)
cd /home/wanhr/sglang/agent_cache && bash -c 'for spec in 14B_FreeInference:48 30B_FreeInference:64 14B_GAIA:48 30B_GAIA:64 14B_TerminalBench:48 30B_TerminalBench:64; do bash evaluations/scripts/draw_cell_figures.sh ${spec%%:*} ${spec#*:}; done'
```
-> per cell nine `rates ...; wrote .../figures/<cell>/<cell>_<name>...` lines, each after its table. The `CHECK:`
lines are the ones `evaluations/rate/README.md` lists: runs with requests unanswered at the client's stop (ten on
`14B_GAIA` and two on `30B_GAIA`; the v1 Terminal-Bench runs had six on `14B_TerminalBench` and one on
`30B_TerminalBench`, and the rerun's are in its records) and HiCache's output-token ratio on `14B_GAIA` at 0.100 and
0.125; none on the two SWE-bench cells.

**Expected result:** no CSV or PNG changes (measured 2026-12-14).
**If it differs:** a PNG alone: another matplotlib or font than the container's; a CSV: a changed record or script.
**Expected lessons:** the same container draws byte-identical PNGs, so a PNG difference names an environment change.

### D.3 Every point's figures

**Status:** checked 2026-12-14, drawn with `--out` into a scratch folder: the 34 points' 68 CSVs equal byte for byte,
and 234 of the 238 PNGs; the other four differ only in their title (below)
**Goal:** each point's TTFT over the run, one timeline a method and the comparison of its methods, in
`<cell>/figures/n<cap>_s0_*`.
**Runs on:** host; the scripts run in the container `sglang_hicache`, as the host user
**Touches:** rewrites the `figures/` folder beside each `points/` folder (per point 2 CSVs, 7 PNGs, 1 PDF)
**Takes:** about 11 min for all 34 points (measured 2026-12-14)

```bash
# host: the per-point figures of the six rate cells and the headline cell, drawn in the container
cd /home/wanhr/sglang/agent_cache && bash evaluations/scripts/draw_timelines.sh 14B_FreeInference 30B_FreeInference 14B_GAIA 30B_GAIA 14B_TerminalBench 30B_TerminalBench evaluations/headline/14B_FreeInference
```
-> a `== <point> (5 runs)` line per point, then `wrote .../n<cap>_s0_ttft_over_time.png, .pdf and .csv`, one `wrote
.../n<cap>_s0_timeline_<method>.png: <N> requests, <S> streams ...` line per method and `cut: ...; wrote
.../n<cap>_s0_compare.png and .csv`; last `ALL DRAWN <UTC time>`.

**Expected result:** only the four `evaluations/headline/14B_FreeInference/figures/n<cap>_s0_ttft_over_time.png`
change, and only in their title row (pixel rows 29 to 52 of 1,944): they were drawn before the script's title changed
on 2026-12-04 (`evaluations/rate/README.md`, the 30B section's step 6). Every CSV is unchanged.
**If it differs:** as D.2.
**Expected lessons:** as D.2.

### D.4 The headline cell's figures across caps

**Status:** checked 2026-12-14 on a scratch copy of the cell: the four CSVs and five PNGs equal byte for byte
**Goal:** `evaluations/headline/14B_FreeInference/figures/`: `ttft_vs_cap_s0`, `queue_vs_cap_s0`, `ttft_vs_sessions_s0`
and `time_points_s0` with its two figures.
**Runs on:** container `sglang_hicache`, as the host user, from the host
**Touches:** rewrites those files (CSV, PNG and PDF)
**Takes:** about a minute

```bash
# host: the headline cell's figures across caps, drawn in the container
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'for s in plot_ttft_vs_cap plot_queue_vs_cap plot_closed_loop plot_time_points; do nice -n 19 ionice -c3 python3 -B evaluations/scripts/$s.py evaluations/headline/14B_FreeInference; done'
```
-> `caps [24, 48, 96, 128]; wrote .../ttft_vs_cap_s0.png, .pdf and .csv`, the same for `queue_vs_cap_s0` (with `ranges
for ['tokencake', 'vllm_lmcache']`) and `ttft_vs_sessions_s0`, then `490 time points, 370 with all slots in use; wrote
.../time_points_s0.csv, ...`. A `findfont` line about the semibold weight is harmless.

**Expected result:** no change (measured 2026-12-14). `ttft_vs_sessions_s0` and `time_points_s0` were drawn again on
2026-12-14; their earlier copies lacked cap 96's `unified` run.
**If it differs:** as D.2.
**Expected lessons:** `ttft_vs_sessions_s0.csv` equals `closed_loop_s0.csv` (D.1) on every window and value, so the two
check each other.

### D.5 The numbers in the READMEs

**Status:** checked 2026-12-14
**Goal:** re-derive the numbers the READMEs state outside the tables: the rate sweeps' cross-cell tables, every
per-run number given for the GAIA and Terminal-Bench cells, and the refused SSD reads.
**Runs on:** host, CPU only
**Touches:** read-only
**Takes:** seconds (`srs_summary.py`: a few seconds a run)

```bash
# host: the rate sweeps' cross-cell tables (evaluations/rate/README.md, "The four cells' result", whose
# Terminal-Bench rows are the v1 runs', archived)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/rate_tables.py \
  --fig 14B_TerminalBench=results/eval_tb_v1_20261214/rate/figures --fig 30B_TerminalBench=results/eval_tb_v1_20261214/rate/figures
```
-> two Markdown tables, the line of best baselines and the line of lowest-TTFT exceptions, each equal to its line in
that section. Without `--fig` it reads the rerun's Terminal-Bench CSVs, once the rerun has drawn them.

```bash
# host: every number evaluations/rate/README.md gives for the four GAIA and Terminal-Bench cells, against their CSVs
# (the Terminal-Bench records of the v1 runs against the archive's CSVs)
cd /home/wanhr/sglang/agent_cache && for c in 14B_GAIA 30B_GAIA; do python3 -B evaluations/scripts/check_readme_csv.py $c; done
for c in 14B_TerminalBench 30B_TerminalBench; do
  python3 -B evaluations/scripts/check_readme_csv.py $c --figures results/eval_tb_v1_20261214/rate/figures; done
```
-> `14B_GAIA: 190 of 190 numbers match the CSV`, then 250, 255 and 275 of as many for the other three (checked
2026-12-14); a mismatch prints its README line and exits 1. The rerun's own records are written `` `<cell>` (v2) at
...``; check them with `--tag v2` once their CSVs are drawn.

```bash
# host: one unified run's refused SSD reads ("N of M SSD read dispatches refused host room" in the READMEs)
cd /home/wanhr/sglang/agent_cache && python3 -B scripts/srs_summary.py --run evaluations/headline/14B_FreeInference/unified/n128_s0
```
-> among its lines `srs_dispatch 46,393` and `srs_dispatch launched=0: 37,017`.

**Expected result:** as each `->` line (measured 2026-12-14).
**If it differs:** a table or a CSV changed in D.1 or D.2; derive those first.
**Expected lessons:** `check_readme_csv.py` checks requests answered a second and TTFT mean, p50, p95 and p99, not
ratios; `rate_tables.py` covers the ratios of the cross-cell section only.

### D.6 Planning outputs

**Status:** checked 2026-12-14: both outputs equal
**Goal:** the planning estimates the plan cites: the rate sweep's model output and the knees of campaign 30's records.
**Runs on:** host, CPU only
**Touches:** writes `/tmp/rate_sweep_estimate.txt`; `knees_c30.py` rewrites `evaluations/profiles/knees_c30.out`
(ignored by git)
**Takes:** about 40 s

```bash
# host: the rate sweep's model output, compared with its committed copy
cd /home/wanhr/sglang/agent_cache && nice -n 19 python3 -B evaluations/scripts/rate_sweep_estimate.py evaluations/headline/14B_FreeInference > /tmp/rate_sweep_estimate.txt && cmp /tmp/rate_sweep_estimate.txt evaluations/profiles/rate_sweep_estimate_14B_FreeInference.txt && echo "rate_sweep_estimate: identical"
```
-> `rate_sweep_estimate: identical`.

```bash
# host: the knees of campaign 30's records (reads /home/wanhr/sglang/agent_cache/results, so only a clone at that path)
cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/scripts/knees_c30.py > evaluations/profiles/knees_c30.out
```
-> prints nothing. Git ignores `*.out`, so a clone has no copy to compare with: its numbers are the knees
`EVAL_PLAN.md` §3 quotes (on this box the file came out equal to the earlier copy, 2026-12-14).

**Expected result:** as each `->` line.
**If it differs:** `rate_sweep_estimate.py` draws arrivals and stand-in orders from CPython's seeded `random` too
(`evaluations/README.md` §3).
**Expected lessons:** none beyond D.1's.

## 6. What each run records

Runs launched after 2026-12-14 end each `LAUNCH` line in key=value fields; the evaluation's own runs predate them. A rerun ran what the evaluation ran when:
- `engine_tree=` is the copy's tree id in `evaluations/ENGINES.txt` (SGLang methods), and `model_rev=` is the profile's revision in `evaluations/models/REVISIONS.txt`. The launcher stops otherwise.
- The container fields match the H200 container as read 2026-12-14: `container_image_id=sha256:be0a84d5e00e5235bd65414817c4ec1b78e9b1938ff929ac010df8d7bd4d0e88`, `container_python=3.12.3`, `container_torch=2.13.0+cu130`, `container_triton=3.7.1`, `container_sglang-kernel=0.4.7`, `container_flashinfer-python=0.6.18`, `container_nixl=1.4.1`, `container_transformers=5.12.1`.
- `tz=+0000 container_tz=+0000`: the server logs carry local time, and every parser reads them as UTC.
- `gpu=` is the GPU unit's UUID. Units differ by up to 16 % in cold prefill, so compare runs on one unit
  (`host_activity/gpu_units.csv` lists the evaluation's).
- `nice=` is the launcher's nice, which the host baselines inherit; zsh gives a job started with `&` nice 5. Each
  driver log's `server nice:` line has the server's own nice. The evaluation's host baselines ran at 5 (§4).

An `ENV` line before a launcher start's first `LAUNCH` lists the launching shell's `VLLM_`, `LMCACHE_`, `CUDA_`, `HF_`, `PYTORCH_`, `NCCL_` and `OMP_` variables and `XDG_CACHE_HOME`, which reach the host baselines' servers.

```bash
# host: the recorded fields of each method of one point (read-only)
P=/home/wanhr/sglang/agent_cache/evaluations/rate/r100/14B_GAIA/points/n48_s0
grep ' LAUNCH ' "$P/launcher.log" | sed -E 's/^([^ ]+) LAUNCH .* -> [^ ]+ ?/\1: /'
```
-> prints one line a method, `<method>: engine_tree=... model_rev=... nice=... tz=...`. For runs launched before 2026-12-14 it prints only `<method>: ` (tested on this point: five such lines).

## 7. Before publishing, and what git cannot hold

- **Keep the engine commits in `main`'s history** (§2's table): a squash or rewrite that drops `1f68567e93` or
  `a7791bd20e` leaves §2 nothing to rebuild the engine copies from. Both are on `main` and `origin/main` (checked
  2026-12-14).
- **Untrack the run-state files**, which `agent_cache/.gitignore` now ignores:
  `git rm --cached agent_cache/results/.current_run agent_cache/results/.run_baselines.pid agent_cache/results/.run_campaigns.pid`.
- **Outside git**, and lost if their hosts drop them: the container image (by digest, `env/container.txt`; a `docker
  save` copy in storage the authors control is the only protection), the forks' sources (`baselines/*/setup.sh` pins
  their commits), the GAIA archives (pinned by sha256) and the Hugging Face datasets and weights (pinned by revision or
  manifest hash). The host itself is described in `env/host.md`.
- **Recorded differences from an ideal run:** the host-run baselines ran at nice 5 and the SGLang servers at nice 0
  (§4); every run started on warm compile caches (§1, E5); the 50 Terminal-Bench runs on the v1 trace are superseded
  and kept under `results/eval_tb_v1_20261214/` (`rate/README.md`).
