# The host of the evaluation runs, and what a rerun needs from its host

Every run under `evaluations/` ran on one Nebius H200 box. This file records that host, read 2026-12-14 with the block
below, and lists what a rerun needs from its own host. The package logs (`/var/log/dpkg.log*`) show no driver, CUDA,
compiler or kernel change since 2026-09-21, so the values held for every run. The container's stack is in
`container.txt`; the GPU unit of each run is not a host fact and is not covered here.

## Facts

```bash
# host: the facts every evaluation run ran on, one labelled line each (read-only; tune2fs needs sudo)
echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader)"
echo "gpu settings: $(nvidia-smi --query-gpu=persistence_mode,ecc.mode.current,mig.mode.current,power.limit,clocks.applications.graphics --format=csv,noheader)"
echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
echo "cuda toolkit: $(readlink -f /usr/local/cuda) $(dpkg-query -W -f='${Version}' cuda-toolkit-13-0), $(/usr/local/cuda/bin/nvcc --version | tail -2 | head -1)"
echo "nvcc on PATH: $(command -v nvcc || echo none)"
echo "c++: $(c++ --version | head -1)"
echo "memlock: $(ulimit -l); dockerd $(systemctl show docker -p LimitMEMLOCK)"
echo "ssd device: $(lsblk -dnb -o NAME,SIZE,LOG-SEC,PHY-SEC /dev/vdc | tr -s ' '); discard_max_bytes $(cat /sys/block/vdc/queue/discard_max_bytes)"
echo "ssd mount: $(findmnt -n -o SOURCE,FSTYPE,OPTIONS /mnt/ssd | tr -s ' ')"
echo "ssd filesystem bytes: $(df -B1 --output=size /mnt/ssd | tail -1 | tr -d ' ')"
echo "ssd reserved blocks: $(sudo tune2fs -l /dev/vdc | sed -n 's/^Reserved block count: *//p')"
echo "ssd features: $(sudo tune2fs -l /dev/vdc | sed -n 's/^Filesystem features: *//p')"
echo "ssd lazy init threads: $(pgrep -xc ext4lazyinit)"
echo "host memory bytes: $(free -b | awk '/^Mem:/{print $2}'); swap bytes: $(free -b | awk '/^Swap:/{print $2}'); shm bytes: $(df -B1 --output=size /dev/shm | tail -1 | tr -d ' ')"
echo "cpu: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) vCPU, $(lscpu | sed -n 's/^NUMA node(s): *//p') NUMA node"
echo "time zone: host $(date +'%Z %z'), container $(docker exec sglang_hicache date +'%Z %z')"
echo "kernel: $(uname -r); os: $(. /etc/os-release && echo "$PRETTY_NAME")"
echo "docker: $(docker version --format '{{.Server.Version}}') $(docker info --format '{{.Driver}}'); $(nvidia-ctk --version | head -1)"
echo "uv: $(uv --version)"
echo "host python: $(python3 --version)"
echo "user: $(id -un) uid $(id -u) gid $(id -g)"
```
-> prints, on the H200 box (measured 2026-12-14):

```
gpu: NVIDIA H200, 143771 MiB, 9.0
gpu settings: Enabled, Enabled, Disabled, 700.00 W, 1980 MHz
driver: 580.173.02
cuda toolkit: /usr/local/cuda-13.0 13.0.3-1, Cuda compilation tools, release 13.0, V13.0.88
nvcc on PATH: none
c++: c++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
memlock: unlimited; dockerd LimitMEMLOCK=infinity
ssd device: vdc 2496449740800 512 4096; discard_max_bytes 0
ssd mount: /dev/vdc ext4 rw,noatime,discard
ssd filesystem bytes: 2456103403520
ssd reserved blocks: 0
ssd features: has_journal ext_attr resize_inode dir_index filetype needs_recovery extent 64bit flex_bg sparse_super large_file huge_file dir_nlink extra_isize metadata_csum
ssd lazy init threads: 0
host memory bytes: 211069919232; swap bytes: 0; shm bytes: 105534959616
cpu: Intel(R) Xeon(R) Platinum 8468, 16 vCPU, 1 NUMA node
time zone: host UTC +0000, container UTC +0000
kernel: 6.11.0-1016-nvidia; os: Ubuntu 24.04.4 LTS
docker: 29.8.0 overlay2; NVIDIA Container Toolkit CLI version 1.20.0
uv: uv 0.12.17 (x86_64-unknown-linux-gnu)
host python: Python 3.12.3
user: wanhr uid 1001 gid 1001
```

- The SSD was formatted on 2026-09-21 with `mkfs.ext4 -F -m 0 -L ssd -E lazy_itable_init=0,lazy_journal_init=0,discard`
  (`RUNBOOK.md` §2.2): no root reserve, and no inode-table zeroing left for the first runs. `discard_max_bytes` is 0,
  so the `discard` mount option never sent a TRIM.
- `memlock unlimited` comes from `/etc/security/limits.conf:68-69` (`* soft memlock unlimited`, `* hard memlock
  unlimited`). The container has its own `--ulimit memlock=-1:-1`.
- The four baseline venvs and the converter venv were built by uv 0.12.17 on its CPython 3.12.14
  (`<venv>/pyvenv.cfg`, `<venv>/bin/python --version`). Host Python 3.12.3 has only the standard library; the table
  scripts need nothing more.

## What a rerun needs from its host

Each item names the H200's value and what breaks or changes without it.

1. **The checkout at `/home/wanhr/sglang` and the HF cache at `/home/wanhr/.cache/huggingface`.** The launch path names
   both (`baselines/common/lib.sh:6`, `AC=` in `baselines/common/run_baselines.sh`, `MODEL_SNAPSHOTS` in
   `evaluations/models/*.env`), and line 1 of every point's `inputs.sha256` holds the trace's absolute path. A symlink
   is enough for the launch scripts, but not for the fork venvs: uv records the resolved path in their `-e` lines, so
   `tokencake/setup.sh` and `continuum/setup.sh` stop on the lock check. Use a real directory or a bind mount.
2. **The container `sglang_hicache`**, created as in `RUNBOOK.md` §2.3: the image by digest, the kernel by hash, the
   three bind mounts of `container.txt`. Check: `docker exec sglang_hicache pip list --format=freeze | diff -
   /home/wanhr/sglang/agent_cache/evaluations/env/sglang_container_freeze.txt` prints nothing.
3. **An H200 and a driver of branch 580 or newer.** The image needs CUDA 13.0 (`NVIDIA_REQUIRE_CUDA=cuda>=13.0`), and
   so do the cu130 torch builds of `vllm_lmcache` and `tokencake`. Every GPU pool in `evaluations/models/*.env` was
   measured on the H200.
4. **The SSD: ext4 at `/mnt/ssd` on `/dev/vdc`, formatted as above, used by the two stores only.**
   - `scripts/start_server.sh:132-133` refuses an L3 directory on any other device. On another box,
     `evaluations/rtx70b/launcher.patch` adds `L3_DEVICE`.
   - Size: a filesystem of at least about 2.2 TB (derived below). The SGLang L3 cleaner's marks are 90 and 80 % of
     the whole filesystem (`scripts/start_server.sh:134-137`, `L3_CLEANER_PCT=90,80` in
     `baselines/common/run_baselines.sh`). It started in all 68 SGLang server logs of the evaluation (48 under `evaluations/`, 20 of the archived
     Terminal-Bench v1 runs in `results/eval_tb_v1_20261214/`) and
     never deleted a page (no `NIXL L3 cleanup: deleted` line). The fullest SGLang run ended at 78 %
     (`headline/14B_FreeInference/points/n96_s0/launcher.log`, unified), 1.92 TB of this filesystem (derived:
     0.78 x 2,456,103,403,520 B). Keeping that under 90 % needs 2.13 TB (derived: 1.92 / 0.9). On a smaller disk the
     cleaner would delete pages where it never did here.
   - The LMCache disk tiers are capped at 1,800 GB (`baselines/vllm_lmcache/start_server.sh:23`); the fullest
     reading over all points, 79 %, was a Continuum + LMCache run with a 1.8 TB store
     (`headline/14B_FreeInference/points/n128_s0/launcher.log`).
   - Both stores open their files with O_DIRECT, so the filesystem must support it.
   - A root reserve (`mkfs.ext4` without `-m 0`) makes an empty disk read about 5 % used and moves the cleaner's
     marks; lazy init writes the inode tables (about 39 GB here, derived: 152,371,200 inodes x 256 B) during the
     first runs.
5. **`memlock` unlimited for the user who starts `run_baselines.sh`** (`ulimit -l` prints `unlimited`). The vLLM-family
   servers run on the host, outside the container's `--ulimit`, and pin their host tiers there: 149.01 GiB for
   vLLM + LMCache, 160 GB for Continuum + LMCache, 120 GiB in one tensor for TokenCake. Whether they fail under a
   default limit was not tested.
6. **Host memory for a 160 GB tier.** Every point's `settings.env` sets `HOST_GB=160`. TokenCake's tier is capped at
   120 GiB because one pinned allocation of 130 GiB failed on this host (`baselines/tokencake/start_server.sh:28-32`).
7. **A CUDA 13.0 toolkit at `/usr/local/cuda` and a C++ compiler `c++`.** FlashInfer's JIT in the `vllm_lmcache` venv
   (0.7.2.post1) and the `tokencake` venv (0.6.11.post2) compiled its kernels at first boot with them
   (`~/.cache/flashinfer/0.7.2.post1/90a/cached_ops/sampling/build.ninja:3-5`: `cuda_home = /usr/local/cuda`,
   `cxx = c++`). The nvcc packages in the locks were not used. Another toolkit or compiler builds other binaries; no
   toolkit at all was not tested.
8. **UTC on the host and in the container** (`date +%z` prints `+0000` in both). SGLang and vLLM stamp their logs in
   local time with no zone, and vLLM's stamps carry no year. Every script that reads server logs takes the stamps as
   UTC, for example `evaluations/scripts/plot_rate_prefill_decode.py` and `scripts/timeline.py`. The baselines run on
   the host and log in the zone of the shell that starts `run_baselines.sh`. The container is UTC unless it was
   created with another `TZ`. On a host in another zone: `sudo timedatectl set-timezone Etc/UTC`.
9. **The launching user is uid 1001.** `baselines/common/run_baselines.sh` gives `/mnt/ssd/baselines` to `1001:1001`
   before every method, and the host-run baselines write their LMCache disk tiers there as the launching user.
   Another uid needs the uid change in `evaluations/rtx70b/launcher.patch`.
10. **uv 0.12.17** (`curl -LsSf https://astral.sh/uv/0.12.17/install.sh | sh`). The baselines' `setup.sh` files make
    CPython 3.12.14 venvs; uv downloads that Python when it is missing.
11. **Default ACLs that give the launching user rwX on the checkout and the HF cache.** The container writes run
    folders as root (on 2026-12-14 the evaluation's runs held 1,270 root-owned entries, every SGLang run folder among them), and the user
    deletes an interrupted attempt's folder, as the launcher's STOP line asks, only through the inherited
    `user:wanhr:rwx` (`getfacl -p /home/wanhr/sglang /home/wanhr/.cache/huggingface/hub` shows
    `default:user:wanhr:rwx`; the acl package was installed 2026-10-09). The evaluation's model files are
    wanhr-owned, downloaded on the host. On a new host: `sudo setfacl -R -m u:wanhr:rwX -m d:u:wanhr:rwX
    /home/wanhr/sglang /home/wanhr/.cache/huggingface`; without the ACLs, delete root-owned run folders with sudo.
    Check: `getfacl -pc /home/wanhr/sglang /home/wanhr/.cache/huggingface/hub 2>/dev/null | grep -c '^default:user:wanhr:rwx'` prints 2 on the H200.
