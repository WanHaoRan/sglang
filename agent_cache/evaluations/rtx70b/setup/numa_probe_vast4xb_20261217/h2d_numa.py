"""Host-to-GPU and GPU-to-host copy rates from pinned host memory on each NUMA node, one GPU and all four at once.

The box has two NUMA nodes, the four GPUs sit on node 0, and the container cannot set a memory policy (seccomp), so
the only lever is where the allocating thread runs: the caller pins this process to one node's CPUs with taskset,
and first touch then places the pinned buffers on that node. The script prints where they landed (memory.numa_stat
deltas) beside the rates. GPUs 0 to 3 must be idle.
  host: taskset -c <node's CPUs> baselines/vllm_lmcache/.venv/bin/python -I h2d_numa.py <label> [GiB a GPU, 4]
"""

import sys
import threading
import time

import torch

LABEL = sys.argv[1]
GIB = int(sys.argv[2]) if len(sys.argv) > 2 else 4
REPS = 5
NGPU = torch.cuda.device_count()


def numa_stat():
    out = {}
    for line in open("/sys/fs/cgroup/memory.numa_stat"):
        f = line.split()
        if f[0] in ("anon", "shmem", "file"):
            out[f[0]] = [int(x.split("=")[1]) for x in f[1:]]
    return out


before = numa_stat()
host = [torch.empty(GIB << 30, dtype=torch.uint8, pin_memory=True) for _ in range(NGPU)]
for h in host:
    h.fill_(1)  # first touch, on this process's node
dev = [torch.empty(GIB << 30, dtype=torch.uint8, device=f"cuda:{g}") for g in range(NGPU)]
after = numa_stat()
moved = {k: [(a - b) / 1e9 for a, b in zip(after[k], before[k])] for k in after}
print(f"{LABEL}: {NGPU} x {GIB} GiB pinned; cgroup delta GB "
      + "; ".join(f"{k} N0 {v[0]:+.1f} N1 {v[1]:+.1f}" for k, v in moved.items()))


def copy(g, h2d, out):
    torch.cuda.set_device(g)
    s = torch.cuda.Stream(device=g)
    with torch.cuda.stream(s):
        src, dst = (host[g], dev[g]) if h2d else (dev[g], host[g])
        dst.copy_(src, non_blocking=True)  # warm-up
        s.synchronize()
        t0 = time.perf_counter()
        for _ in range(REPS):
            dst.copy_(src, non_blocking=True)
        s.synchronize()
        out[g] = REPS * (GIB << 30) / (time.perf_counter() - t0) / 1e9


for h2d in (True, False):
    name = "H2D" if h2d else "D2H"
    one = {}
    copy(0, h2d, one)
    res = {}
    ths = [threading.Thread(target=copy, args=(g, h2d, res)) for g in range(NGPU)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    agg = NGPU * REPS * (GIB << 30) / wall / 1e9
    print(f"{LABEL}: {name} GPU 0 alone {one[0]:.1f} GB/s; all {NGPU} at once "
          + " ".join(f"{res[g]:.1f}" for g in range(NGPU)) + f" GB/s, {agg:.1f} GB/s in all")
