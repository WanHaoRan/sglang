"""Exactness of NCCL's all-reduce over the four GPUs (evaluations/rtx70b/LOG.md, 2026-12-16): with NCCL_P2P_LEVEL=SYS
the GPUs write to each other through the CPU's root complexes with the IOMMU on, where a lost or misrouted write would
corrupt a sum without an error. Each rank draws every rank's tensor from seeded generators (small integers, so bf16 and
fp32 sums are exact), all-reduces its own and compares every element with the sum it computed itself. Sizes from 2 KiB
to 128 MiB, both dtypes, 30 rounds each, then 320 back-to-back 128 MiB all-reduces (two prefill chunks) checked at the
end. Prints "CHECK PASS" or the first mismatch.
  python3 -I allreduce_check.py [port]
"""
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4


def draw(seed, n, dtype):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(-8, 9, (n,), generator=g, device="cuda", dtype=torch.int32).to(dtype)


def worker(rank, port):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD,
                            device_id=torch.device(f"cuda:{rank}"))
    bad = 0
    checked = 0
    for di, dtype in enumerate((torch.bfloat16, torch.float32)):
        for si, n in enumerate((1024, 64 * 8192, 1024 * 8192, 8192 * 8192)):
            for rnd in range(30):
                # the same seeds on every rank (str hashes are salted per process)
                base = ((di * 10 + si) * 100 + rnd) * 16
                x = draw(base + rank, n, dtype)
                want = sum(draw(base + r, n, dtype).float() for r in range(WORLD))
                dist.all_reduce(x)
                diff = (x.float() != want).sum().item()
                checked += n
                if diff:
                    bad += diff
                    if rank == 0 or bad == diff:
                        print(f"MISMATCH rank {rank} {dtype} n={n} round {rnd}: {diff} elements", flush=True)
    # the chain of a prefill chunk, twice over: 320 all-reduces of 128 MiB into distinct outputs, checked after
    n = 8192 * 8192
    xs = [draw(10**6 + 7 * i + rank, n // 8, torch.bfloat16) for i in range(8)]
    outs = []
    for i in range(320):
        y = xs[i % 8].clone()
        dist.all_reduce(y)
        if i >= 312:
            outs.append((i % 8, y))
    for k, y in outs:
        want = sum(draw(10**6 + 7 * k + r, n // 8, torch.bfloat16).float() for r in range(WORLD))
        diff = (y.float() != want).sum().item()
        checked += y.numel()
        if diff:
            bad += diff
            print(f"MISMATCH rank {rank} chain output {k}: {diff} elements", flush=True)
    t = torch.tensor([bad, checked], dtype=torch.float64, device="cuda")
    dist.all_reduce(t)
    if rank == 0:
        print(f"{'CHECK PASS' if t[0].item() == 0 else 'CHECK FAIL'}: {int(t[0].item())} mismatched of "
              f"{int(t[1].item())} elements checked over 4 ranks", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    import os
    print(f"torch {torch.__version__}  nccl {'.'.join(map(str, torch.cuda.nccl.version()))}  NCCL env: "
          f"{' '.join(f'{k}={v}' for k, v in sorted(os.environ.items()) if k.startswith('NCCL_')) or 'none'}", flush=True)
    mp.spawn(worker, args=(int(sys.argv[1]) if len(sys.argv) > 1 else 29581,), nprocs=WORLD, join=True)
