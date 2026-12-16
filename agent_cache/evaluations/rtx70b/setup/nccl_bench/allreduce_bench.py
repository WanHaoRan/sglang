"""All-reduce bandwidth over the four GPUs at TP 4, and each GPU's bf16 GEMM speed (evaluations/rtx70b/LOG.md,
2026-12-16, "Prefill is 3 to 6 times slower than on the first box"). Run with the Python of one method's environment;
NCCL_* variables pass through. Prints one line a size from rank 0, then a line a GPU for the GEMM.
  python3 -I allreduce_bench.py [port]
The sizes are the 70B's at TP 4: a decode step of 64 requests (64 x 8192 bf16 = 1 MiB), a prefill chunk of 1,024
tokens (16 MiB) and of 8,192 tokens (128 MiB); the chunk's 160 all-reduces (2 a layer, 80 layers) are timed back to back.
"""
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4
SIZES = [("decode 64 req", 64 * 8192), ("prefill 1024 tok", 1024 * 8192), ("prefill 8192 tok", 8192 * 8192)]


def timed(fn, iters):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def worker(rank, port):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD,
                            device_id=torch.device(f"cuda:{rank}"))
    for name, n in SIZES:
        x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
        for _ in range(5):
            dist.all_reduce(x)
        iters = 200 if n < 2**22 else 20
        dt = timed(lambda: dist.all_reduce(x), iters)
        nbytes = n * 2
        if rank == 0:
            alg = nbytes / dt / 1e9
            print(f"allreduce {name:18s} {nbytes / 2**20:8.1f} MiB  {dt * 1e3:9.3f} ms  algbw {alg:7.2f} GB/s  "
                  f"busbw {alg * 2 * (WORLD - 1) / WORLD:7.2f} GB/s", flush=True)
    x = torch.ones(8192 * 8192, dtype=torch.bfloat16, device="cuda")
    dt = timed(lambda: [dist.all_reduce(x) for _ in range(160)], 2)
    if rank == 0:
        print(f"allreduce x160 at 8192 tokens (one chunk's): {dt:.3f} s", flush=True)
    dist.barrier()
    # one GPU's GEMM: an 8,192-token chunk through the MLP's gate-up projection at TP 4 (8192 x 8192 x 14336)
    a = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(8192, 14336, dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        a @ b
    dt = timed(lambda: a @ b, 20)
    for r in range(WORLD):
        if r == rank:
            print(f"gemm gpu {rank} ({torch.cuda.get_device_name(rank)}): {2 * 8192 * 8192 * 14336 / dt / 1e12:.0f} TFLOPS",
                  flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 29561
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  nccl {'.'.join(map(str, torch.cuda.nccl.version()))}  "
          f"NCCL env: {' '.join(f'{k}={v}' for k, v in sorted(os.environ.items()) if k.startswith('NCCL_')) or 'none'}",
          flush=True)
    mp.spawn(worker, args=(port,), nprocs=WORLD, join=True)
