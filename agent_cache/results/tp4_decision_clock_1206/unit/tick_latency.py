"""Latency of one DecisionClock tick on a gloo group of N ranks (the backend of the TP CPU group the clock reduces
over): the cost the TP change adds to a scheduler pass, which ticks twice.

  container: python3 tick_latency.py [ranks=4] [ticks=20000]
Prints one line: ranks, ticks, p50/p90/p99 microseconds a tick (rank 0's timings, after a warm-up and a barrier).
"""

import sys
import tempfile
import time
from datetime import timedelta

import torch

from sglang.srt.mem_cache.decision_clock import DecisionClock


def _worker(rank: int, world: int, ticks: int, store: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=120),
    )
    clock = DecisionClock(group=torch.distributed.group.WORLD, read_rate_fn=lambda: 2.5)
    for _ in range(500):
        clock.tick()
    torch.distributed.barrier()
    samples = []
    for _ in range(ticks):
        start = time.perf_counter()
        clock.tick()
        samples.append(time.perf_counter() - start)
    if rank == 0:
        samples.sort()

        def us(q: float) -> float:
            return samples[int(q * (len(samples) - 1))] * 1e6

        print(
            f"ranks={world} ticks={ticks} p50={us(0.5):.1f}us p90={us(0.9):.1f}us "
            f"p99={us(0.99):.1f}us"
        )
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    world = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    with tempfile.TemporaryDirectory(prefix="tick-latency-") as directory:
        torch.multiprocessing.spawn(
            _worker, args=(world, ticks, f"{directory}/store"), nprocs=world, join=True
        )
