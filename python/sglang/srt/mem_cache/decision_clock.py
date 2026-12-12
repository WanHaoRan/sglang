"""The clock the three-tier cache design decides on (agent_cache/UNIFIED_DESIGN_HANDOFF.md).

On one rank it reads the wall clock where it is asked, as before. Under tensor
parallelism every rank runs its own copy of the scheduler and the tree, and must take
the same decisions, but each rank reads its clocks at its own moment and its read
thread measures its own rate. So with more than one rank the clock moves only at
ticks: every rank reads its clocks and its read thread's rate, and one all-reduce over
the TP group gives every rank the latest reading of any rank and the slowest rate.
The Scheduler ticks when a pass starts, before its input is stamped, and when a
batch's result is in, before its requests are stamped; between ticks every read
returns the tick's value.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import torch


class DecisionClock:
    """Wall-clock reads (perf_counter and monotonic seconds) and the storage read
    rate, as every rank of the TP group sees them."""

    def __init__(
        self,
        *,
        group: Optional[torch.distributed.ProcessGroup] = None,
        read_rate_fn: Optional[Callable[[], Optional[float]]] = None,
    ):
        # None reads the local clocks live: one rank, or nothing decides on them.
        self._group = group
        # This rank's measured storage read rate (ms per page), sampled at each tick.
        self._read_rate_fn = read_rate_fn
        self._perf = 0.0
        self._mono = 0.0
        self._read_ms_per_page: Optional[float] = None

    @property
    def agreed(self) -> bool:
        return self._group is not None

    def perf(self) -> float:
        return time.perf_counter() if self._group is None else self._perf

    def mono(self) -> float:
        return time.monotonic() if self._group is None else self._mono

    def read_ms_per_page(self, local: Optional[float]) -> Optional[float]:
        """The storage read rate to decide on; `local` is this rank's own."""
        return local if self._group is None else self._read_ms_per_page

    def tick(self) -> None:
        """Agree on the time and the read rate; every rank of the group must call it
        at the same point of the same pass."""
        if self._group is None:
            return
        rate = None if self._read_rate_fn is None else self._read_rate_fn()
        reading = torch.tensor(
            [time.perf_counter(), time.monotonic(), -1.0 if rate is None else rate],
            dtype=torch.float64,
        )
        # The latest reading keeps the clock monotonic; the slowest rank's rate is
        # the one a read waits for, as a read lands once every rank has read it.
        torch.distributed.all_reduce(
            reading, op=torch.distributed.ReduceOp.MAX, group=self._group
        )
        perf, mono, rate = reading.tolist()
        self._perf, self._mono = perf, mono
        self._read_ms_per_page = None if rate < 0.0 else rate
