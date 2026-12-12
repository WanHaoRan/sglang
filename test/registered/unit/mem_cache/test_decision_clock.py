"""The TP ranks decide on one clock, one read rate and one landing verdict; no GPU."""

import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache import decision_clock
from sglang.srt.mem_cache.decision_clock import DecisionClock
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _SkewedTime:
    """The time module as one rank reads it: perf_counter ahead and monotonic behind by
    its offset, so that each reading's maximum comes from a different rank."""

    def __init__(self, *, offset_s: float):
        self.offset_s = offset_s
        self.base_s = 0.0

    def perf_counter(self) -> float:
        return self.base_s + self.offset_s

    def monotonic(self) -> float:
        return 1000.0 + self.base_s - self.offset_s


def _init_two_ranks(rank: int, rendezvous: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )


def _clock_trace(rank: int, rendezvous: str) -> None:
    _init_two_ranks(rank, rendezvous)
    try:
        skewed = _SkewedTime(offset_s=5.0 * rank)
        local = {"rate": None}
        clock = DecisionClock(
            group=torch.distributed.group.WORLD, read_rate_fn=lambda: local["rate"]
        )
        # Each rank's own read rate per pass; the slower rank's read lands last.
        rates = [(2.0, None), (None, None), (1.0, 3.0)]
        agreed_rates = [2.0, None, 3.0]
        with mock.patch.object(decision_clock, "time", skewed):
            for step, local_rates in enumerate(rates):
                local["rate"] = local_rates[rank]
                skewed.base_s = 10.0 * step
                clock.tick()
                # Time moves on within the pass; the decisions keep the tick's.
                skewed.base_s += 1.0
                assert clock.perf() == 10.0 * step + 5.0, (rank, step, clock.perf())
                assert clock.mono() == 1000.0 + 10.0 * step, (rank, step, clock.mono())
                got = clock.read_ms_per_page(local=local["rate"])
                assert got == agreed_rates[step], (rank, step, got)
    finally:
        torch.distributed.destroy_process_group()


def _landing_cache(*, landed: dict) -> UnifiedRadixCache:
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tp_world_size = 2
    cache.tp_group = None
    cache.attn_cp_group = None
    cache.attn_tp_group = None
    cache.pp_rank = 0
    cache.pp_size = 1
    cache.pp_group = None
    event = SimpleNamespace(finish_event=SimpleNamespace(query=lambda: landed["now"]))
    cache.cache_controller = SimpleNamespace(
        layer_done_counter=SimpleNamespace(events=[event])
    )
    cache.loading_check = mock.Mock()
    return cache


def _landing_trace(rank: int, rendezvous: str) -> None:
    _init_two_ranks(rank, rendezvous)
    try:
        landed = {"now": False}
        cache = _landing_cache(landed=landed)
        # Rank 0's copy of its heads lands one pass before rank 1's.
        for step, expected in enumerate((False, False, True)):
            landed["now"] = step >= 2 - (rank == 0)
            got = cache.is_load_back_landed(0)
            assert got is expected, (rank, step, got)
            # loading_check reduces too: every rank calls it in the same pass or none does.
            assert cache.loading_check.call_count == int(expected), (rank, step)
    finally:
        torch.distributed.destroy_process_group()


class TestDecisionClock(unittest.TestCase):
    def test_one_rank_reads_live_time_and_its_own_rate(self):
        """With no group (TP = 1) the clock is time itself: the design decides as it does
        on one GPU, and a tick reduces nothing (there is no process group to reduce on)."""
        skewed = _SkewedTime(offset_s=0.0)
        clock = DecisionClock()
        with mock.patch.object(decision_clock, "time", skewed):
            clock.tick()
            skewed.base_s = 7.0
            self.assertEqual(clock.perf(), 7.0)
            self.assertEqual(clock.mono(), 1007.0)
        self.assertEqual(clock.read_ms_per_page(local=4.0), 4.0)
        self.assertIsNone(clock.read_ms_per_page(local=None))

    def test_ranks_agree_on_each_reading_and_hold_it_through_the_pass(self):
        """Skewed ranks see the same perf_counter, monotonic and read rate after a tick,
        each the maximum over ranks on its own, unchanged until the next tick; the rate
        is unknown only while no rank has one."""
        with tempfile.TemporaryDirectory(prefix="decision-clock-") as directory:
            torch.multiprocessing.spawn(
                _clock_trace, args=(f"{directory}/store",), nprocs=2, join=True
            )

    def test_held_batch_runs_once_every_rank_copy_landed(self):
        """A rank whose share of a load-back landed first must keep holding the batch:
        ranks that ran it a pass apart would forward different batches."""
        with tempfile.TemporaryDirectory(prefix="decision-landing-") as directory:
            torch.multiprocessing.spawn(
                _landing_trace, args=(f"{directory}/store",), nprocs=2, join=True
            )


if __name__ == "__main__":
    unittest.main()
