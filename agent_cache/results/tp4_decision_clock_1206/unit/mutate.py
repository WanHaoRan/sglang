"""Run the decision-clock tests against mutants; each must fail."""
import sys, time, unittest
sys.path.insert(0, "/sgl-workspace/sglang/test/registered/unit/mem_cache")
import test_decision_clock as t
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.decision_clock import DecisionClock

def run(name):
    suite = unittest.TestSuite([t.TestDecisionClock(name)])
    r = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w")).run(suite)
    return "PASS" if r.wasSuccessful() else "FAIL"

mutant = sys.argv[1]
if mutant == "old_landing":
    UnifiedRadixCache.is_load_back_landed = lambda self, i: UnifiedRadixCache.is_load_back_event_done(self, i)
    print(mutant, run("test_held_batch_runs_once_every_rank_copy_landed"))
elif mutant == "live_under_tp":
    DecisionClock.perf = lambda self: t.decision_clock.time.perf_counter()
    print(mutant, run("test_ranks_agree_on_each_reading_and_hold_it_through_the_pass"))
elif mutant == "min_rate":
    import torch
    orig = DecisionClock.tick
    def tick(self):
        if self._group is None: return
        rate = None if self._read_rate_fn is None else self._read_rate_fn()
        reading = torch.tensor([time.perf_counter(), time.monotonic(), -1.0 if rate is None else rate], dtype=torch.float64)
        reading = torch.tensor([t.decision_clock.time.perf_counter(), t.decision_clock.time.monotonic(), -1.0 if rate is None else rate], dtype=torch.float64)
        torch.distributed.all_reduce(reading, op=torch.distributed.ReduceOp.MIN, group=self._group)
        self._perf, self._mono, r = reading.tolist()
        self._read_ms_per_page = None if r < 0 else r
    DecisionClock.tick = tick
    print(mutant, run("test_ranks_agree_on_each_reading_and_hold_it_through_the_pass"))
elif mutant == "frozen_at_one_rank":
    DecisionClock.perf = lambda self: self._perf
    print(mutant, run("test_one_rank_reads_live_time_and_its_own_rate"))
