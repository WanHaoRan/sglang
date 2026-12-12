"""Timing probe of results/tp4_decision_clock_1206 (README.md): every 60 s each TP rank prints how long its agreed
DecisionClock ticks took (the gloo all-reduce the TP change adds) and their share of the rank's wall time since the
first tick. It times the ticks and changes nothing else.

Loaded by putting this folder first on the server's PYTHONPATH (ENGINE_PYTHONPATH=<this folder>:<engine>).
"""

import os
import sys
import time

import sglang.srt.mem_cache.decision_clock as decision_clock

_tick = decision_clock.DecisionClock.tick
_samples: list = []
_state = {"first": None, "next_report": 0.0}


def _report(now: float) -> None:
    recent = sorted(_samples[-20000:])

    def us(q: float) -> float:
        return recent[int(q * (len(recent) - 1))] * 1e6

    wall = max(now - _state["first"], 1e-9)
    print(
        f"tick_probe pid={os.getpid()} ticks={len(_samples)} p50={us(0.5):.0f}us p90={us(0.9):.0f}us "
        f"p99={us(0.99):.0f}us in_ticks_s={sum(_samples):.1f} wall_s={wall:.0f} "
        f"share={sum(_samples) / wall:.4f} rate_per_s={len(_samples) / wall:.1f}",
        file=sys.stderr,
        flush=True,
    )


def _timed_tick(self):
    if not self.agreed:
        return _tick(self)
    start = time.perf_counter()
    _tick(self)
    end = time.perf_counter()
    _samples.append(end - start)
    if _state["first"] is None:
        _state["first"] = start
        _state["next_report"] = start + 60.0
    if end >= _state["next_report"]:
        _state["next_report"] = end + 60.0
        _report(end)


decision_clock.DecisionClock.tick = _timed_tick
