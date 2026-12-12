"""Negative control of results/tp4_decision_clock_1206 (README.md, run B): every TP rank decides on its
own clock again, as before the TP change, and the change's two input records (ntp_tick, srs_dispatch) are
dropped, so that only the stock decision records (match_prefix, insert, evict, prefetch_from_storage,
check_prefetch_progress, init_load_back, ...) can catch a divergence.

Loaded by putting this folder first on the server's PYTHONPATH (ENGINE_PYTHONPATH=<this folder>:<engine>);
Python imports sitecustomize at startup in every process, the TP schedulers included. It changes nothing
else: the guards stay lifted, as the handoff warns against (RTX_70B_HANDOFF.md section 4).
"""

import sys

import sglang.srt.mem_cache.decision_clock as decision_clock
import sglang.srt.utils.rank_consensus_checker as rank_consensus_checker

_clock_init = decision_clock.DecisionClock.__init__
_assert_same = rank_consensus_checker.assert_same


def _rank_local_clock(self, *, group=None, read_rate_fn=None):
    _clock_init(self, group=None, read_rate_fn=read_rate_fn)


def _decision_records_only(msg_fmt, *args):
    if msg_fmt.startswith(("ntp_tick ", "srs_dispatch ")):
        return
    _assert_same(msg_fmt, *args)


decision_clock.DecisionClock.__init__ = _rank_local_clock
rank_consensus_checker.assert_same = _decision_records_only
print("negative control: rank-local decision clock", file=sys.stderr)
