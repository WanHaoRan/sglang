"""Check that a program trace's waits follow the reply whose tools ran during them.

  python3 check_wait_alignment.py TRACE.programs.jsonl.gz [TRACE ...]

In an agent session the wait before request k is the time the tools of reply k-1 ran, so reply k-1's tool key
predicts it better than request k's own key, whose tools run only after request k. For each trace this prints the
typical miss of a per-key median of ln(wait) (exp of the mean absolute deviation, in-sample) with no key, with the
previous reply's key and with the request's own key, over the tool waits that follow a request with a key. A trace is
"aligned" when the previous reply's key predicts better, else "SHIFTED"; the exit status is 1 when any trace is
SHIFTED. A trace whose waits sit one request early (each wait timing its own request's commands) reads SHIFTED.
Stdlib only.
"""
from __future__ import annotations

import collections
import gzip
import json
import math
import statistics
import sys

# ln of a zero wait is undefined: waits below this count as this (seconds), as gap_hints.GAP_FLOOR_S.
WAIT_FLOOR_S = 0.01


def typical_miss(pairs: list) -> float:
    """exp of the mean |ln wait - the median ln wait of its key|."""
    by_key = collections.defaultdict(list)
    for key, x in pairs:
        by_key[key].append(x)
    median = {key: statistics.median(xs) for key, xs in by_key.items()}
    return math.exp(statistics.fmean(abs(x - median[key]) for key, x in pairs))


def wait_pairs(path: str) -> tuple:
    """(previous reply's key, ln wait), (own key, ln wait) and (one key, ln wait) for every scored wait."""
    prev, own, none = [], [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            tree = json.loads(line)
            if tree.get("kind") != "tree":
                continue
            for stream in tree["streams"]:
                reqs = stream["requests"]
                for k in range(1, len(reqs)):
                    before, r = reqs[k - 1], reqs[k]
                    if before.get("key") and r.get("key") and r.get("gap") == "tool":
                        x = math.log(max(float(r.get("wait") or 0.0), WAIT_FLOOR_S))
                        prev.append((before["key"], x))
                        own.append((r["key"], x))
                        none.append(("*", x))
    return prev, own, none


def main(argv: list) -> int:
    if not argv:
        print(__doc__.strip().split("\n\n")[0])
        return 2
    shifted = False
    for path in argv:
        prev, own, none = wait_pairs(path)
        if not prev:
            print(f"{path}: no tool waits with keys to score")
            continue
        a, b, c = typical_miss(prev), typical_miss(own), typical_miss(none)
        verdict = "aligned" if a < b else "SHIFTED"
        shifted |= verdict == "SHIFTED"
        print(f"{path}: {len(prev)} waits; typical miss with no key x{c:.2f}, previous reply's key x{a:.2f}, "
              f"own key x{b:.2f}: {verdict}")
    return 1 if shifted else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
