"""Compare two builds of a program trace request by request, and test whether only the waits moved.

  python3 compare_trace_waits.py OLD.programs.jsonl.gz NEW.programs.jsonl.gz

For each request field it counts the requests whose value differs between the builds (the trees must match by id
and order, and each stream by request count). For the waits it also tests the one-step move a converter fix makes:
the new wait before request k equal to the old wait before request k-1, for k >= 2. It prints one line per field
and a final line; the exit status is 0 when every field but "wait" and "t" (each request's start time, which follows
the waits) is unchanged and every new wait from request 2 on equals the old wait one request earlier. Stdlib only.
"""
from __future__ import annotations

import collections
import gzip
import json
import sys

# Waits are written with millisecond precision or finer; differences below this are rounding.
TOLERANCE_S = 1e-3
MOVED_FIELDS = ("wait", "t")


def trees(path: str) -> dict:
    out = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            tree = json.loads(line)
            if tree.get("kind") == "tree":
                out[tree["tree"]] = tree
    return out


def main(argv: list) -> int:
    if len(argv) != 2:
        print(__doc__.strip().split("\n\n")[0])
        return 2
    old, new = trees(argv[0]), trees(argv[1])
    if list(old) != list(new):
        print(f"STOP: the builds hold different trees or orders ({len(old)} and {len(new)} trees)")
        return 1
    differ, requests, moved, not_moved, first = collections.Counter(), 0, 0, 0, []
    for tid, a in old.items():
        b = new[tid]
        if len(a["streams"]) != len(b["streams"]):
            print(f"STOP: {tid}: {len(a['streams'])} streams, then {len(b['streams'])}")
            return 1
        for sa, sb in zip(a["streams"], b["streams"]):
            ra, rb = sa["requests"], sb["requests"]
            if len(ra) != len(rb):
                print(f"STOP: {tid}: a stream of {len(ra)} requests, then {len(rb)}")
                return 1
            for k, (x, y) in enumerate(zip(ra, rb)):
                requests += 1
                for field in set(x) | set(y):
                    if x.get(field) != y.get(field):
                        differ[field] += 1
                if k == 1:
                    first.append(float(y.get("wait") or 0.0))
                if k >= 2:
                    same = abs(float(y.get("wait") or 0.0) - float(ra[k - 1].get("wait") or 0.0)) <= TOLERANCE_S
                    moved += same
                    not_moved += not same
    print(f"{len(old)} trees, {requests} requests in both builds")
    for field in sorted(differ):
        print(f"  {field}: differs on {differ[field]} requests")
    unexpected = sorted(f for f in differ if f not in MOVED_FIELDS)
    print(f"  wait before request k >= 2 equals the old wait before request k-1: {moved} of {moved + not_moved}")
    if first:
        xs = sorted(first)
        print(f"  new wait before request 1 (the first reply's run time): p10 {xs[len(xs) // 10]:.2f} s, "
              f"p50 {xs[len(xs) // 2]:.2f} s, max {xs[-1]:.2f} s")
    ok = not unexpected and not_moved == 0
    print("only the waits moved, one request later" if ok else f"CHECK: other fields differ {unexpected}, "
          f"{not_moved} waits did not move as expected")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
