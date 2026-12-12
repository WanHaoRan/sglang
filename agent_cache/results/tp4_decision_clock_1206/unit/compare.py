"""Per-file comparison of two run_unit_tests.sh sweeps (default: head/ against final/): passed, failed and errored
counts, and the tests failing in each. A file is flagged when the second sweep fails a test the first passes.

  host: python3 compare.py [first=head] [second=final]
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sweep(tag: str) -> dict:
    rows = {}
    with open(os.path.join(HERE, tag, "summary.txt")) as f:
        for line in f:
            match = re.match(r"^(\S+) (\S+\.py) :: (.*)$", line.strip())
            if not match:
                continue
            rc, path, tail = match.groups()
            counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|error|skipped)", tail)}
            log = os.path.join(HERE, tag, os.path.basename(path)[:-3] + ".log")
            failing = set()
            if os.path.exists(log):
                with open(log, errors="replace") as g:
                    failing = {m.group(1) for m in re.finditer(r"^(?:FAILED|ERROR) (\S+)", g.read(), re.M)}
            rows[path] = (rc, counts, failing)
    return rows


def main() -> None:
    first, second = (sys.argv[1:3] + ["head", "final"][len(sys.argv[1:3]):])[:2]
    a, b = sweep(first), sweep(second)
    flagged = 0
    for path in sorted(set(a) | set(b)):
        ra, rb = a.get(path), b.get(path)
        fmt = lambda r: "absent" if r is None else " ".join(f"{k}={v}" for k, v in sorted(r[1].items())) or f"rc={r[0]}"
        new_failures = (rb[2] - (ra[2] if ra else set())) if rb else set()
        mark = "NEW FAILURES" if new_failures else ""
        flagged += bool(new_failures)
        print(f"{path}\n    {first}: {fmt(ra)}\n    {second}: {fmt(rb)} {mark}")
        for test in sorted(new_failures):
            print(f"      new: {test}")
        if ra and rb and ra[2] - rb[2]:
            print(f"      fixed or gone: {len(ra[2] - rb[2])}")
    print(f"files where {second} fails a test {first} does not: {flagged}")


if __name__ == "__main__":
    main()
