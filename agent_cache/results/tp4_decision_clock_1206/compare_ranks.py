"""Every HICACHE_EVT kind of a TP run, each rank's lines against rank 0's, in order.

  host: python3 compare_ranks.py <run dir>/server.log <tp>

For each kind: the line count of every rank, then "identical", or for each rank whose lines differ from rank 0's
at the same position, how many and of which sort:
  - "timing only": equal once measured durations (fields named ms or ending in _ms, ms_page or _us) and the
    census's view of the write thread's queue (wq) are masked;
  - "<which> thread": a kind a per-rank I/O thread logs about its own work, which no decision reads as it is (see
    IO_THREAD_KINDS);
  - "totals equal": a kind logged in per-rank time windows, whose summed fields agree (TOTALED_KINDS);
  - "census timer": the host census, sampled when a per-rank timer fires (LOCAL_TIMER_KINDS);
  - "beyond timing": anything else, with the first differing pair. These are the divergences.
Positions past the shorter rank's end count as differing.

Only the lines before the stop's SIGTERM are compared: on SIGTERM the stock shutdown drains each rank's storage
queues on its own (storage_attachment.py, drain_storage_control_queues_local: "without cross-rank synchronization"),
while a write thread may already have failed on the released host pool. The first output line says where the cut
fell and how many event lines it left out.
"""

import re
import sys
from collections import defaultdict

TAG = re.compile(r" TP(\d+)\] HICACHE_EVT (\S+) (.*)$")
MEASURED = re.compile(r"\b([a-z0-9_]*(?:ms|ms_page|_us)|wq)=[-0-9.]+")
NUMBERS = re.compile(r"\b([a-z_]+)=(\d+)\b")
IO_THREAD_KINDS = {
    # It merges the writes queued when it wakes (hybrid_cache_controller._take_backup_group); the scheduler sees
    # only the acks (h2s_done), drained in a count the ranks agree on.
    "h2s_io": "write thread",
    "h2s_group": "write thread",
    # Its own progress on a read; prefetch_sync_thread_func gives the scheduler the MIN over the ranks.
    "s2h_io": "read thread",
    # Its own ms-a-page EWMA; the decision clock agrees on the slowest rank's at each tick.
    "srs_rate": "read thread",
}
# The NIXL touch thread logs what it stamped once a time window has passed.
TOTALED_KINDS = ("l3_touch",)
# Taken when a per-rank timer fires (host_census.HostCensusLog on time.monotonic), so a rank can sample another
# scheduler pass than rank 0, and its refusal counters cover that rank's own window; census_position.py checks
# each differing census against the decision records logged before it.
LOCAL_TIMER_KINDS = {"host_census": "census timer, see census_position.py"}


def by_kind_and_rank(path: str) -> tuple:
    """(events by kind and rank before the stop, the stop's line number or None, event lines after it)."""
    events = defaultdict(lambda: defaultdict(list))
    stop_line, after_stop = None, 0
    # newline="\n": lines end at \n only, as grep counts them (progress bars write \r).
    with open(path, errors="replace", newline="\n") as f:
        for number, line in enumerate(f, start=1):
            if stop_line is None and "SIGTERM received" in line:
                stop_line = number
            match = TAG.search(line.rstrip("\n"))
            if not match:
                continue
            if stop_line is not None:
                after_stop += 1
                continue
            rank, kind, rest = match.groups()
            events[kind][int(rank)].append(rest)
    return events, stop_line, after_stop


def differing(a: list, b: list) -> list:
    """(position, rank 0's line, the other rank's line) wherever they differ."""
    n = max(len(a), len(b))
    pad = lambda lines: lines + [None] * (n - len(lines))
    return [(i, x, y) for i, (x, y) in enumerate(zip(pad(a), pad(b))) if x != y]


def masked(lines: list) -> list:
    return [MEASURED.sub(r"\1=*", line) for line in lines]


def totals(lines: list) -> dict:
    summed = defaultdict(int)
    for line in lines:
        for name, value in NUMBERS.findall(line):
            summed[name] += int(value)
    return dict(summed)


def compare(kind: str, base: list, other: list) -> tuple:
    """(note, first differing pair or None, whether it is a divergence)."""
    diff = differing(base, other)
    if not diff:
        return None, None, False
    if kind in IO_THREAD_KINDS:
        return f"{len(diff)} differ, {IO_THREAD_KINDS[kind]}", None, False
    if kind in TOTALED_KINDS:
        a, b = totals(base), totals(other)
        if a == b:
            return f"{len(diff)} lines split differently, totals equal {a}", None, False
        return f"totals differ: {a} against {b}", None, True
    real = differing(masked(base), masked(other))
    if not real:
        return f"{len(diff)} differ, timing only", None, False
    if kind in LOCAL_TIMER_KINDS:
        return f"{len(diff)} differ, {len(real)} beyond timing: {LOCAL_TIMER_KINDS[kind]}", None, False
    return f"{len(real)} differ beyond timing", real[0], True


def main() -> None:
    path, tp = sys.argv[1], int(sys.argv[2])
    events, stop_line, after_stop = by_kind_and_rank(path)
    if stop_line is None:
        print("compared: every line (no SIGTERM in the log)")
    else:
        print(f"compared: the lines before the stop's SIGTERM (log line {stop_line}); {after_stop} event lines after it left out")
    divergent = 0
    for kind in sorted(events):
        ranks = events[kind]
        notes, firsts = [], []
        for r in range(1, tp):
            note, first, diverges = compare(kind, ranks[0], ranks[r])
            if note is None:
                continue
            notes.append(f"rank {r}: {note}")
            divergent += diverges
            if first is not None:
                i, x, y = first
                firsts.append(f"    first at {i}: rank 0: {x}\n    {' ' * len(str(i))}           rank {r}: {y}")
        counts = [len(ranks[r]) for r in range(tp)]
        print(f"{kind:18s} lines={counts} {'; '.join(notes) or 'identical'}")
        for first in firsts:
            print(first)
    print(f"kinds where a rank differs from rank 0 beyond timing: {divergent}")


if __name__ == "__main__":
    main()
