"""Where each rank took each host_census line: the number of decision records it had logged before it (README.md,
"Longer runs at TP 4"). The census runs on a per-rank timer (host_census.HostCensusLog, time.monotonic), so a rank can
take its i-th census at another scheduler pass than rank 0. If the ranks' trees agree, a census whose fields differ
was taken at a different position, and one taken at the same position has the same fields, but for its refusal
counters (backup_refused, refused, cut), which count over the window of the rank's own timer.

  host: python3 census_position.py <run dir>/server.log <tp>

The decision records counted are kinds that are identical on every rank in compare_ranks.py and logged by the
scheduler thread; the I/O threads' kinds, the per-window touch log and the census itself are left out. Lines from the
stop's SIGTERM on are left out, as in compare_ranks.py. The last line checks the counted records merged in log order,
measured fields masked: every rank's scheduler logged the same records in the same order.
"""

import re
import sys
from datetime import datetime

TAG = re.compile(r" TP(\d+)\] HICACHE_EVT (\S+) (.*)$")
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)")
FIELD = re.compile(r"(\w+)=(\S+)")
MEASURED = re.compile(r"\b([a-z0-9_]*(?:ms|ms_page|_us)|wq)=[-0-9.]+")
NOT_COUNTED = {
    "host_census",
    # Logged by per-rank I/O threads: writes, reads, the read rate, NIXL touch windows.
    "h2s_io",
    "h2s_group",
    "s2h_io",
    "srs_rate",
    "l3_touch",
    # The storage prefetch thread logs its lookup once the hit count is TP-synced
    # (cache_controller.prefetch_thread_func), so its place among the scheduler's records is its own.
    "s2h_query",
    # Copy completions, which carry the copy's measured time.
    "d2h_done",
    "h2d_done",
}


def read_records(path: str, tp: int) -> tuple:
    """Per rank: the counted records in log order, and [(how many came before it, masked fields, log time)] per census."""
    records = [[] for _ in range(tp)]
    censuses = [[] for _ in range(tp)]
    with open(path, errors="replace", newline="\n") as f:
        for line in f:
            if "SIGTERM received" in line:
                break
            match = TAG.search(line.rstrip("\n"))
            if not match:
                continue
            rank, kind, rest = int(match.group(1)), match.group(2), MEASURED.sub(r"\1=*", match.group(3))
            if kind == "host_census":
                logged = datetime.strptime(STAMP.search(line).group(1), "%Y-%m-%d %H:%M:%S.%f")
                censuses[rank].append((len(records[rank]), rest, logged))
            elif kind not in NOT_COUNTED:
                records[rank].append(f"{kind} {rest}")
    return records, censuses


def fields_that_differ(a: str, b: str) -> dict:
    x, y = dict(FIELD.findall(a)), dict(FIELD.findall(b))
    return {k: (x.get(k), y.get(k)) for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)}


def main() -> None:
    path, tp = sys.argv[1], int(sys.argv[2])
    records, censuses = read_records(path, tp)
    n = min(len(c) for c in censuses)
    table = {(same_pos, same_fields): 0 for same_pos in (True, False) for same_fields in (True, False)}
    apart, between = [], []
    for i in range(n):
        for r in range(1, tp):
            (pos0, fields0, logged0), (pos, fields, logged) = censuses[0][i], censuses[r][i]
            key = (pos == pos0, fields == fields0)
            table[key] += 1
            if key[1]:
                continue
            ms = abs((logged - logged0).total_seconds()) * 1000
            if not key[0]:
                apart.append(ms)
                between.append(abs(pos - pos0))
            print(f"census {i} rank {r}: position {pos} (rank 0: {pos0}), logged {ms:.0f} ms apart, "
                  f"fields (rank 0, rank {r}): {fields_that_differ(fields0, fields)}")
    print(f"census lines compared: {n} on each of {tp} ranks ({n * (tp - 1)} pairs with rank 0)")
    for (same_pos, same_fields), count in table.items():
        print(f"  {'same' if same_pos else 'other'} position, {'same' if same_fields else 'differing'} fields: {count}")
    if apart:
        print(f"  differing at another position: logged {min(apart):.0f} to {max(apart):.0f} ms apart, "
              f"{min(between)} to {max(between)} decision records apart")
    counts = [len(r) for r in records]
    same = all(records[r] == records[0] for r in range(1, tp))
    print(f"decision records in log order, measured fields masked: {counts} a rank; the same on every rank: {same}")


if __name__ == "__main__":
    main()
