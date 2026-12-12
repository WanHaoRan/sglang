"""Where a scheduler's main thread spent its time, from a py-spy raw profile (README.md, "The cost of the ticks").

  host: python3 pyspy_breakdown.py runs/r2_tp0_pyspy_raw.txt

The profile was taken in r2 with py-spy 0.4 inside the container: `py-spy record -p <TP0 scheduler pid> -d 30 -r 200
-f raw --nonblocking` (about 3,600 main-thread samples over 30 s; py-spy fell a few seconds behind). Each sample goes to
the first category whose frame it holds, in the order below.
"""

import collections
import re
import sys

CATEGORIES = (
    ("decision clock tick", r";tick \(decision_clock\.py"),
    ("copy_done wait (the GPU)", r";synchronize \(torch/cuda/streams\.py"),
    ("request broadcast", r"broadcast_pyobj"),
    ("load-back landed (MIN)", r"is_load_back_landed"),
    ("stock hicache all-reduce", r";_all_reduce \(unified_radix_cache\.py|all_reduce \(torch/distributed"),
    ("next-turn prefetcher", r"next_turn_prefetch\.py"),
    ("run_batch (launch)", r";run_batch \("),
    ("process result (rest)", r"process_batch_result"),
    ("scheduling (rest)", r"get_next_batch_to_run"),
    ("ingest (rest)", r"recv_requests|ingest_requests|process_input_requests"),
)


def main() -> None:
    counts, total = collections.Counter(), 0
    with open(sys.argv[1], errors="replace") as f:
        for line in f:
            match = re.match(r"(.*) (\d+)$", line.rstrip("\n"))
            # The main thread's stacks start at the spawned process's module; threads' at _bootstrap.
            if not match or not line.startswith("<module>"):
                continue
            stack, n = match.group(1), int(match.group(2))
            total += n
            name = next((name for name, pattern in CATEGORIES if re.search(pattern, stack)), "other")
            counts[name] += n
    print(f"main-thread samples: {total}")
    for name, n in counts.most_common():
        print(f"  {name:28s} {n:5d}  {100 * n / total:5.1f}%")


if __name__ == "__main__":
    main()
