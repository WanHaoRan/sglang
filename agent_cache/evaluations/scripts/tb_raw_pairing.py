"""How much of the tool key's predictive value the v1 Terminal-Bench trace kept, measured on the raw trials.

  python3 tb_raw_pairing.py TRIALS_PER_RUN RUN_DIR [RUN_DIR ...]
  e.g. python3 tb_raw_pairing.py 100000 data/raw/terminal_bench_2/submissions/terminal-bench/2.0/Terminus2__*

Terminus-2 stamps a step once its commands have run, so a step's timestamp minus its call's latency minus the previous
step's timestamp is the run time of the step's own commands. The v1 trace (data/eval/terminal_bench.programs.jsonl.gz,
converter at 9938bd5b18) played that run time before the step's call, so the replay paired it with the previous reply's
key; the commands that ran are the step's own. For every such wait this prints the mean |ln wait - the key's median ln
wait| under three groupings: the previous reply's key (the v1 replay's pairing), the step's own key (the true pairing)
and no key. In-sample medians; a key with fewer than 5 waits uses the overall median. Runs on the host; stdlib only.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from gap_hints import command_word  # noqa: E402
from program_trace import hint_key  # noqa: E402

# Waits below this count as this (seconds): ln of zero is undefined, as gap_hints.GAP_FLOOR_S.
WAIT_FLOOR_S = 0.01
# Fewest waits behind a key's own median, as gap_hints.MIN_POOLED.
MIN_PER_KEY = 5


def _ts(stamp: str) -> float:
    return dt.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def step_key(step: dict) -> str | None:
    """The key convert_terminal_bench.step_key builds: the first tool call and the first word of its keystrokes."""
    calls = step.get("tool_calls") or []
    if not calls:
        return None
    keystrokes = calls[0]["arguments"].get("keystrokes")
    return hint_key(calls[0]["function_name"], command_word(keystrokes) if isinstance(keystrokes, str) else None)


def rows_of(run_dir: str, limit: int) -> list:
    """(run, previous step's key, own key, ln run time) for every step after the first of each usable trial."""
    folders = sorted({os.path.dirname(os.path.dirname(p)) for p in
                      glob.glob(os.path.join(run_dir, "**", "agent", "trajectory.json"), recursive=True)},
                     key=os.path.basename)[:limit]
    rows = []
    for folder in folders:
        with open(os.path.join(folder, "agent", "trajectory.json")) as f:
            agent = json.load(f)["steps"][1:]
        with open(os.path.join(folder, "result.json")) as f:
            meta = (json.load(f).get("agent_result") or {}).get("metadata") or {}
        latencies = [x / 1000 for x in meta.get("api_request_times_msec") or []]
        if not agent or len(latencies) not in (len(agent), len(agent) + 1) or meta.get("summarization_count"):
            continue
        stamps = [_ts(s["timestamp"]) for s in agent]
        for i in range(1, len(agent)):
            run_s = max(WAIT_FLOOR_S, stamps[i] - latencies[i] - stamps[i - 1])
            rows.append((os.path.basename(run_dir.rstrip("/")), step_key(agent[i - 1]), step_key(agent[i]),
                         math.log(run_s)))
    return rows


def mean_miss(pairs: list) -> tuple:
    """(mean |x - its key's median|, mean |x - the overall median|)."""
    overall = statistics.median(x for _, x in pairs)
    by_key: dict = {}
    for key, x in pairs:
        by_key.setdefault(key, []).append(x)
    median = {key: statistics.median(xs) for key, xs in by_key.items() if len(xs) >= MIN_PER_KEY}
    return (statistics.fmean(abs(x - median.get(key, overall)) for key, x in pairs),
            statistics.fmean(abs(x - overall) for _, x in pairs))


def main(argv: list) -> int:
    if len(argv) < 2:
        print(__doc__.strip().split("\n\n")[0])
        return 2
    rows = [r for run_dir in argv[1:] for r in rows_of(run_dir, int(argv[0]))]
    for run in sorted({r[0] for r in rows}) + ["ALL"]:
        sub = [r for r in rows if run in (r[0], "ALL")]
        previous, none = mean_miss([(r[1], r[3]) for r in sub])
        own, _ = mean_miss([(r[2], r[3]) for r in sub])
        print(f"{run}: waits {len(sub)}; mean |ln wait - key median|: previous reply's key (v1 replay) {previous:.3f}, "
              f"own key (true) {own:.3f}, no key {none:.3f}; kept {(none - previous) / (none - own):.0%} of the key's value")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
