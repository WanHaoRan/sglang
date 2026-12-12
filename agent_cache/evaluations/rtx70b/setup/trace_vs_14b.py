"""The rebuilt SWE-bench trace against the one the 14B sweep replayed (LOG.md, 2026-12-06, section 3.5).

The pinned trace (sha256 4d318b19...) was not reachable from this box, so the trace was rebuilt from the dataset
with the same converter and cut; its gzip hash differs. This compares it with every request the 14B headline runs
sent (evaluations/headline/14B_FreeInference/*/*/programs_*/client.jsonl): the trace header, and per request (tree,
stream, position) the output target, the key, the recorded wait and the prompt length the client built.

  host: cd /home/wanhr/sglang/agent_cache && python3 -B evaluations/rtx70b/setup/trace_vs_14b.py
"""

import collections
import glob
import gzip
import json
import os
import sys

AC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(AC, "scripts"))
from program_trace import BlockPrompts  # noqa: E402

TRACE = os.path.join(AC, "data/eval/freeinference_swebench.programs.jsonl.gz")
LOGS = sorted(glob.glob(os.path.join(AC, "evaluations/headline/14B_FreeInference/*/*/programs_*/client.jsonl")))


def main() -> None:
    with gzip.open(TRACE, "rt") as f:
        header = json.loads(f.readline())
        prompts = {}
        for line in f:
            tree = json.loads(line)
            prompts[tree["tree"]] = BlockPrompts(tree, block_tokens=header["block_tokens"], synth=None, bust=None,
                                                 play_tag="")
    stats, first = collections.Counter(), []
    for path in LOGS:
        with open(path) as f:
            run = json.loads(f.readline())
            old = dict(run["trace_header"], converter=dict(run["trace_header"]["converter"], created=None))
            new = dict(header, converter=dict(header["converter"], created=None))
            stats["headers equal but for the date"] += old == new
            for line in f:
                r = json.loads(line)
                if r.get("kind") != "req":
                    continue
                p = prompts.get(r["tree"])
                if p is None:
                    stats["tree missing"] += 1
                    continue
                q = p.tree["streams"][r["stream"]]["requests"][r["k"]]
                n = len(p.blocks(r["stream"], r["k"])) * p.B + int(q.get("tail") or 0)
                diffs = [name for name, same in (
                    ("out", q["out"] == r["out_target"]),
                    ("key", q["key"] == r["key"]),
                    ("wait", abs((q["wait"] or 0.0) - (r["wait_rec"] or 0.0)) < 1e-3),
                    ("prompt", n == r["prompt_sent"]),
                ) if not same]
                stats["requests checked"] += 1
                stats["requests differing"] += bool(diffs)
                if diffs and len(first) < 5:
                    first.append((os.path.relpath(path, AC), r["rid"], diffs))
    print(f"trace: {os.path.relpath(TRACE, AC)}, {len(prompts)} trees, created {header['converter']['created']}")
    print(f"client logs: {len(LOGS)}")
    for key in ("headers equal but for the date", "requests checked", "tree missing", "requests differing"):
        print(f"{key}: {stats[key]}")
    for item in first:
        print("  first differing:", item)


if __name__ == "__main__":
    main()
