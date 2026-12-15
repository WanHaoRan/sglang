"""Section 3.2's table rows recomputed on the box's three traces with the repository's own trace_profile.py
(tree_row and summarize, imported read-only), at the 128K limit (and 64K for SWE-bench's older row).
Writes profile_rows.json here."""
import json
import os
import sys

from common import AC, TRACES

sys.path.insert(0, os.path.join(AC, "evaluations", "scripts"))
import trace_profile  # noqa: E402
from program_trace import iter_trees, read_header  # noqa: E402


def main():
    out = {}
    for name, path in TRACES.items():
        hdr = read_header(path)
        rows = [trace_profile.tree_row(t, hdr["block_tokens"], hdr["content"]) for t in iter_trees(path)]
        out[name] = {"all_sessions": len(rows)}
        for lim in (65536, 131072):
            fit = [r for r in rows if r["peak"] <= lim]
            out[name][str(lim)] = trace_profile.summarize(fit)
        print(name, json.dumps(out[name]["131072"]))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_rows.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
