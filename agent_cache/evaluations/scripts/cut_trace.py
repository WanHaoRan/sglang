"""Cut one benchmark out of a converted program trace: the header line and the trees of the named harnesses, byte for
byte, in the source order. The result is a trace file the replay reads like any other (EVAL_PLAN.md section 5.3).

    python3 -B cut_trace.py <source .programs.jsonl.gz> <out .programs.jsonl.gz> --bench swe-bench
    python3 -B cut_trace.py <source> <out> --harness eval:swe-bench [--harness ...]

--bench names a group of trace_profile.py (swe-bench, interactive, assistant). Writes <out> and <out>.stats.json
(source and its sha256, the harnesses kept, the trees kept and their peak contexts against 40,960, 65,536 and 131,072
tokens). No GPU; the 662 MB FreeInference trace takes a few minutes.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_profile import BENCH, INTERACTIVE, LIMITS, tree_row  # noqa: E402


def harnesses_of(bench: str) -> set:
    if bench == "interactive":
        return set(INTERACTIVE)
    named = {h for h, b in BENCH.items() if b == bench}
    if not named:
        sys.exit(f"STOP: unknown --bench {bench} (swe-bench, interactive, assistant)")
    return named


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--bench", help="a benchmark group of trace_profile.py")
    ap.add_argument("--harness", action="append", default=[], help="a harness name, repeatable")
    a = ap.parse_args()
    keep = set(a.harness) | (harnesses_of(a.bench) if a.bench else set())
    if not keep:
        sys.exit("STOP: name --bench or --harness")
    if os.path.exists(a.out):
        sys.exit(f"STOP: {a.out} exists; cut files are inputs that runs pin, so they are never overwritten")
    trees = 0
    fits = {lim: 0 for lim in LIMITS}
    seen = {}
    tmp = a.out + ".part"
    with gzip.open(a.source, "rt") as src, gzip.open(tmp, "wt") as dst:
        header = src.readline()
        if json.loads(header).get("kind") != "header":
            sys.exit(f"STOP: {a.source} does not start with a header line")
        dst.write(header)
        hdr = json.loads(header)
        B, content = hdr.get("block_tokens"), hdr.get("content")
        for line in src:
            tree = json.loads(line)
            row = tree_row(tree, B, content)
            seen[row["harness"]] = seen.get(row["harness"], 0) + 1
            if row["harness"] not in keep:
                continue
            dst.write(line)
            trees += 1
            for lim in LIMITS:
                fits[lim] += row["peak"] <= lim
    os.replace(tmp, a.out)
    missing = sorted(keep - set(seen))
    stats = {"source": os.path.abspath(a.source), "source_sha256": sha256(a.source), "out_sha256": sha256(a.out),
             "harnesses": sorted(keep), "harnesses_missing": missing, "trees": trees,
             "trees_within": {str(lim): n for lim, n in fits.items()}}
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    if missing:
        print(f"WARNING: no tree of {missing} in the source", file=sys.stderr)
    return 0 if trees else 1


if __name__ == "__main__":
    sys.exit(main())
