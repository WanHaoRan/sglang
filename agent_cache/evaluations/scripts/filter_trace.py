"""Derive a column trace from a converted one: keep the sessions whose capped span is within a bound, optionally give
every session one system name (the key of the replay's online wait tables) or the system [agent, group] (one table per
agent and source run, as scripts/chat_calls.py writes it), and recompute lambda_b by the rate rule of EVAL_PLAN.md
section 3.1 (lambda_b x capped mean span = 1.5 x 128 sessions offered). The source is never changed.

    python3 -B filter_trace.py <source .programs.jsonl.gz> <out .programs.jsonl.gz> [--max-span-s 5400]
        [--system NAME | --system-by-group]

The capped span is trace_profile.py's span_capped: the root stream's waits, each capped at GAP_CAP (1,200 s), plus its
recorded durations. Writes <out> and <out>.stats.json (source and its sha256, the bound, sessions kept and dropped,
the capped mean span before and after, lambda_b). The header line is copied with a "derived" entry added.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_profile import tree_row  # noqa: E402

OFFERED = 1.5 * 128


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
    ap.add_argument("--max-span-s", type=float, default=0.0, help="keep sessions whose capped span is at most this")
    names = ap.add_mutually_exclusive_group()
    names.add_argument("--system", default=None, help="one system name for every session")
    names.add_argument("--system-by-group", action="store_true",
                       help="give each session the system [agent, group]; every tree must carry both")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"STOP: {a.out} exists; derived traces are inputs that runs pin, so they are never overwritten")
    kept_spans, all_spans, dropped, systems = [], [], 0, collections.Counter()
    tmp = a.out + ".part"
    with gzip.open(a.source, "rt") as src, gzip.open(tmp, "wt") as dst:
        header = json.loads(src.readline())
        if header.get("kind") != "header":
            sys.exit(f"STOP: {a.source} does not start with a header line")
        B, content = header.get("block_tokens"), header.get("content")
        header["derived"] = {"script": "evaluations/scripts/filter_trace.py", "source": os.path.basename(a.source),
                             "max_span_s": a.max_span_s or None, "system": a.system}
        if a.system_by_group:
            header["derived"]["system_by_group"] = "[agent, group]"
        dst.write(json.dumps(header) + "\n")
        for line in src:
            tree = json.loads(line)
            span = tree_row(tree, B, content)["span_capped"]
            all_spans.append(span)
            if a.max_span_s and span > a.max_span_s:
                dropped += 1
                continue
            if a.system:
                tree["system"] = [a.system]
            elif a.system_by_group:
                if not (tree.get("agent") and tree.get("group")):
                    sys.exit(f"STOP: tree {tree.get('tree')} has no agent or no group; nothing to key its system by")
                tree["system"] = [tree["agent"], tree["group"]]
                systems["|".join(tree["system"])] += 1
            dst.write(json.dumps(tree) + "\n")
            kept_spans.append(span)
    os.replace(tmp, a.out)
    mean = st.mean(kept_spans) if kept_spans else 0.0
    stats = {"source": os.path.abspath(a.source), "source_sha256": sha256(a.source), "out_sha256": sha256(a.out),
             "max_span_s": a.max_span_s or None, "system": a.system, "sessions_in": len(all_spans),
             "sessions_kept": len(kept_spans), "sessions_dropped": dropped,
             "capped_mean_span_s_in": round(st.mean(all_spans), 1) if all_spans else None,
             "capped_mean_span_s_kept": round(mean, 1),
             "rate_lambda": round(OFFERED / mean, 3) if mean else None}
    if a.system_by_group:
        stats["system_by_group"] = "[agent, group]"
        stats["systems"] = dict(sorted(systems.items()))
    with open(a.out + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    return 0 if kept_spans else 1


if __name__ == "__main__":
    sys.exit(main())
