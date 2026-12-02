"""Per-harness profile of a converted program trace, for planning the evaluation (EVAL_PLAN.md).

For every tree (a session): its harness, requests, streams (subagents), peak context (prompt + output tokens), the
request-weighted mean prompt, the new (uncached) tokens and output tokens per request, the waits by kind, and its span.
Grouped by harness, over the trees whose peak context fits 64K and 128K tokens (the replay drops a session over
--max-context). No GPU; reads the trace once (the 662 MB FreeInference trace takes a few minutes).

  python3 -B trace_profile.py <trace.programs.jsonl.gz> [--out <file.json>]
"""
import argparse
import collections
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from program_trace import end_of, iter_trees, read_header  # noqa: E402

LIMITS = (40960, 65536, 131072)
# FreeInference harnesses grouped into the benchmarks the plan names (EVAL_PLAN.md); other traces keep their harness.
BENCH = {"eval:swe-bench": "swe-bench", "hermes": "assistant"}
INTERACTIVE = {"opencode", "claude-code", "codex", "kilo", "pi", "oh-my-pi", "cline", "copilot", "zcode", "openclaw",
               "zoo", "openhands"}


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def tree_row(tree, B, content):
    reqs = [r for s in tree["streams"] for r in s["requests"]]
    if content == "blocks":
        prompt = [(r["keep"] + len(r["new"])) * B + int(r.get("tail") or 0) for r in reqs]
        new = [len(r["new"]) * B + int(r.get("tail") or 0) for r in reqs]
    else:
        prompt = [int(r["prefix"]) + int(r["append"]) for r in reqs]
        new = [int(r["append"]) for r in reqs]
    out = [int(r["out"]) for r in reqs]
    waits = collections.defaultdict(list)
    for r in reqs:
        if r.get("wait") and r.get("gap"):
            waits[r["gap"]].append(float(r["wait"]))
    harness = tree.get("harness") or (tree.get("system") or ["?"])[0] or "?"
    return dict(harness=str(harness), requests=len(reqs), streams=len(tree["streams"]),
                peak=max((p + o for p, o in zip(prompt, out)), default=0), prompt_mean=st.mean(prompt) if prompt else 0,
                new_mean=st.mean(new) if new else 0, out_mean=st.mean(out) if out else 0,
                span=max((end_of(r) for r in reqs), default=0.0), waits={k: v for k, v in waits.items()},
                # the replay caps each wait at GAP_CAP (1,200 s in every campaign): the root stream's span under that cap
                span_capped=sum(min(float(r.get("wait") or 0.0), 1200.0) + float(r.get("dur") or 0.0)
                                for r in tree["streams"][0]["requests"]))


def summarize(rows):
    w = collections.defaultdict(list)
    for r in rows:
        for k, v in r["waits"].items():
            w[k] += v
    nw = sum(len(v) for v in w.values()) or 1
    reqs = sum(r["requests"] for r in rows) or 1
    return dict(
        sessions=len(rows),
        requests_per_session_median=q([r["requests"] for r in rows], 0.5),
        requests_per_session_mean=round(reqs / max(1, len(rows)), 1),
        streams_per_session_mean=round(st.mean(r["streams"] for r in rows), 2) if rows else None,
        sessions_with_subagents=round(sum(r["streams"] > 1 for r in rows) / max(1, len(rows)), 3),
        peak_context_p50=q([r["peak"] for r in rows], 0.5), peak_context_p90=q([r["peak"] for r in rows], 0.9),
        prompt_mean_request_weighted=round(sum(r["prompt_mean"] * r["requests"] for r in rows) / reqs),
        new_tokens_per_request=round(sum(r["new_mean"] * r["requests"] for r in rows) / reqs),
        output_tokens_per_request=round(sum(r["out_mean"] * r["requests"] for r in rows) / reqs),
        span_s_mean=round(st.mean(r["span"] for r in rows)) if rows else None,
        span_capped_s_mean=round(st.mean(r["span_capped"] for r in rows)) if rows else None,
        span_capped_s_p50=round(q([r["span_capped"] for r in rows], 0.5) or 0),
        span_s_p50=round(q([r["span"] for r in rows], 0.5) or 0), span_s_p90=round(q([r["span"] for r in rows], 0.9) or 0),
        wait_share={k: round(len(v) / nw, 3) for k, v in w.items()},
        wait_p50_s={k: round(q(v, 0.5), 2) for k, v in w.items()},
        wait_p90_s={k: round(q(v, 0.9), 2) for k, v in w.items()},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out")
    a = ap.parse_args()
    hdr = read_header(a.trace)
    B, content = hdr.get("block_tokens"), hdr.get("content")
    rows = [tree_row(t, B, content) for t in iter_trees(a.trace)]
    res = {"trace": os.path.basename(a.trace), "source": hdr.get("source"), "all_sessions": len(rows), "by_limit": {}}
    for lim in LIMITS:
        fit = [r for r in rows if r["peak"] <= lim]
        groups = collections.defaultdict(list)
        for r in fit:
            groups[r["harness"]].append(r)
        bench = collections.defaultdict(list)
        for r in fit:
            h = r["harness"]
            bench[BENCH.get(h, "interactive-coding" if h in INTERACTIVE else h)].append(r)
        res["by_limit"][str(lim)] = {"all": summarize(fit), "benchmark": {b: summarize(g) for b, g in bench.items()},
                                     "harness": {h: summarize(g) for h, g in sorted(groups.items(), key=lambda x: -len(x[1]))}}
    text = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
