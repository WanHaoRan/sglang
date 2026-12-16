"""Per-request arrays of a trace in the replay's session order (CPU only; reads the trace, writes arrays_<name>.npz here).

The selection is replay_programs.load_trees with the knee pilots' and the sweeps' client settings (recipe none:
--sample shuffle, no --split-idle, no compaction cut, --max-context 131072, --seed 0): trees in file order, a tree
dropped when its peak (keep + len(new)) x 16 + tail + out exceeds 131,072, then random.Random("0:order").shuffle; a
run replays the first K. Every kept tree is stored, so the first K of any run are the first K sessions here.

Per request (sessions in replay order, requests in stream order; all three traces are one stream a session, checked):
  sess, k             session index in replay order, request index in its session
  P                   prompt tokens sent: (keep + len(new)) x 16 + tail (BlockPrompts.prompt)
  n_blk               the trace's new tokens: len(new) x 16 + tail
  lcp                 leading blocks of the prompt already sent before it (infinite cache, the replay's ideal_cached):
                      the session's earlier requests and every earlier session of the same scope, sessions taken in
                      replay order (so the first K sessions see only each other)
  o                   output tokens (forced)
  wait                recorded wait before the request (raw; the replay caps it at 1,200 s and a first request has 0)
  base_prev           1 when the request's base is the previous request of its stream
Uncached tokens with an infinite cache: n_inf = P - 16 lcp (block-exact) and n_page = P - 64 floor(16 lcp / 64), the
radix cache matching whole 64-token pages (page size 64 on both models).

    python3 -B trace_arrays.py            # all three traces
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
from program_trace import iter_trees, read_header  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = "/home/wanhr/sglang/agent_cache/data/eval"
TRACES = {
    "swebench": f"{EVAL}/freeinference_swebench.programs.jsonl.gz",
    "gaia": f"{EVAL}/openhands_gaia.programs.jsonl.gz",
    "tb": f"{EVAL}/terminal_bench.programs.jsonl.gz",
}
MAX_CONTEXT = 131072


def peak(tree, B):
    return max((r["keep"] + len(r["new"])) * B + int(r.get("tail") or 0) + r["out"]
               for st in tree["streams"] for r in st["requests"])


def build(name, path, seed=0):
    hdr = read_header(path)
    B = hdr["block_tokens"]
    trees, dropped = [], 0
    for tree in iter_trees(path):
        if peak(tree, B) > MAX_CONTEXT:
            dropped += 1
            continue
        trees.append(tree)
    random.Random(f"{seed}:order").shuffle(trees)
    cols = {c: [] for c in ("sess", "k", "P", "n_blk", "lcp", "o", "wait", "base_prev", "keep")}
    seen = {}            # scope -> set of block ids already sent
    multi = 0
    ids = []
    for si, tree in enumerate(trees):
        ids.append(tree["tree"])
        if len(tree["streams"]) != 1:
            multi += 1
        scope = str(tree.get("scope") or tree["tree"])
        S = seen.setdefault(scope, set())
        blocks_of = {}
        for s, st in enumerate(tree["streams"]):
            for k, r in enumerate(st["requests"]):
                base = r.get("base")
                if base is None:
                    blocks = list(r["new"])
                else:
                    blocks = blocks_of[tuple(base)][: r["keep"]] + list(r["new"])
                blocks_of[(s, k)] = blocks
                # leading blocks already sent: chained ids, so a seen id means its whole prefix was sent
                lo, hi = 0, len(blocks)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if blocks[mid - 1] in S:
                        lo = mid
                    else:
                        hi = mid - 1
                P = len(blocks) * B + int(r.get("tail") or 0)
                cols["sess"].append(si)
                cols["k"].append(k)
                cols["P"].append(P)
                cols["n_blk"].append(len(r["new"]) * B + int(r.get("tail") or 0))
                cols["lcp"].append(lo)
                cols["o"].append(max(1, int(r["out"])))
                cols["wait"].append(float(r.get("wait") or 0.0))
                cols["base_prev"].append(1 if base is not None and list(base) == [s, k - 1] else 0)
                cols["keep"].append(int(r.get("keep") or 0))
                S.update(blocks)
        del blocks_of
    arr = {c: np.array(v, dtype=np.float64 if c == "wait" else np.int64) for c, v in cols.items()}
    out = os.path.join(HERE, f"arrays_{name}.npz")
    np.savez_compressed(out, ids=np.array(ids), dropped=dropped, multi_stream=multi, block_tokens=B, **arr)
    print(f"{name}: kept {len(trees)} sessions, dropped {dropped} over {MAX_CONTEXT}, multi-stream {multi}, "
          f"requests {len(arr['P'])}, unique blocks {sum(len(v) for v in seen.values())} -> {out}", flush=True)


if __name__ == "__main__":
    for name in (sys.argv[1:] or TRACES):
        build(name, TRACES[name])
