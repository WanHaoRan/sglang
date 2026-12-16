"""Explore the three traces as the replay loads them (load_trees: 128K filter, seed-0 shuffle). CPU only."""
import argparse, sys, types, json, statistics as st
sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
import replay_programs as rp
from program_trace import materialize_blocks

AC = "/home/wanhr/sglang/agent_cache/data/eval/"
for name in ("freeinference_swebench", "openhands_gaia", "terminal_bench"):
    a = argparse.Namespace(trace=AC + name + ".programs.jsonl.gz", wait_field="wait", split_idle=None,
                           split_compaction=False, max_context=131072, sample="shuffle", seed=0, trees=0)
    header, trees, dropped = rp.load_trees(a)
    Bt = header["block_tokens"]
    nstreams = [len(t["streams"]) for t in trees]
    first_wait = [t["streams"][0]["requests"][0]["wait"] for t in trees]
    scopes = set(str(t.get("scope")) for t in trees)
    base_prev = base_other = base_none = 0
    keep_full = keep_short = 0
    reqs = 0
    for t in trees[:300]:
        rs = t["streams"][0]["requests"]
        for k, r in enumerate(rs):
            reqs += 1
            b = r.get("base")
            if b is None:
                base_none += 1
            elif tuple(b) == (0, k - 1):
                base_prev += 1
                prev = rs[k - 1]
                if r["keep"] == prev["keep"] + len(prev["new"]):
                    keep_full += 1
                else:
                    keep_short += 1
            else:
                base_other += 1
    # cross-session sharing of first requests: blocks of request 0 seen in earlier sessions (same scope)
    seen = set()
    shared, total = 0, 0
    for t in trees[:300]:
        bl = materialize_blocks(t)
        b0 = bl[(0, 0)]
        lo = 0
        while lo < len(b0) and b0[lo] in seen:
            lo += 1
        shared += lo; total += len(b0)
        for v in bl.values():
            seen.update(v)
    print(name, "header", {k: header[k] for k in ("source", "content", "block_tokens")}, "trees", len(trees), "dropped", dropped)
    print("  streams per tree: max", max(nstreams), "trees with >1:", sum(n > 1 for n in nstreams))
    print("  first wait: max", max(first_wait), "nonzero", sum(w > 0 for w in first_wait))
    print("  scopes:", len(scopes), list(scopes)[:3])
    print("  base None/prev/other (first 300 trees):", base_none, base_prev, base_other, "keep full/short:", keep_full, keep_short, "of", reqs)
    print("  first request blocks shared with earlier sessions (first 300): %.1f%% (%d of %d blocks)" % (100 * shared / total, shared, total))
    r0 = trees[0]["streams"][0]["requests"][:3]
    print("  sample req keys:", [sorted(r.keys()) for r in r0][:1])
