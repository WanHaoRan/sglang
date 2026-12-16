"""Debug: match the real client's plays to the trace's sessions by tree id; requests served vs the trace's length."""
import json, sys
import numpy as np
import intervals as iv
import window_mix as wm
tag = sys.argv[1]
d = iv.load(tag)
args = json.loads(open(d["client"]).readline())["args"]
import argparse, types
sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
import replay_programs as rp
a = dict(args); a["trace"] = a["trace"].replace("/sgl-workspace/sglang/agent_cache", "/home/wanhr/sglang/agent_cache")
header, trees, dropped = rp.load_trees(argparse.Namespace(**a))
order = {t["tree"]: i for i, t in enumerate(trees)}
L = {t["tree"]: sum(len(s["requests"]) for s in t["streams"]) for t in trees}
plays, reqs = {}, {}
for line in open(d["client"]):
    if '"kind":"play"' in line:
        r = json.loads(line); plays[r["play"]] = r
    elif '"kind":"req"' in line:
        r = json.loads(line)
        if r.get("phase") == "profile":
            reqs.setdefault(r["play"], []).append(r)
rows = []
for p, R in reqs.items():
    tree = R[0]["tree"]; n = len(R)
    pr = plays.get(p)
    rows.append((p, order.get(tree), L.get(tree), n, pr["start"] if pr else None, pr["end"] if pr else None, max(x.get("k", 0) for x in R), sum(1 for x in R if x.get("error"))))
rows.sort()
mism = [r for r in rows if r[1] != r[0]]
print("plays", len(rows), "play id != trace index:", len(mism))
ended_early = [r for r in rows if r[5] is not None and r[3] < r[2]]
print("plays with an end record but fewer requests than the trace:", len(ended_early))
for r in ended_early[:15]:
    print("   play %d idx %s trace len %s served %d start %.1f end %.1f max k %d errors %d" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]))
streams = [len(t["streams"]) for t in trees]
print("streams per tree: max", max(streams), "trees with >1 stream", sum(s > 1 for s in streams))
# requests per stream role in client records
roles = {}
for R in reqs.values():
    for x in R:
        roles[(x.get("role"), x.get("stream"))] = roles.get((x.get("role"), x.get("stream")), 0) + 1
print("role/stream counts (top):", sorted(roles.items(), key=lambda kv: -kv[1])[:6])
