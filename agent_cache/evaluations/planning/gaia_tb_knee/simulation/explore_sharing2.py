"""Realized sharing among concurrently running requests: for random sets of B requests from B distinct sessions (seed-0
replayed sessions), distinct blocks / total blocks. Chained ids: distinct = |union of block ids|. CPU only."""
import argparse, sys, types, random
sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
import replay_programs as rp
from program_trace import materialize_blocks

AC = "/home/wanhr/sglang/agent_cache/data/eval/"
for name, K in (("freeinference_swebench", 150), ("openhands_gaia", 200), ("terminal_bench", 150)):
    a = argparse.Namespace(trace=AC + name + ".programs.jsonl.gz", wait_field="wait", split_idle=None,
                           split_compaction=False, max_context=131072, sample="shuffle", seed=0, trees=K)
    header, trees, dropped = rp.load_trees(a)
    seqs = []
    for t in trees:
        bl = materialize_blocks(t)
        seqs.append([bl[(0, k)] for k in range(len(t["streams"][0]["requests"]))])
    rng = random.Random(1)
    for B in (8, 16, 24):
        ratios = []
        for _ in range(300):
            ss = rng.sample(range(len(seqs)), B)
            tot, u = 0, set()
            for s in ss:
                q = seqs[s][rng.randrange(len(seqs[s]))]
                tot += len(q); u.update(q)
            ratios.append(len(u) / tot)
        ratios.sort()
        print(f"{name} B={B}: distinct/total mean {sum(ratios)/len(ratios):.4f} p10 {ratios[30]:.4f} p90 {ratios[270]:.4f}")
