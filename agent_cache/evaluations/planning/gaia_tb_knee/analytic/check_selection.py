"""Selection check: the session order in arrays_<trace>.npz against the play records of finished runs (client.jsonl
'play' records carry the play id, which is the index in load_trees' order, and the tree id)."""
import glob
import json
import sys

import numpy as np

RUNS = {
    "swebench": ["/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/unified/n24_s0",
                 "/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/unified/n48_s0",
                 "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n32_s0",
                 "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n128_s0",
                 "/home/wanhr/sglang/agent_cache/evaluations/rate/r125/14B_FreeInference/unified/n48_s0"],
}
out = {}
for name, dirs in RUNS.items():
    ids = np.load(f"arrays_{name}.npz")["ids"]
    for d in dirs:
        f = glob.glob(d + "/programs_*/client.jsonl")[0]
        plays = {}
        for line in open(f):
            if '"kind":"play"' in line:
                p = json.loads(line)
                plays[p["play"]] = p["tree"]
        ok = sum(1 for i, t in plays.items() if i < len(ids) and ids[i] == t)
        out[d] = dict(plays=len(plays), identical=ok)
        print(f"{name} {d.split('agent_cache/')[1]}: {len(plays)} plays, {ok} at the same index")
json.dump(out, open("check_selection.json", "w"), indent=1)
