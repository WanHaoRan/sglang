"""Prefixes shared ACROSS sessions (the same system prompt, or the same task in several attempts): the pool holds
them once, while the client's kappa counts them in every running request, so K / B falls below kappa. For random
groups of B sessions among the first K of the replay order: the tokens of their first prompts that another member
of the group also holds (sum of lengths minus the union of block ids, x 16), per session. Written as a correction
to the tokens a running request holds: kappa_unique = kappa - shared. Writes shared_prefix.json."""
import json
import random
import sys

import numpy as np

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
from program_trace import iter_trees  # noqa: E402

from common import r, save  # noqa: E402
from trace_arrays import MAX_CONTEXT, TRACES, peak  # noqa: E402

out = {}
for name, path in TRACES.items():
    trees = [t for t in iter_trees(path) if peak(t, 16) <= MAX_CONTEXT]
    random.Random("0:order").shuffle(trees)
    firsts = []
    for t in trees[:300]:
        r0 = t["streams"][0]["requests"][0]
        firsts.append(list(r0["new"]))      # a first request has base None: its blocks are its new ids
    rng = random.Random(1)
    res = {}
    for B in (8, 13, 16, 20, 24):
        sh = []
        for _ in range(400):
            g = rng.sample(range(len(firsts)), B)
            tot = sum(len(firsts[i]) for i in g)
            uni = len(set().union(*(set(firsts[i]) for i in g)))
            sh.append(16 * (tot - uni) / B)
        res[str(B)] = dict(shared_tokens_per_session=float(np.mean(sh)), p10=float(np.percentile(sh, 10)),
                           p90=float(np.percentile(sh, 90)))
    fl = np.array([16 * len(f) for f in firsts], float)
    out[name] = dict(first_prompt_tokens_mean=float(fl.mean()), by_group_size=res)
    print(f"{name}: first prompt {fl.mean():.0f} tokens; shared across a group of B sessions, per session: "
          + ", ".join(f"B={b}: {v['shared_tokens_per_session']:.0f} ({v['p10']:.0f}-{v['p90']:.0f})" for b, v in res.items()))
json.dump(r(out, 2), open("shared_prefix.json", "w"), indent=1)
save("shared_prefix", r(out, 2))
