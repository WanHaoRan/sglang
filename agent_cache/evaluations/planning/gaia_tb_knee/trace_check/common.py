"""Shared loading for the trace checks (EVAL_PLAN.md sections 3.2 and 4.16). CPU only; reads the repository read-only.

Each trace is read once with the repository's own program_trace.iter_trees and kept as a compact pickle in this folder
(cache_<name>.pkl), so a reboot costs one re-read. The replay's session list is rebuilt exactly as
scripts/replay_programs.py load_trees does it for the evaluation runs (recipe none, no split, --max-context 131072,
--sample shuffle, --seed 0): trees in file order, those whose peak prompt + output exceeds 131,072 tokens dropped,
then random.Random("0:order").shuffle, then the first K.
"""
import json
import os
import pickle
import random
import sys

AC = "/home/wanhr/sglang/agent_cache"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(AC, "scripts"))
from program_trace import iter_trees, read_header, split_programs  # noqa: E402

TRACES = {
    "swebench": os.path.join(AC, "data/eval/freeinference_swebench.programs.jsonl.gz"),
    "gaia": os.path.join(AC, "data/eval/openhands_gaia.programs.jsonl.gz"),
    "tb": os.path.join(AC, "data/eval/terminal_bench.programs.jsonl.gz"),
}
MAX_CONTEXT = 131072
GAP_CAP = 1200.0
SEED = 0
# K of the knee pilots (EVAL_PLAN.md 4.16.3): 6N on GAIA, 3N on Terminal-Bench and SWE-bench.
KN = {"swebench": 3, "gaia": 6, "tb": 3}
CAPS = (16, 24, 32, 48, 64, 96)
K_RATE_125 = 461


def load(name):
    """Sessions of a trace in file order: dicts of per-request lists (one stream each; checked)."""
    path = os.path.join(HERE, f"cache_{name}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    trace = TRACES[name]
    hdr = read_header(trace)
    B = hdr["block_tokens"]
    assert hdr["content"] == "blocks" and B == 16, hdr
    sessions = []
    for tree in iter_trees(trace):
        progs = split_programs(tree, idle_s=None, compaction=False, content=hdr["content"])
        assert len(progs) == 1 and progs[0] is tree
        assert len(tree["streams"]) == 1, tree["tree"]
        reqs = tree["streams"][0]["requests"]
        s = {"id": tree["tree"], "scope": str(tree.get("scope") or tree["tree"]), "group": tree.get("group"),
             "system": tree.get("system"), "t": [], "dur": [], "wait": [], "out": [], "keep": [], "nnew": [],
             "tail": [], "base": [], "gap": [], "new": [], "deps": []}
        for k, r in enumerate(reqs):
            base = r.get("base")
            assert base is None or base[0] == 0
            s["t"].append(float(r["t"]))
            s["dur"].append(float(r["dur"]))
            s["wait"].append(float(r["wait"]))
            s["out"].append(int(r["out"]))
            s["keep"].append(int(r["keep"]))
            s["nnew"].append(len(r["new"]))
            s["tail"].append(int(r.get("tail") or 0))
            s["base"].append(-1 if base is None else int(base[1]))
            s["gap"].append(r.get("gap"))
            s["new"].append(list(r["new"]))
            s["deps"].append([tuple(d) for d in r["deps"]])
        s["P"] = [(kp + nn) * B + tl for kp, nn, tl in zip(s["keep"], s["nnew"], s["tail"])]
        s["peak"] = max(p + o for p, o in zip(s["P"], s["out"]))
        sessions.append(s)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(sessions, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)
    return sessions


def within(sessions):
    """The sessions the replay keeps (peak prompt + output within 131,072 tokens), in file order."""
    return [s for s in sessions if s["peak"] <= MAX_CONTEXT]


def seed0_order(sessions):
    """The replay's session order for seed 0: load_trees' shuffle of the kept sessions (file order in)."""
    kept = within(sessions)
    idx = list(range(len(kept)))
    random.Random(f"{SEED}:order").shuffle(idx)   # the permutation depends only on the length and the seed
    return [kept[i] for i in idx]


def arrival_times(rate, *, duration=3600.0, n_max=100000):
    """run_arrivals' seeded arrival times before the wall cap: t0 = 0, then expovariate increments."""
    rng = random.Random(f"{SEED}:arrivals")
    out, t = [], 0.0
    while t < duration and len(out) < n_max:
        out.append(t)
        t += rng.expovariate(rate)
    return out


def think(s, k):
    """The replay's think before request k: the recorded wait capped at 1,200 s (gap scale 1), 0 for the first."""
    return 0.0 if k == 0 else min(s["wait"][k], GAP_CAP)


def update_result(key, value):
    """Merge one entry into result.json (written as we go, so a reboot loses nothing)."""
    path = os.path.join(HERE, "result.json")
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data[key] = value
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)
