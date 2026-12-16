"""Read the three traces once into cache_<name>.pkl and print basic counts and structure checks."""
import time

from common import MAX_CONTEXT, TRACES, load, within

for name in TRACES:
    t0 = time.time()
    ss = load(name)
    kept = within(ss)
    first_waits = [s["wait"][0] for s in ss]
    chain = all(s["deps"][k] == ([(0, k - 1)] if k else []) for s in ss for k in range(len(s["t"])))
    gaps = {}
    for s in ss:
        for k, g in enumerate(s["gap"]):
            gaps[(k == 0, g)] = gaps.get((k == 0, g), 0) + 1
    scopes = len({s["scope"] for s in ss})
    print(f"{name}: {len(ss)} trees, {len(kept)} within {MAX_CONTEXT}, requests {sum(len(s['t']) for s in ss)} "
          f"(within: {sum(len(s['t']) for s in kept)}), first waits nonzero {sum(w != 0 for w in first_waits)}, "
          f"deps a chain {chain}, gaps (first?, kind) {gaps}, scopes {scopes}, {time.time() - t0:.1f} s")
