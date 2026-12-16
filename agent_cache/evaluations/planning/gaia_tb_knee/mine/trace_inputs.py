"""Knee-model inputs per column from the traces, as the replay sees them (128K filter, seed-0 order, first K)."""
import json
import random
import statistics as st
import sys

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
from program_trace import iter_trees, read_header  # noqa: E402

TRACES = {
    "swe": "/home/wanhr/sglang/agent_cache/data/eval/freeinference_swebench.programs.jsonl.gz",
    "gaia": "/home/wanhr/sglang/agent_cache/data/eval/openhands_gaia.programs.jsonl.gz",
    "tb": "/home/wanhr/sglang/agent_cache/data/eval/terminal_bench.programs.jsonl.gz",
}
LIMIT, GAP_CAP = 131072, 1200.0


def load(path):
    h = read_header(path)
    B = h["block_tokens"]
    trees = []
    for t in iter_trees(path):
        reqs = []
        for s in t["streams"]:
            for r in s["requests"]:
                p = (r["keep"] + len(r["new"])) * B + int(r.get("tail") or 0)
                n = len(r["new"]) * B + int(r.get("tail") or 0)
                reqs.append((p, n, int(r["out"]), float(r.get("wait") or 0.0), r["new"][:8]))
        if max(p + o for p, n, o, w, _ in reqs) > LIMIT:
            continue
        trees.append(reqs)
    random.Random("0:order").shuffle(trees)
    return trees


def stats(trees, seen_first_blocks=None):
    reqs = [r for t in trees for r in t]
    P = st.mean(r[0] for r in reqs)
    o = st.mean(r[2] for r in reqs)
    n_all = st.mean(r[1] for r in reqs)
    later = [r for t in trees for r in t[1:]]
    first = [t[0] for t in trees]
    kappa = sum(r[2] * (r[0] + r[2] / 2) for r in reqs) / sum(r[2] for r in reqs)
    think = [0.0] * len(first) + [min(r[3], GAP_CAP) for r in later]
    thl = sorted(min(r[3], GAP_CAP) for r in later)
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return dict(sessions=len(trees), req_per_session=len(reqs) / len(trees), P=P, o=o, n=n_all,
                n_first=st.mean(r[1] for r in first), n_later=st.mean(r[1] for r in later) if later else 0,
                kappa=kappa, think_all=st.mean(think), think_later=st.mean(thl), think_p50=q(thl, .5),
                think_p90=q(thl, .9), think_p99=q(thl, .99), over10=sum(x > 10 for x in thl) / len(thl),
                over60=sum(x > 60 for x in thl) / len(thl))


def held(trees, t_tok, ttft=0.5):
    """Tokens a session holds in service, weighted by replayed time (each request: ttft + o t_tok + wait before it)."""
    num = den = 0.0
    for t in trees:
        for i, (p, n, o, w, _) in enumerate(t):
            wait = 0.0 if i == 0 else min(w, GAP_CAP)
            # during the wait the session holds the previous context; during service it holds p (+ o/2 on average)
            prev = (t[i - 1][0] + t[i - 1][2]) if i else 0
            num += wait * prev + (ttft + o * t_tok) * (p + o / 2)
            den += wait + ttft + o * t_tok
    return num / den


out = {}
for col, path in TRACES.items():
    trees = load(path)
    kn = 6 if col == "gaia" else 3
    row = {"whole": stats(trees)}
    for N in (16, 24, 32, 48, 64, 96):
        row[f"first_{kn * N}"] = stats(trees[: kn * N])
    row["first_461"] = stats(trees[:461])
    row["held"] = {f"{int(1000 * tt)}ms": held(trees, tt) for tt in (0.025, 0.030, 0.037)}
    out[col] = row
    w = row["whole"]
    print(f"{col}: sessions {w['sessions']} req/s {w['req_per_session']:.1f} P {w['P']:.0f} o {w['o']:.0f} n {w['n']:.0f} "
          f"(first {w['n_first']:.0f}, later {w['n_later']:.0f}) kappa {w['kappa']:.0f} think_all {w['think_all']:.2f} "
          f"later {w['think_later']:.2f} held {row['held']}", flush=True)
json.dump(out, open("trace_inputs.json", "w"), indent=1)
