"""The request mix a run's window sees, from the trace alone, and X_max from it (deliverable 6's last step).

A run replays K sessions in the seed's shuffled order (load_trees: 128K filter, shuffle "<seed>:order", first K);
they arrive at the client's seeded times (random.Random("<seed>:arrivals"), expovariate(rate)) and take a free slot
first come first served (at most N in service). Within a session request i+1 is sent wait_{i+1} after reply i
(x gap_scale, capped at gap_cap). At the ceiling every request takes TTFT + (o_i - 1) t_tok with the recipe's t_tok
at saturation and one TTFT for all, solved by bisection so that the simulated window throughput equals the recipe's
X_max for the simulated window mix (the closed loop runs at the server's ceiling). The window: requests sent in [a, b). Sessions are cut at the wall cap.

    python3 -B window_mix.py                # validate on the knee pilot and the saturated rate runs
Writes window_mix.json.
"""
import heapq
import json
import random
import sys
import types

import numpy as np

import recipe as rc

CAL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b"


def load_sessions(run_args):
    import argparse
    sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
    sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
    import replay_programs as rp
    a = dict(run_args)
    a["trace"] = a["trace"].replace("/sgl-workspace/sglang/agent_cache", "/home/wanhr/sglang/agent_cache")
    header, trees, dropped = rp.load_trees(argparse.Namespace(**a))
    Bt = header["block_tokens"]
    S = []
    multi = 0
    for t in trees:
        multi += len(t["streams"]) > 1
        reqs = []
        for s in t["streams"]:          # SWE-bench sessions have one stream (checked: multi == 0)
            for i, r in enumerate(s["requests"]):
                p = (r["keep"] + len(r["new"])) * Bt + int(r.get("tail") or 0)
                n = len(r["new"]) * Bt + int(r.get("tail") or 0)
                w = 0.0 if i == 0 else min(float(r.get(a["wait_field"]) or 0.0) * a["gap_scale"], a["gap_cap"])
                reqs.append((p, n, int(r["out"]), w))
        S.append(np.array(reqs, float))
    return S, multi


def simulate(S, N, rate, seed, wall, win, ttft, t_tok):
    """Send times of every request (session, index) under the slot rule; returns the window's requests."""
    rng = random.Random(f"{seed}:arrivals")
    t, arrivals = 0.0, []
    for _ in S:
        if t >= wall:
            break
        arrivals.append(t)
        t += rng.expovariate(rate)
    free = [0.0] * N
    heapq.heapify(free)
    sent = []
    for k, arr in enumerate(arrivals):
        start = max(arr, heapq.heappop(free))
        if start >= wall:
            heapq.heappush(free, start)
            continue
        R = S[k]
        tt = start
        for i in range(len(R)):
            if i:
                tt += R[i, 3]
            if tt >= wall:
                break
            sent.append((tt, k, i))
            tt += ttft + max(R[i, 2] - 1, 0) * t_tok
        heapq.heappush(free, tt)
    a, b = win
    W = np.array([S[k][i] for (ts, k, i) in sent if a <= ts < b])
    return W, len(arrivals)


def mix(W):
    P, n, o, w = W[:, 0], W[:, 1], W[:, 2], W[:, 3]
    c = P - n
    return dict(requests=len(W), P=float(P.mean()), o=float(o.mean()), n=float(n.mean()),
                pairs=float(np.mean(n * c + n * n / 2)), kappa=float(np.sum(o * (P + o / 2)) / np.sum(o)),
                Z=float(w.mean()), decode_s=None)


def predict_window(S, N, rate, seed, wall, win, c, sat, iters=30):
    """Solve for the TTFT at which the simulated window throughput equals the recipe's X_max of the simulated mix
    (bisection on TTFT; t_tok from the recipe at that mix). Below the knee no TTFT >= TTFT0 brings the closed loop up
    to X_max: then the window is not saturated and TTFT0 is returned with a flag."""
    a, b = win

    def evaluate(ttft, t_tok):
        W, K = simulate(S, N, rate, seed, wall, win, ttft, t_tok)
        m = mix(W)
        p = rc.predict(cap=N, c=c, sat=sat, **{k: m[k] for k in ("P", "o", "n", "pairs", "kappa", "Z")})
        return len(W) / (b - a), m, p

    t_tok = 0.028
    lo, hi = sat.get("ttft0", 0.07), 300.0
    xs, m, p = evaluate(lo, t_tok)
    t_tok = p["t_tok_sat"]
    xs, m, p = evaluate(lo, t_tok)
    hist = [dict(ttft=lo, X_sim=xs, X=p["X_max"], kappa=m["kappa"])]
    if xs <= p["X_max"]:
        return m, p, hist, False
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        xs, m, p = evaluate(mid, t_tok)
        t_tok = p["t_tok_sat"]
        hist.append(dict(ttft=mid, X_sim=xs, X=p["X_max"], kappa=m["kappa"]))
        if xs > p["X_max"]:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.01:
            break
    return m, p, hist, True


if __name__ == "__main__":
    import intervals as iv
    V = json.load(open(f"{CAL}/recipe_validation.json"))
    ops = json.load(open(f"{CAL}/operating_points.json"))
    c, sat = V["coef_rate_only"], V["sat_constants"]
    out = {}
    cases = [(f"knee_n{n}", n) for n in (48, 64, 96, 128)] + [("r100_unified", 64), ("r125_unified", 64)]
    cache = {}
    for tag, N in cases:
        d = iv.load(tag)
        args = json.loads(open(d["client"]).readline())["args"]
        key = (args["trees"], args["seed"])
        if key not in cache:
            cache[key] = load_sessions(args)
        S, multi = cache[key]
        win = tuple(ops[tag]["window"])
        m, p, hist, saturated = predict_window(S, N, args["arrival_rate"], args["seed"], args["duration"], win, c, sat)
        meas = dict(P=ops[tag]["P_client"], o=ops[tag]["o_client"], n=ops[tag]["n_client"], kappa=ops[tag]["kappa_client"],
                    Z=ops[tag]["acc"]["think_s"], X=ops[tag]["X_client"], ttft=ops[tag]["acc"]["ttft_s"],
                    requests=ops[tag]["acc"]["requests"])
        out[tag] = dict(N=N, window=win, sessions=len(S), multi_stream_sessions=multi, sim_mix=m, pred=p, passes=hist, saturated=saturated,
                        measured=meas)
        print(f"{tag:13s} N {N:3d} window {win[0]:.0f}-{win[1]:.0f}: simulated mix P {m['P']:.0f} (meas {meas['P']:.0f}) "
              f"o {m['o']:.1f} ({meas['o']:.1f}) n {m['n']:.0f} ({meas['n']:.0f}) kappa {m['kappa']:.0f} ({meas['kappa']:.0f}) "
              f"Z {m['Z']:.2f} ({meas['Z']:.2f}) requests {m['requests']} ({meas['requests']}) | X pred {p['X_max']:.3f} "
              f"vs meas {meas['X']:.3f} ({(p['X_max']/meas['X']-1)*100:+.1f}%) TTFT sim {hist[-1]['ttft']:.2f} "
              f"(meas {meas['ttft']:.2f}) X_sim {hist[-1]['X_sim']:.3f} saturated {saturated} B {p['B_sat']:.1f} steps {len(hist)}")
    json.dump(out, open(f"{CAL}/window_mix.json", "w"), indent=1, default=float)
