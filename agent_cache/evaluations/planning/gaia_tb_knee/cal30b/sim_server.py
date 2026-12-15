"""A step-level simulation of one SGLang server (the fitted cost model) under the replay client, from a trace alone.

Client (as scripts/replay_programs.py, arrival mode): the K sessions of load_trees (128K filter, seed shuffle, first K)
arrive at random.Random("<seed>:arrivals") expovariate(rate) times and take one of N slots first come first served; a
session sends request i+1 wait_{i+1} (x gap_scale, <= gap_cap) after reply i; nothing is sent at or after the wall cap.
Server (FCFS, mixed chunks off): when the queue head fits, a prefill batch admits queued requests (up to 8,192 new
tokens, at most 64 running) while the running requests' reserved context sum (P + o) plus the head's stays under
U POOL / rK; a prefill batch blocks decoding; otherwise one decode step of all running requests. Costs (fitted):
  prefill batch: sum_i [p1 n_i + p2 (n_i c_i + n_i^2/2)] + p0 per batch of 8,192 tokens, or p0 b_sat a request while
                 the queue stays non-empty (the engine groups prefills at saturation; b_sat measured), plus
                 h fh c_i of exposed host loads while saturated;
  decode step:   T(B, K) = d0 + d1 B + d2 K + de (1 - 0.85^B), K = rK x the running requests' P + tokens made.
A request's first token comes at the end of its prefill batch, its last when it has o tokens.

    python3 -B sim_server.py      # validate: every knee pilot cap and the rate sweep's unified runs
Writes sim_validation.json.
"""
import argparse
import heapq
import json
import random
import sys
import types
from collections import deque

import numpy as np

CAL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b"
POOL = 668096
MAX_RUNNING = 64
CHUNK = 8192
Q = 0.15


def load_sessions(run_args):
    sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
    sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
    import replay_programs as rp
    a = dict(run_args)
    a["trace"] = a["trace"].replace("/sgl-workspace/sglang/agent_cache", "/home/wanhr/sglang/agent_cache")
    header, trees, dropped = rp.load_trees(argparse.Namespace(**a))
    Bt = header["block_tokens"]
    S = []
    for t in trees:
        if len(t["streams"]) != 1:
            raise SystemExit("STOP: a session with several streams; this simulation runs one stream a session")
        reqs = []
        for i, r in enumerate(t["streams"][0]["requests"]):
            p = (r["keep"] + len(r["new"])) * Bt + int(r.get("tail") or 0)
            n = len(r["new"]) * Bt + int(r.get("tail") or 0)
            w = 0.0 if i == 0 else min(float(r.get(a["wait_field"]) or 0.0) * a["gap_scale"], a["gap_cap"])
            reqs.append((p, n, max(1, int(r["out"])), w))
        S.append(reqs)
    return S


def simulate(S, N, rate, seed, wall, c, sat, grace=30.0, h_key="h_unified"):
    rng = random.Random(f"{seed}:arrivals")
    arrivals, t = [], 0.0
    for _ in S:
        if t >= wall:
            break
        arrivals.append(t)
        t += rng.expovariate(rate)
    cap_tokens = sat["U"] * POOL / sat["rK"]
    ev = []                                   # (time, seq, kind, k, i): kind 0 arrival, 1 send
    seq = 0
    for k, a in enumerate(arrivals):
        heapq.heappush(ev, (a, seq, 0, k, 0))
        seq += 1
    free_slots, waiting = N, deque()
    queue = deque()                           # (t_send, k, i)
    running = []                              # [k, i, P, o, gen, t_send, t_first]
    reserved = 0.0                            # sum of P + o of running requests
    kv = 0.0                                  # sum of P + gen
    recs = []                                 # (k, i, t_send, ttft, latency, P, n, o, wait)
    lanes = []                                # (t, live)
    live = 0
    t = 0.0
    end = wall + grace
    next_lane = 60.0

    def start_session(k, now):
        nonlocal live, seq
        live += 1
        heapq.heappush(ev, (now, seq, 1, k, 0))
        seq += 1

    while True:
        # events due
        while ev and ev[0][0] <= t:
            te, _, kind, k, i = heapq.heappop(ev)
            if kind == 0:
                if free_slots > 0 and te < wall:
                    free_slots -= 1
                    start_session(k, te)
                else:
                    waiting.append(k)
            else:
                if te < wall:
                    queue.append((te, k, i))
                else:                          # the session is cut by the wall cap
                    live -= 1
                    free_slots += 1
        while t >= next_lane:
            lanes.append((next_lane, live))
            next_lane += 60.0
        if t >= end:
            break
        # admission: a prefill batch
        batch, toks = [], 0
        while queue and len(running) + len(batch) < MAX_RUNNING and (toks < CHUNK or not batch):
            ts, k, i = queue[0]
            P, n, o, w = S[k][i]
            if reserved + P + o > cap_tokens and (running or batch):
                break
            queue.popleft()
            batch.append((ts, k, i))
            reserved += P + o
            toks += n
        if batch:
            saturated = len(queue) > 0
            dt = 0.0
            for ts, k, i in batch:
                P, n, o, w = S[k][i]
                cc = P - n
                dt += c["p1"] * n + c["p2"] * (n * cc + 0.5 * n * n)
                if saturated:
                    dt += c[h_key] * sat["fh"] * cc
            dt += c["p0"] * (sat["b_sat"] * len(batch) if saturated else max(1, -(-toks // CHUNK)))
            t += dt
            for ts, k, i in batch:
                P, n, o, w = S[k][i]
                kv += P + 1
                running.append([k, i, P, o, 1, ts, t])
            # requests with a single output token finish at their first token
            done = [r for r in running if r[4] >= r[3]]
        elif running:
            B = len(running)
            t += c["d0"] + c["d1"] * B + c["d2"] * sat["rK"] * kv + c["de"] * (1 - (1 - Q) ** B)
            for r in running:
                r[4] += 1
            kv += B
            done = [r for r in running if r[4] >= r[3]]
        else:
            done = []
            if not ev:
                break
            t = max(t, ev[0][0])
            continue
        if done:
            ids = set(id(r) for r in done)
            running = [r for r in running if id(r) not in ids]
            for k, i, P, o, gen, ts, tf in done:
                reserved -= P + o
                kv -= P + gen
                recs.append((k, i, ts, tf - ts, t - ts, P, S[k][i][1], o, S[k][i][3]))
                if i + 1 < len(S[k]):
                    heapq.heappush(ev, (t + S[k][i + 1][3], seq, 1, k, i + 1))
                    seq += 1
                else:
                    live -= 1
                    free_slots += 1
            while free_slots > 0 and waiting:
                k = waiting.popleft()
                free_slots -= 1
                start_session(k, t)
    return recs, lanes, len(arrivals)


def window_stats(recs, lanes, a, b):
    W = [r for r in recs if a <= r[2] < b]
    if not W:
        return None
    R = np.array([r[2:] for r in W], float)       # t_send, ttft, latency, P, n, o, wait
    first = np.array([r[1] == 0 for r in W])
    ttft, lat, P, n, o, w = R[:, 1], R[:, 2], R[:, 3], R[:, 4], R[:, 5], R[:, 6]
    dec = lat - ttft
    think = np.where(first, 0.0, w)
    c = P - n
    m = o > 1
    ln = [x[1] for x in lanes if a <= x[0] <= b]
    return dict(requests=len(W), X=len(W) / (b - a), ttft=float(ttft.mean()), decode=float(dec.mean()),
                think=float(think.mean()), cycle=float(ttft.mean() + dec.mean() + think.mean()),
                t_tok_sum=float(dec[m].sum() / (o[m] - 1).sum()), t_tok_p50=float(np.median(dec[m] / (o[m] - 1))),
                P=float(P.mean()), o=float(o.mean()), n=float(n.mean()),
                kappa=float(np.sum(o * (P + o / 2)) / np.sum(o)), live=float(np.mean(ln)) if ln else None)


# ---------------------------------------------------------------- CLI for other traces -----------------------------
CLIENT_DEFAULTS = dict(wait_field="wait", split_idle=None, split_compaction=False, max_context=131072, sample="shuffle",
                       seed=0, gap_scale=1.0, gap_cap=1200.0)


def full_slot_window(lanes, cap, settle=240.0, duration=3600.0, margin=600.0):
    """closed_loop.py's rule on simulated lanes: from the first record with every slot in use + settle, to the last such
    record, at most duration - margin."""
    full = [t for t, live in lanes if live >= cap]
    if not full:
        return None
    lo, hi = full[0] + settle, min(full[-1], duration - margin)
    return (lo, hi) if hi > lo else None


def run_point(trace, cap, rate, trees, duration, seed=0, window=None, coef="rate", **over):
    """Simulate one point; window None takes closed_loop's full-slot window, else 900-3000 s style (a, b)."""
    args = dict(CLIENT_DEFAULTS, trace=trace, trees=trees, seed=seed, **over)
    S = load_sessions(args)
    V = json.load(open(f"{CAL}/recipe_validation.json"))
    c = V["coef_rate_only"] if coef == "rate" else json.load(open(f"{CAL}/fit_final.json"))["fits"]["high"]["coef"]
    recs, lanes, K = simulate(S, cap, rate, seed, duration, c, V["sat_constants"])
    win = window or full_slot_window(lanes, cap, duration=duration)
    return dict(cap=cap, rate=rate, trees=trees, duration=duration, window=win,
                stats=window_stats(recs, lanes, *win) if win else None, sessions_arrived=K)


def knee_sweep(trace, caps, rate=0.65, k_per_cap=3, duration=2400.0, seed=0, **over):
    """The knee pilot in simulation: X, TTFT and the cycle by cap, then KNEE.md's rule: X_max the highest window X,
    the cycle at the largest cap whose TTFT is under 1 s while X still rises, N* = X_max x that cycle."""
    rows = [run_point(trace, n, rate, k_per_cap * n, duration, seed, **over) for n in caps]
    ok = [r for r in rows if r["stats"]]
    xmax = max(r["stats"]["X"] for r in ok)
    below = [r for i, r in enumerate(ok) if r["stats"]["ttft"] < 1.0 and (i + 1 == len(ok) or ok[i + 1]["stats"]["X"] > r["stats"]["X"])]
    cyc = below[-1]["stats"]["cycle"] if below else None
    return dict(rows=rows, X_max=xmax, cap_below=below[-1]["cap"] if below else None, cycle_below=cyc,
                N_star=xmax * cyc if cyc else None)


if __name__ == "__main__" and len(sys.argv) > 1:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--caps", default="16,24,32,48,64,96,128")
    ap.add_argument("--rate", type=float, default=0.65)
    ap.add_argument("--k-per-cap", type=int, default=3)
    ap.add_argument("--duration", type=float, default=2400.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    o = ap.parse_args()
    res = knee_sweep(o.trace, [int(x) for x in o.caps.split(",")], o.rate, o.k_per_cap, o.duration, o.seed)
    for r in res["rows"]:
        st = r["stats"]
        if st:
            print(f"cap {r['cap']:4d} window {r['window'][0]:.0f}-{r['window'][1]:.0f}: X {st['X']:.3f} TTFT {st['ttft']:.2f} "
                  f"decode {st['decode']:.2f} think {st['think']:.2f} cycle {st['cycle']:.2f} t_tok {st['t_tok_sum']*1e3:.2f} ms "
                  f"P {st['P']:.0f} o {st['o']:.1f} n {st['n']:.0f} kappa {st['kappa']:.0f}")
        else:
            print(f"cap {r['cap']:4d}: slots never all in use")
    print(f"X_max {res['X_max']:.3f}, largest cap below the knee {res['cap_below']} (cycle {res['cycle_below']}), N* {res['N_star']}")
    if o.out:
        json.dump(res, open(o.out, "w"), indent=1, default=float)
elif __name__ == "__main__":
    import csv

    import intervals as iv
    V = json.load(open(f"{CAL}/recipe_validation.json"))
    c, sat = V["coef_rate_only"], V["sat_constants"]
    ops = json.load(open(f"{CAL}/operating_points.json"))
    knee_csv = {f"knee_n{r['cap']}": r for r in csv.DictReader(open(
        "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/closed_loop_s0.csv"))}
    out = {}
    cache = {}
    for tag in [f"knee_n{n}" for n in (24, 32, 48, 64, 96, 128)] + [f"r{r}_unified" for r in ("025", "050", "075", "100", "125")]:
        d = iv.load(tag)
        args = json.loads(open(d["client"]).readline())["args"]
        key = (args["trees"], args["seed"])
        if key not in cache:
            cache[key] = load_sessions(args)
        S = cache[key]
        recs, lanes, K = simulate(S, args["max_active"], args["arrival_rate"], args["seed"], args["duration"], c, sat)
        a, b = ops[tag]["window"]
        sim = window_stats(recs, lanes, a, b)
        acc = ops[tag]["acc"]
        meas = dict(X=acc["x_per_s"], ttft=acc["ttft_s"], decode=acc["decode_s"], think=acc["think_s"], cycle=acc["cycle_s"],
                    t_tok_sum=ops[tag]["t_tok_sum_s"], t_tok_p50=ops[tag]["t_tok_p50_s"], P=ops[tag]["P_client"],
                    kappa=ops[tag]["kappa_client"], live=acc["live"], requests=acc["requests"])
        out[tag] = dict(window=[a, b], sim=sim, meas=meas, sessions_arrived=K, requests_total=len(recs))
        print(f"{tag:13s} {a:5.0f}-{b:<5.0f} X sim {sim['X']:.3f} meas {meas['X']:.3f} ({(sim['X']/meas['X']-1)*100:+5.1f}%) | "
              f"TTFT {sim['ttft']:6.2f} ({meas['ttft']:6.2f}) | t_tok {sim['t_tok_sum']*1e3:5.2f} ({meas['t_tok_sum']*1e3:5.2f}) ms | "
              f"cycle {sim['cycle']:6.2f} ({meas['cycle']:6.2f}) | P {sim['P']/1e3:5.1f}k ({meas['P']/1e3:5.1f}k) kappa "
              f"{sim['kappa']/1e3:5.1f}k ({meas['kappa']/1e3:5.1f}k) | live {sim['live']} ({meas['live']})", flush=True)
    json.dump(out, open(f"{CAL}/sim_validation.json", "w"), indent=1, default=float)
