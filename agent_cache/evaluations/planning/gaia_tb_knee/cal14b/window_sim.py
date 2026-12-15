"""Out-of-sample prediction of a run's window mix, then X_max and N*, with no run data:
 1. sessions: the client's own selection (replay_programs.load_trees: file order, drop peak > max_context,
    random.Random(f"{seed}:order").shuffle, first K), checked against the run's play records;
 2. arrivals: random.Random(f"{seed}:arrivals"), t = 0, then t += expovariate(rate) (run_arrivals);
 3. a session-level closed loop: at most N sessions in service, FCFS; a request is sent, answered after
    TTFT + (o - 1) * t_tok, and the next is sent after its recorded wait (min(wait, 1200)); TTFT is the
    recipe's own-prefill time plus one step below the ceiling, and past it the queueing that makes the
    simulated throughput equal the recipe's X for the requests in service (fixed point);
 4. the window as closed_loop.py takes it (cap sweep: first full-slot minute + 240 s, to the last full-slot
    minute, at most duration - 600; rate sweep: 900-3000 s); its requests give P, o, n, kappa, think;
 5. the recipe (recipe.py) on that mix gives X; iterate 3-5 to a fixed point."""
import heapq
import json
import random
import sys

import numpy as np

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
from program_trace import iter_trees, read_header  # noqa: E402

from common import save_result  # noqa: E402

POOL, MAXRUN = 593984, 64
TRACE = "/home/wanhr/sglang/agent_cache/data/eval/freeinference_swebench.programs.jsonl.gz"
R = json.load(open("result.json"))
dec = R["decode_model"]["pooled_huber"]
pre = R["prefill_model"]["B_interval_excess"]["unified unambiguous Huber"]
C = (dec["d0_ms"] * 1e-3, dec["d1_ms_per_req"] * 1e-3, dec["d2_ns_per_token"] * 1e-9,
     pre["p0_ms"] * 1e-3, pre["p1_us"] * 1e-6, pre["p2_ns"] * 1e-9)
cb = R["recipe"]["coefficients"]["below-knee runs only, 2-term decode"]
C_BELOW = (cb["d0_ms"] * 1e-3, cb["d1_ms"] * 1e-3, cb["d2_ns"] * 1e-9, cb["p0_ms"] * 1e-3, cb["p1_us"] * 1e-6,
           cb["p2_ns"] * 1e-9)


def load_sessions(path, seed, K, max_context=131072):
    hdr = read_header(path)
    BT = hdr["block_tokens"]
    trees = []
    for tree in iter_trees(path):
        reqs = [r for s in tree["streams"] for r in s["requests"]]
        P = np.array([(r["keep"] + len(r["new"])) * BT + int(r.get("tail") or 0) for r in reqs], float)
        O = np.array([int(r["out"]) for r in reqs], float)
        if (P + O).max() > max_context:
            continue
        N = np.array([len(r["new"]) * BT + int(r.get("tail") or 0) for r in reqs], float)
        W = np.array([0.0] + [min(float(r.get("wait") or 0.0), 1200.0) for r in reqs[1:]])
        trees.append((tree["tree"], P, N, O, W))
    random.Random(f"{seed}:order").shuffle(trees)
    return trees[:K]


def arrivals(seed, rate, n, duration):
    rng = random.Random(f"{seed}:arrivals")
    t, out = 0.0, []
    for _ in range(n):
        if t >= duration:
            break
        out.append(t)
        t += rng.expovariate(rate)
    return out


def recipe_x(P, o, n, kap, pairs, c=C, u=0.96, beta=1.0):
    d0, d1, d2, p0, p1, p2 = c
    Bm = min(MAXRUN, u * POOL / kap)
    T = d0 + d1 * Bm + d2 * kap * Bm
    s_pre = beta * p0 + p1 * n + p2 * pairs
    X = 1.0 / (s_pre + o * T / Bm)
    t_tok = T + Bm * s_pre / o
    s_own = p0 + p1 * n + p2 * pairs
    return X, t_tok, Bm, s_own


def t_tok_below(B, kap, s_pre, o, c=C):
    d0, d1, d2 = c[:3]
    return d0 + d1 * B + d2 * kap * B + B * s_pre / o


def simulate(sessions, arr, cap, duration, ttft_q, t_tok, ttft0):
    """Session-level closed loop. Returns per request (send, P, n, o, wait, first) and lanes (minute, live)."""
    reqs = []
    free_at = []                      # heap of slot release times
    starts = []
    live_events = []
    for i, ((tid, P, N, O, W), ta) in enumerate(zip(sessions, arr)):
        if len(free_at) < cap:
            st = ta
        else:
            st = max(ta, heapq.heappop(free_at))
        if st >= duration:
            break
        t = st
        for k in range(len(P)):
            if k > 0:
                t += W[k]
            if t >= duration:
                break
            reqs.append((t, P[k], N[k], O[k], W[k], 1.0 if k == 0 else 0.0))
            t += ttft0 + ttft_q + (O[k] - 1) * t_tok
        end = min(t, duration)
        heapq.heappush(free_at, end)
        starts.append(st)
        live_events.append((st, end))
    return np.array(reqs), live_events


def window_of(live_events, cap, duration, settle=240.0, margin=600.0):
    minutes = np.arange(60.0, duration + 1, 60.0)
    st = np.array([a for a, b in live_events]); en = np.array([b for a, b in live_events])
    live = np.array([np.sum((st <= m) & (en > m)) for m in minutes])
    full = minutes[live >= cap]
    if not len(full):
        return None, live
    return (full[0] + settle, min(full[-1], duration - margin)), live


def mix(rq, lo, hi):
    m = (rq[:, 0] >= lo) & (rq[:, 0] < hi)
    x = rq[m]
    P, N, O, W, F = x[:, 1], x[:, 2], x[:, 3], x[:, 4], x[:, 5]
    return dict(P=P.mean(), n=N.mean(), o=O.mean(), kappa=float(np.sum(O * (P + O / 2)) / O.sum()),
                think=float(np.where(F > 0, 0, W).mean()), pairs=float(np.mean(N * (P - N / 2))), requests=int(m.sum()))


def run_case(label, seed, K, rate, cap, duration, window=None, c=C, play_check=None, trace=TRACE, u=0.96):
    sessions = load_sessions(trace, seed, K)
    if play_check:
        ids = [json.loads(l)["tree"] for l in open(play_check) if '"kind":"play"' in l]
        plays = {json.loads(l)["play"]: json.loads(l)["tree"] for l in open(play_check) if '"kind":"play"' in l}
        order_ok = all(sessions[p][0] == t for p, t in plays.items() if p < len(sessions))
        print(f"  [{label}] selection check against the run's play records: {len(plays)} plays, order "
              f"{'identical' if order_ok else 'DIFFERENT'}")
    arr = arrivals(seed, rate, len(sessions), duration)
    sessions = sessions[:len(arr)]
    # fixed point: start below the ceiling
    ttft_q, t_tok, ttft0 = 0.0, 0.037, 0.09
    for it in range(30):
        rq, ev = simulate(sessions, arr, cap, duration, ttft_q, t_tok, ttft0)
        win = window or window_of(ev, cap, duration)[0]
        if win is None:
            win = (900.0, 3000.0)
        mx = mix(rq, *win)
        X, tt_max, Bm, s_own = recipe_x(mx["P"], mx["o"], mx["n"], mx["kappa"], mx["pairs"], c=c, u=u)
        Xsim = mx["requests"] / (win[1] - win[0])
        # live sessions in the window, and the batch the cycle implies
        st = np.array([a for a, b in ev]); en = np.array([b for a, b in ev])
        grid = np.arange(win[0], win[1], 10.0)
        Nl = np.mean([np.sum((st <= g) & (en > g)) for g in grid])
        dec_think = (mx["o"] - 1) * t_tok + mx["think"]
        # below the ceiling: B from Little on the decode stage at the simulated rate
        s_pre = c[3] + c[4] * mx["n"] + c[5] * mx["pairs"]
        B = min(Bm, Xsim * mx["o"] * t_tok)
        new_t_tok = t_tok_below(B, mx["kappa"], s_pre, mx["o"], c) if B < Bm else tt_max
        new_ttft0 = s_own + new_t_tok
        # past the ceiling: queueing so that the simulated rate equals the recipe's X
        new_q = max(0.0, Nl / X - (new_ttft0 + (mx["o"] - 1) * new_t_tok + mx["think"])) if Xsim > X * 0.999 or ttft_q > 0 else 0.0
        if abs(new_q - ttft_q) < 0.01 and abs(new_t_tok - t_tok) < 1e-5:
            ttft_q, t_tok, ttft0 = new_q, new_t_tok, new_ttft0
            break
        ttft_q = 0.5 * ttft_q + 0.5 * new_q
        t_tok, ttft0 = new_t_tok, new_ttft0
    rq, ev = simulate(sessions, arr, cap, duration, ttft_q, t_tok, ttft0)
    win = window or window_of(ev, cap, duration)[0] or (900.0, 3000.0)
    mx = mix(rq, *win)
    X, tt_max, Bm, s_own = recipe_x(mx["P"], mx["o"], mx["n"], mx["kappa"], mx["pairs"], c=c, u=u)
    Xsim = mx["requests"] / (win[1] - win[0])
    cyc = ttft0 + ttft_q + (mx["o"] - 1) * t_tok + mx["think"]
    out = dict(label=label, window=list(win), mix=mx, X_recipe_ceiling=X, X_sim=Xsim, B_max=Bm, t_tok_ms=1e3 * t_tok,
               ttft_s=ttft0 + ttft_q, cycle_s=cyc, saturated=bool(ttft_q > 0), iterations=it + 1)
    print(f"  [{label}] window {win[0]:.0f}-{win[1]:.0f}: P {mx['P']:.0f} o {mx['o']:.1f} n {mx['n']:.0f} kappa "
          f"{mx['kappa']:.0f} think {mx['think']:.2f} | X_ceiling {X:.3f}, X_sim {Xsim:.3f}, t_tok {1e3*t_tok:.1f} ms, "
          f"TTFT {ttft0+ttft_q:.2f} s, cycle {cyc:.2f} s, saturated {ttft_q > 0}")
    return out


if __name__ == "__main__":
    RUN = "/home/wanhr/sglang/agent_cache/evaluations"
    CL = lambda d: __import__("glob").glob(d + "/programs_*/client.jsonl")[0]  # noqa: E731
    res = {}
    for cname, c in (("all-run coefficients", C), ("below-knee coefficients (2-term decode)", C_BELOW)):
        print(f"== {cname}")
        out = {}
        out["cap24"] = run_case("cap 24", 0, 72, 0.65, 24, 10800.0,
                                play_check=CL(f"{RUN}/headline/14B_FreeInference/unified/n24_s0"), c=c)
        out["cap48"] = run_case("cap 48", 0, 144, 0.65, 48, 10800.0,
                                play_check=CL(f"{RUN}/headline/14B_FreeInference/unified/n48_s0"), c=c)
        for rr, K, rate in (("r075", 276, 0.075), ("r100", 372, 0.100), ("r125", 461, 0.125)):
            out[rr] = run_case(f"rate {rate}", 0, K, rate, 48, 3600.0, window=(900.0, 3000.0),
                               play_check=CL(f"{RUN}/rate/{rr}/14B_FreeInference/unified/n48_s0"), c=c)
        Xm = out["cap48"]["X_recipe_ceiling"]
        cyc24 = out["cap24"]["cycle_s"]
        out["N_star_pred"] = Xm * cyc24
        out["check"] = dict(X_max_pred=Xm, X_max_meas=2.847, X_err_pct=100 * (Xm / 2.847 - 1), cycle24_pred=cyc24,
                            cycle24_meas=9.09, N_star_pred=Xm * cyc24, N_star_meas=25.9,
                            rate_plateaus={k: (out[k]["X_recipe_ceiling"], m) for k, m in
                                           (("r075", 2.888), ("r100", 2.746), ("r125", 2.682))})
        print(f"  => X_max pred {Xm:.3f} vs 2.847 measured ({100*(Xm/2.847-1):+.1f}%); cycle_24 pred {cyc24:.2f} s vs 9.09; "
              f"N* pred {Xm*cyc24:.1f} vs 25.9; rate plateaus "
              + ", ".join(f"{k} {out[k]['X_recipe_ceiling']:.3f} vs {m}" for k, m in (("r075", 2.888), ("r100", 2.746), ("r125", 2.682))))
        res[cname] = out
    save_result("out_of_sample", {
        "method": __doc__, "source": "trace file + the client's seeded selection and arrivals (replay_programs.py "
                                     "load_trees, run_arrivals); coefficients from decode.py/prefill.py or the below-knee "
                                     "refit; derived (no X, N*, cycle or window mix from the runs is an input)",
        "results": res})
