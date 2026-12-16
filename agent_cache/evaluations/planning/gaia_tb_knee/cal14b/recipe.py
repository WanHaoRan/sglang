"""Deliverable 6: the recipe, and its out-of-sample check on the 14B SWE-bench knee.

Recipe (14B on this H200, FA3, the frozen engines' settings):
  B_max = min(64, u * POOL / kappa)                     running requests when the GPU pool binds
  T_max = d0 + d1 * B_max + d2 * (B_max * kappa)        pure decode step at the ceiling
  s_pre = beta * p0 + p1 * n + p2 * E[n (P - n/2)]      prefill seconds a request (pairs ~ n (P - n/2) from means)
  X_max = 1 / (s_pre + o * T_max / B_max)               requests a second, all slots full
  t_tok(B) = T(B, kappa * B) + B * s_pre / o            client decode time a token with B running (below the knee)
  t_tok_max = t_tok(B_max)
  cycle* = TTFT* + (o - 1) * t_tok_max + think,  TTFT* = s_own + t_tok_max (own prefill, beta = 1, plus one step)
  N* = X_max * cycle*
Inputs: P, o, n, kappa (sum o (P + o/2) / sum o), think (mean wait, 0 for first requests); u, beta engine-side.
Check: coefficients refitted on runs below the knee only; inputs from the trace file (whole trace, and the sessions
each run replayed), never from X or N measured; compared with KNEE.md (X_max 2.847, cycle_24 9.09 s, N* 25.9)."""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
from program_trace import iter_trees, read_header  # noqa: E402

from common import RUNS, chain_features, client_reqs, intervals, load, save_result  # noqa: E402
from fit1 import huber  # noqa: E402

POOL, MAXRUN = 593984, 64
TRACE = "/home/wanhr/sglang/agent_cache/data/eval/freeinference_swebench.programs.jsonl.gz"
BELOW = ["cap_unified_n24", "cap_sglang_hicache_n24", "rate_unified_r025", "rate_sglang_hicache_r025",
         "rate_unified_r050", "rate_sglang_hicache_r050"]
BELOW_U = ["cap_unified_n24", "rate_unified_r025", "rate_unified_r050"]
R = json.load(open("result.json"))


def predict(inp, c, u=0.96, beta=1.0, ttft=None):
    P, o, n, kap, think = inp["P"], inp["o"], inp["n"], inp["kappa"], inp["think"]
    pairs = inp.get("pairs") or n * (P - n / 2)
    d0, d1, d2, p0, p1, p2 = c
    T = lambda B: d0 + d1 * B + d2 * kap * B  # noqa: E731
    s_pre = beta * p0 + p1 * n + p2 * pairs
    s_own = p0 + p1 * n + p2 * pairs
    Bm = min(MAXRUN, u * POOL / kap)
    Xm = 1.0 / (s_pre + o * T(Bm) / Bm)
    tt = lambda B: T(B) + B * s_pre / o  # noqa: E731
    ttft_ = s_own + tt(Bm) if ttft is None else ttft
    cyc = ttft_ + (o - 1) * tt(Bm) + think
    return dict(B_max=Bm, K_max=Bm * kap, T_max_ms=1e3 * T(Bm), s_pre_s=s_pre, decode_s_per_req=o * T(Bm) / Bm,
                X_max=Xm, t_tok_max_ms=1e3 * tt(Bm), ttft_star_s=ttft_, cycle_star_s=cyc, N_star=Xm * cyc,
                t_tok_curve_ms={int(B): 1e3 * tt(B) for B in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20) if B <= Bm + 1e-9})


# ---------- coefficients: all runs (decode.py, prefill.py) and below-knee runs only (refit here)
dec = R["decode_model"]["pooled_huber"]
pre = R["prefill_model"]["B_interval_excess"]["unified unambiguous Huber"]
C_all = (dec["d0_ms"] * 1e-3, dec["d1_ms_per_req"] * 1e-3, dec["d2_ns_per_token"] * 1e-9,
         pre["p0_ms"] * 1e-3, pre["p1_us"] * 1e-6, pre["p2_ns"] * 1e-9)
two = R["decode_model"]["two_term_huber_no_B"]
C_all2 = (two["a_ms"] * 1e-3, 0.0, two["b_ns_per_token"] * 1e-9) + C_all[3:]
Bd, Kd, Td, ys, Xs = [], [], [], [], []
for name in BELOW:
    d = load(name)
    iv = intervals(d)
    m = (iv["B0"] >= 1) & (iv["B1"] >= 1) & (iv["Bbar"] >= 1) & (iv["prun0"] == 0) & (iv["np_"] == 0)
    Bd.append(iv["Bbar"][m]); Kd.append(iv["Kbar"][m]); Td.append(iv["dt"][m] / 40)
Bd, Kd, Td = map(np.concatenate, (Bd, Kd, Td))
b3 = huber(np.column_stack([np.ones(len(Td)), Bd, Kd]), Td)
b2 = huber(np.column_stack([np.ones(len(Td)), Kd]), Td)
for name in BELOW_U:
    d = load(name)
    iv = intervals(d)
    pairs, amb, cont, ctx = chain_features(d["pre"])
    tp, td = d["pre"][:, 0] - d["t0"], d["dec"][:, 0] - d["t0"]
    idx = np.searchsorted(tp, td, side="right")
    n_ = len(iv["dt"])
    p2s, am = np.zeros(n_), np.zeros(n_)
    for j in range(n_):
        a, b = idx[j], idx[j + 1]
        if b > a:
            p2s[j], am[j] = pairs[a:b].sum(), amb[a:b].max()
    m = (iv["B0"] >= 1) & (iv["B1"] >= 1) & (iv["Bbar"] >= 1) & (iv["prun0"] == 0) & (iv["np_"] > 0) & (am < 1)
    ys.append(iv["dt"][m] - 40 * (b3[0] + b3[1] * iv["Bbar"][m] + b3[2] * iv["Kbar"][m]))
    Xs.append(np.column_stack([iv["np_"][m], iv["pnew"][m], p2s[m]]))
pb = huber(np.concatenate(Xs), np.concatenate(ys))
C_below3 = (b3[0], b3[1], b3[2], pb[0], pb[1], pb[2])
C_below2 = (b2[0], 0.0, b2[1], pb[0], pb[1], pb[2])
print(f"below-knee decode 3-term: d0 {1e3*b3[0]:.3f} ms d1 {1e6*b3[1]:.1f} us d2 {1e9*b3[2]:.2f} ns; 2-term: a {1e3*b2[0]:.3f} ms "
      f"b {1e9*b2[1]:.2f} ns; below-knee prefill (unified cap24/r025/r050): p0 {1e3*pb[0]:.2f} ms p1 {1e6*pb[1]:.2f} us "
      f"p2 {1e9*pb[2]:.4f} ns")
# u from below-knee runs: the pool fill the scheduler reaches when it binds (Decode lines' token usage)
us = {}
for name in ("cap_unified_n24", "rate_unified_r050", "cap_sglang_hicache_n24", "rate_sglang_hicache_r050"):
    d = load(name)
    t = d["dec"][:, 0] - d["t0"]
    lo, hi = (300, 1080) if "cap" in name else (900, 3000)
    uu = d["dec"][(t >= lo) & (t <= hi), 3]
    us[name] = dict(p50=float(np.median(uu)), p90=float(np.percentile(uu, 90)), p95=float(np.percentile(uu, 95)),
                    max=float(uu.max()))
print("usage below the knee:", {k: (round(v["p50"], 2), round(v["p90"], 2), round(v["max"], 2)) for k, v in us.items()})
U_BELOW = float(np.mean([v["p90"] for v in us.values()]))

# ---------- inputs from the trace: whole trace, and the sessions each run replayed
hdr = read_header(TRACE)
BT = hdr["block_tokens"]
trees = {}
for tree in iter_trees(TRACE):
    reqs = [r for s in tree["streams"] for r in s["requests"]]
    P = np.array([(r["keep"] + len(r["new"])) * BT + int(r.get("tail") or 0) for r in reqs], float)
    N = np.array([len(r["new"]) * BT + int(r.get("tail") or 0) for r in reqs], float)
    O = np.array([int(r["out"]) for r in reqs], float)
    if (P + O).max() > 131072:
        continue
    W = np.array([0.0] + [min(float(r.get("wait") or 0.0), 1200.0) for r in reqs[1:]])
    trees[tree["tree"]] = (P, N, O, W)


def inputs_of(ids):
    P = np.concatenate([trees[i][0] for i in ids]); N = np.concatenate([trees[i][1] for i in ids])
    O = np.concatenate([trees[i][2] for i in ids]); W = np.concatenate([trees[i][3] for i in ids])
    return dict(P=P.mean(), o=O.mean(), n=N.mean(), kappa=float(np.sum(O * (P + O / 2)) / O.sum()), think=W.mean(),
                pairs=float(np.mean(N * (P - N / 2))), sessions=len(ids), requests=len(P))


def played(name):
    path = glob.glob(f"{json.load(open('result.json'))['facts'] and ''}")  # placeholder, replaced below
    return path


RUNDIR = {l.split()[1][4:-4]: l.split()[0] for l in open("runlist.txt")}
inp = {"whole trace (1,033 sessions)": inputs_of(list(trees))}
for name in ("cap_unified_n24", "cap_unified_n48", "rate_unified_r075", "rate_unified_r100", "rate_unified_r125"):
    f = glob.glob(RUNDIR[name] + "/programs_*/client.jsonl")[0]
    ids, inwin = [], []
    lo, hi = (300, 1080) if name == "cap_unified_n24" else (360, 1860) if name == "cap_unified_n48" else (900, 3000)
    for line in open(f):
        if '"kind":"play"' in line:
            p = json.loads(line)
            if p["tree"] in trees:
                ids.append(p["tree"])
                if p["start"] < hi and p["end"] > lo:
                    inwin.append(p["tree"])
    inp[f"{name}: sessions replayed ({len(ids)})"] = inputs_of(ids)
    inp[f"{name}: sessions in service in the window ({len(inwin)})"] = inputs_of(inwin)
# the window's own requests (measured mix; the identity's inputs, for reference)
for name, lo, hi in (("cap_unified_n48", 360, 1860), ("cap_unified_n24", 300, 1080)):
    c = client_reqs(load(name))
    m = (c["t_send"] >= lo) & (c["t_send"] < hi)
    P, O, Nn = c["prompt"][m], c["out"][m], c["prompt"][m] - c["cached"][m]
    inp[f"{name}: window's requests (client records)"] = dict(
        P=P.mean(), o=O.mean(), n=Nn.mean(), kappa=float(np.sum(O * (P + O / 2)) / O.sum()),
        think=float(np.where(c["first"][m] > 0, 0, c["wait"][m]).mean()), pairs=float(np.mean(Nn * (P - Nn / 2))),
        requests=int(m.sum()))
print(f"\n{'inputs':62s} {'P':>6s} {'o':>6s} {'n':>5s} {'kappa':>6s} {'think':>5s}")
for k, v in inp.items():
    print(f"{k:62s} {v['P']:6.0f} {v['o']:6.1f} {v['n']:5.0f} {v['kappa']:6.0f} {v['think']:5.2f}")

# ---------- predictions
MEAS = dict(X_max=2.847, cycle_24=9.09, N_star=25.9, t_tok_p50_cap24=35.7, t_tok_mean_cap24=36.1, t_tok_p50_cap48=36.7,
            t_tok_mean_cap48=37.0, B_cap48=19.5)
coefsets = {"all runs, 3-term decode": C_all, "all runs, 2-term decode": C_all2,
            "below-knee runs only, 3-term decode": C_below3, "below-knee runs only, 2-term decode": C_below2}
preds = {}
print(f"\n{'inputs':62s} {'coefficients':36s} {'u':>4s} {'B_max':>5s} {'X_max':>6s} {'err%':>6s} {'t_tok*':>6s} {'cycle*':>6s} {'N*':>5s}")
for ik, iv_ in inp.items():
    for ck, cv in coefsets.items():
        for u in (0.96, U_BELOW):
            p = predict(iv_, cv, u=u, beta=1.0)
            preds[f"{ik} | {ck} | u {u:.3f}"] = p
            if ck.endswith("2-term decode") and "all runs" in ck:
                continue
            print(f"{ik[:62]:62s} {ck:36s} {u:4.2f} {p['B_max']:5.1f} {p['X_max']:6.3f} {100*(p['X_max']/MEAS['X_max']-1):6.1f} "
                  f"{p['t_tok_max_ms']:6.1f} {p['cycle_star_s']:6.2f} {p['N_star']:5.1f}")
save_result("recipe", {
    "formulas": __doc__,
    "coefficients": {k: dict(d0_ms=1e3 * v[0], d1_ms=1e3 * v[1], d2_ns=1e9 * v[2], p0_ms=1e3 * v[3], p1_us=1e6 * v[4],
                             p2_ns=1e9 * v[5]) for k, v in coefsets.items()},
    "u_measured_saturated": 0.96, "u_below_knee_p90_mean": U_BELOW, "usage_below_knee": us,
    "inputs": inp, "measured_reference": MEAS,
    "measured_reference_source": "KNEE.md 2-3 (closed_loop.py windows): X_max unified cap 48 360-1860 s; cycle_24 "
                                 "unified cap 24 300-1080 s; t_tok from client_tok.py",
    "predictions": preds})
