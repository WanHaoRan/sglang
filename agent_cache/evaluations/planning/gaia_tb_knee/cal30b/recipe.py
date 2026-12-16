"""Deliverable 6: the recipe (X_max, t_tok, N*) for Qwen3-30B-A3B-Instruct-2507 on this H200 (FA3, page 64, overlap on,
mixed chunks off, chunk 8192, 64 running requests at most, GPU pool 668,096 tokens), as an importable function.

    import recipe; recipe.predict(P=..., o=..., n=..., pairs=..., kappa=..., Z=...)

Workload inputs (request-weighted means over the requests a run would serve):
    P      prompt tokens;  o  output tokens;  n  uncached (prefilled) tokens;
    pairs  attention pairs a request prefills, mean of n_i c_i + n_i^2 / 2 (c_i its cached prefix); if only means are
           known, pairs ~ n (P - n/2) (on SWE-bench this overstates pairs by about 5%, see validate());
    kappa  the KV a decoding request holds, output-weighted: sum o_i (P_i + o_i/2) / sum o_i;
    Z      think: the mean wait before a request (0 for a session's first), as replayed (x1, capped at 1,200 s);
    fh     share of the cached prefix that comes from host memory at saturation (0.97 measured on SWE-bench).
Formulas (seconds):
    T(B, K)   = d0 + d1 B + d2 K + de (1 - (1 - q)^B)                 one decode step, B requests reading K KV tokens
    pre(b)    = p0 b + p1 n + p2 pairs                                 prefill a request; b batches a request
    h2d       = h fh (P - n)                                           exposed host -> GPU load a request
    B_sat     = min(64, cap, U POOL / (rK kappa));  K_sat = rK kappa B_sat (= U POOL when the pool binds)
    1/X_max   = o T(B_sat, K_sat) / B_sat + pre(b_sat) + h2d
    t_tok(B)  = T(B, B rK kappa) + B (pre(1) + h2d_B) / o              client decode time a token at a mean of B
                                                                       requests decoding (B >= 6; x 1.07-1.20 below)
    N*        = B_sat (o - 1) / o + X_max (TTFT0 + Z)                  where the line X = N / cycle meets X_max
Run as a script: validate() on the SWE-bench knee pilot (out of sample: model and constants fitted on the rate sweep).
"""
import json
import sys

import numpy as np

CAL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b"
POOL = 668096
MAX_RUNNING = 64
Q = 0.15
# Saturation constants, measured on the rate sweep's saturated unified runs (r100, r125; window 900-3000 s), see
# validate(): pool usage at saturation, K/B over kappa, prefill batches a request, host share of the cached prefix.
SAT = dict(U=0.9663, rK=1.0195, b_sat=0.5529, fh=0.9756, ttft0=0.070)   # = recipe_validation.json sat_constants


def coef(which="high"):
    """The interval model's coefficients (seconds): 'high' = the model (high-load runs), 'rate' = rate sweep only."""
    f = json.load(open(f"{CAL}/fit_final.json"))
    if which == "high":
        return dict(f["fits"]["high"]["coef"])
    return dict(json.load(open(f"{CAL}/recipe_validation.json"))["coef_rate_only"])


def E(B, q=Q):
    return 1 - (1 - q) ** B


def T(B, K, c):
    return c["d0"] + c["d1"] * B + c["d2"] * K + c["de"] * E(B)


def predict(P, o, n, kappa, Z, pairs=None, cap=None, c=None, sat=None, h_key="h_unified", B_live=None):
    c = c or coef("high")
    s = dict(SAT, **(sat or {}))
    if pairs is None:
        pairs = n * (P - n / 2)
    B_pool = s["U"] * POOL / (s["rK"] * kappa)
    B = min(MAX_RUNNING, cap or 1e9, B_pool)
    K = s["rK"] * kappa * B
    Tsat = T(B, K, c)
    pre_sat = c["p0"] * s["b_sat"] + c["p1"] * n + c["p2"] * pairs
    pre_1 = c["p0"] + c["p1"] * n + c["p2"] * pairs
    h2d = c[h_key] * s["fh"] * (P - n)
    inv = o * Tsat / B + pre_sat + h2d
    X = 1 / inv
    out = dict(B_pool=B_pool, B_sat=B, K_sat=K, T_sat=Tsat, decode_per_req=o * Tsat / B, pre_sat=pre_sat, pre_1=pre_1,
               h2d=h2d, X_max=X, t_tok_sat=B / (o * X), N_star=B * (o - 1) / o + X * (s["ttft0"] + Z), pairs=pairs)
    if B_live is not None:   # below the knee: no host loads (all hits on the GPU), one batch a request
        out["t_tok_live"] = T(B_live, B_live * s["rK"] * kappa, c) + B_live * pre_1 / o
    return out


# ---------------------------------------------------------------- validation (run as a script) ----------------------
def _trace_workload(run_args, sel_trees=None):
    """P, o, n, pairs, kappa, Z of the sessions a run replayed, from the trace via the client's own load_trees."""
    import argparse
    import types
    sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
    sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
    import replay_programs as rp
    a = dict(run_args)
    a["trace"] = a["trace"].replace("/sgl-workspace/sglang/agent_cache", "/home/wanhr/sglang/agent_cache")
    header, trees, dropped = rp.load_trees(argparse.Namespace(**a))
    Bt = header["block_tokens"]
    R = []
    for t in trees:
        for s in t["streams"]:
            for i, r in enumerate(s["requests"]):
                p = (r["keep"] + len(r["new"])) * Bt + int(r.get("tail") or 0)
                nn = len(r["new"]) * Bt + int(r.get("tail") or 0)
                w = 0.0 if i == 0 else min(float(r.get(a["wait_field"]) or 0.0) * a["gap_scale"], a["gap_cap"])
                R.append((p, nn, int(r["out"]), w))
    R = np.array(R, float)
    P, nn, oo, w = R[:, 0], R[:, 1], R[:, 2], R[:, 3]
    c = P - nn
    return dict(sessions=len(trees), requests=len(R), P=P.mean(), o=oo.mean(), n=nn.mean(),
                pairs=float(np.mean(nn * c + nn * nn / 2)), kappa=float(np.sum(oo * (P + oo / 2)) / np.sum(oo)),
                Z=float(w.mean()), dropped=dropped)


def _window_workload(tag, a, b):
    import intervals as iv
    d = iv.load(tag)
    W = [r for r in d["reqs"] if a <= r[0] < b]
    P = np.array([r[3] for r in W], float)
    o = np.array([r[4] for r in W], float)
    c = np.array([r[5] for r in W], float)
    n = P - c
    first = np.array([r[8] == 0 and r[6] == 0 for r in W])
    w = np.array([0.0 if f else r[7] for r, f in zip(W, first)])
    return dict(requests=len(W), P=P.mean(), o=o.mean(), n=n.mean(), pairs=float(np.mean(n * c + n * n / 2)),
                kappa=float(np.sum(o * (P + o / 2)) / np.sum(o)), Z=float(w.mean()))


def validate():
    import pickle

    import fit_final as ff
    import fit_joint as fj
    ops = json.load(open(f"{CAL}/operating_points.json"))
    out = {}
    # 1. the interval model fitted on the rate sweep only (both engines, all five rates): the "training" runs
    Tt = pickle.load(open(fj.T_PKL, "rb"))
    TR = [x for x in Tt if x["tag"].startswith("r")]
    names, cc, se, r2, res, pred, y = ff.fitm(TR)
    c_rate = ff.as_dict(names, cc)
    out["coef_rate_only"] = c_rate
    out["coef_rate_only_r2"] = float(r2)
    # 2. saturation constants from the saturated rate runs (unified r100, r125; 900-3000 s)
    cons = {}
    for t in ("r100_unified", "r125_unified"):
        o_ = ops[t]
        cons[t] = dict(U=o_["usage"], rK=o_["K_per_B"] / o_["kappa_client"], b_sat=o_["batches_per_req"],
                       fh=o_["h2d_tokens_per_req"] / (o_["P_client"] - o_["n_client"]))
    sat = {k: float(np.mean([cons[t][k] for t in cons])) for k in ("U", "rK", "b_sat", "fh")}
    # TTFT0: the low-load TTFT of the rate sweep (r025, r050; both engines)
    sat["ttft0"] = float(np.mean([ops[t]["acc"]["ttft_s"] for t in ops if t[:4] in ("r025", "r050")]))
    out["sat_constants_from_rate_runs"] = cons
    out["sat_constants"] = sat
    print("training: interval model on the rate sweep only (%d intervals, R2 %.5f)" % (len(TR), r2))
    print("   " + ", ".join(f"{k}={v*1e3:.4f}ms" if k in ("d0", "d1", "de", "p0") else f"{k}={v:.4g}" for k, v in c_rate.items()))
    print("saturation constants (r100, r125 unified):", {k: round(v, 4) for k, v in sat.items()})
    # 3. test: the knee pilot (unified, caps 24-128, 0.65 sessions/s, 40 min; none of it used above)
    knee = {}
    tests = {}
    for cap in (48, 64, 96, 128):
        tag = f"knee_n{cap}"
        a, b = ops[tag]["window"]
        ww = _window_workload(tag, a, b)
        p_w = predict(cap=cap, c=c_rate, sat=sat, **{k: ww[k] for k in ("P", "o", "n", "pairs", "kappa", "Z")})
        p_wm = predict(cap=cap, c=c_rate, sat=sat, **{k: ww[k] for k in ("P", "o", "n", "kappa", "Z")})   # pairs ~ n(P-n/2)
        meas = dict(X=ops[tag]["X_client"], B=ops[tag]["B"], K=ops[tag]["K"], t_tok=ops[tag]["t_tok_sum_s"])
        tests[tag] = dict(window=[a, b], workload=ww, pred=p_w, pred_mean_pairs=p_wm, measured=meas)
        print(f"{tag}: window {a:.0f}-{b:.0f} workload P {ww['P']:.0f} o {ww['o']:.1f} n {ww['n']:.0f} pairs/n "
              f"{ww['pairs']/ww['n']:.0f} kappa {ww['kappa']:.0f} Z {ww['Z']:.2f} | pred B {p_w['B_sat']:.1f} (meas "
              f"{meas['B']:.1f}) T {p_w['T_sat']*1e3:.2f} ms X {p_w['X_max']:.3f} (meas {meas['X']:.3f}, "
              f"{(p_w['X_max']/meas['X']-1)*100:+.1f}%) | with pairs ~ n(P-n/2): X {p_wm['X_max']:.3f} "
              f"({(p_wm['X_max']/meas['X']-1)*100:+.1f}%) | t_tok sat {p_w['t_tok_sat']*1e3:.2f} (meas sum/sum "
              f"{meas['t_tok']*1e3:.2f}) ms")
    # the ceiling: caps 96 and 128 measured 4.482 each (closed_loop_s0.csv)
    Xmax_meas = 4.482
    Xmax_pred = float(np.mean([tests[f"knee_n{c}"]["pred"]["X_max"] for c in (96, 128)]))
    # the knee: N* = B_sat (o-1)/o + X_max (TTFT0 + Z), Z from cap 32's window (the cycle KNEE.md uses), B_sat at the ceiling
    a32, b32 = ops["knee_n32"]["window"]
    w32 = _window_workload("knee_n32", a32, b32)
    Bc = float(np.mean([tests[f"knee_n{c}"]["pred"]["B_sat"] for c in (96, 128)]))
    oc = float(np.mean([tests[f"knee_n{c}"]["workload"]["o"] for c in (96, 128)]))
    N_pred = Bc * (oc - 1) / oc + Xmax_pred * (sat["ttft0"] + w32["Z"])
    knee["window_workload"] = dict(X_max_pred=Xmax_pred, X_max_meas=Xmax_meas, X_err=Xmax_pred / Xmax_meas - 1,
                                   B_sat_pred=Bc, Z_cap32=w32["Z"], ttft0=sat["ttft0"], N_star_pred=N_pred,
                                   N_star_meas=36.1, N_err=N_pred / 36.1 - 1,
                                   N_star_pred_ttft_067=Bc * (oc - 1) / oc + Xmax_pred * (0.67 + w32["Z"]))
    print(f"KNEE (window workload): X_max pred {Xmax_pred:.3f} vs 4.482 ({(Xmax_pred/4.482-1)*100:+.1f}%); "
          f"N* pred {N_pred:.1f} vs 36.1 ({(N_pred/36.1-1)*100:+.1f}%) [B_sat {Bc:.1f}, Z(cap 32 window) {w32['Z']:.2f} s, "
          f"TTFT0 {sat['ttft0']:.3f} s; with cap 32's measured TTFT 0.67 s: {knee['window_workload']['N_star_pred_ttft_067']:.1f}]")
    # 4. the same from the trace alone: the sessions each run replayed (load_trees with its own arguments)
    import intervals as iv
    trace = {}
    for cap in (32, 96, 128):
        tag = f"knee_n{cap}"
        d = iv.load(tag)
        args = json.loads(open(d["client"]).readline())["args"]
        tw = _trace_workload(args)
        p_t = predict(cap=cap, c=c_rate, sat=sat, **{k: tw[k] for k in ("P", "o", "n", "pairs", "kappa", "Z")})
        trace[tag] = dict(workload=tw, pred=p_t)
        print(f"{tag} trace workload ({tw['sessions']} sessions, {tw['requests']} requests): P {tw['P']:.0f} o {tw['o']:.1f} "
              f"n {tw['n']:.0f} pairs/n {tw['pairs']/tw['n']:.0f} kappa {tw['kappa']:.0f} Z {tw['Z']:.2f} -> B {p_t['B_sat']:.1f} "
              f"X {p_t['X_max']:.3f}")
    Xt = float(np.mean([trace[f"knee_n{c}"]["pred"]["X_max"] for c in (96, 128)]))
    Bt = float(np.mean([trace[f"knee_n{c}"]["pred"]["B_sat"] for c in (96, 128)]))
    ot = float(np.mean([trace[f"knee_n{c}"]["workload"]["o"] for c in (96, 128)]))
    Zt = trace["knee_n32"]["workload"]["Z"]
    Nt = Bt * (ot - 1) / ot + Xt * (sat["ttft0"] + Zt)
    knee["trace_workload"] = dict(X_max_pred=Xt, X_err=Xt / Xmax_meas - 1, B_sat_pred=Bt, Z_trace_cap32=Zt,
                                  N_star_pred=Nt, N_err=Nt / 36.1 - 1)
    print(f"KNEE (trace workload): X_max pred {Xt:.3f} vs 4.482 ({(Xt/4.482-1)*100:+.1f}%); N* pred {Nt:.1f} vs 36.1 "
          f"({(Nt/36.1-1)*100:+.1f}%) [B_sat {Bt:.1f}, Z(trace, cap 32's 96 sessions) {Zt:.2f} s]")
    # 5. the same with the model fitted on all high-load runs (in sample), for reference
    c_high = coef("high")
    Xh = float(np.mean([predict(cap=c, c=c_high, sat=sat, **{k: tests[f"knee_n{c}"]["workload"][k]
                                                             for k in ("P", "o", "n", "pairs", "kappa", "Z")})["X_max"]
                        for c in (96, 128)]))
    knee["window_workload_high_model"] = dict(X_max_pred=Xh, X_err=Xh / Xmax_meas - 1)
    print(f"(in sample, model fitted on all high-load runs incl. the pilot: X_max {Xh:.3f}, {(Xh/4.482-1)*100:+.1f}%)")
    out["tests"] = tests
    out["trace"] = trace
    out["knee"] = knee
    json.dump(out, open(f"{CAL}/recipe_validation.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    validate()
