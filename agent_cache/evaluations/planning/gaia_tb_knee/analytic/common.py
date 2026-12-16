"""Shared pieces of the closed-form knee estimate: the calibrated H200 models, the per-request arrays, the request-mix
statistics, the closed form, and result.json bookkeeping (written as we go, so a reboot loses nothing).

Model constants (tags: measured = read from the logs; derived = fitted or computed from measured values):
  14B  calibration cal14b/result.json: decode Huber on 11,551 decode-only intervals of 18 runs (d0, d1, d2), prefill
       interval excess, unified (p0, p1, p2); pool 593,984 and host 976,576 tokens (server logs, measured).
       Pool usage at saturation u 0.962 and rK = (K/B) / kappa_client 1.015: measured here (check_rk14.py) in unified's
       four saturated windows (cap 48: u 0.962, rK 1.011; r075/r100/r125: u 0.964/0.961/0.962, rK 1.014/1.016/1.021).
       The calibration's recipe took u 0.96 and rK 1 (K = B kappa).
       Prefill batches a request at the ceiling beta 0.58 (measured by the calibration, 0.56-0.58); no exposed h2d term.
  30B  calibration cal30b/result.json and fit_final.json ("high" fit): T(B,K) = d0 + d1 B + d2 K + de (1 - 0.85^B);
       prefill p0/p1/p2; exposed host-to-GPU load h 0.104 us a token over fh 0.976 of the cached prefix;
       U 0.966, rK 1.0195, b_sat 0.553 (rate sweep r100/r125, measured by the calibration); TTFT0 0.07 s.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULT = os.path.join(HERE, "result.json")
CAL14 = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal14b/result.json"
CAL30 = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/fit_final.json"


def _models():
    r14 = json.load(open(CAL14))
    dec = r14["decode_model"]["pooled_huber"]
    pre = r14["prefill_model"]["B_interval_excess"]["unified unambiguous Huber"]
    c30 = json.load(open(CAL30))["fits"]["high"]["coef"]
    return {
        "14B": dict(name="Qwen3-14B", pool=593984, host=976576, maxrun=64, u=0.962, rK=1.015,
                    d0=dec["d0_ms"] * 1e-3, d1=dec["d1_ms_per_req"] * 1e-3, d2=dec["d2_ns_per_token"] * 1e-9,
                    de=0.0, q=0.85, p0=pre["p0_ms"] * 1e-3, p1=pre["p1_us"] * 1e-6, p2=pre["p2_ns"] * 1e-9,
                    beta=0.58, h=0.0, fh=0.0, ttft_res=0.025,
                    swe_below=dict(cap=24, ttft=0.38, source="KNEE.md 2: unified cap 24, window 300-1080 s")),
        "30B": dict(name="Qwen3-30B-A3B-Instruct-2507", pool=668096, host=1627648, maxrun=64, u=0.966, rK=1.0195,
                    d0=c30["d0"], d1=c30["d1"], d2=c30["d2"], de=c30["de"], q=0.85, p0=c30["p0"], p1=c30["p1"],
                    p2=c30["p2"], beta=0.553, h=c30["h_unified"], fh=0.976, ttft_res=0.025,
                    swe_below=dict(cap=32, ttft=0.67, source="results/eval_qwen3_30b_knee/README.md 3: cap 32, 300-900 s")),
    }


MODELS = _models()
TRACE_NAMES = {"swebench": "FreeInference SWE-bench", "gaia": "GAIA (OpenHands)", "tb": "Terminal-Bench 2.0 (Terminus-2)"}
GAP_CAP = 1200.0


def load_arrays(name):
    z = np.load(os.path.join(HERE, f"arrays_{name}.npz"))
    A = {k: z[k] for k in z.files}
    A["n"] = A["P"] - 64 * ((16 * A["lcp"]) // 64)             # uncached, infinite cache at 64-token pages
    A["think"] = np.where(A["k"] == 0, 0.0, np.minimum(A["wait"], GAP_CAP))
    A["ns"] = int(A["sess"].max()) + 1
    A["start"] = np.flatnonzero(A["k"] == 0)                     # first request of each session, in session order
    A["count"] = np.diff(np.append(A["start"], len(A["P"])))
    return A


def mix(P, n, o, think, first=None):
    """Request-weighted inputs of the closed form for a set of requests."""
    P, n, o, think = (np.asarray(x, float) for x in (P, n, o, think))
    c = P - n
    out = dict(requests=int(len(P)), P=float(P.mean()), o=float(o.mean()), n=float(n.mean()),
               pairs=float(np.mean(n * c + 0.5 * n * n)), kappa=float(np.sum(o * (P + o / 2)) / np.sum(o)),
               think=float(think.mean()), cached=float(c.mean()))
    if first is not None:
        out["first_share"] = float(np.mean(first))
    return out


def mix_of_sessions(A, K=None):
    """Inputs over every request of the first K sessions (all kept sessions when K is None)."""
    m = A["sess"] < (K if K else A["ns"])
    return mix(A["P"][m], A["n"][m], A["o"][m], A["think"][m], A["k"][m] == 0)


# ------------------------------------------------------------------------------------------------ the closed form ---
def T_step(M, B, K):
    """Pure decode step (s) with B running requests holding K tokens of KV."""
    return M["d0"] + M["d1"] * B + M["d2"] * K + M["de"] * (1.0 - M["q"] ** B)


def s_pre(M, x, beta):
    """Prefill seconds a request: beta batches, its uncached tokens, their attention pairs."""
    return beta * M["p0"] + M["p1"] * x["n"] + M["p2"] * x["pairs"]


def h2d(M, x):
    return M["h"] * M["fh"] * (x["P"] - x["n"])


def ceiling(M, x, u=None, rK=None, beta=None, dscale=1.0, pscale=1.0):
    """Saturation: B_sat = min(64, u pool / (rK (kappa - dS))); X_max = 1 / (prefill + h2d + o T(B_sat, K_read) / B_sat).
    dS (x["dS"], default 0): prefix tokens a running request shares with the other running requests beyond what
    SWE-bench's sessions share (where rK was measured); the pool holds them once, but a decode step reads every
    request's whole context (measured on the 14B GAIA flight: flight_decode_*.json), so K_read = rK kappa B."""
    u = M["u"] if u is None else u
    rK = M["rK"] if rK is None else rK
    beta = M["beta"] if beta is None else beta
    dS = x.get("dS", 0.0)
    B = min(M["maxrun"], u * M["pool"] / (rK * (x["kappa"] - dS)))
    K = rK * x["kappa"] * B
    T = dscale * T_step(M, B, K)
    pre = pscale * s_pre(M, x, beta)
    hd = h2d(M, x)
    dec = x["o"] * T / B
    X = 1.0 / (pre + hd + dec)
    return dict(B_sat=B, K_sat=K, K_pool=rK * (x["kappa"] - dS) * B, T_ms=1e3 * T, prefill_s=pre, h2d_s=hd, decode_s=dec,
                X_max=X, t_tok_ms=1e3 * B / (x["o"] * X), pool_bound=bool(B < M["maxrun"]))


def t_tok_below(M, x, B, rK=None, dscale=1.0, pscale=1.0):
    """Client decode time a token with B decoding (below the knee, each prefill its own batch)."""
    rK = M["rK"] if rK is None else rK
    return dscale * T_step(M, B, rK * x["kappa"] * B) + B * (pscale * s_pre(M, x, 1.0) + h2d(M, x)) / x["o"]


def ttft_own(M, x, t_tok, pscale=1.0):
    """TTFT with no queueing: the request's own prefill (one batch), its host load, half a step (the running step it
    waits for) and 10 ms of client remainder; at low load this is the measured prefill + 20-30 ms (cal14b ttft_check)."""
    return pscale * s_pre(M, x, 1.0) + h2d(M, x) + 0.5 * t_tok + 0.010


B_KNEE = 0.95   # the batch just below the knee over the pool-bound batch of the same window's mix (SWE-bench, measured
                # B: 17.37 at the 14B's cap 24 and 19.05 at the 30B's cap 32, against B_sat 18.3 and 20.2: 0.949, 0.943)


def knee(M, x_sat, x_cyc=None, ttft=None, swe_ref=None, b_knee=None, **kw):
    """N* = X_max x cycle, cycle = TTFT + (o - 1) t_tok(B_knee) + think, as KNEE.md: the ceiling times the cycle just
    below the knee, whose batch B_knee = b_knee x B_sat of the cycle's mix (b_knee 0.95, SWE-bench; 1 = the pool-bound
    batch itself) and t_tok(B) = T(B, rK kappa B) + B (prefill + h2d) / o (other requests' prefills interleave).
    x_sat: the mix that sets the ceiling; x_cyc: the mix of the cycle (default x_sat). ttft: 'own' (no queueing),
    'swe' (SWE-bench's below-knee TTFT plus the extra own prefill of this mix over SWE-bench's, swe_ref = that mix),
    or a number."""
    x_cyc = x_cyc or x_sat
    b_knee = B_KNEE if b_knee is None else b_knee
    c = ceiling(M, x_sat, **kw)
    # the knee's batch in the cycle's mix (its kappa may differ from the ceiling mix's)
    ksub = {k: v for k, v in kw.items() if k in ("u", "rK", "beta", "dscale", "pscale")}
    cc = ceiling(M, x_cyc, **ksub)
    Bk = b_knee * cc["B_sat"]
    tt = t_tok_below(M, x_cyc, Bk, rK=kw.get("rK"), dscale=kw.get("dscale", 1.0), pscale=kw.get("pscale", 1.0))
    pscale = kw.get("pscale", 1.0)
    own = ttft_own(M, x_cyc, tt, pscale)
    if ttft is None or ttft == "own":
        T0 = own
    elif ttft == "swe":
        own_ref = pscale * s_pre(M, swe_ref, 1.0) + h2d(M, swe_ref)
        T0 = M["swe_below"]["ttft"] + (pscale * s_pre(M, x_cyc, 1.0) + h2d(M, x_cyc) - own_ref)
    else:
        T0 = float(ttft)
    dec = (x_cyc["o"] - 1) * tt
    cyc = T0 + dec + x_cyc["think"]
    return dict(**c, cycle_t_tok_ms=1e3 * tt, ttft_s=T0, ttft_own_s=own, decode_s_cycle=dec, think_s=x_cyc["think"],
                cycle_s=cyc, N_star=c["X_max"] * cyc, B_knee=Bk, b_knee=b_knee)


# ------------------------------------------------------------------------------------------------ bookkeeping -------
def save(key, value):
    """Merge one top-level key into result.json (atomic replace)."""
    R = json.load(open(RESULT)) if os.path.exists(RESULT) else {}
    R[key] = value
    tmp = RESULT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, default=float)
    os.replace(tmp, RESULT)


def r(x, nd=3):
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, nd) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), nd)
    if isinstance(x, np.integer):
        return int(x)
    return x


# ------------------------------------------------------------------------- prefixes shared across sessions -------
def delta_shared(trace, B):
    """Extra shared prefix tokens a running request has with the others (this trace minus SWE-bench, at a group of B
    running sessions; shared_prefix.json, linear between its group sizes)."""
    S = json.load(open(os.path.join(HERE, "shared_prefix.json")))

    def at(tr):
        g = S[tr]["by_group_size"]
        bs = sorted(int(b) for b in g)
        vals = [g[str(b)]["shared_tokens_per_session"] for b in bs]
        return float(np.interp(B, bs, vals))
    return 0.0 if trace == "swebench" else at(trace) - at("swebench")
