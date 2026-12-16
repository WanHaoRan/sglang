"""Deliverable 4: the operating point in saturated windows, and the identity
    1/X = s_pre + o_dec * T(B, K) / B + s_res
s_pre: prefill model seconds over the window's batches / requests; o_dec: decode tokens a request (server log);
T(B, K): the pure decode step (decode.py) at the window's step-weighted B and K; s_res: the rest of the wall time
(idle, stalls, model error) a request. X: requests sent in the window and answered / window length (closed_loop.py's
accounting, client records). Server quantities use the 40-step Decode intervals inside the window."""
import json

import numpy as np

from common import chain_features, client_reqs, intervals, load, save_result

D0, D1, D2 = 8.403e-3, -37.35e-6, 43.95e-9
COEF = {"unified": (8.35e-3, 42.04e-6, 1.4199e-9), "sglang_hicache": (21.05e-3, 39.86e-6, 1.4315e-9)}
POOL = 593984
# (run, window lo-hi s from the client's start, label, source of the window)
WIN = [
    ("cap_unified_n24", 300, 1080, "below knee", "KNEE.md 2"),
    ("rate_unified_r050", 900, 3000, "near knee", "rate README"),
    ("cap_unified_n48", 360, 1860, "ceiling", "KNEE.md 2"),
    ("rate_unified_r075", 900, 3000, "ceiling", "rate README"),
    ("rate_unified_r100", 900, 3000, "ceiling", "rate README"),
    ("rate_unified_r125", 900, 3000, "ceiling", "rate README"),
    ("cap_unified_n96", 420, 1800, "past knee, minutes 7-30", "KNEE.md 2-3"),
    ("cap_unified_n96", 1800, 6360, "past knee, minutes 30-106 (reads refused)", "KNEE.md 2-3"),
    ("cap_unified_n128", 480, 1800, "past knee, minutes 8-30", "KNEE.md 2"),
    ("cap_unified_n128", 1800, 10200, "past knee, minutes 30-170 (reads refused)", "KNEE.md 2"),
    ("cap_sglang_hicache_n24", 300, 1080, "below knee", "KNEE.md 2"),
    ("rate_sglang_hicache_r050", 900, 3000, "near knee", "rate README"),
    ("cap_sglang_hicache_n48", 360, 5160, "saturated", "KNEE.md 2"),
    ("cap_sglang_hicache_n96", 420, 10200, "saturated", "KNEE.md 2"),
    ("cap_sglang_hicache_n128", 480, 10200, "saturated", "KNEE.md 2"),
    ("rate_sglang_hicache_r075", 900, 3000, "saturated", "rate README"),
    ("rate_sglang_hicache_r100", 900, 3000, "saturated", "rate README"),
    ("rate_sglang_hicache_r125", 900, 3000, "saturated", "rate README"),
]
cache = {}
rows = []
hdr = (f"{'run':24s} {'window':>11s} {'X':>6s} {'Xpred':>6s} {'err%':>5s} {'B':>5s} {'K':>7s} {'K/B':>6s} {'u':>5s} "
       f"{'T ms':>6s} {'step':>6s} {'pre%':>5s} {'res%':>5s} {'o':>5s} {'odec':>5s} {'n srv':>6s} {'n cli':>6s} "
       f"{'P':>6s} {'s_pre':>6s} {'o*T/B':>6s} {'s_res':>6s} {'bat/r':>5s} {'live':>5s}")
print(hdr)
for name, lo, hi, label, src in WIN:
    if name not in cache:
        d = load(name)
        iv = intervals(d)
        pairs, amb, cont, ctx = chain_features(d["pre"])
        cache[name] = (d, iv, pairs)
    d, iv, pairs = cache[name]
    meth = "unified" if "unified" in name else "sglang_hicache"
    p0, p1, p2 = COEF[meth]
    m = (iv["t_lo"] >= lo) & (iv["t_hi"] <= hi)
    W = iv["dt"][m].sum()
    nint = m.sum()
    tok = iv["tok"][m].sum()
    B = tok / (40 * nint)
    K = iv["Kbar"][m].mean()
    u = iv["u1"][m].mean()
    T = D0 + D1 * B + D2 * K
    t_dec = 40 * nint * T
    # prefill batches inside the covered intervals
    tp = d["pre"][:, 0] - d["t0"]
    lo_c, hi_c = iv["t_lo"][m].min(), iv["t_hi"][m].max()
    pm = (tp > lo_c) & (tp <= hi_c)
    pre = d["pre"][pm]
    t_pre = p0 * pm.sum() + p1 * pre[:, 2].sum() + p2 * pairs[pm].sum()
    t_res = W - t_dec - t_pre
    # client
    c = client_reqs(d)
    cm = (c["t_send"] >= lo) & (c["t_send"] < hi)
    X = cm.sum() / (hi - lo)
    R = X * W            # requests the covered time answers at the measured rate
    o = c["out"][cm].mean()
    P = c["prompt"][cm].mean()
    n_cli = (c["prompt"][cm] - c["cached"][cm]).mean()
    n_srv = pre[:, 2].sum() / R
    lanes = d["c_lanes"]
    lm = (lanes[:, 0] >= lo) & (lanes[:, 0] <= hi)
    live = lanes[lm, 1].mean() if lm.any() else float("nan")
    s_pre, s_dec, s_res = t_pre / R, t_dec / R, t_res / R
    o_dec = tok / R
    Xpred = 1.0 / (s_pre + s_dec)
    row = dict(run=name, window=[lo, hi], label=label, window_source=src, X_measured=X, X_pred_no_residual=Xpred,
               X_err_pct=100 * (Xpred / X - 1), requests=int(cm.sum()), B=B, K=K, K_over_B=K / B, usage=u,
               K_over_pool=K / POOL, T_pure_ms=1e3 * T, step_effective_ms=1e3 * W / (40 * nint),
               prefill_share=t_pre / W, decode_share=t_dec / W, residual_share=t_res / W, o_client=o,
               o_dec_server=o_dec, n_uncached_server=n_srv, n_uncached_client=n_cli, P_client=P,
               pairs_per_request=pairs[pm].sum() / R, batches_per_request=pm.sum() / R, s_pre=s_pre,
               decode_s_per_request=s_dec, s_res=s_res, inv_X=1 / X, live_sessions=live,
               coefficients=dict(decode=[D0, D1, D2], prefill=[p0, p1, p2]))
    rows.append(row)
    print(f"{name:24s} {lo:5d}-{hi:5d} {X:6.3f} {Xpred:6.3f} {row['X_err_pct']:5.1f} {B:5.1f} {K:7.0f} {K/B:6.0f} {u:5.2f} "
          f"{1e3*T:6.2f} {1e3*W/(40*nint):6.2f} {100*t_pre/W:5.1f} {100*t_res/W:5.1f} {o:5.1f} {o_dec:5.1f} {n_srv:6.0f} "
          f"{n_cli:6.0f} {P:6.0f} {s_pre:6.3f} {s_dec:6.3f} {s_res:6.3f} {pm.sum()/R:5.2f} {live:5.1f}")
save_result("saturation", {"identity": "1/X = s_pre + o_dec*T(B,K)/B + s_res; X_pred_no_residual = 1/(s_pre + o_dec*T/B)",
                           "source": "server.log Decode/Prefill lines and client.jsonl of each run, windows as listed; "
                                     "measured (X, B, K, usage, o, n, P), derived (T, s_pre, shares)",
                           "rows": rows})
