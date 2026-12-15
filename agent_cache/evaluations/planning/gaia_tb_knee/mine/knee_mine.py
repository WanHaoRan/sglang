"""My own closed-form knee check (the third view next to the workflow's two), from the coefficients the interrupted
calibration attempts had fitted (cal30b/model.py COEF_HIGH; cal14b decode-only Huber fit and unified prefill fit),
the trace inputs of trace_inputs.json, and the measured SWE-bench anchors. Anchored version: X scaled by the measured
SWE-bench ceiling over the model's SWE-bench value, so the model's error on SWE-bench cancels."""
import json

T = json.load(open("trace_inputs.json"))
M = {
    "30B": dict(pool=668096, u=0.966, step=lambda B, K: 2.9769e-3 + 0.0060e-3 * B + 0.0254e-6 * K + 4.3284e-3 * (1 - 0.85 ** B),
                p0=16.7169e-3, p1=11.8695e-6, p2=1.346969e-9, X_swe=4.482, cyc_swe=8.06, ttft_below=0.67, tt_ratio=0.97,
                ratio=1.77, host=1627648),
    "14B": dict(pool=593984, u=0.97, step=lambda B, K: 8.403e-3 - 0.0374e-3 * B + 43.95e-9 * K,
                p0=8.5e-3, p1=41.5e-6, p2=1.42e-9, X_swe=2.847, cyc_swe=9.09, ttft_below=0.38, tt_ratio=0.97,
                ratio=1.85, host=976576),
}
KAPPA_WINDOW = 29.7e3 / T["swe"]["whole"]["kappa"]   # measured K/B at the 30B's cap 48 over the trace's kappa (0.93)


def point(m, t, batches_per_req):
    kappa = t["kappa"] * KAPPA_WINDOW
    K = m["u"] * m["pool"]
    B = min(64.0, K / kappa)
    step = m["step"](B, K)
    n, P, o = t["n"], t["P"], t["o"]
    prefix = P - n
    pre = m["p0"] * batches_per_req + m["p1"] * n + m["p2"] * (n * prefix + 0.5 * n * n)
    dec = o * step / B
    X = 1.0 / (pre + dec)
    share = pre / (pre + dec)
    t_tok = step / (1 - share) * m["tt_ratio"]
    return dict(B=B, step_ms=1e3 * step, pre_ms=1e3 * pre, dec_ms=1e3 * dec, X=X, prefill_share=share, t_tok_ms=1e3 * t_tok)


rows = []
for model, m in M.items():
    swe = point(m, T["swe"]["whole"], 0.56)
    anchor = m["X_swe"] / swe["X"]
    print(f"{model} SWE-bench model: B {swe['B']:.1f} step {swe['step_ms']:.1f} ms prefill {swe['pre_ms']:.0f} ms decode "
          f"{swe['dec_ms']:.0f} ms X {swe['X']:.3f} (measured ceiling {m['X_swe']}; anchor x{anchor:.3f}) t_tok {swe['t_tok_ms']:.1f} ms")
    for col, kn in (("gaia", 6), ("tb", 3)):
        t = T[col]["whole"]
        for bpr in (0.56, 1.0):
            p = point(m, t, bpr)
            ttft = m["ttft_below"] + max(0.0, p["pre_ms"] - swe["pre_ms"]) / 1e3
            cycle = ttft + (t["o"] - 1) * p["t_tok_ms"] / 1e3 + t["think_all"]
            for name, X in (("model", p["X"]), ("anchored", p["X"] * anchor)):
                N = X * cycle
                rows.append(dict(cell=f"{model}_{col}", batches_per_req=bpr, how=name, X=X, B=p["B"], cycle=cycle, N=N,
                                 cap_raw=m["ratio"] * N, capacity=X / t["req_per_session"]))
                print(f"  {model}_{col} bpr {bpr:.2f} {name:8s}: B {p['B']:.1f} prefill {p['pre_ms']:.0f} ms decode {p['dec_ms']:.0f} ms "
                      f"X {X:.3f} t_tok {p['t_tok_ms']:.1f} ms cycle {cycle:.1f} s N* {N:.1f} cap_raw {m['ratio'] * N:.1f} "
                      f"capacity {X / t['req_per_session']:.4f}/s")
    held = {c: T[c]["held"]["30ms"] for c in ("swe", "gaia", "tb")}
    print(f"  held a session at replay pace (30 ms): " + ", ".join(f"{c} {v:,.0f}" for c, v in held.items())
          + f"; GPU+host {m['pool'] + m['host']:,}")
json.dump(rows, open("knee_mine.json", "w"), indent=1)
