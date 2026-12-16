"""Deliverable 2: pure decode step time T(B, K) from decode-only intervals (two consecutive Decode lines, 40 steps,
no Prefill line between; B = generated tokens / 40, K = mean of the two lines' #token). Filters as fit1.py."""
import numpy as np

from common import RUNS, WINDOWS, intervals, load, save_result
from fit1 import huber, ols

rng = np.random.default_rng(0)
BELOW = ["cap_unified_n24", "cap_sglang_hicache_n24", "rate_unified_r025", "rate_sglang_hicache_r025",
         "rate_unified_r050", "rate_sglang_hicache_r050"]


def collect():
    rows = []
    for name in RUNS:
        iv = intervals(load(name))
        m = (iv["B0"] >= 1) & (iv["B1"] >= 1) & (iv["Bbar"] >= 1) & (iv["prun0"] == 0) & (iv["np_"] == 0)
        lo, hi = WINDOWS[name]
        rows.append(dict(B=iv["Bbar"][m], K=iv["Kbar"][m], T=iv["dt"][m] / 40, run=np.array([name] * m.sum()),
                         win=(iv["t_lo"][m] >= lo) & (iv["t_hi"][m] <= hi)))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def fit(D, m, cols=("1", "B", "K"), fn=huber):
    X = np.column_stack([np.ones(m.sum()) if c == "1" else D[c][m] for c in cols])
    b = fn(X, D["T"][m])
    r = D["T"][m] - X @ b
    r2 = 1 - np.sum(r ** 2) / np.sum((D["T"][m] - D["T"][m].mean()) ** 2)
    return b, r, r2


def boot(D, m, names, nb=300, cols=("1", "B", "K")):
    """Cluster bootstrap over runs (intervals within a run are correlated)."""
    out = []
    names = np.array(names)
    for _ in range(nb):
        pick = rng.choice(names, len(names), replace=True)
        idx = np.concatenate([np.flatnonzero(m & (D["run"] == p)) for p in pick])
        X = np.column_stack([np.ones(len(idx)) if c == "1" else D[c][idx] for c in cols])
        out.append(ols(X, D["T"][idx]))
    return np.percentile(np.array(out), [2.5, 97.5], axis=0)


D = collect()
allm = np.ones(len(D["T"]), bool)
res = {"definition": "T = d0 + d1*B + d2*K seconds per decode step; B running requests, K = the Decode line's #token "
                     "(GPU pool tokens in use, not available and not evictable), decode-only intervals of 40 steps",
       "source": "server.log Decode/Prefill lines of all 18 runs (cap sweep n24-n128 x 2 methods, rate sweep r025-r125 "
                 "x 2 methods at cap 48), whole runs; measured, fitted"}
b, r, r2 = fit(D, allm)
ci = boot(D, allm, RUNS)
print(f"pooled Huber: d0 {1e3*b[0]:.3f} ms, d1 {1e6*b[1]:.1f} us, d2 {1e9*b[2]:.2f} ns  R2 {r2:.4f} rmse {1e3*np.sqrt(np.mean(r**2)):.2f} ms "
      f"MAE {1e3*np.mean(np.abs(r)):.2f} ms n {allm.sum()} | run-bootstrap 95% (OLS): d0 {1e3*ci[0,0]:.2f}-{1e3*ci[1,0]:.2f} ms, "
      f"d1 {1e6*ci[0,1]:.0f}-{1e6*ci[1,1]:.0f} us, d2 {1e9*ci[0,2]:.2f}-{1e9*ci[1,2]:.2f} ns")
res["pooled_huber"] = dict(d0_ms=1e3 * b[0], d1_ms_per_req=1e3 * b[1], d2_ns_per_token=1e9 * b[2], R2=r2,
                           rmse_ms=1e3 * np.sqrt(np.mean(r ** 2)), mae_ms=1e3 * np.mean(np.abs(r)), n=int(allm.sum()),
                           kv_read_TBps=163840 / b[2] / 1e12,
                           run_bootstrap_95_ols={"d0_ms": list(1e3 * ci[:, 0]), "d1_ms": list(1e3 * ci[:, 1]),
                                                 "d2_ns": list(1e9 * ci[:, 2])})
bo, ro, r2o = fit(D, allm, fn=ols)
res["pooled_ols"] = dict(d0_ms=1e3 * bo[0], d1_ms_per_req=1e3 * bo[1], d2_ns_per_token=1e9 * bo[2], R2=r2o)
b2, r2_, r22 = fit(D, allm, cols=("1", "K"))
print(f"two-term Huber T = a + b K: a {1e3*b2[0]:.3f} ms, b {1e9*b2[1]:.2f} ns, R2 {r22:.4f}, rmse {1e3*np.sqrt(np.mean(r2_**2)):.2f} ms")
res["two_term_huber_no_B"] = dict(a_ms=1e3 * b2[0], b_ns_per_token=1e9 * b2[1], R2=r22, rmse_ms=1e3 * np.sqrt(np.mean(r2_ ** 2)))
for lab, mm in (("unified", np.array(["unified" in x for x in D["run"]])),
                ("sglang_hicache", np.array(["sglang" in x for x in D["run"]]))):
    bb, rr, rr2 = fit(D, mm)
    print(f"{lab:15s} d0 {1e3*bb[0]:.3f} ms d1 {1e6*bb[1]:.1f} us d2 {1e9*bb[2]:.2f} ns R2 {rr2:.4f} n {mm.sum()}")
    res["by_method_" + lab] = dict(d0_ms=1e3 * bb[0], d1_ms_per_req=1e3 * bb[1], d2_ns_per_token=1e9 * bb[2], R2=rr2,
                                   n=int(mm.sum()))
bel = np.isin(D["run"], BELOW)
bb, rr, rr2 = fit(D, bel)
cib = boot(D, bel, BELOW)
print(f"below-knee runs only ({', '.join(BELOW)}): d0 {1e3*bb[0]:.3f} ms d1 {1e6*bb[1]:.1f} us d2 {1e9*bb[2]:.2f} ns R2 {rr2:.4f} n {bel.sum()}, "
      f"K range {D['K'][bel].min():.0f}-{D['K'][bel].max():.0f}")
res["below_knee_only_huber"] = dict(runs=BELOW, d0_ms=1e3 * bb[0], d1_ms_per_req=1e3 * bb[1], d2_ns_per_token=1e9 * bb[2],
                                    R2=rr2, n=int(bel.sum()), K_max=float(D["K"][bel].max()),
                                    run_bootstrap_95_ols={"d0_ms": list(1e3 * cib[:, 0]), "d2_ns": list(1e9 * cib[:, 2])})
# per run: residual of the pooled model, and d2 refitted with d0, d1 pinned
print(f"\n{'run':26s} {'n':>5s} {'B':>5s} {'K':>8s} {'T ms':>6s} {'resid ms':>8s} {'resid %':>7s} {'d2 pinned':>9s} | window: n, B, K, T, resid ms")
per = {}
for name in RUNS:
    mm = D["run"] == name
    rr = D["T"][mm] - (b[0] + b[1] * D["B"][mm] + b[2] * D["K"][mm])
    y = D["T"][mm] - b[0] - b[1] * D["B"][mm]
    d2p = np.sum(y * D["K"][mm]) / np.sum(D["K"][mm] ** 2)
    w = mm & D["win"]
    rw = D["T"][w] - (b[0] + b[1] * D["B"][w] + b[2] * D["K"][w])
    per[name] = dict(n=int(mm.sum()), B=D["B"][mm].mean(), K=D["K"][mm].mean(), T_ms=1e3 * D["T"][mm].mean(),
                     resid_ms=1e3 * rr.mean(), resid_pct=100 * rr.mean() / D["T"][mm].mean(), d2_pinned_ns=1e9 * d2p,
                     win_n=int(w.sum()), win_B=D["B"][w].mean() if w.any() else None,
                     win_K=D["K"][w].mean() if w.any() else None, win_T_ms=1e3 * D["T"][w].mean() if w.any() else None,
                     win_resid_ms=1e3 * rw.mean() if w.any() else None)
    p = per[name]
    print(f"{name:26s} {p['n']:5d} {p['B']:5.1f} {p['K']:8.0f} {p['T_ms']:6.2f} {p['resid_ms']:8.2f} {p['resid_pct']:7.2f} {p['d2_pinned_ns']:9.2f} | "
          + (f"{p['win_n']:4d} {p['win_B']:5.1f} {p['win_K']:8.0f} {p['win_T_ms']:6.2f} {p['win_resid_ms']:6.2f}" if w.any() else "-"))
res["per_run"] = per
# linearity
print("\nresidual by K bin (pooled Huber):")
kb = []
for lo, hi in ((0, 1e5), (1e5, 2e5), (2e5, 3e5), (3e5, 4e5), (4e5, 5e5), (5e5, 5.5e5), (5.5e5, 6e5)):
    mm = (D["K"] >= lo) & (D["K"] < hi)
    if mm.sum():
        rr = r[mm]
        kb.append(dict(K_lo=lo, K_hi=hi, n=int(mm.sum()), T_ms=1e3 * D["T"][mm].mean(), resid_ms=1e3 * rr.mean(),
                       resid_p50_ms=1e3 * np.median(rr)))
        print(f"  K [{lo:7.0f},{hi:7.0f}) n {mm.sum():5d} T {1e3*D['T'][mm].mean():6.2f} ms resid mean {1e3*rr.mean():6.2f} p50 {1e3*np.median(rr):6.2f}")
print("residual by B bin:")
bbins = []
for lo, hi in ((1, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 32), (32, 65)):
    mm = (D["B"] >= lo) & (D["B"] < hi)
    if mm.sum():
        rr = r[mm]
        bbins.append(dict(B_lo=lo, B_hi=hi, n=int(mm.sum()), K=D["K"][mm].mean(), resid_ms=1e3 * rr.mean()))
        print(f"  B [{lo:2d},{hi:2d}) n {mm.sum():5d} K {D['K'][mm].mean():8.0f} resid mean {1e3*rr.mean():6.2f} p50 {1e3*np.median(rr):6.2f}")
res["linearity_resid_by_K"] = kb
res["linearity_resid_by_B"] = bbins
res["physics"] = {"d2_as_bandwidth_TBps": 163840 / b[2] / 1e12,
                  "weights_read_ms_at_that_bandwidth": 27.57 * 2 ** 30 / (163840 / b[2]) * 1e3,
                  "note": "derived: d2 = 163,840 B / 3.73 TB/s; d0 8.4 ms ~ the 29.6 GB of weights read at the same rate "
                          "(7.9 ms) plus ~0.5 ms; d1 is ~0 (CUDA-graph batch padding to 1,2,4,8,12,16,24,32,...)"}
save_result("decode_model", res)
