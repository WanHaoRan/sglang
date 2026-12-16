"""Interval model with chain-corrected prefill attention work.

For each decode interval: dt = 40*(d0 + d1*B + d2*K) + sum over its prefill batches of (p0 + p1*new + p2*pairs_true).
1) Fixed coefficients (decode from decode-only intervals, prefill from continuation chunks): residual by run.
2) Free fit of p0, p1, p2 on the decode-pinned excess, per engine, using intervals whose batches are unambiguous.
"""
import numpy as np

from common import RUNS, WINDOWS, add_events, chain_features, intervals, load
from fit1 import huber, ols

D0, D1, D2 = 8.403e-3, -37.4e-6, 43.95e-9      # model A, pooled Huber (fit2.py)
P0, P1, P2 = 19.8e-3, 40.3e-6, 1.421e-9        # continuation chunks, pooled Huber (chunks2.py)


def collect():
    out = []
    for name in RUNS:
        d = load(name)
        iv = add_events(d, intervals(d))
        pairs, amb, cont, ctx = chain_features(d["pre"])
        tp = d["pre"][:, 0] - d["t0"]
        td = d["dec"][:, 0] - d["t0"]
        idx = np.searchsorted(tp, td, side="right")
        n = len(iv["dt"])
        iv["pairs2"] = np.zeros(n)
        iv["amb"] = np.zeros(n)
        iv["ncont"] = np.zeros(n)
        for j in range(n):
            a, b = idx[j], idx[j + 1]
            if b > a:
                iv["pairs2"][j] = pairs[a:b].sum()
                iv["amb"][j] = amb[a:b].max()
                iv["ncont"][j] = cont[a:b].sum()
        m = (iv["B0"] >= 1) & (iv["B1"] >= 1) & (iv["Bbar"] >= 1) & (iv["prun0"] == 0)
        sub = {k: v[m] for k, v in iv.items()}
        lo, hi = WINDOWS[name]
        sub["inwin"] = (sub["t_lo"] >= lo) & (sub["t_hi"] <= hi)
        sub["run"] = np.array([name] * m.sum())
        out.append(sub)
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def main():
    D = collect()
    dec = 40 * (D0 + D1 * D["Bbar"] + D2 * D["Kbar"])
    pf = P0 * D["np_"] + P1 * D["pnew"] + P2 * D["pairs2"]
    r = D["dt"] - dec - pf
    print("1) fixed coefficients: residual = dt - decode model - prefill model (whole runs | run windows)")
    print(f"{'run':28s} {'n':>5s} {'sum dt s':>9s} {'decode%':>8s} {'prefill%':>8s} {'resid%':>7s} {'p50 ms':>7s} | "
          f"{'win n':>5s} {'decode%':>8s} {'prefill%':>8s} {'resid%':>7s} {'p50 ms':>7s}")
    for name in RUNS:
        m = D["run"] == name
        w = m & D["inwin"]
        s, sw = D["dt"][m].sum(), D["dt"][w].sum()
        print(f"{name:28s} {m.sum():5d} {s:9.0f} {100 * dec[m].sum() / s:8.1f} {100 * pf[m].sum() / s:8.1f} "
              f"{100 * r[m].sum() / s:7.1f} {1e3 * np.median(r[m]):7.1f} | {w.sum():5d} "
              f"{100 * dec[w].sum() / max(sw, 1e-9):8.1f} {100 * pf[w].sum() / max(sw, 1e-9):8.1f} "
              f"{100 * r[w].sum() / max(sw, 1e-9):7.1f} {1e3 * np.median(r[w]) if w.any() else 0:7.1f}")
    print("\n2) free prefill fit on y = dt - decode model, intervals with prefill, unambiguous batches only (amb < 1)")
    y = D["dt"] - dec
    is_u = np.array(["unified" in x for x in D["run"]])
    p = D["np_"] > 0
    for lab, mm in (("pooled", p), ("unified", p & is_u), ("sglang_hicache", p & ~is_u),
                    ("pooled unamb", p & (D["amb"] < 1)), ("unified unamb", p & is_u & (D["amb"] < 1)),
                    ("sglang unamb", p & ~is_u & (D["amb"] < 1)),
                    ("unified single-seq only", p & is_u & (D["amb"] == 0)),
                    ("rate r025 both", p & np.array(["r025" in x for x in D["run"]]))):
        X = np.column_stack([D["np_"][mm], D["pnew"][mm], D["pairs2"][mm]])
        for fl, fn in (("Huber", huber), ("OLS", ols)):
            b = fn(X, y[mm])
            rr = y[mm] - X @ b
            print(f"  {lab:24s} {fl:5s} n {mm.sum():5d} p0 {1e3 * b[0]:6.2f} ms p1 {1e6 * b[1]:6.2f} us p2 "
                  f"{1e12 * b[2]:7.1f} ps | rmse {1e3 * np.sqrt(np.mean(rr ** 2)):6.1f} ms sum r/sum y "
                  f"{rr.sum() / y[mm].sum():+.3f}")
    np.savez("intervals_all.npz", **{k: v for k, v in D.items() if k != "run"}, run=D["run"].astype(str))


if __name__ == "__main__":
    main()
