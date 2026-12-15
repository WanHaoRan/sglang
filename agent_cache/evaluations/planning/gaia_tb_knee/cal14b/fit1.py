"""Fits of the decode-interval model.

A: decode-only intervals (no prefill batch between the two Decode lines): dt/40 = d0 + d1*B + d2*K
B: all intervals: dt = 40*(d0 + d1*B + d2*K) + p0*nprefill + p1*new + p2*pairs
Filters: B at both ends >= 1, mean B >= 1, no prefill line inside with #running-req 0.
"""
import sys

import numpy as np

from common import RUNS, WINDOWS, intervals, load


def ols(X, y, w=None):
    if w is None:
        w = np.ones(len(y))
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def huber(X, y, c=1.345, it=50):
    beta = ols(X, y)
    for _ in range(it):
        r = y - X @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        u = np.abs(r) / (c * s)
        w = np.where(u <= 1, 1.0, 1.0 / u)
        nb = ols(X, y, w)
        if np.allclose(nb, beta, rtol=1e-7, atol=1e-12):
            break
        beta = nb
    return beta


def stats(X, y, beta):
    r = y - X @ beta
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(r ** 2) / ss
    return r, r2


def collect(names, window_only=False):
    rows = []
    for name in names:
        d = load(name)
        iv = intervals(d)
        m = (iv["B0"] >= 1) & (iv["B1"] >= 1) & (iv["Bbar"] >= 1) & (iv["prun0"] == 0)
        if window_only:
            lo, hi = WINDOWS[name]
            m &= (iv["t_lo"] >= lo) & (iv["t_hi"] <= hi)
        sub = {k: v[m] for k, v in iv.items()}
        sub["run"] = np.array([name] * m.sum())
        rows.append(sub)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def main():
    window_only = "--window" in sys.argv
    D = collect(RUNS, window_only)
    n = len(D["dt"])
    print(f"intervals: {n} ({'windows only' if window_only else 'whole runs'})")
    # ---- A: decode-only
    a = D["np_"] == 0
    XA = np.column_stack([np.ones(a.sum()), D["Bbar"][a], D["Kbar"][a]])
    yA = D["dt"][a] / 40
    for lab, fn in (("OLS", ols), ("Huber", huber)):
        b = fn(XA, yA)
        r, r2 = stats(XA, yA, b)
        print(f"A {lab:5s}: d0 {1e3 * b[0]:.3f} ms, d1 {1e6 * b[1]:.2f} us/req, d2 {1e9 * b[2]:.2f} ns/token "
              f"(= {163840 / b[2] / 1e12:.2f} TB/s KV), R2 {r2:.4f}, rmse {1e3 * np.sqrt(np.mean(r ** 2)):.2f} ms, "
              f"resid p5/p50/p95 {1e3 * np.percentile(r, 5):.2f}/{1e3 * np.percentile(r, 50):.2f}/"
              f"{1e3 * np.percentile(r, 95):.2f} ms, n {a.sum()}")
    bA = huber(XA, yA)
    # by run: residual mean with pooled A
    print("A by run (Huber pooled): mean resid ms, and per-run OLS fit")
    for name in RUNS:
        mm = D["run"][a] == name
        if mm.sum() < 20:
            continue
        r = yA[mm] - XA[mm] @ bA
        try:
            br = ols(XA[mm], yA[mm])
        except Exception:
            br = [np.nan] * 3
        print(f"  {name:28s} n {mm.sum():5d} B {XA[mm, 1].mean():5.1f} K {XA[mm, 2].mean():8.0f} "
              f"resid {1e3 * r.mean():6.2f} ms (p50 {1e3 * np.median(r):6.2f}) | own fit d0 {1e3 * br[0]:6.2f} "
              f"d1 {1e6 * br[1]:7.1f} d2 {1e9 * br[2]:6.2f}")
    # ---- B: all intervals
    XB = np.column_stack([40 * np.ones(n), 40 * D["Bbar"], 40 * D["Kbar"], D["np_"], D["pnew"], D["ppairs"]])
    yB = D["dt"]
    for lab, fn in (("OLS", ols), ("Huber", huber)):
        b = fn(XB, yB)
        r, r2 = stats(XB, yB, b)
        print(f"B {lab:5s}: d0 {1e3 * b[0]:.3f} ms, d1 {1e6 * b[1]:.2f} us, d2 {1e9 * b[2]:.2f} ns | p0 {1e3 * b[3]:.2f} "
              f"ms/batch, p1 {1e6 * b[4]:.2f} us/tok, p2 {1e12 * b[5]:.1f} ps/pair ; R2 {r2:.4f} rmse "
              f"{1e3 * np.sqrt(np.mean(r ** 2)):.1f} ms resid p5/50/95 {1e3 * np.percentile(r, 5):.1f}/"
              f"{1e3 * np.percentile(r, 50):.1f}/{1e3 * np.percentile(r, 95):.1f} ms; rel |r|/dt p50 "
              f"{np.median(np.abs(r) / yB):.3f}")
    bB = huber(XB, yB)
    print("B by run (Huber pooled): mean and median resid (ms per interval) and resid/dt")
    for name in RUNS:
        mm = D["run"] == name
        if mm.sum() < 20:
            continue
        r = yB[mm] - XB[mm] @ bB
        print(f"  {name:28s} n {mm.sum():5d} dt {1e3 * yB[mm].mean():7.0f} ms resid mean {1e3 * r.mean():7.1f} p50 "
              f"{1e3 * np.median(r):6.1f} ; sum resid/sum dt {r.sum() / yB[mm].sum():6.3f}")
    np.save("fitB_huber.npy", bB)
    np.save("fitA_huber.npy", bA)


if __name__ == "__main__":
    main()
