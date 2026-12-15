"""Two-stage fit: decode coefficients from decode-only intervals (model A), then the prefill excess
y = dt - 40*(d0 + d1*B + d2*K) regressed on prefill features, per engine and pooled, with and without h2d tokens.
Also binned excess per new token against cached length (single-seq batches' intervals)."""
import sys

import numpy as np

from common import RUNS, WINDOWS, add_events, intervals, load
from fit1 import huber, ols

np.set_printoptions(linewidth=200)


def collect(names):
    rows = []
    for name in names:
        d = load(name)
        iv = add_events(d, intervals(d))
        m = (iv["B0"] >= 1) & (iv["B1"] >= 1) & (iv["Bbar"] >= 1) & (iv["prun0"] == 0)
        sub = {k: v[m] for k, v in iv.items()}
        sub["run"] = np.array([name] * m.sum())
        lo, hi = WINDOWS[name]
        sub["inwin"] = (sub["t_lo"] >= lo) & (sub["t_hi"] <= hi)
        rows.append(sub)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def fitA(D, mask):
    a = mask & (D["np_"] == 0)
    X = np.column_stack([np.ones(a.sum()), D["Bbar"][a], D["Kbar"][a]])
    return huber(X, D["dt"][a] / 40), a.sum()


def report(lab, X, y, cols, fn=huber):
    b = fn(X, y)
    r = y - X @ b
    r2 = 1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2)
    parts = []
    for c, v in zip(cols, b):
        if c == "p0":
            parts.append(f"p0 {1e3 * v:6.2f} ms/batch")
        elif c == "pseq":
            parts.append(f"pseq {1e3 * v:6.2f} ms/seq")
        elif c == "p1":
            parts.append(f"p1 {1e6 * v:6.2f} us/tok")
        elif c == "p2":
            parts.append(f"p2 {1e12 * v:7.1f} ps/pair")
        elif c == "h2d":
            parts.append(f"h2d {1e9 * v:6.2f} ns/tok")
        elif c == "c":
            parts.append(f"c {1e3 * v:6.2f} ms")
    print(f"  {lab:44s} {' | '.join(parts)} ; R2 {r2:.3f} rmse {1e3 * np.sqrt(np.mean(r ** 2)):6.1f} ms "
          f"sum r/sum y {r.sum() / y.sum():+.3f} n {len(y)}")
    return b


def main():
    D = collect(RUNS)
    is_u = np.array([("unified" in r) for r in D["run"]])
    allm = np.ones(len(D["dt"]), bool)
    for lab, mm in (("pooled", allm), ("unified", is_u), ("sglang_hicache", ~is_u)):
        bA, na = fitA(D, mm)
        print(f"{lab}: A (Huber) d0 {1e3 * bA[0]:.3f} ms d1 {1e6 * bA[1]:.1f} us d2 {1e9 * bA[2]:.2f} ns (n {na})")
    bA, _ = fitA(D, allm)
    dec = 40 * (bA[0] + bA[1] * D["Bbar"] + bA[2] * D["Kbar"])
    y = D["dt"] - dec
    p = D["np_"] > 0
    print("\nPrefill excess fits (decode pinned to pooled A):")
    for lab, mm in (("pooled", p), ("unified", p & is_u), ("sglang_hicache", p & ~is_u),
                    ("pooled, windows", p & D["inwin"]), ("unified, windows", p & is_u & D["inwin"]),
                    ("sglang_hicache, windows", p & ~is_u & D["inwin"])):
        X3 = np.column_stack([D["np_"][mm], D["pnew"][mm], D["ppairs"][mm]])
        report(lab + " [p0 p1 p2] Huber", X3, y[mm], ["p0", "p1", "p2"])
        report(lab + " [p0 p1 p2] OLS", X3, y[mm], ["p0", "p1", "p2"], ols)
        X4 = np.column_stack([D["np_"][mm], D["pnew"][mm], D["ppairs"][mm], D["h2d_tok"][mm]])
        report(lab + " [p0 p1 p2 h2d] Huber", X4, y[mm], ["p0", "p1", "p2", "h2d"])
        X5 = np.column_stack([D["np_"][mm], D["pseq"][mm], D["pnew"][mm], D["ppairs"][mm]])
        report(lab + " [p0 pseq p1 p2] Huber", X5, y[mm], ["p0", "pseq", "p1", "p2"])
    # h2d effect in decode-only intervals
    a = D["np_"] == 0
    print("\nDecode-only intervals: residual vs h2d tokens in the interval")
    r = y[a] / 40
    h = D["h2d_tok"][a]
    for lo_, hi_ in ((0, 1), (1, 20000), (20000, 60000), (60000, 1e12)):
        mm = (h >= lo_) & (h < hi_)
        if mm.sum():
            print(f"  h2d in [{lo_:.0f},{hi_:.0g}): n {mm.sum():5d} mean resid per step {1e3 * r[mm].mean():6.2f} ms "
                  f"(p50 {1e3 * np.median(r[mm]):6.2f}) mean h2d {h[mm].mean():8.0f}")
    np.save("fitA_pooled.npy", bA)


if __name__ == "__main__":
    main()
