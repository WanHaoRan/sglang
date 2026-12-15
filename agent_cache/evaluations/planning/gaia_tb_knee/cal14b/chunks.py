"""Direct prefill batch times from chunked-prefill continuations.

With prefill priority and the overlap scheduler, the chunk after a chunk of the same request runs next, with no decode
step between, so the time between the two result lines (Prefill batch log lines) is the GPU time of the second chunk.
Pair (A, B) qualifies when both are single-sequence batches and B.cached == A.cached + A.new (B continues A's request),
and no Decode line lies between them.
Fit: dt = p0 + p1*new + p2*new*(cached + new/2)."""
import numpy as np

from common import RUNS, load
from fit1 import huber, ols

rows = []
for name in RUNS:
    d = load(name)
    pre, dec = d["pre"], d["dec"]
    td = dec[:, 0]
    for i in range(1, len(pre)):
        a, b = pre[i - 1], pre[i]
        if a[1] != 1 or b[1] != 1:
            continue
        if b[3] != a[3] + a[2]:
            continue
        # no decode line between
        j = np.searchsorted(td, a[0], side="right")
        if j < len(td) and td[j] < b[0]:
            continue
        rows.append((b[0] - a[0], b[2], b[3], a[2], 1.0 if "unified" in name else 0.0, RUNS.index(name), b[5]))
R = np.array(rows)
print("pairs:", len(R), " unified:", int(R[:, 4].sum()))
dt, new, cached = R[:, 0], R[:, 1], R[:, 2]
pairs = new * (cached + new / 2)
X = np.column_stack([np.ones(len(dt)), new, pairs])
for lab, fn in (("OLS", ols), ("Huber", huber)):
    for sub, m in (("all", np.ones(len(dt), bool)), ("unified", R[:, 4] == 1), ("sglang_hicache", R[:, 4] == 0),
                   ("new>=4096", new >= 4096), ("new<4096", new < 4096)):
        b = fn(X[m], dt[m])
        r = dt[m] - X[m] @ b
        print(f"{lab:5s} {sub:15s} n {m.sum():5d} p0 {1e3 * b[0]:7.2f} ms p1 {1e6 * b[1]:6.2f} us/tok p2 "
              f"{1e12 * b[2]:7.1f} ps/pair | rmse {1e3 * np.sqrt(np.mean(r ** 2)):6.1f} ms, resid p5/50/95 "
              f"{1e3 * np.percentile(r, 5):6.1f}/{1e3 * np.percentile(r, 50):6.1f}/{1e3 * np.percentile(r, 95):6.1f}")
# binned view: time per new token by cached bin for full chunks (new == 8192)
print("\nfull 8192-token chunks: ms per chunk and us/token by cached prefix")
m = new == 8192
for lo, hi in ((0, 1), (1, 8193), (8193, 16385), (16385, 24577), (24577, 32769), (32769, 49153), (49153, 1e9)):
    mm = m & (cached >= lo) & (cached < hi)
    if mm.sum() >= 3:
        print(f"  cached [{lo:6.0f},{hi:7.0f}) n {mm.sum():5d} mean cached {cached[mm].mean():7.0f} dt p50 "
              f"{1e3 * np.median(dt[mm]):7.1f} ms mean {1e3 * dt[mm].mean():7.1f} ms -> {1e6 * np.median(dt[mm]) / 8192:6.1f} us/tok")
print("\nshort last chunks (new < 8192): us/token by new and cached bins (median)")
for nlo, nhi in ((1, 512), (512, 2048), (2048, 4096), (4096, 8192)):
    for clo, chi in ((8192, 8193), (16384, 16385), (24576, 24577), (32768, 1e9)):
        mm = (new >= nlo) & (new < nhi) & (cached >= clo) & (cached < chi)
        if mm.sum() >= 5:
            print(f"  new [{nlo},{nhi}) cached [{clo},{chi:.0f}) n {mm.sum():4d} mean new {new[mm].mean():6.0f} dt p50 "
                  f"{1e3 * np.median(dt[mm]):6.1f} ms")
np.save("chunk_pairs.npy", R)
