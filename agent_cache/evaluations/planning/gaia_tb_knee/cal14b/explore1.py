"""First look: per run's window, distribution of decode-interval quantities."""
import numpy as np

from common import RUNS, WINDOWS, intervals, load, client_reqs

np.set_printoptions(linewidth=200)
print(f"{'run':28s} {'nint':>5s} {'B̄':>6s} {'Kbar':>8s} {'K/B':>7s} {'u':>5s} {'dt/40ms':>8s} {'p50':>6s} "
      f"{'npre/int':>8s} {'new/int':>8s} {'seq>1%':>6s} {'q0>0%':>6s} {'decOnly dt/40':>12s} {'prun0%':>6s}")
for name in RUNS:
    d = load(name)
    iv = intervals(d)
    lo, hi = WINDOWS[name]
    m = (iv["t_lo"] >= lo) & (iv["t_hi"] <= hi)
    if m.sum() == 0:
        print(name, "no intervals")
        continue
    B = iv["Bbar"][m]
    K = iv["Kbar"][m]
    pre = d["pre"]
    tp = pre[:, 0] - d["t0"]
    pm = (tp >= lo) & (tp <= hi)
    seqgt1 = 100.0 * np.mean(pre[pm, 1] > 1) if pm.any() else 0
    deconly = m & (iv["np_"] == 0)
    print(f"{name:28s} {m.sum():5d} {B.mean():6.1f} {K.mean():8.0f} {K.sum() / B.sum():7.0f} {iv['u1'][m].mean():5.2f} "
          f"{1000 * iv['dt'][m].mean() / 40:8.1f} {1000 * np.median(iv['dt'][m]) / 40:6.1f} {iv['np_'][m].mean():8.2f} "
          f"{iv['pnew'][m].mean():8.0f} {seqgt1:6.1f} {100 * np.mean(iv['q0'][m] > 0):6.1f} "
          f"{1000 * iv['dt'][deconly].mean() / 40 if deconly.any() else 0:12.1f} {100 * iv['prun0'][m].mean():6.1f}")
