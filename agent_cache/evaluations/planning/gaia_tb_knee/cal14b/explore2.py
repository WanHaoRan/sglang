"""Client-side running batch and KV against the server's #running-req and #token at each Decode line."""
import numpy as np

from common import RUNS, WINDOWS, client_reqs, load

print(f"{'run':28s} {'n':>5s} {'B_log':>6s} {'B_cli':>6s} {'K_log':>8s} {'K_cli':>8s} {'Kcli/Bcli':>9s} "
      f"{'Klog-Kcli':>9s} {'(Klog-Kcli)/Bcli':>9s} {'Kprefill_cli':>12s}")
for name in RUNS:
    d = load(name)
    c = client_reqs(d)
    lo, hi = WINDOWS[name]
    tf = c["t_send"] + c["ttft"]          # first token
    te = c["t_send"] + c["lat"]           # last token
    dur = np.maximum(te - tf, 1e-6)
    dec = d["dec"]
    td = dec[:, 0] - d["t0"]
    m = (td >= lo) & (td <= hi)
    tds = td[m]
    Bc = np.zeros(len(tds))
    Kc = np.zeros(len(tds))
    Kp = np.zeros(len(tds))
    order = np.argsort(c["t_send"])
    for i, t in enumerate(tds):
        a = (tf <= t) & (te > t)
        frac = (t - tf[a]) / dur[a]
        gen = 1 + frac * np.maximum(c["out"][a] - 1, 0)
        Bc[i] = a.sum()
        Kc[i] = np.sum(c["prompt"][a] + gen)
        w = (c["t_send"] <= t) & (tf > t)   # sent, waiting for first token
        Kp[i] = np.sum(c["prompt"][w])
    Bl, Kl = dec[m, 1], dec[m, 2]
    print(f"{name:28s} {m.sum():5d} {Bl.mean():6.1f} {Bc.mean():6.1f} {Kl.mean():8.0f} {Kc.mean():8.0f} "
          f"{Kc.sum() / max(Bc.sum(), 1):9.0f} {np.mean(Kl - Kc):9.0f} {np.mean(Kl - Kc) / max(Bc.mean(), 1e-9):9.0f} "
          f"{Kp.mean():12.0f}")
