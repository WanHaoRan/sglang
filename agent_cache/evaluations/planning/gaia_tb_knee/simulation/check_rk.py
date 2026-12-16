"""rK: the Decode line's #token (distinct locked KV + in-flight) over the client's summed KV of requests decoding
(prompt + tokens generated so far), at the Decode line times of the saturated windows. Also B_log vs B_client. CPU only."""
import json, numpy as np
NPZ = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal14b/npz/"
P30 = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/parsed/"

def kv_at(times, ts, tf, tl, P, o):
    """sum over requests decoding at each time of P + generated so far, and their count."""
    out_k = np.zeros(len(times)); out_b = np.zeros(len(times))
    order = np.argsort(tf)
    ts, tf, tl, P, o = ts[order], tf[order], tl[order], P[order], o[order]
    for j, t in enumerate(times):
        m = (tf <= t) & (tl > t)
        g = np.where(tl[m] > tf[m], (t - tf[m]) / (tl[m] - tf[m]) * (o[m] - 1), 0) + 1
        out_k[j] = np.sum(P[m] + g); out_b[j] = m.sum()
    return out_k, out_b

def report(tag, dec_t, dec_B, dec_K, ts, ttft, lat, P, o, lo, hi):
    tf, tl = ts + ttft, ts + lat
    sel = (dec_t >= lo) & (dec_t < hi)
    k, b = kv_at(dec_t[sel], ts, tf, tl, P, o)
    print(f"{tag}: window {lo}-{hi}: Decode lines {sel.sum()}, B_log {dec_B[sel].mean():.2f} B_client {b.mean():.2f}; "
          f"K_log {dec_K[sel].mean():.0f} K_sum_client {k.mean():.0f}; rK = {dec_K[sel].mean()/k.mean():.4f}; "
          f"K_log/B_log {dec_K[sel].mean()/dec_B[sel].mean():.0f}")

for name, lo, hi in (("cap_unified_n48", 360, 1860), ("cap_unified_n24", 300, 1080), ("rate_unified_r100", 900, 3000)):
    z = np.load(NPZ + name + ".npz")
    t0 = float(z["c_t_start"][0]); dec = z["dec"]; c = z["c_req"]
    report("14B " + name, dec[:, 0] - t0, dec[:, 1], dec[:, 2], c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4], lo, hi)

for tag, lo, hi in (("knee_n64", 360, 1740), ("knee_n96", 420, 1800), ("knee_n32", 300, 900), ("r100_unified", 900, 3000)):
    d = json.load(open(P30 + tag + ".json"))
    t0 = d["t0"]
    dec = np.array([(x[0], x[1], x[2]) for x in d["decode"]], float)
    R = np.array([(x[0], x[1], x[2], x[3], x[4]) for x in d["reqs"] if x[1] is not None], float)
    report("30B " + tag, dec[:, 0] - t0, dec[:, 1], dec[:, 2], R[:, 0], R[:, 1], R[:, 2], R[:, 3], R[:, 4], lo, hi)
