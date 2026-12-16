"""Deliverable 5, finer: the client's decode time a token against the live batch, in 5-minute bins of every run, and
the closed form a later step can use without logs:

    t_tok(B) = T(B, B kappa) + B (prefill a request + h2d a request) / o

B: the time-mean number of requests decoding (client records: first token received, last not yet), which is what
Little's law gives (B = X (o - 1) t_tok); kappa: the KV a decoding request holds (client: prompt + tokens made so far,
time-mean over the decoding requests); prefill a request from the workload alone, p0 b + p1 n + p2 (n c + n^2/2) per
request (b = 1 batch a request below the knee; measured b in the bin for the "logged" variant), h2d from the logged
host loads (0 below the knee). Measured t_tok: (latency - TTFT) / (completion - 1) of requests (>= 2 tokens) whose decode
midpoint falls in the bin; sum over sum, mean and p50. Writes ttok_bins.json.
"""
import json
import pickle

import numpy as np

import fit_joint as fj
import intervals as iv

CAL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b"
C = json.load(open(f"{CAL}/fit_final.json"))["fits"]["high"]["coef"]
T = pickle.load(open(fj.T_PKL, "rb"))
A = pickle.load(open(fj.A_PKL, "rb"))
BIN = 300.0


def step(B, K):
    return C["d0"] + C["d1"] * B + C["d2"] * K + C["de"] * fj.E(B)


if __name__ == "__main__":
    out = []
    for tag in iv.TAGS:
        d = iv.load(tag)
        t0, dur = d["t0"], d["args"]["duration"]
        hk = "h_hicache" if "hicache" in tag else "h_unified"
        rows = A[tag]["rows"]
        busy = [x for x in T if x["tag"] == tag]
        for lo in np.arange(0, dur, BIN):
            hi = lo + BIN
            R = [r for r in rows if lo <= 0.5 * (r["t_prev"] + r["t"]) - t0 < hi]
            if not R:
                continue
            W = sum(r["dt"] for r in R)
            Bbar = sum(r["c_decoding"] * r["dt"] for r in R) / W
            kv = sum(r["c_kv"] * r["dt"] for r in R)
            kappa = kv / max(1e-9, sum(r["c_decoding"] * r["dt"] for r in R))
            Bs = [x for x in busy if lo <= x["t"] - 0.5 * x["dt"] < hi]
            steps = 40 * len(Bs)
            Bstep = sum(40 * x["B"] for x in Bs) / steps if steps else 0.0
            pre_log = sum(C["p0"] * x["npre"] + C["p1"] * x["a_new"] + C["p2"] * x["pairs"] for x in Bs)
            h2d_log = sum(C[hk] * x["h2d"] for x in Bs)
            npre = sum(x["npre"] for x in Bs)
            reqs = d["reqs"]
            first = [r for r in reqs if lo <= r[0] + r[1] < hi]                    # first token in the bin
            dec = [r for r in reqs if r[4] > 1 and lo <= r[0] + 0.5 * (r[1] + r[2]) < hi]
            if len(dec) < 50 or not first or Bbar < 0.5:
                continue
            tt = np.array([(r[2] - r[1]) / (r[4] - 1) for r in dec])
            t_sum = sum(r[2] - r[1] for r in dec) / sum(r[4] - 1 for r in dec)
            o = float(np.mean([r[4] for r in first]))
            n = np.array([r[3] - r[5] for r in first], float)
            c = np.array([r[5] for r in first], float)
            pairs = float(np.mean(n * c + 0.5 * n * n))
            b_bin = npre / len(first)
            pre_wl = C["p0"] * 1.0 + C["p1"] * n.mean() + C["p2"] * pairs          # workload only, b = 1
            pre_lg = C["p0"] * b_bin + C["p1"] * n.mean() + C["p2"] * pairs        # with the logged batches a request
            h2d_req = h2d_log / len(first)
            Tb = step(Bbar, Bbar * kappa)
            pred_wl = Tb + Bbar * (pre_wl + h2d_req) / o
            pred_lg = Tb + Bbar * (pre_lg + h2d_req) / o
            out.append(dict(tag=tag, lo=float(lo), hi=float(hi), busy=W and sum(x["dt"] for x in Bs) / W, B=Bbar,
                            B_step=Bstep, kappa=kappa, n_dec=len(dec), n_first=len(first), o=o, n=float(n.mean()),
                            pairs=pairs, b=b_bin, T=Tb, pre_wl=pre_wl, pre_lg=pre_lg, h2d_req=h2d_req,
                            t_sum=t_sum, t_mean=float(tt.mean()), t_p50=float(np.median(tt)), pred_wl=pred_wl,
                            pred_lg=pred_lg, queue=float(np.mean([x["q1"] > 0 for x in Bs])) if Bs else 0.0))
    json.dump(out, open(f"{CAL}/ttok_bins.json", "w"), indent=1)
    print(f"{len(out)} bins (>= 50 decoding requests)")
    print("by live batch B (client decoding, time mean): bins, mean kappa, measured t_tok sum/sum, mean, p50 | "
          "closed form (b = 1) and with logged b: mean ratio measured/predicted and its spread")
    edges = [0.5, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 30]
    for lo, hi in zip(edges[:-1], edges[1:]):
        S = [x for x in out if lo <= x["B"] < hi]
        if not S:
            continue
        r_wl = np.array([x["t_sum"] / x["pred_wl"] for x in S])
        r_lg = np.array([x["t_sum"] / x["pred_lg"] for x in S])
        print(f"  B {lo:4.1f}-{hi:4.1f} bins {len(S):4d} kappa {np.mean([x['kappa'] for x in S])/1e3:5.1f}k "
              f"t_tok {np.mean([x['t_sum'] for x in S])*1e3:6.2f} mean {np.mean([x['t_mean'] for x in S])*1e3:6.2f} "
              f"p50 {np.mean([x['t_p50'] for x in S])*1e3:6.2f} ms | pred(b=1) {np.mean([x['pred_wl'] for x in S])*1e3:6.2f} "
              f"ratio {r_wl.mean():.3f} (p10 {np.percentile(r_wl,10):.3f} p90 {np.percentile(r_wl,90):.3f}) | "
              f"pred(logged b) ratio {r_lg.mean():.3f} | queue share {np.mean([x['queue'] for x in S]):.2f}")
    for name, sel in (("unsaturated bins (server queue empty at > 90% of lines)", lambda x: x["queue"] < 0.1),
                      ("saturated bins (queue at > 90% of lines)", lambda x: x["queue"] > 0.9),
                      ("unified bins", lambda x: "hicache" not in x["tag"]),
                      ("sglang_hicache bins", lambda x: "hicache" in x["tag"])):
        S = [x for x in out if sel(x)]
        r_wl = np.array([x["t_sum"] / x["pred_wl"] for x in S])
        r_lg = np.array([x["t_sum"] / x["pred_lg"] for x in S])
        rp = np.array([x["t_p50"] / x["pred_wl"] for x in S])
        print(f"  {name:58s} bins {len(S):4d}: measured(sum/sum)/pred b=1 {r_wl.mean():.3f} sd {r_wl.std():.3f}; "
              f"logged b {r_lg.mean():.3f} sd {r_lg.std():.3f}; p50/pred b=1 {rp.mean():.3f}")
