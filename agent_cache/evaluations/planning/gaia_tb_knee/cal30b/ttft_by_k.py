"""TTFT of a session's first request against its later ones, and TTFT against prompt size, in each saturated window."""
import json
import numpy as np
import intervals as iv
ops = json.load(open("operating_points.json"))
for tag in ("knee_n48", "knee_n64", "knee_n96", "knee_n128", "r100_unified", "r125_unified", "r100_sglang_hicache", "r125_sglang_hicache"):
    d = iv.load(tag); a, b = ops[tag]["window"]
    W = [r for r in d["reqs"] if a <= r[0] < b]
    k0 = np.array([r[6] == 0 for r in W]); tt = np.array([r[1] for r in W]); P = np.array([r[3] for r in W], float)
    q = np.quantile(P[~k0], [0.25, 0.5, 0.75])
    bins = [tt[~k0 & (P < q[0])].mean(), tt[~k0 & (P >= q[0]) & (P < q[1])].mean(), tt[~k0 & (P >= q[1]) & (P < q[2])].mean(), tt[~k0 & (P >= q[2])].mean()]
    print(f"{tag:20s} first requests {k0.sum():4d} TTFT {tt[k0].mean():6.2f} s | later {(~k0).sum():5d} TTFT {tt[~k0].mean():6.2f} s | later by prompt quartile " + " ".join(f"{x:6.2f}" for x in bins) + f" (quartile edges {q[0]/1e3:.1f}k {q[1]/1e3:.1f}k {q[2]/1e3:.1f}k)")
