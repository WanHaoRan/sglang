"""Variant check on ttok_bins.json: the step term at the batch a decoding request experiences, B + 1 when unsaturated
(it always sees itself; Poisson-like fluctuation), B when the server queue holds (batch pinned by the pool)."""
import json
import numpy as np
import fit_joint as fj
C = json.load(open("fit_final.json"))["fits"]["high"]["coef"]
def step(B, K): return C["d0"] + C["d1"] * B + C["d2"] * K + C["de"] * fj.E(B)
S = json.load(open("ttok_bins.json"))
for x in S:
    be = x["B"] + 1.0
    x["pred_p1"] = step(be, be * x["kappa"]) + x["B"] * (x["pre_wl"] + x["h2d_req"]) / x["o"]
edges = [0.5, 2, 4, 6, 8, 10, 12, 16, 20, 22, 24, 30]
print("B bin: bins | t_tok sum/sum ms | ratio to pred(B) | ratio to pred(B+1)")
for lo, hi in zip(edges[:-1], edges[1:]):
    Z = [x for x in S if lo <= x["B"] < hi]
    if not Z: continue
    r0 = np.array([x["t_sum"] / x["pred_wl"] for x in Z]); r1 = np.array([x["t_sum"] / x["pred_p1"] for x in Z])
    print(f"  {lo:4.1f}-{hi:4.1f} {len(Z):4d} | {np.mean([x['t_sum'] for x in Z])*1e3:6.2f} | {r0.mean():.3f} sd {r0.std():.3f} | {r1.mean():.3f} sd {r1.std():.3f}")
for name, sel in (("unsaturated (queue < 0.1)", lambda x: x["queue"] < 0.1), ("partly (0.1-0.9)", lambda x: 0.1 <= x["queue"] <= 0.9), ("saturated (queue > 0.9)", lambda x: x["queue"] > 0.9)):
    Z = [x for x in S if sel(x)]
    r0 = np.array([x["t_sum"] / x["pred_wl"] for x in Z]); r1 = np.array([x["t_sum"] / x["pred_p1"] for x in Z])
    rp0 = np.array([x["t_p50"] / x["pred_wl"] for x in Z]); rp1 = np.array([x["t_p50"] / x["pred_p1"] for x in Z])
    print(f"  {name:26s} bins {len(Z):3d}: sum/sum vs pred(B) {r0.mean():.3f} sd {r0.std():.3f}, vs pred(B+1) {r1.mean():.3f} sd {r1.std():.3f} | p50 vs pred(B) {rp0.mean():.3f}, vs pred(B+1) {rp1.mean():.3f}")
