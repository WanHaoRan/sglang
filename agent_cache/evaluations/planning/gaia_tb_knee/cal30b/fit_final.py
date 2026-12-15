"""The final interval model (recreated 2026-12-08 from the previous attempt's fit_final.py, plus agreement checks).

Common GPU coefficients for both engines and an engine-specific exposed host-load (h2d) term:
  dt = 40 (d0 + d1 B + d2 K + de E(B)) + p0 npre + p1 new + p2 pairs + h_engine h2d
fitted by OLS over busy decode-line intervals. Writes fit_final.json (coefficients in seconds) and prints:
  - the fits on all runs, high-load runs (the model), low-load runs; OLS se; a 5-min block bootstrap of the model;
  - per run: measured over predicted interval time (all busy intervals, pure-decode ones, saturated ones);
  - T(B, K) of separate fits (unified / sglang_hicache / knee caps / rate runs / pure-decode intervals only) at the
    operating points of the runs, to show whether they agree (raw coefficients are collinear, predictions are not).
"""
import json
import pickle

import numpy as np

import fit_joint as fj
import intervals as iv

T = pickle.load(open(fj.T_PKL, "rb"))
OUT = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/fit_final.json"
BASE = ["d0", "d1", "d2_per_1k", "de", "p0", "p1_per_1k", "p2_per_1e9pairs"]
SCALE = {"d0": 1.0, "d1": 1.0, "d2_per_1k": 1e-3, "de": 1.0, "p0": 1.0, "p1_per_1k": 1e-3, "p2_per_1e9pairs": 1e-9,
         "pseq": 1.0, "h2d_unified_per_1k": 1e-3, "h2d_hicache_per_1k": 1e-3}
KEY = {"d0": "d0", "d1": "d1", "d2_per_1k": "d2", "de": "de", "p0": "p0", "p1_per_1k": "p1", "p2_per_1e9pairs": "p2",
       "pseq": "pseq", "h2d_unified_per_1k": "h_unified", "h2d_hicache_per_1k": "h_hicache"}
HIGH = lambda t: t.startswith("knee") or t[:4] in ("r075", "r100", "r125")
LOW = lambda t: t[:4] in ("r025", "r050")
# operating points (B, K) to compare T(B, K) of separate fits: low rate, mid rate, cap-32 knee, saturated cap 64
REF = [(2.5, 77e3), (6.6, 196e3), (19.1, 603e3), (22.8, 646e3)]


def matrix(TT, base=BASE, pseq=False):
    names, M = fj.design(TT, base + (["pseq"] if pseq else []))
    hu = np.array([x["h2d"] / 1e3 if "hicache" not in x["tag"] else 0.0 for x in TT])
    hh = np.array([x["h2d"] / 1e3 if "hicache" in x["tag"] else 0.0 for x in TT])
    return names + ["h2d_unified_per_1k", "h2d_hicache_per_1k"], np.column_stack([M, hu, hh])


def fitm(TT, **kw):
    y = np.array([x["dt"] for x in TT])
    names, M = matrix(TT, **kw)
    keep = np.abs(M).sum(axis=0) > 0          # an engine absent from the subset has an all-zero h2d column
    coef = np.zeros(M.shape[1])
    c, *_ = np.linalg.lstsq(M[:, keep], y, rcond=None)
    coef[keep] = c
    pred = M @ coef
    res = y - pred
    s2 = np.sum(res ** 2) / (len(y) - keep.sum())
    se = np.zeros(M.shape[1])
    se[keep] = np.sqrt(np.diag(s2 * np.linalg.inv(M[:, keep].T @ M[:, keep])))
    return names, coef, se, 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2), res, pred, y


def as_dict(names, coef):
    return {KEY[n]: float(c * SCALE[n]) for n, c in zip(names, coef)}


def step(c, B, K):
    return c["d0"] + c["d1"] * B + c["d2"] * K + c["de"] * fj.E(B)


def pure_decode_fit(TT):
    """T(B, K) from intervals with no prefill line inside (40 decode steps only); no h2d term."""
    S = [x for x in TT if x["npre"] == 0]
    names, M = fj.design(S, ["d0", "d1", "d2_per_1k", "de"])
    y = np.array([x["dt"] for x in S])
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    res = y - M @ coef
    return as_dict(names, coef), 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2), len(S), res / y


if __name__ == "__main__":
    out = {"Q": fj.Q, "fits": {}}
    for g, sel in (("all", lambda t: True), ("high", HIGH), ("low", LOW)):
        TT = [x for x in T if sel(x["tag"])]
        names, coef, se, r2, res, pred, y = fitm(TT)
        rel = res / y
        out["fits"][g] = dict(n=len(TT), r2=float(r2), resid_sd_s=float(res.std()), mean_interval_s=float(y.mean()),
                              rel_resid_p5_p50_p95=[float(np.percentile(rel, p)) for p in (5, 50, 95)],
                              coef=as_dict(names, coef), se=as_dict(names, se))
        print(f"{g} runs (n={len(TT)}): R2 {r2:.5f}, resid sd {res.std()*1e3:.1f} ms, rel resid p5/p50/p95 "
              f"{np.percentile(rel,5)*100:.1f}/{np.percentile(rel,50)*100:.1f}/{np.percentile(rel,95)*100:.1f}%, "
              f"mean interval {y.mean()*1e3:.0f} ms")
        for n, c, s in zip(names, coef, se):
            print(f"     {n:22s} {c*1e3:10.4f} ms  (se {s*1e3:.4f})")
    # the model: high-load fit; its block bootstrap
    TT = [x for x in T if HIGH(x["tag"])]
    blocks = {}
    for k, x in enumerate(TT):
        blocks.setdefault((x["tag"], int(x["t"] // 300)), []).append(k)
    keys = list(blocks)
    rng = np.random.default_rng(0)
    y = np.array([x["dt"] for x in TT])
    names, M = matrix(TT)
    boots = []
    for b in range(200):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([blocks[keys[i]] for i in pick])
        c, *_ = np.linalg.lstsq(M[idx], y[idx], rcond=None)
        boots.append(c)
    boots = np.array(boots)
    out["bootstrap_high"] = {KEY[n]: [float(v * SCALE[n]) for v in np.percentile(boots[:, j], [2.5, 50, 97.5])]
                             for j, n in enumerate(names)}
    stepb = np.array([[step(as_dict(names, c), B, K) for (B, K) in REF] for c in boots])
    out["bootstrap_high_T_at_ref"] = {f"B{B}_K{K/1e3:.0f}k": [float(v) for v in np.percentile(stepb[:, i], [2.5, 50, 97.5])]
                                      for i, (B, K) in enumerate(REF)}
    print("high-load fit, 5-min block bootstrap (200): 2.5/50/97.5 percentiles")
    for j, n in enumerate(names):
        p = np.percentile(boots[:, j], [2.5, 50, 97.5]) * 1e3
        print(f"     {n:22s} {p[0]:9.4f} {p[1]:9.4f} {p[2]:9.4f}")
    for k, v in out["bootstrap_high_T_at_ref"].items():
        print(f"     T({k}) ms 95% {v[0]*1e3:.2f} {v[1]*1e3:.2f} {v[2]*1e3:.2f}")
    C = out["fits"]["high"]["coef"]
    # per run agreement with the model
    print("per run, model (high-load fit): measured / predicted interval time, all busy | pure decode | saturated")
    names, coef = list(C.keys()), None
    out["per_run"] = {}
    for tag in iv.TAGS:
        S = [x for x in T if x["tag"] == tag]
        def pr(x):
            h = C["h_hicache"] if "hicache" in tag else C["h_unified"]
            return (40 * step(C, x["B"], x["K"]) + C["p0"] * x["npre"] + C["p1"] * x["a_new"] + C["p2"] * x["pairs"]
                    + h * x["h2d"])
        def ratio(Z):
            return float(sum(x["dt"] for x in Z) / sum(pr(x) for x in Z)) if Z else None
        pd_ = [x for x in S if x["npre"] == 0]
        sat = [x for x in S if x["q0"] > 0 and x["q1"] > 0]
        rel = np.array([(x["dt"] - pr(x)) / x["dt"] for x in S])
        out["per_run"][tag] = dict(n=len(S), all=ratio(S), pure_decode=ratio(pd_), n_pure=len(pd_), saturated=ratio(sat),
                                   n_sat=len(sat), rel_sd=float(rel.std()))
        f = lambda v: f"{v:.4f}" if v is not None else "  -   "
        print(f"  {tag:20s} n {len(S):6d} all {f(ratio(S))} | pure {len(pd_):5d} {f(ratio(pd_))} | sat {len(sat):5d} "
              f"{f(ratio(sat))} | rel sd {rel.std()*100:.1f}%")
    # separate fits: T(B, K) at the reference points
    groups = {"model (high-load, both engines)": [x for x in T if HIGH(x["tag"])],
              "all runs": T,
              "unified, high load": [x for x in T if HIGH(x["tag"]) and "hicache" not in x["tag"]],
              "sglang_hicache, high load": [x for x in T if HIGH(x["tag"]) and "hicache" in x["tag"]],
              "unified, all": [x for x in T if "hicache" not in x["tag"]],
              "sglang_hicache, all": [x for x in T if "hicache" in x["tag"]],
              "knee caps 24-128": [x for x in T if x["tag"].startswith("knee")],
              "rate runs, all": [x for x in T if x["tag"].startswith("r")],
              "rate 0.025+0.050": [x for x in T if LOW(x["tag"])],
              "rate 0.075-0.125": [x for x in T if x["tag"][:4] in ("r075", "r100", "r125")]}
    out["T_at_ref_by_group"] = {}
    print("T(B, K) in ms at " + ", ".join(f"(B {B}, K {K/1e3:.0f}k)" for B, K in REF) + " and p1, p2, p0 of each fit")
    for g, TT in groups.items():
        names, coef, se, r2, res, pred, y = fitm(TT)
        c = as_dict(names, coef)
        vals = [step(c, B, K) for B, K in REF]
        out["T_at_ref_by_group"][g] = dict(n=len(TT), r2=float(r2), T=[float(v) for v in vals], p0=c["p0"], p1=c["p1"],
                                           p2=c["p2"])
        print(f"  {g:34s} n {len(TT):6d} R2 {r2:.4f} | T " + " ".join(f"{v*1e3:6.2f}" for v in vals) +
              f" | p0 {c['p0']*1e3:5.1f} ms p1 {c['p1']*1e6:5.2f} us p2 {c['p2']*1e9:5.3f} ns")
    for g, sel in (("pure-decode intervals, all runs", lambda t: True), ("pure-decode, high load", HIGH),
                   ("pure-decode, unified", lambda t: "hicache" not in t),
                   ("pure-decode, sglang_hicache", lambda t: "hicache" in t)):
        c, r2, n, rel = pure_decode_fit([x for x in T if sel(x["tag"])])
        vals = [step(c, B, K) for B, K in REF]
        out["T_at_ref_by_group"][g] = dict(n=n, r2=float(r2), T=[float(v) for v in vals], coef=c,
                                           rel_resid_p5_p95=[float(np.percentile(rel, 5)), float(np.percentile(rel, 95))])
        print(f"  {g:34s} n {n:6d} R2 {r2:.4f} | T " + " ".join(f"{v*1e3:6.2f}" for v in vals) +
              f" | d0 {c['d0']*1e3:.3f} d1 {c['d1']*1e3:.4f} d2/1k {c['d2']*1e6:.4f} de {c['de']*1e3:.3f} ms")
    out["REF"] = REF
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)
