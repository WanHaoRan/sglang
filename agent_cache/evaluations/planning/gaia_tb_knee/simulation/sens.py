"""Sensitivity: one model or engine assumption changed at a time; the key SWE-bench validation points and the four
cells' pilot grids rerun, N* rederived as cells.py does (mem_safe: X_max over N within the SWE-bench-safe memory).
CPU only. Writes sens_<variant>.json and result.json's sensitivity_runs.<variant>.

    python3 -B sens.py --variant distinct_kv
"""
import argparse
import json
import sys

import cells
import knee
import results
import sim

VARIANTS = {
    "base": dict(),
    "distinct_kv": dict(attn_kv="distinct"),            # decode reads distinct held KV (shared prefixes read once)
    "decode_only_kv": dict(attn_kv="sum"),              # decode K = summed context of decoding requests only (rK 1)
    "no_pool_sharing": dict(share_pool=False),          # running requests' shared prefixes held once each
    "no_cross_cache": dict(cross_cache=False),          # first requests miss other sessions' shared prefixes
    "no_hold": dict(hold=False),                        # SGLANG_HICACHE_PREFILL_LOAD_HOLD_STEPS off
    "evict_lru": dict(evict="lru"),                     # GPU entries evicted oldest first
    "no_overlap": dict(overlap=False),                  # requests visible to the next pass at once
    "seed1": dict(_seed=1),
    "seed2": dict(_seed=2),
    "seed7": dict(_seed=7),
    "seed6": dict(_seed=6),
    "seed5": dict(_seed=5),
    "seed4": dict(_seed=4),
    "seed3": dict(_seed=3),
    # 14B decode: the two-term form (cal14b: use far above B 25) and the below-knee refit
    "dec14_two_term": dict(_model="14B", d0=8.384e-3, d1=0.0, d2=42.88e-9),
    "dec14_below_knee": dict(_model="14B", d0=8.215e-3, d1=0.0612e-3, d2=43.02e-9),
    # 14B prefill from direct chunk times (p0 19.8 ms, p1 40.3 us, p2 1.421 ns) instead of the interval excess
    "pre14_direct_chunks": dict(_model="14B", p0=19.8e-3, p1=40.3e-6, p2=1.421e-9),
    # 30B: the rate-sweep-only refit (cal30b validation protocol)
    "fit30_rate_only": dict(_model="30B", d0=2.970e-3, d1=0.023e-3, d2=24.4e-9, de=4.494e-3, p0=16.22e-3, p1=11.86e-6,
                            p2=1.349e-9),
    # host copies 50% slower and 50% faster
    "h2d_slow": dict(_scale_h2d=1.5),
    "h2d_fast": dict(_scale_h2d=0.5),
}
VAL = [("14B", dict(cap=24, rate=0.65, trees=72, duration=10800, window=(300, 1080)), 2.591, 0.38),
       ("14B", dict(cap=48, rate=0.65, trees=144, duration=10800, window=(360, 1860)), 2.847, 7.49),
       ("14B", dict(cap=48, rate=0.100, trees=372, duration=3600, window=(900, 3000)), 2.746, 7.769),
       ("30B", dict(cap=32, rate=0.65, trees=96, duration=2400, window=(300, 900)), 3.867, 0.67),
       ("30B", dict(cap=64, rate=0.65, trees=192, duration=2400, window=(360, 1740)), 4.368, 6.74),
       ("30B", dict(cap=128, rate=0.65, trees=384, duration=2400, window=(480, 1800)), 4.482, 21.19),
       ("30B", dict(cap=64, rate=0.100, trees=372, duration=3600, window=(900, 3000)), 4.139, 6.164)]


def opts_for(model, spec):
    o = {k: v for k, v in spec.items() if not k.startswith("_")}
    if "_scale_h2d" in spec:
        o["h2d_a"] = sim.MODELS[model]["h2d_a"] * spec["_scale_h2d"]
        o["h2d_b"] = sim.MODELS[model]["h2d_b"] * spec["_scale_h2d"]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    spec = VARIANTS[a.variant]
    only = spec.get("_model")
    seed = spec.get("_seed", 0)
    refs = cells.mem_refs()
    out = dict(variant=a.variant, spec=spec, validation=[], cells={})
    if seed == 0:
        for model, kw, X, ttft in VAL:
            if only and model != only:
                continue
            res, _ = sim.run_case(model, "swebench", **kw, **opts_for(model, spec))
            w = res["window_stats"]
            out["validation"].append(dict(model=model, cap=kw["cap"], rate=kw["rate"], X_sim=w["X"], X_meas=X,
                                          X_err_pct=100 * (w["X"] / X - 1), ttft_sim=w["ttft"], ttft_meas=ttft))
            print(f"[{a.variant}] {model} cap {kw['cap']} rate {kw['rate']}: X {w['X']:.3f} vs {X} "
                  f"({100*(w['X']/X-1):+.1f}%) TTFT {w['ttft']:.2f} vs {ttft}", flush=True)
    for model, trace, cell, pcaps in cells.CELLS:
        if only and model != only:
            continue
        o = opts_for(model, spec)
        if seed:
            sim.prepare_trace(trace, seed)
            rows = []
            for n in knee.CAPS:
                res, s = sim.run_case(model, trace, cap=n, rate=knee.RATE[trace], trees=knee.KPER[trace] * n,
                                      duration=2400, seed=seed, **o)
                w = res["window_stats"]
                rows.append(dict(cap=n, w=w, bins=res["bins"]))
        else:
            rows, _ = knee.run_cell(model, trace, "pilot", knee.CAPS, o)
        safe = refs[model]["safe"]
        try:
            d = cells.derive(rows, model, lambda r: r["w"]["in_service_distinct"] <= safe * 1.02)
        except (TypeError, ValueError) as e:
            d = dict(error=str(e))
        curve = [dict(N=r["cap"], X=r["w"]["X"], ttft=r["w"]["ttft"], cycle=r["w"]["cycle"]) for r in rows if r["w"]]
        out["cells"][cell] = dict(derived=d, curve=curve)
        print(f"[{a.variant}] {cell}: " + (f"X_max {d['X_max']:.3f} (N {d['X_max_N']}), below {d['N_below']} "
              f"(TTFT {d['ttft_below']:.2f}, cycle {d['cycle']:.2f}), N* {d['N_star']:.1f}, cap_raw {d['cap_raw']:.1f}"
              if "X_max" in d else str(d)), flush=True)
    with open(f"sens_{a.variant}.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    if not a.no_write:
        results.update("sensitivity_runs", results.rnd(out, 4), key=a.variant)


if __name__ == "__main__":
    sys.exit(main())
