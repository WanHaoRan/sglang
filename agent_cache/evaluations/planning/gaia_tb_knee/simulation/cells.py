"""Step 3's derivation for the four cells from knee_<model>_<trace>_{pilot,long}.json (run knee.py first).
CPU only, seconds. Writes cells.json and result.json's "cells".

Variants of X_max (the plan's rule takes the highest window X among the caps where X stopped rising):
  grid:        every N of the grid (8-128), the task's literal rule
  mem_safe:    only N whose distinct tokens in service stay within what SWE-bench showed safe for the model (the
               simulation has no host tier or SSD; past that level the real server refused SSD reads and lost half
               its throughput on SWE-bench)
  pilot_caps:  only the plan's pilot caps of the cell (EVAL_PLAN.md 4.16's table), as the real pilot would see them
  long:        the long steady window (K = 12N, 1 h, window to 3,000 s), mem_safe
The cycle is always the plan's: TTFT + decode + think at the largest N with mean TTFT under 1 s and X still rising.
"""
import json

import results
import sim

CELLS = [("14B", "gaia", "14B_GAIA", [16, 24, 32, 48]), ("14B", "tb", "14B_TerminalBench", [24, 32, 48, 64]),
         ("30B", "gaia", "30B_GAIA", [16, 24, 32, 48]), ("30B", "tb", "30B_TerminalBench", [32, 48, 64, 96])]
RATIO = {"14B": 1.85, "30B": 1.77}
RPS = {"gaia": 21.4, "tb": 28.0}
PLAN = {"14B_GAIA": dict(knee=21, cap=39, X=1.39, cycle=15.3, capacity=0.065),
        "14B_TerminalBench": dict(knee=30, cap=55, X=1.06, cycle=28.3, capacity=0.038),
        "30B_GAIA": dict(knee=27, cap=47, X=2.19, cycle=12.1, capacity=0.102),
        "30B_TerminalBench": dict(knee=40, cap=71, X=1.67, cycle=24.0, capacity=0.060)}


def load(model, trace, variant):
    return json.load(open(f"knee_{model}_{trace}_{variant}.json"))


def mem_refs():
    """Distinct tokens in service in the simulation's own SWE-bench pilots at the caps whose measured runs kept
    (or lost) their throughput: 14B cap 48 kept it (0 of 1,157 SSD reads refused over 3 h; 0-0.3% in the 1 h rate
    sweep at cap 48), 14B cap 96 lost it (61% refused, from minute 20-30); 30B caps up to 128 kept it in their
    40-min pilot (0 refused), and cap 64 for 1 h in the rate sweep."""
    out = {}
    for model, caps in (("14B", (48, 96)), ("30B", (64, 128))):
        d = load(model, "swebench", "pilot")
        rows = {r["cap"]: r for r in d["rows"]}
        out[model] = {f"cap{c}": dict(sum=rows[c]["w"]["in_service_tokens"], distinct=rows[c]["w"]["in_service_distinct"])
                      for c in caps}
    out["14B"]["safe"] = out["14B"]["cap48"]["distinct"]
    out["14B"]["failed"] = out["14B"]["cap96"]["distinct"]
    out["30B"]["safe"] = out["30B"]["cap128"]["distinct"]          # 40 min, 0 refused
    out["30B"]["safe_1h"] = out["30B"]["cap64"]["distinct"]        # 1 h rate sweep at cap 64
    return out


def derive(rows, model, allowed):
    ok = [r for r in rows if r["w"]]
    cand = [r for r in ok if allowed(r)]
    xmax_row = max(cand, key=lambda r: r["w"]["X"])
    below = None
    for i, r in enumerate(ok):
        rising = i + 1 < len(ok) and ok[i + 1]["w"]["X"] > r["w"]["X"]
        if r["w"]["ttft"] < 1.0 and rising:
            below = r
    cyc = below["w"]["cycle"]
    n = xmax_row["w"]["X"] * cyc
    return dict(X_max=xmax_row["w"]["X"], X_max_N=xmax_row["cap"], N_below=below["cap"], cycle=cyc,
                ttft_below=below["w"]["ttft"], decode_below=below["w"]["decode"], think_below=below["w"]["think"],
                N_star=n, cap_raw=RATIO[model] * n)


def main():
    refs = mem_refs()
    out = dict(memory_references=refs, cells={})
    for model, trace, cell, pcaps in CELLS:
        P = load(model, trace, "pilot")
        Lg = load(model, trace, "long")
        safe = refs[model]["safe"]
        rows = P["rows"]
        v = {}
        v["grid"] = derive(rows, model, lambda r: True)
        v["mem_safe"] = derive(rows, model, lambda r: r["w"]["in_service_distinct"] <= safe * 1.02)
        prow = [r for r in rows if r["cap"] in pcaps]
        if not any(r["w"] and r["w"]["ttft"] < 1.0 for r in prow):
            # the plan (4.16.3, If it differs): TTFT over a second at the lowest cap: add a cap of half the lowest
            half = min(pcaps) // 2
            prow = [r for r in rows if r["cap"] in pcaps or r["cap"] == half]
            pcaps = sorted(set(pcaps) | {half})
        v["pilot_caps"] = derive(prow, model, lambda r: True)
        v["pilot_caps"]["caps"] = pcaps
        v["long"] = derive(Lg["rows"], model, lambda r: r["w"]["in_service_distinct"] <= safe * 1.02)
        if model == "30B":
            v["mem_safe_1h"] = derive(rows, model, lambda r: r["w"]["in_service_distinct"] <= refs["30B"]["safe_1h"] * 1.02)
        ok = [r for r in rows if r["w"]]
        one_s = next((r["cap"] for r in ok if r["w"]["ttft"] >= 1.0), None)
        one_s_bin = next((r["cap"] for r in ok if r["bins"] and max(b[3] for b in r["bins"]) >= 1.0), None)
        rps_rep = {r["cap"]: r["requests_per_session_replayed"] for r in rows}
        curve = [dict(N=r["cap"], K=r["trees"], window=r["window"], X=r["w"]["X"], ttft=r["w"]["ttft"],
                      ttft_p50=r["w"]["ttft_p50"], ttft_p90=r["w"]["ttft_p90"], max_5min_ttft=max(b[3] for b in r["bins"]),
                      decode=r["w"]["decode"], think=r["w"]["think"], cycle=r["w"]["cycle"], little_ttft=r["w"]["little_ttft"],
                      tok_ms_p50=r["w"]["tok_ms_p50"], B=r["w"].get("B_log"), usage=r["w"].get("usage_log"),
                      P=r["w"]["P"], o=r["w"]["o"], n=r["w"]["n"], kappa=r["w"]["kappa"],
                      tokens_in_service=r["w"]["in_service_tokens"], tokens_in_service_distinct=r["w"]["in_service_distinct"],
                      tokens_per_session=r["w"]["per_session_tokens"],
                      over_gpu_plus_host=r["w"]["in_service_distinct"] / (sim.MODELS[model]["pool"] + sim.MODELS[model]["host"]),
                      over_swebench_safe=r["w"]["in_service_distinct"] / safe)
                 for r in ok]
        long_curve = [dict(N=r["cap"], X=r["w"]["X"], ttft=r["w"]["ttft"], cycle=r["w"]["cycle"],
                           tokens_in_service_distinct=r["w"]["in_service_distinct"]) for r in Lg["rows"] if r["w"]]
        prim = v["mem_safe"]
        cell_out = dict(model=model, trace=trace, pilot_rate=sim and P["rows"][0]["trees"] and None, curve=curve,
                        long_curve=long_curve, variants=v, primary="mem_safe",
                        one_s_rule_window_mean=one_s, one_s_rule_5min_bin=one_s_bin,
                        capacity_trace_rps=prim["X_max"] / RPS[trace],
                        capacity_replayed_rps=prim["X_max"] / rps_rep[prim["X_max_N"]],
                        requests_per_session_trace=RPS[trace], requests_per_session_replayed=rps_rep[prim["X_max_N"]],
                        plan_estimate=PLAN[cell], gpu_plus_host_tokens=sim.MODELS[model]["pool"] + sim.MODELS[model]["host"],
                        swebench_safe_distinct=safe)
        cell_out.pop("pilot_rate")
        out["cells"][cell] = cell_out
        print(f"{cell}: " + "; ".join(f"{k}: X_max {x['X_max']:.3f} (N {x['X_max_N']}), below {x['N_below']} "
                                      f"(TTFT {x['ttft_below']:.2f}, cycle {x['cycle']:.2f}), N* {x['N_star']:.1f}, "
                                      f"cap_raw {x['cap_raw']:.1f}" for k, x in v.items()))
        print(f"   1 s rule: window mean {one_s}, 5-min bin {one_s_bin}; capacity {cell_out['capacity_trace_rps']:.4f} "
              f"(trace rps) / {cell_out['capacity_replayed_rps']:.4f} (replayed); plan: {PLAN[cell]}")
        for c in curve:
            flag = "OVER SWE-bench-safe" if c["over_swebench_safe"] > 1.02 else ""
            print(f"   N {c['N']:3d}: X {c['X']:.3f} TTFT {c['ttft']:6.2f} cycle {c['cycle']:6.2f} B {c['B']:.1f} "
                  f"in service {c['tokens_in_service']/1e6:.2f}M sum / {c['tokens_in_service_distinct']/1e6:.2f}M distinct "
                  f"= {c['over_gpu_plus_host']:.2f} x (GPU+host), {c['over_swebench_safe']:.2f} x safe {flag}")
    with open("cells.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    results.update("cells_detail", results.rnd(out, 4))
    print(json.dumps(results.rnd(refs), indent=1))


if __name__ == "__main__":
    main()
