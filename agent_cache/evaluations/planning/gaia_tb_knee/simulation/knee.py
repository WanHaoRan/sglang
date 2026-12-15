"""Step 3: a cell's knee in simulation (unified), by KNEE.md sections 1 and 3 and the 30B pilot's rule.
CPU only. Writes knee_<model>_<trace>_<variant>.json and result.json's cells.<cell>.<variant>.

    python3 -B knee.py --model 14B --trace gaia [--variant pilot|long] [--caps 8,12,...] [--opt key=value ...]

pilot: the plan's knee pilot (sessions arriving at the column's rate, K = 6N on GAIA and 3N elsewhere, 40 min wall
       cap, closed_loop.py's full-slot window with 240 s settle).
long:  a long steady window: K = 12N sessions (enough to keep the slots full), the same arrival rate, 1 h wall cap,
       window from 240 s after the slots first fill to 3,000 s (or the last full record).
"""
import argparse
import json
import sys

import results
import sim

CAPS = [8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 96, 128]
RATE = {"gaia": 1.5, "tb": 0.45, "swebench": 0.65}
KPER = {"gaia": 6, "tb": 3, "swebench": 3}
CAP_RATIO = {"14B": 1.85, "30B": 1.77}          # 48/26 and 64/36.1 (the SWE-bench sweeps)
REQ_PER_SESSION_TRACE = {"gaia": 21.4, "tb": 28.0, "swebench": 58.8}   # EVAL_PLAN.md section 3.2 (measured, profiles)
GPU_HOST = {m: sim.MODELS[m]["pool"] + sim.MODELS[m]["host"] for m in sim.MODELS}
CELL = {("14B", "gaia"): "14B_GAIA", ("14B", "tb"): "14B_TerminalBench", ("30B", "gaia"): "30B_GAIA",
        ("30B", "tb"): "30B_TerminalBench", ("14B", "swebench"): "14B_FreeInference",
        ("30B", "swebench"): "30B_FreeInference"}


def derive(rows, model):
    """X_max, the largest cap below the knee (sub-second TTFT, X still rising) and its cycle, N*, the 1 s rules."""
    ok = [r for r in rows if r["w"]]
    xmax_row = max(ok, key=lambda r: r["w"]["X"])
    xmax = xmax_row["w"]["X"]
    below = None
    for i, r in enumerate(ok):
        rising = i + 1 < len(ok) and ok[i + 1]["w"]["X"] > r["w"]["X"]
        if r["w"]["ttft"] < 1.0 and rising:
            below = r
    cyc = below["w"]["cycle"] if below else None
    nstar = xmax * cyc if cyc else None
    one_s_mean = next((r["cap"] for r in ok if r["w"]["ttft"] >= 1.0), None)
    one_s_bin = next((r["cap"] for r in ok if r["bins"] and max(b[3] for b in r["bins"]) >= 1.0), None)
    return dict(X_max=xmax, X_max_cap=xmax_row["cap"], cap_below_knee=below["cap"] if below else None,
                cycle_below=cyc, ttft_below=below["w"]["ttft"] if below else None,
                decode_below=below["w"]["decode"] if below else None, think_below=below["w"]["think"] if below else None,
                N_star=nstar, cap_raw=CAP_RATIO[model] * nstar if nstar else None,
                one_s_rule_window_mean=one_s_mean, one_s_rule_5min_bin=one_s_bin)


def run_cell(model, trace, variant, caps, opts):
    rate, kper = RATE[trace], KPER[trace]
    rows = []
    for n in caps:
        if variant == "pilot":
            res, s = sim.run_case(model, trace, cap=n, rate=rate, trees=kper * n, duration=2400, **opts)
        else:
            res, s = sim.run_case(model, trace, cap=n, rate=rate, trees=12 * n, duration=3600, **opts)
            fi = res["fill"]
            if fi["first_full"] is not None:
                lo = fi["first_full"] + 240
                hi = min(3000.0, fi["last_full"])
                if hi > lo:
                    res["window_stats"] = s.window(lo, hi)
                    res["bins"] = s.ttft_bins(lo, hi)
                else:
                    res["window_stats"] = res["bins"] = None
        w = res["window_stats"]
        sess = s.S[:res["arrived"]]
        rps = sum(len(x["reqs"]) for x in sess) / len(sess)
        row = dict(cap=n, trees=res["trees"], arrived=res["arrived"], window=w["window"] if w else None,
                   w=results.rnd(w, 4) if w else None, bins=results.rnd(res["bins"]) if res["bins"] else None,
                   fill=res["fill"], requests_per_session_replayed=rps, stats=results.rnd(res["stats"]))
        rows.append(row)
        if w:
            print(f"{model} {trace} {variant} N {n:3d} K {res['trees']:4d} window {w['window'][0]:.0f}-{w['window'][1]:.0f}: "
                  f"X {w['X']:.3f} TTFT {w['ttft']:.2f} (p50 {w['ttft_p50']:.2f}) decode {w['decode']:.2f} think "
                  f"{w['think']:.2f} cycle {w['cycle']:.2f} Little {w['little_ttft']:.2f} tok p50 {w['tok_ms_p50']:.1f} | "
                  f"B {w.get('B_log', 0):.1f} usage {w.get('usage_log', 0):.3f} P {w['P']:.0f} o {w['o']:.0f} n {w['n']:.0f} "
                  f"c_host {w['c_host']:.0f} | in service {w.get('in_service_tokens', 0)/1e6:.2f}M "
                  f"(distinct {w.get('in_service_distinct', 0)/1e6:.2f}M, {w.get('per_session_tokens', 0):.0f}/session) "
                  f"| max 5-min TTFT {max(b[3] for b in res['bins']):.2f}", flush=True)
        else:
            print(f"{model} {trace} {variant} N {n:3d}: no full-slot window ({res['fill']})", flush=True)
    d = derive(rows, model)
    rps_trace = REQ_PER_SESSION_TRACE[trace]
    d["capacity_sessions_s_trace_mean"] = d["X_max"] / rps_trace
    xrow = next(r for r in rows if r["cap"] == d["X_max_cap"])
    d["capacity_sessions_s_replayed"] = d["X_max"] / xrow["requests_per_session_replayed"]
    d["requests_per_session_trace"] = rps_trace
    d["requests_per_session_replayed_at_Xmax"] = xrow["requests_per_session_replayed"]
    d["gpu_plus_host_tokens"] = GPU_HOST[model]
    return rows, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--variant", default="pilot", choices=("pilot", "long"))
    ap.add_argument("--caps", default=",".join(map(str, CAPS)))
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    opts = {}
    for kv in a.opt:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        opts[k] = v
    caps = [int(x) for x in a.caps.split(",")]
    rows, d = run_cell(a.model, a.trace, a.variant, caps, opts)
    name = f"{a.variant}{('_' + a.tag) if a.tag else ''}"
    print(json.dumps(results.rnd(d), indent=1))
    out = dict(model=a.model, trace=a.trace, variant=a.variant, opts=opts, rows=rows, derived=d)
    with open(f"knee_{a.model}_{a.trace}_{name}.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    if not a.no_write:
        results.update("knee_runs", dict(derived=results.rnd(d), opts=opts, curve=[
            dict(N=r["cap"], X=r["w"]["X"] if r["w"] else None, ttft=r["w"]["ttft"] if r["w"] else None,
                 cycle=r["w"]["cycle"] if r["w"] else None,
                 in_service_tokens=r["w"].get("in_service_tokens") if r["w"] else None) for r in rows]),
            key=f"{CELL[(a.model, a.trace)]}/{name}")


if __name__ == "__main__":
    sys.exit(main())
