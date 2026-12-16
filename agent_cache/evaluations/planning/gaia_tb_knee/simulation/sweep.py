"""Step 4: the open-arrival sweep in simulation (unified): client arrival rule, the first K sessions of seed 0 (all that
arrive before the 1 h wall cap), window 900-3000 s. CPU only. Writes sweep_<cell>.json and result.json's rate_sweep.

    python3 -B sweep.py --model 14B --trace gaia --caps 24,32,40
"""
import argparse
import json
import sys

import results
import sim

RATES = [0.025, 0.050, 0.075, 0.100, 0.125, 0.175, 0.250]
CELL = {("14B", "gaia"): "14B_GAIA", ("14B", "tb"): "14B_TerminalBench", ("30B", "gaia"): "30B_GAIA",
        ("30B", "tb"): "30B_TerminalBench", ("14B", "swebench"): "14B_FreeInference", ("30B", "swebench"): "30B_FreeInference"}
RPS = {"gaia": 21.4, "tb": 28.0, "swebench": 58.8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--caps", required=True)
    ap.add_argument("--rates", default=",".join(map(str, RATES)))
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
    cell = CELL[(a.model, a.trace)]
    tr = sim.prepare_trace(a.trace, 0)
    out = dict(model=a.model, trace=a.trace, cell=cell, opts=opts, caps={})
    for cap in [int(x) for x in a.caps.split(",")]:
        rows = []
        for rate in [float(x) for x in a.rates.split(",")]:
            K = len(sim.arrival_times(rate, 0, 3600.0, 100000))
            res, s = sim.run_case(a.model, a.trace, cap=cap, rate=rate, trees=K, duration=3600, window=(900, 3000),
                                  **opts)
            w, f = res["window_stats"], res["fill"]
            sess = s.S[:K]
            rps = sum(len(x["reqs"]) for x in sess) / K
            # arrivals in the window and the requests they offer (offered load as the rate sweep's table: arrivals a
            # second x requests a session of the arriving sessions)
            arr = sim.arrival_times(rate, 0, 3600.0, K)
            offered = rate * rps
            full = [tm for tm, lv, _f, _w in s.lanes if lv >= cap]
            full_win = [tm for tm in full if 900 <= tm <= 3000]
            row = dict(rate=rate, K=K, requests_per_session_replayed=rps, offered_req_s=offered,
                       X=w["X"], ttft=w["ttft"], ttft_p50=w["ttft_p50"], ttft_p90=w["ttft_p90"], ttft_p99=w["ttft_p99"],
                       decode=w["decode"], think=w["think"], live_mean=w["live"], B=w.get("B_log"), usage=w.get("usage_log"),
                       n=w["n"], P=w["P"], slots_first_full_s=f["first_full"], slots_last_full_s=f["last_full"],
                       full_share_of_window=len(full_win) / 36.0, waiting_at_3000=f["waiting_at_3000"],
                       live_at_3000=f["live_at_3000"], started=res["started"],
                       tokens_in_service=w.get("in_service_tokens"), tokens_in_service_distinct=w.get("in_service_distinct"),
                       max_5min_ttft=max(b[3] for b in res["bins"]))
            rows.append(row)
            print(f"{cell} cap {cap} rate {rate:.3f} K {K}: X {w['X']:.3f} (offered {offered:.2f}) TTFT {w['ttft']:.2f} "
                  f"(p50 {w['ttft_p50']:.2f} p99 {w['ttft_p99']:.1f}) live {w['live']:.1f} | slots full from "
                  f"{f['first_full']} ({100*row['full_share_of_window']:.0f}% of window records) waiting at 3000: "
                  f"{f['waiting_at_3000']} | in service {row['tokens_in_service_distinct']/1e6:.2f}M distinct", flush=True)
        # saturation: the lowest rate whose slots fill inside the window and leave sessions waiting at 3,000 s
        sat = next((r["rate"] for r in rows if r["slots_first_full_s"] is not None and r["slots_first_full_s"] <= 3000
                    and (r["waiting_at_3000"] or 0) > 0), None)
        Xsat = max(r["X"] for r in rows)
        rps_tr = RPS[a.trace]
        cap_sessions = Xsat / rps_tr
        out["caps"][str(cap)] = dict(rows=rows, saturates_at_rate=sat, X_plateau=Xsat,
                                     capacity_sessions_s=cap_sessions,
                                     rate_0125_over_capacity=0.125 / cap_sessions,
                                     rate_0125_at_least_1_5x=0.125 >= 1.5 * cap_sessions)
        print(f"{cell} cap {cap}: saturates at rate {sat}; plateau X {Xsat:.3f}; capacity {cap_sessions:.4f} sessions/s "
              f"(trace {rps_tr} req/session); 0.125 = {0.125/cap_sessions:.2f} x capacity", flush=True)
    name = f"sweep_{cell}{('_' + a.tag) if a.tag else ''}"
    with open(name + ".json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    if not a.no_write:
        results.update("rate_sweep_runs", results.rnd(out, 4), key=name)


if __name__ == "__main__":
    sys.exit(main())
