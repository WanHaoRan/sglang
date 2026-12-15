"""Compact rate-sweep rows and the saturation verdict per cell into result.json's rate_sweep (from sweep_<cell>.json)."""
import json

import results

CELLS = ["14B_GAIA", "14B_TerminalBench", "30B_GAIA", "30B_TerminalBench"]
rows, verdicts = [], []
for cell in CELLS:
    d = json.load(open(f"sweep_{cell}.json"))
    for cap, c in d["caps"].items():
        for r in c["rows"]:
            rows.append(dict(cell=cell, cap=int(cap), rate=r["rate"], K=r["K"], X_req_s=r["X"],
                             offered_req_s=r["offered_req_s"], ttft_mean_s=r["ttft"], ttft_p50_s=r["ttft_p50"],
                             ttft_p99_s=r["ttft_p99"], slots_first_full_s=r["slots_first_full_s"],
                             full_share_of_window=r["full_share_of_window"], waiting_at_3000=r["waiting_at_3000"],
                             live_mean=r["live_mean"], tokens_in_service_distinct=r["tokens_in_service_distinct"],
                             tag="derived (simulation, seed 0, window 900-3000 s, 1 h wall cap)"))
        sat_rows = [r for r in c["rows"] if r["rate"] >= 0.125]
        x_hi = sum(r["X"] for r in sat_rows) / len(sat_rows)
        cap_lo = x_hi / {"GAIA": 21.4, "TerminalBench": 28.0}[cell.split("_")[1]]
        verdicts.append(dict(cell=cell, cap=int(cap), saturates_at_rate=c["saturates_at_rate"],
                             X_max_over_rates=c["X_plateau"], capacity_from_max=c["capacity_sessions_s"],
                             X_mean_at_rates_0125_to_0250=x_hi, capacity_from_high_rates=cap_lo,
                             rate_0125_over_capacity=[0.125 / c["capacity_sessions_s"], 0.125 / cap_lo],
                             rate_0125_over_saturating_rate=0.125 / c["saturates_at_rate"] if c["saturates_at_rate"] else None))
results.update("rate_sweep", results.rnd(rows, 4))
results.update("rate_sweep_verdicts", results.rnd(verdicts, 4))
for v in verdicts:
    print(json.dumps(results.rnd(v, 3)))
