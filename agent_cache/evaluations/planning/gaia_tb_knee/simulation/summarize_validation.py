"""Compact validation rows (measured vs simulated) from validation_<tag>.json into result.json's validation_swebench."""
import json
import sys

import results

tag = sys.argv[1] if len(sys.argv) > 1 else "base"
v = json.load(open(f"validation_{tag}.json"))
rows = []
for model, caps in v["caps"].items():
    for r in caps:
        m, s = r["measured"], r["sim"]
        rows.append(dict(model=model, kind="closed loop (knee pilot / cap sweep), measured window", cap=r["cap"],
                         window=r["window"], note=m.get("note"),
                         X_meas=m["X"], X_sim=s["X"], X_err_pct=round(r["X_err_pct"], 1),
                         ttft_meas=m["ttft"], ttft_sim=s["ttft"], decode_meas=m["decode"], decode_sim=s["decode"],
                         think_meas=m["think"], think_sim=s["think"], cycle_meas=m["cycle"], cycle_sim=s["cycle"],
                         tok_ms_p50_meas=m["tok_p50"], tok_ms_p50_sim=s["tok_ms_p50"], B_meas=m["B"],
                         B_sim=s.get("B_log"), usage_meas=m["usage"], usage_sim=s.get("usage_log"),
                         n_meas=m["n"], n_sim=s["n"], tag_meas="measured (closed_loop.py rows, server logs)",
                         tag_sim="derived (simulation)"))
for model, rr in v["rates"].items():
    for r in rr:
        m, s, f = r["measured"], r["sim"], r["fill"]
        rows.append(dict(model=model, kind="open arrivals, window 900-3000 s", rate=r["rate"], K=r["K"],
                         X_meas=m["X"], X_sim=s["X"], X_err_pct=round(r["X_err_pct"], 1), ttft_meas=m["ttft"],
                         ttft_sim=s["ttft"], slots_full_from_meas=m["slots_full_from"],
                         slots_full_from_sim=f["first_full"], waiting_at_3000_meas=m["waiting_at_3000"],
                         waiting_at_3000_sim=f["waiting_at_3000"], B_sim=s.get("B_log"), usage_sim=s.get("usage_log"),
                         tag_meas="measured (evaluations/rate/figures_<model>/rate_sweep_s0.csv)",
                         tag_sim="derived (simulation)"))
results.update("validation_swebench", results.rnd(rows))
print(len(rows), "rows written")
