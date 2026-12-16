"""Collect the step outputs into result.json's "summary" (the numbers the hand-off reports, with their tags)."""
import glob
import json
import os

from common import r, save

H = os.path.dirname(os.path.abspath(__file__))
ld = lambda f: json.load(open(os.path.join(H, f)))  # noqa: E731
TS, V1, V2, VP, C, S = (ld(f) for f in ("trace_stats.json", "v1_swebench.json", "v2_swebench.json",
                                         "validate_procedure.json", "cells.json", "sensitivity.json"))
flights = {os.path.basename(f): ld(os.path.basename(f)) for f in sorted(glob.glob(os.path.join(H, "flight*.json")))}

val = []
for mk, meas in (("14B", dict(X=2.847, cycle=9.09, N=25.9)), ("30B", dict(X=4.482, cycle=8.06, N=36.1))):
    for lab, d in (("v1: the replayed sessions' full requests (first 3N, seed-0 order)", V1[mk]),
                   ("v2: the pilot window's requests (sim.py), KNEE.md's caps", V2[mk]["knee"])):
        for tt in ("ttft_own", "ttft_swe"):
            k = d[tt]
            val.append(dict(model=mk, version=lab, ttft=("own prefill + half a step + 10 ms, no queueing" if tt == "ttft_own"
                                                           else "measured below-knee TTFT (0.38 / 0.67 s)"),
                            X_max_pred=k["X_max"], X_max_meas=meas["X"], X_err_pct=k["X_err_pct"],
                            cycle_pred=k["cycle_s"], cycle_meas=meas["cycle"], cycle_err_pct=k["cycle_err_pct"],
                            N_star_pred=k["N_star"], N_star_meas=meas["N"], N_err_pct=k["N_err_pct"]))
    p = VP[mk]["cells_procedure"]
    val.append(dict(model=mk, version="v2 as applied to the cells (fixed point: ceiling at f N*, cycle at N*, pooled caps)",
                    ttft="measured below-knee TTFT", X_max_pred=p["knee"]["X_max"], X_max_meas=meas["X"],
                    X_err_pct=p["X_err_pct"], cycle_pred=p["knee"]["cycle_s"], cycle_meas=meas["cycle"],
                    cycle_err_pct=p["cycle_err_pct"], N_star_pred=p["knee"]["N_star"], N_star_meas=meas["N"],
                    N_err_pct=p["N_err_pct"], N_err_pct_ttft_own=p["N_err_pct_ttft_own"]))
    sp = V2[mk]["knee"]["sim_pilot_rule"]
    val.append(dict(model=mk, version="KNEE.md's rule on the simulated pilot (sim.py rows)", X_max_pred=sp["X_max"],
                    X_max_meas=meas["X"], X_err_pct=100 * (sp["X_max"] / meas["X"] - 1), cycle_pred=sp["cycle"],
                    cycle_meas=meas["cycle"], cycle_err_pct=100 * (sp["cycle"] / meas["cycle"] - 1), N_star_pred=sp["N_star"],
                    N_star_meas=meas["N"], N_err_pct=100 * (sp["N_star"] / meas["N"] - 1)))
    for rate, v in V2[mk]["rates"].items():
        val.append(dict(model=mk, version=f"rate sweep plateau at {rate} (window 900-3000 s, cap {v['cap']})",
                        X_max_pred=v["X_cf_on_sim_mix"], X_max_meas=v["X_meas"],
                        X_err_pct=100 * (v["X_cf_on_sim_mix"] / v["X_meas"] - 1), X_sim=v["X_sim"]))

cells = []
for name, c in C.items():
    v2 = c["v2_window_mix"]["knee"]
    mem = c["memory_at_cap"]
    sp = c["simulated_pilot"]
    cells.append(dict(
        cell=name, X_max_req_s=v2["X_max"], cycle_s=v2["cycle_s"], N_star=v2["N_star"],
        N_star_range=c["N_star_range"]["rss"], cap_raw=c["cap"]["cap_raw"], cap_range=c["cap"]["cap_range_rss"],
        capacity_sessions_s=c["capacity"]["sessions_per_s"], running_batch_at_saturation=v2["B_sat"],
        tokens_per_running_request=v2["K_sat"] / v2["B_sat"],
        unique_pool_tokens_per_running_request=v2["K_pool"] / v2["B_sat"],
        tokens_in_service_per_session=mem["held_tokens_per_session"], tokens_in_service_at_cap=mem["tokens_in_service"],
        share_of_gpu_plus_host=mem["share_of_gpu_plus_host"], one_second_rule_N=c["simulated_grid"]["first_cap_ttft_over_1s"],
        cycle_parts=dict(ttft=v2["ttft_s"], decode=v2["decode_s_cycle"], t_tok_ms=v2["cycle_t_tok_ms"], think=v2["think_s"]),
        versions=dict(v0_whole_trace=c["v0_whole_trace"]["knee"]["N_star"], v1_replayed=c["v1_replayed_sessions"]["knee"]["N_star"],
                      v2_window=v2["N_star"], v2_ttft_own=c["v2_window_mix"]["knee_ttft_own"]["N_star"]),
        simulated_pilot=dict(caps=sp["caps"], X={k: v["X"] for k, v in sp["rows"].items()},
                             ttft={k: v["ttft"] for k, v in sp["rows"].items()}, N_star_rule=sp["N_star"],
                             still_rising=sp["still_rising_at_top"]),
        plan_ratio_method=c["plan_ratio_method"], u=c["u"]["value"], dS=c["dS_shared_prefix_extra"]))
summary = dict(validation_swebench=val, cells=cells, flights=flights,
               sensitivity={k: dict(base_N=v["base_N"], ranked=v["ranked"][:6],
                                    top=[dict(input=x, **{kk: v["rows"][x][kk] for kk in ("dN_minus20_pct", "dN_plus20_pct",
                                                                                         "cap_minus20", "cap_plus20")})
                                         for x in v["ranked"][:6]]) for k, v in S.items()})
save("summary", r(summary, 4))
print(json.dumps(r(cells, 3), indent=1)[:6000])
