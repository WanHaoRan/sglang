"""The hand-off's structured answer, built from result.json (printed as JSON and saved as structured.json)."""
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, "result.json")))
S = R["summary"]
C = R["cells"]


def rd(x, n=3):
    if isinstance(x, dict):
        return {k: rd(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [rd(v, n) for v in x]
    return round(x, n) if isinstance(x, float) else x


val = []
for v in S["validation_swebench"]:
    if v["version"].startswith("rate sweep"):
        val.append(dict(model=v["model"], check=v["version"], X_pred=v["X_max_pred"], X_meas=v["X_max_meas"],
                        X_err_pct=v["X_err_pct"], tag="derived vs measured"))
    else:
        val.append(dict(model=v["model"], version=v["version"], ttft=v.get("ttft"), X_max_pred=v["X_max_pred"],
                        X_max_meas=v["X_max_meas"], X_err_pct=v["X_err_pct"], cycle_pred=v.get("cycle_pred"),
                        cycle_meas=v.get("cycle_meas"), cycle_err_pct=v.get("cycle_err_pct"), N_star_pred=v["N_star_pred"],
                        N_star_meas=v["N_star_meas"], N_err_pct=v["N_err_pct"], tag="derived vs measured (KNEE.md, 30B README 3)"))
fl = S["flights"]
f16 = fl["flight_eval_knee_14B_GAIA_14B_GAIA_unified_n16_s0_300_1800.json"]
fs = fl["flight_server_n16_s0_14B_300_1800.json"]
fd = fl["flight_decode_n16_s0_14B_300_1800.json"]
val.append(dict(model="14B", check="out of sample on GAIA: the parent's test flight, cap 16, K 96, window 300-1800 s "
                                   "(GPU-2eb1bb10)",
                X_meas=f16["measured"]["X"], X_closed_form_on_measured_mix=f16["closed_form_on_measured_mix"]["X_max"],
                X_sim=f16["simulated"]["X"], ttft_meas=f16["measured"]["ttft"], ttft_sim=f16["simulated"]["ttft"],
                cycle_meas=f16["measured"]["cycle"], cycle_sim=f16["simulated"]["cycle"],
                kappa_meas=f16["measured"]["mix"]["kappa"], kappa_sim=f16["simulated"]["mix"]["kappa"],
                P_meas=f16["measured"]["mix"]["P"], P_sim=f16["simulated"]["mix"]["P"],
                uncached_meas=f16["measured"]["n_measured"], uncached_arrays=f16["measured"]["n_arrays"],
                B_meas=fs["B_timemean"], u_meas=fs["u"], rK_meas=fs["rK"],
                decode_step_ms_meas=fd["step_ms_measured"], decode_step_ms_full_contexts=fd["T_ms_model_full_contexts"],
                decode_step_ms_unique_K=fd["T_ms_model_unique_K"],
                knee_implied=16 - f16["measured"]["X"] * (f16["measured"]["ttft"] - 0.50),
                tag="measured (client.jsonl, server.log, read-only) vs derived"))
f32 = fl.get("flight_eval_knee_14B_GAIA_14B_GAIA_unified_n32_s0_300_900.json")
fs32 = fl.get("flight_server_n32_s0_14B_300_900.json")
fd32 = fl.get("flight_decode_n32_s0_14B_300_900.json")
if f32:
    val.append(dict(model="14B", check="out of sample on GAIA: the parent's test flight, cap 32, K 192, PARTIAL window "
                                       "300-900 s (the run was still going)",
                    X_meas=f32["measured"]["X"], X_closed_form_on_measured_mix=f32["closed_form_on_measured_mix"]["X_max"],
                    X_sim=f32["simulated"]["X"], ttft_meas=f32["measured"]["ttft"], ttft_sim=f32["simulated"]["ttft"],
                    cycle_meas=f32["measured"]["cycle"], cycle_sim=f32["simulated"]["cycle"],
                    kappa_meas=f32["measured"]["mix"]["kappa"], kappa_sim=f32["simulated"]["mix"]["kappa"],
                    o_meas=f32["measured"]["mix"]["o"], o_sim=f32["simulated"]["mix"]["o"],
                    uncached_meas=f32["measured"]["n_measured"], uncached_arrays=f32["measured"]["n_arrays"],
                    B_meas=fs32["B_timemean"], u_meas=fs32["u"], u_derived=0.947, rK_meas=fs32["rK"],
                    queue_meas=fs32["queue_timemean"], decode_step_ms_meas=fd32["step_ms_measured"],
                    decode_step_ms_full_contexts=fd32["T_ms_model_full_contexts"],
                    decode_step_ms_unique_K=fd32["T_ms_model_unique_K"], ssd_reads_refused="0 of 166",
                    tag="measured (client.jsonl, server.log, read-only) vs derived"))
cells = []
for c in S["cells"]:
    name = c["cell"]
    cj = C[name]
    rng = cj["N_star_range"]
    sw = cj["rate_sweep_at_cap"]
    mem = cj["memory_at_cap"]
    sp = c["simulated_pilot"]
    notes = (f"v2 closed form: X_max on the pilot window's mix at the sweep cap ({cj['v2_window_mix']['cap_ceiling']}), "
             f"cycle {c['cycle_parts']['ttft']:.2f} TTFT + {c['cycle_parts']['decode']:.2f} decode "
             f"({c['cycle_parts']['t_tok_ms']:.1f} ms a token at B {cj['v2_window_mix']['knee']['B_knee']:.1f}) + "
             f"{c['cycle_parts']['think']:.2f} think on the mix at cap {cj['v2_window_mix']['cap_cycle']}; u {c['u']:.3f}, "
             f"shared prefix dS {c['dS']:.0f}. Other inputs: v0 whole trace {c['versions']['v0_whole_trace']:.1f}, v1 replayed "
             f"sessions {c['versions']['v1_replayed']:.1f}, whole-trace think {rng['other_inputs']['whole-trace think']:.1f}. "
             f"Simulated pilot on 4.16.3's caps {sp['caps']}: KNEE.md's rule gives {sp['N_star_rule']:.1f}"
             f"{' with X still rising at the top cap' if sp['still_rising'] else ''}. Plan's ratio method: X "
             f"{c['plan_ratio_method']['X_max']:.2f}, N* {c['plan_ratio_method']['N_star']:.1f}, cap "
             f"{c['plan_ratio_method']['cap']:.0f}. Capacity < 0.083: no 0.175/0.250 rates.")
    cells.append(dict(
        cell=name, X_max_req_s=c["X_max_req_s"], cycle_s=c["cycle_s"], N_star=c["N_star"], N_star_range=c["N_star_range"],
        cap_raw=c["cap_raw"], capacity_sessions_s=c["capacity_sessions_s"], running_batch_at_saturation=c["running_batch_at_saturation"],
        tokens_per_running_request=c["tokens_per_running_request"], tokens_in_service_per_session=c["tokens_in_service_per_session"],
        one_second_rule_N=c["one_second_rule_N"],
        memory_note=(f"cap {mem['cap']}: {mem['tokens_in_service']/1e6:.2f}M tokens in service (pilot window) = "
                     f"{100*mem['share_of_gpu_plus_host']:.0f}% of GPU pool + host ({mem['gpu_plus_host']/1e6:.2f}M); the sweep's "
                     f"900-3000 s window at 0.125: {100*sw['0.125']['share_of_gpu_plus_host']:.0f}%. Same metric on SWE-bench: "
                     f"14B cap 48 80% (0 reads refused), cap 96 153% (61% refused); 30B caps 64/96/128 71/101/129% (0 refused "
                     f"in 40 min). Unique pool tokens a running request {c['unique_pool_tokens_per_running_request']:.0f}."),
        notes=notes))
rates = []
for name in C:
    for rate, v in C[name]["rate_sweep_at_cap"].items():
        rates.append(dict(cell=name, cap=C[name]["cap"]["cap_rounded"], rate=float(rate), K=v["K"], offered_over_capacity=v["offered_over_capacity"],
                          X_sim=v["X_sim"], ttft_sim=v["ttft_sim"], live_sim=v["live_sim"], cap_binds=v["cap_binds"],
                          memory_share=v["share_of_gpu_plus_host"]))
out = dict(validation_swebench=rd(val), cells=rd(cells), rate_sweep=rd(rates))
json.dump(out, open(os.path.join(H, "structured.json"), "w"), indent=1)
print(json.dumps(out)[:200], "...", len(json.dumps(out)))
