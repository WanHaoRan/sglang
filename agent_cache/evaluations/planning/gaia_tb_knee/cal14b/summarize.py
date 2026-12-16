"""Assemble result.json's 'summary' from the computed sections (no number typed by hand except the KNEE.md references)."""
import json

from common import save_result

R = json.load(open("result.json"))
f, dm, pm = R["facts"], R["decode_model"], R["prefill_model"]
sat = {f"{r['run']} {r['window'][0]}-{r['window'][1]}": r for r in R["saturation"]["rows"]}
ct = R["client_decode_per_token"]
oos = R["out_of_sample"]["results"]["all-run coefficients"]
oosb = R["out_of_sample"]["results"]["below-knee coefficients (2-term decode)"]
rp = R["recipe"]["predictions"]
r2 = lambda x, n=3: round(float(x), n)  # noqa: E731
pd = dm["pooled_huber"]
pB = pm["B_interval_excess"]["unified unambiguous Huber"]
pA = pm["A_direct_continuation_chunks"]
c48 = sat["cap_unified_n48 360-1860"]
S = {
 "1_facts (measured; server.log start-up lines, identical in all 18 runs)": {
   "gpu_pool_tokens": f["gpu_kv_pool_tokens"], "gpu_pool_GiB": f["gpu_kv_pool_GiB"],
   "host_pool_tokens": f["host_pool_tokens"], "host_pool_GB_decimal": f["host_pool_GB_decimal"],
   "weights_GiB": f["weights_GiB"], "kv_bytes_per_token": f["kv_bytes_per_token"],
   "max_running_requests": f["max_running_requests"], "chunked_prefill_size": f["chunked_prefill_size"],
   "max_prefill_tokens": f["max_prefill_tokens"], "decode_log_interval": f["decode_log_interval"],
   "page_size": f["page_size"], "context_len": f["context_len"], "attention": f["attention_backend"],
   "overlap_on": f["overlap_scheduler_on"], "mixed_chunk": f["mixed_chunk"],
   "engines": f["engine_by_method"], "eviction": f["radix_eviction_policy_by_method"],
   "engine_code_note": "the two frozen copies differ only in managers/, mem_cache/, arg_groups, environ.py; layers/, "
                       "models/, model_executor/, sampling/ identical (diff -rq, measured)"},
 "2_decode_step (measured fit; decode-only 40-step intervals, all 18 runs)": {
   "T_seconds": f"T(B,K) = {r2(pd['d0_ms'])} ms + ({r2(pd['d1_ms_per_req'],4)} ms) x B + {r2(pd['d2_ns_per_token'],2)} ns x K",
   "R2": r2(pd["R2"], 4), "rmse_ms": r2(pd["rmse_ms"], 2), "n_intervals": pd["n"],
   "run_bootstrap_95": pd["run_bootstrap_95_ols"], "kv_read_TBps": r2(pd["kv_read_TBps"], 2),
   "two_term": dm["two_term_huber_no_B"], "unified": dm["by_method_unified"], "sglang_hicache": dm["by_method_sglang_hicache"],
   "per_run_mean_residual_pct_range": [r2(min(v["resid_pct"] for v in dm["per_run"].values()), 2),
                                       r2(max(v["resid_pct"] for v in dm["per_run"].values()), 2)],
   "saturated_window_residual_ms_range": [r2(min(v["win_resid_ms"] for v in dm["per_run"].values() if v["win_resid_ms"] is not None), 2),
                                          r2(max(v["win_resid_ms"] for v in dm["per_run"].values() if v["win_resid_ms"] is not None), 2)],
   "curvature": dm["linearity_resid_by_K"], "below_knee_only": dm["below_knee_only_huber"]},
 "3_prefill (measured fits)": {
   "form": "batch seconds = p0 + p1*n + p2*n*(c + n/2), summed over the batch's requests; chunks of 8,192",
   "interval_excess_unified": pB, "interval_excess_sglang_hicache": pm["B_interval_excess"]["sglang_hicache unambiguous Huber"],
   "direct_chunks_all": pA["all Huber"], "direct_chunks_partial": pA["partial (new < 8192) Huber"],
   "direct_full_8192_chunks": pA["full 8192 (no intercept) Huber"], "small_n_floor": pm["A_shape_small_n"][:3],
   "flops": pm["anchor_flops"], "anchor_cold_20000": pm["anchor_cold_20000"],
   "anchor_cap128": {k: v for k, v in pm["anchor_cap128"].items() if "cap_unified_n128" in k},
   "ttft_check_r025": "TTFT = model + 20-30 ms flat for n 145-5,044 (unified), 20-43 ms (sglang_hicache); ttft_check_r025"},
 "4_saturation (measured X, B, K, n, o; derived T, s_pre, shares)": {
   k: {x: (r2(v[x], 4) if isinstance(v[x], float) else v[x]) for x in
       ("label", "X_measured", "X_pred_no_residual", "X_err_pct", "B", "K", "K_over_B", "usage", "T_pure_ms",
        "step_effective_ms", "prefill_share", "decode_share", "residual_share", "o_client", "o_dec_server",
        "n_uncached_server", "n_uncached_client", "P_client", "s_pre", "decode_s_per_request", "s_res", "inv_X",
        "batches_per_request", "live_sessions")} for k, v in sat.items()},
 "5_client_t_tok (measured)": {
   "by_window": [{x: (r2(v[x], 2) if isinstance(v[x], float) else v[x]) for x in
                  ("run", "window", "label", "B_server", "live_sessions", "client_ms_per_token_mean",
                   "client_ms_per_token_p50", "server_step_effective_ms", "T_pure_ms", "model_T_plus_B_spre_over_o_ms")}
                 for v in ct["by_window"]] + ct["by_window_rate_0.025"],
   "binned_below_knee": ct["binned_by_B_during_decode"]["below knee (cap 24, r025, r050; both methods)"]},
 "6_recipe_and_out_of_sample (derived)": {
   "recipe": R["recipe"]["formulas"],
   "inputs_rule": "use the requests the run's window will serve (window_sim.run_case: the client's seeded selection and "
                  "arrivals plus a session-level closed loop), not trace-wide means",
   "oos_all_run_coefficients": oos["check"], "oos_below_knee_coefficients": oosb["check"],
   "oos_window_mix_cap48": oos["cap48"]["mix"], "measured_window_mix_cap48": R["recipe"]["inputs"]["cap_unified_n48: window's requests (client records)"],
   "trace_wide_inputs_prediction": {k: rp[k] for k in rp if k.startswith("whole trace") and "all runs, 3-term" in k and "0.960" in k},
   "replayed_sessions_inputs_prediction": {k: rp[k] for k in rp if k.startswith("cap_unified_n48: sessions replayed") and "all runs, 3-term" in k and "0.960" in k},
   "window_sensitivity": R["out_of_sample_window_sensitivity"]},
}
save_result("summary", S)
print(json.dumps(S["6_recipe_and_out_of_sample (derived)"]["oos_all_run_coefficients"], indent=1))
print(json.dumps(S["2_decode_step (measured fit; decode-only 40-step intervals, all 18 runs)"]["T_seconds"]))
print(json.dumps(c48 and {k: S["4_saturation (measured X, B, K, n, o; derived T, s_pre, shares)"]["cap_unified_n48 360-1860"][k] for k in ("X_measured", "X_pred_no_residual", "B", "K", "K_over_B", "usage", "T_pure_ms", "step_effective_ms", "prefill_share", "o_client", "n_uncached_server", "s_pre", "decode_s_per_request", "inv_X")}))
