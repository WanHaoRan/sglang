"""Assemble result.json from the outputs in this folder (facts.json, fit_final.json, anchors.json,
operating_points.json, ttok_bins.json, recipe_validation.json, window_mix.json, sim_validation.json,
sim_knee_swebench.json). Every number carries its source; tags: measured / derived / estimate."""
import json

import numpy as np

import fit_joint as fj

CAL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b"
L = lambda f: json.load(open(f"{CAL}/{f}"))
F, M, A, O, TB, V, WM, SV, SK = (L("facts.json"), L("fit_final.json"), L("anchors.json"), L("operating_points.json"),
                                 L("ttok_bins.json"), L("recipe_validation.json"), L("window_mix.json"),
                                 L("sim_validation.json"), L("sim_knee_swebench.json"))
C = M["fits"]["high"]["coef"]
BS = M["bootstrap_high"]
r64 = F["knee_n64"]
KNEE = "results/eval_qwen3_30b_knee/30B_FreeInference/unified/n<cap>_s0"
RATE = "evaluations/rate/r<rate>/30B_FreeInference/<method>/n64_s0"


def T(B, K, c=C):
    return c["d0"] + c["d1"] * B + c["d2"] * K + c["de"] * fj.E(B)


facts = {
    "source": "server.log + server_args.txt of all 16 runs (knee pilot caps 24-128 unified; rate sweep r025-r125 unified "
              "and sglang_hicache), identical in every run unless noted; parsed by parse_logs.py, facts.py",
    "gpu_pool_tokens": dict(value=r64["gpu_pool_tokens"], tag="measured",
                            line="KV Cache is allocated. dtype: torch.bfloat16, #tokens: 668096, K size: 30.59 GB, V size: 30.59 GB; max_total_num_tokens=668096"),
    "gpu_pool_size": dict(value="61.18 GiB (K 30.59 + V 30.59; SGLang's 'GB' here is 2^30 bytes) = 65.7 GB", tag="measured"),
    "host_pool_tokens": dict(value=r64["host_pool_tokens"], tag="measured"),
    "host_pool_GB": dict(value=r64["host_pool_gb"], tag="measured", note="decimal GB: 1,627,648 x 98,304 B = 160.0e9 B (149.0 GiB); hicache_ratio 2.0, hicache_size 160"),
    "weights_GiB": dict(value=r64["weights_gb"], tag="measured", note="'Load weight end ... mem usage=57.02 GB' (2^30 units) = 61.2 GB decimal; avail 82.05 after weights, 19.00 after graphs"),
    "kv_bytes_per_token": dict(value=98304, tag="derived", note="48 layers x 4 KV heads x 128 x 2 (K,V) x 2 B; log check: (30.59+30.59) GiB / 668,096 = 98,326 B (rounding of the GiB figures); host 160.00e9 / 1,627,648 = 98,301 B"),
    "max_running_requests": dict(value=r64["max_running_requests"], tag="measured"),
    "chunked_prefill_size": dict(value=r64["chunked_prefill_size"], tag="measured"),
    "max_prefill_tokens": dict(value=r64["max_prefill_tokens"], tag="measured"),
    "decode_log_interval": dict(value=r64["args"]["decode_log_interval"], tag="measured", note="server_args; a Decode line every 40 decode steps, gen throughput = tokens since the previous Decode line / wall time since it (metrics_reporter.py report_decode_stats), so B = gen x dt / 40"),
    "decode_line_token_field": "#token = max_total_num_tokens - (available + evictable) (pool_stats_observer._get_token_info): KV held by running requests plus locked/in-flight entries; at saturation K/B is 1.1-2.5% above the client's KV per decoding request (rK, measured)",
    "other_args": dict(value={k: r64["args"][k] for k in ("attention_backend", "page_size", "context_length", "mem_fraction_static", "enable_mixed_chunk", "disable_overlap_schedule", "schedule_policy", "hicache_write_policy", "hicache_mem_layout", "hicache_storage_backend", "num_continuous_decode_steps", "moe_runner_backend")}, tag="measured"),
    "decode_cuda_graph_bs": dict(value=r64["decode_graph_bs"], tag="measured"),
    "retractions": dict(value=0, tag="measured", note="no 'KV cache pool is full. Retract requests.' line in any of the 16 logs"),
    "engines": dict(value={"unified": "frozen/engine_main1f68_20261201 (arm three_tier_wc_oracle_v2_nu_owned, radix eviction return_chance, next-turn prefetch on)",
                           "sglang_hicache": "frozen/engine_fa3fix_20261122 (arm three_tier_wc, radix eviction lru, next-turn prefetch off)"},
                    tag="measured", note="run.txt engine= and server_args; sglang_hicache is NOT the same engine copy as unified"),
    "device": dict(value=r64["device"], tag="measured", note="MoE config lookup names NVIDIA_H200; the GPU UUID is not in the run logs (evaluations/rate/README.md states GPU-dfe98332)"),
}

hi = M["fits"]["high"]
decode = {
    "form": "T(B,K) = d0 + d1*B + d2*K + de*(1 - (1-q)^B), q = 0.15; B running requests, K KV tokens read (#token)",
    "fit": "OLS over decode-line intervals (40 decode steps + the prefill lines inside), jointly with the prefill terms and an engine-specific h2d term; 'high-load' set: knee caps 24-128 + rate 0.075-0.125, both engines; fit_final.py",
    "coef": dict(d0_ms=C["d0"] * 1e3, d1_ms=C["d1"] * 1e3, d2_ns_per_token=C["d2"] * 1e9, de_ms=C["de"] * 1e3, q=0.15, tag="derived"),
    "bootstrap95_5min_blocks": dict(d0_ms=[x * 1e3 for x in BS["d0"][::2]], d1_ms=[x * 1e3 for x in BS["d1"][::2]],
                                    d2_ns=[x * 1e9 for x in BS["d2"][::2]], de_ms=[x * 1e3 for x in BS["de"][::2]]),
    "fit_quality": dict(intervals=hi["n"], R2=hi["r2"], resid_sd_ms=hi["resid_sd_s"] * 1e3, mean_interval_ms=hi["mean_interval_s"] * 1e3,
                        rel_resid_p5_p50_p95=hi["rel_resid_p5_p50_p95"],
                        per_run_measured_over_model="0.995-1.005 on all 16 runs (fit_final_out.txt)",
                        pure_decode_only_fit="27,423 intervals without prefill: d0 2.986 d1 0.030 d2 24.3 ns de 4.40 ms, R2 0.9928; T at the reference points within 0.5% of the model"),
    "T_ms_at": {f"B{B}_K{K/1e3:.0f}k": T(B, K) * 1e3 for B, K in M["REF"]},
    "T_ms_at_95": {k: [x * 1e3 for x in v] for k, v in M["bootstrap_high_T_at_ref"].items()},
    "agreement": {g: dict(n=v["n"], T_ms=[x * 1e3 for x in v["T"]]) for g, v in M["T_at_ref_by_group"].items()},
    "agreement_summary": "T(B,K) at (2.5,77k), (6.6,196k), (19.1,603k), (22.8,646k): every separate fit (unified, sglang_hicache, knee caps, rate runs, low rates, high rates, pure-decode intervals) within -1.2%..+0.7% of the model; raw d1/de vary between fits (collinear), predictions do not",
    "q_profile": "R2 flat for q 0.12-0.18 (0.99602-0.99604); uniform routing's 8/128 = 0.0625 fits slightly worse (0.99586) with d0 3.42, d1 -0.09, de 8.29 ms (previous attempt's fit_q, reproduced coefficients at q 0.15)",
    "per_token_decode_cost_ms_at_saturation": "T/B = 23.72/22.8 = 1.04 ms of GPU a decoded token on SWE-bench (pool-bound B)",
}

ck = A["check_run"]
prefill = {
    "form": "per prefill batch: p0 + sum over its chunks [p1*n + p2*(n*prefix + n^2/2)], chunks of <= 8,192 tokens; one batch blocks all decoding (mixed chunks off)",
    "coef": dict(p0_ms_per_batch=C["p0"] * 1e3, p1_us_per_token=C["p1"] * 1e6, p2_ns_per_pair=C["p2"] * 1e9, tag="derived (same joint fit)"),
    "bootstrap95": dict(p0_ms=[x * 1e3 for x in BS["p0"][::2]], p1_us=[x * 1e6 for x in BS["p1"][::2]], p2_ns=[x * 1e9 for x in BS["p2"][::2]]),
    "h2d": dict(unified_us_per_token=C["h_unified"] * 1e6, sglang_hicache_us_per_token=C["h_hicache"] * 1e6, tag="derived",
                note="exposed GPU time per host->GPU token completed in the interval (h2d_done events)"),
    "per_token_view": "a token prefilled on a prefix c costs p1 + p2*(c + n/2): 11.9 + 1.347e-3*c us, e.g. 42.9 us at c = 23k; plus p0 a batch (16.7 ms)",
    "anchors": {
        "cold_20000_tokens": dict(measured_client_ttft_s=0.637, model_s=ck["cold20000"]["model_s"], model_chunks_s=ck["cold20000"]["model_chunks_s"],
                                  server_forward_s=ck["cold20000"]["server_forward_s"],
                                  note="results/20261122_012501_three_tier_wc_custom_L1100000_H30 (engine_ec_20261111d, isolated, pool 99,968): Prefill lines 0.230/0.227/0.145 s apart (0.602 s) against the model's 0.159/0.250/0.148; the first chunk was the server's first large prefill; client TTFT adds about 35 ms. Model -12.6% vs 0.637"),
        "cold_16384_tokens_x33": dict(measured_forward_p50_s=ck["cold16384"]["forward_s_p50"], range_s=ck["cold16384"]["forward_s_range"], model_s=ck["cold16384"]["model_s"],
                                      chunk_spacing_p50_s=[ck["cold16384"]["chunk1_spacing_s_p50"], ck["cold16384"]["chunk2_spacing_s_p50"]],
                                      note="same check run, its 33 filler requests (1 output token): model +2% (0.409 vs 0.401 s)"),
        "engine_online_fit_30B": {t: dict(a_us=v["a_us_p50"], b_ns_per_t2c2=v["b_ns_p50"], per_pair_ns=v["b_per_pair_ns"]) for t, v in A["online_fit"].items()},
        "engine_online_fit_note": "HICACHE_EVT prices rec_a_us/rec_b_ns (PrefillCostModel: s = a*new + b*(total^2 - cached^2), turns admitted at once); at low load (r025, r050) b = 0.708-0.719 ns = 1.415-1.438 ns a pair against p2 1.347 (+5-7%), a = 21.5-24.0 us (it absorbs p0 / n); the engine's own docstring: FA3 empty queue a 12.3-13.4 us, b 0.69-0.72 ns; at saturation the online fit freezes (few turns admitted at once) and is not usable",
        "14B_online_model": "95.8 us a token at cap 128 (evaluations/headline/14B_FreeInference/README.md; the 14B engine's rec_a). The 30B's prefill per uncached token at its ceiling (cap 128 window): 33.9 ms / 583 = 58 us (17 us batch share + 11.9 us linear + 29 us attention at 21.4k context); its online a there 58.6 us (b 0). So a 30B prefilled token costs about 0.6x the 14B's; the plan's 95.8 us must not be used for the 30B",
    },
}

sat_rows = []
for t in ["knee_n24", "knee_n32", "knee_n48", "knee_n64", "knee_n96", "knee_n128", "r075_unified", "r075_sglang_hicache",
          "r100_unified", "r100_sglang_hicache", "r125_unified", "r125_sglang_hicache", "r050_unified", "r025_unified"]:
    o = O[t]
    pr = o["per_req_s"]
    src = (KNEE.replace("<cap>", t.split("_n")[1]) if t.startswith("knee") else
           RATE.replace("<rate>", t[1:4]).replace("<method>", t.split("_", 1)[1]))
    sat_rows.append(dict(
        run=t, source=src, window_s=o["window"], tag="measured (server log + client) / derived (model terms)",
        saturated=o["server_queue_share"] > 0.9, server_queue_share=round(o["server_queue_share"], 3), busy_share=round(o["busy_share"], 3),
        B=round(o["B"], 2), client_decoding=round(o["client_decoding"], 2), K=round(o["K"]), K_per_B=round(o["K_per_B"]),
        kappa_client=round(o["kappa_client"]), usage=round(o["usage"], 4), step_eff_ms=round(o["step_eff_s"] * 1e3, 2),
        T_BK_model_ms=round(o["step_model_s"] * 1e3, 2), prefill_share=round(o["prefill_share"], 4), h2d_share=round(o["h2d_share"], 4),
        o_client=round(o["o_client"], 1), o_decode_server=round(o["o_decode_server"], 1), P=round(o["P_client"]), n_uncached_client=round(o["n_client"]),
        new_tokens_per_req_server=round(o["new_per_req"]), batches_per_req=round(o["batches_per_req"], 3), ctx_per_new=round(o["ctx_per_new"]),
        h2d_tokens_per_req=round(o["h2d_tokens_per_req"]), X_client=o["X_client"], X_server_busy=round(o["X_server"], 3),
        inv_X_meas_ms=round(o["inv_X_meas_s"] * 1e3, 1), inv_X_pred_ms=round(o["inv_X_pred_s"] * 1e3, 1),
        identity="1/X = %.1f prefill (%.1f batch + %.1f tokens + %.1f attention) + %.1f decode (o' x T/B) + %.1f h2d = %.1f ms vs %.1f measured (%+.1f%%)" % (
            (pr["prefill_batch"] + pr["prefill_tokens"] + pr["prefill_attention"]) * 1e3, pr["prefill_batch"] * 1e3, pr["prefill_tokens"] * 1e3,
            pr["prefill_attention"] * 1e3, pr["decode"] * 1e3, pr["h2d"] * 1e3, o["inv_X_pred_s"] * 1e3, o["inv_X_meas_s"] * 1e3,
            (o["inv_X_pred_s"] / o["inv_X_meas_s"] - 1) * 100),
        client_ttft_s=o["acc"]["ttft_s"], client_decode_s=o["acc"]["decode_s"], client_think_s=o["acc"]["think_s"], live=o["acc"]["live"]))

ttok_rows = []
for t in ["r025_unified", "r025_sglang_hicache", "r050_unified", "r050_sglang_hicache", "knee_n24", "knee_n32", "r075_unified",
          "r075_sglang_hicache", "knee_n48", "knee_n64", "r100_unified", "r100_sglang_hicache", "knee_n96", "knee_n128",
          "r125_unified", "r125_sglang_hicache"]:
    o = O[t]
    Bb = o["client_decoding"]
    pre1 = C["p0"] + C["p1"] * o["n_client"] + C["p2"] * o["ctx_per_new"] * o["n_client"]
    pred = T(Bb, Bb * o["kappa_client"] * 1.0195) + Bb * pre1 / o["o_client"]
    ttok_rows.append(dict(run=t, window_s=o["window"], region=("below knee" if o["server_queue_share"] < 0.1 else ("at knee" if o["server_queue_share"] < 0.9 else "past knee (saturated)")),
                          B_step_weighted=round(o["B"], 2), B_client_decoding_time_mean=round(Bb, 2), live_sessions=o["acc"]["live"],
                          t_tok_mean_ms=round(o["t_tok_mean_s"] * 1e3, 2), t_tok_p50_ms=round(o["t_tok_p50_s"] * 1e3, 2),
                          t_tok_sum_over_sum_ms=round(o["t_tok_sum_s"] * 1e3, 2), server_effective_step_ms=round(o["step_eff_s"] * 1e3, 2),
                          closed_form_ms=round(pred * 1e3, 2), tag="measured (client records) / derived (closed form)",
                          source=(KNEE.replace("<cap>", t.split("_n")[1]) if t.startswith("knee") else RATE.replace("<rate>", t[1:4]).replace("<method>", t.split("_", 1)[1]))))

edges = [0.5, 2, 4, 6, 8, 10, 12, 16, 20, 22, 24, 30]
bins = []
for lo, hi_ in zip(edges[:-1], edges[1:]):
    S = [x for x in TB if lo <= x["B"] < hi_]
    if S:
        bins.append(dict(B_range=[lo, hi_], bins=len(S), t_tok_ms=round(float(np.mean([x["t_sum"] for x in S])) * 1e3, 2),
                         t_p50_ms=round(float(np.mean([x["t_p50"] for x in S])) * 1e3, 2),
                         closed_form_ratio=round(float(np.mean([x["t_sum"] / x["pred_wl"] for x in S])), 3)))

sv = {t: dict(X_sim=v["sim"]["X"], X_meas=v["meas"]["X"], err=v["sim"]["X"] / v["meas"]["X"] - 1, ttft_sim=v["sim"]["ttft"], ttft_meas=v["meas"]["ttft"],
              cycle_sim=v["sim"]["cycle"], cycle_meas=v["meas"]["cycle"], t_tok_sim_ms=v["sim"]["t_tok_sum"] * 1e3, t_tok_meas_ms=v["meas"]["t_tok_sum"] * 1e3,
              kappa_sim=v["sim"]["kappa"], kappa_meas=v["meas"]["kappa"]) for t, v in SV.items()}
sk = SK
res = dict(
    model="Qwen/Qwen3-30B-A3B-Instruct-2507 on one H200 (FA3, bf16 KV, page 64, overlap scheduler on, mixed chunks off, chunk 8192, 64 running max, GPU pool 668,096 tokens, host 160 GB); 16 SWE-bench runs, seed 0",
    status="complete 2026-12-08 (resumed after the reboot; parse re-run, previous fits reproduced exactly, operating points, t_tok, recipe, window-mix and step simulation added)",
    facts=facts, decode_model=decode, prefill_model=prefill, saturation_points=sat_rows,
    client_decode_ms_vs_batch=dict(per_run=ttok_rows, bins_5min_all_runs=bins,
                                   note="closed form t_tok(B) = T(B, rK*B*kappa) + B*(p0 + p1 n + p2 pairs)/o with B the time-mean number decoding (client): band means 0.972-1.028 for B >= 6 (123 of 159 five-minute bins; 93 of them single bins within +-3%, all within 0.950-1.072), 7-20% low for B < 6 (a decoding request sees itself: inspection effect); B+1 instead overshoots 3-5%. The step simulation reproduces low B (r025: 8.47 vs 8.42 ms)"),
    recipe_constants=dict(sat=V["sat_constants"], source="r100_unified, r125_unified windows 900-3000 s (U, rK, b_sat, fh); r025+r050 both engines (TTFT0)", tag="measured"),
    validation=dict(
        protocol="cost model refit on the rate sweep only (57,835 intervals, R2 0.99683; coef_rate_only) + saturation constants from r100/r125 unified; tested on the knee pilot (unified, caps 24-128, 0.65 sessions/s, 40 min), whose logs were not used. Measured: X_max 4.482 (caps 96, 128), N* = 4.482 x 8.06 = 36.1 (cap 32's cycle), results/eval_qwen3_30b_knee/README.md section 3",
        closed_form_window_mix=V["knee"]["window_workload"], closed_form_trace_whole_sessions=V["knee"]["trace_workload"],
        closed_form_per_cap={t: dict(X_pred=v["pred"]["X_max"], X_meas=v["measured"]["X"], B_pred=v["pred"]["B_sat"], B_meas=v["measured"]["B"]) for t, v in V["tests"].items()},
        step_simulation_per_run=sv,
        step_simulation_knee_sweep=dict(rows=[dict(cap=r["cap"], window=r["window"], X=r["stats"]["X"], ttft=r["stats"]["ttft"], cycle=r["stats"]["cycle"], t_tok_ms=r["stats"]["t_tok_sum"] * 1e3) for r in sk["rows"] if r["stats"]],
                                        X_max=sk["X_max"], cap_below=sk["cap_below"], cycle_below=sk["cycle_below"], N_star=sk["N_star"],
                                        vs_measured=dict(X_max=4.482, N_star=36.1)),
        constant_ttft_window_mix={t: dict(X_pred=v["pred"]["X_max"], X_meas=v["measured"]["X"]) for t, v in WM.items()},
    ),
)
json.dump(res, open(f"{CAL}/result.json", "w"), indent=1, default=float)
print("wrote result.json", len(json.dumps(res, default=float)))
for r in ttok_rows:
    print(f"{r['run']:20s} {r['region']:22s} B {r['B_client_decoding_time_mean']:5.1f} t_tok mean {r['t_tok_mean_ms']:6.2f} p50 {r['t_tok_p50_ms']:6.2f} sum {r['t_tok_sum_over_sum_ms']:6.2f} closed form {r['closed_form_ms']:6.2f}")
