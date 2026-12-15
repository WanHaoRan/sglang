"""Add the recipe text, caveats, the undetermined items and the script list to result.json (after assemble_result.py)."""
import json

CAL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b"
res = json.load(open(f"{CAL}/result.json"))
res["predict_recipe"] = (
    "Inputs, request-weighted over the requests a run's WINDOW serves (not whole sessions): P prompt, o output, n uncached, "
    "pairs = mean(n_i*c_i + n_i^2/2) (c_i cached prefix; if only means: n*(P - n/2), about +5% on SWE-bench), "
    "kappa = sum o_i*(P_i + o_i/2) / sum o_i (KV a decoding request holds), Z = mean think (0 for first requests), cap N. "
    "Get the window mix from sim_server.py (trace + the client's seeded arrivals + this cost model); whole-trace means put "
    "kappa 11-21% high and X_max 15% low on the SWE-bench pilot. "
    "Constants (30B, this H200; derived from the rate sweep): POOL 668,096; U 0.966 (pool usage at saturation); rK 1.0195 "
    "(#token per running request / kappa); b_sat 0.553 prefill batches a request at saturation; fh 0.976 (share of the cached "
    "prefix reloaded from host at saturation); TTFT0 0.07 s. "
    "T(B,K) = 2.977 ms + 0.006 ms*B + 25.4 ns*K + 4.328 ms*(1 - 0.85^B). pre(b) = 16.72 ms*b + 11.87 us*n + 1.347 ns*pairs. "
    "h2d = 0.104 us*fh*(P - n) (sglang_hicache: 0.856 us). "
    "(1) B_sat = min(64, N, U*POOL/(rK*kappa)) = min(64, N, 633,200/kappa); K_sat = rK*kappa*B_sat (645,600 when the pool binds). "
    "(2) 1/X_max = o*T(B_sat, K_sat)/B_sat + pre(0.553) + h2d. "
    "(3) Client decode time a token: at saturation t_tok = B_sat/(o*X_max); below it t_tok(B) = T(B, rK*kappa*B) + B*(pre(1) + h2d)/o "
    "with B the time-mean number of requests decoding (Little: B = X*(o-1)*t_tok; solve with X = N/(TTFT0 + o*t_tok + Z)); "
    "within +-3% for B >= 6, 7-20% low for B < 6. "
    "(4) Knee: N* = B_sat*(o-1)/o + X_max*(TTFT0 + Z). "
    "SWE-bench check (cap-96 window: P 23,623, o 188.9, n 575, pairs/n 22,332, kappa 26,660; Z 2.58 s from cap 32): B_sat 23.75, "
    "T 23.73 ms; 1/X = 188.7 decode + 33.4 prefill + 2.3 h2d ms -> X_max 4.455 (measured 4.482); N* 35.4-35.8 (measured 36.1). "
    "For curves by cap (X, TTFT, cycle) and N* by KNEE.md's rule run: python3 -B sim_server.py --trace <trace.programs.jsonl.gz> "
    "--caps 16,24,32,48,64,96,128 [--rate 0.65 --k-per-cap 3 --duration 2400]; on SWE-bench it gives X_max 4.558, cap 32 below the "
    "knee, cycle 8.08 s, N* 36.8 (measured 4.482, cap 32, 8.06 s, 36.1).")
res["caveats"] = [
    "sglang_hicache ran frozen/engine_fa3fix_20261122 (radix eviction lru, next-turn prefetch off), not unified's engine_main1f68_20261201: "
    "its decode/prefill GPU costs agree with unified's within about 1%, but its exposed host-load cost is 8.2x (0.856 vs 0.104 us a token) and it "
    "recomputes more at high rates (n 981 and 1,266 vs 590 and 588 at 0.100/0.125), so its X is lower (3.79/3.47 vs 4.14/3.95 req/s).",
    "The decode form is phenomenological: d1 is not distinguishable from 0 (95% -0.005..0.015 ms), q = 0.15 is fitted (flat 0.12-0.18); "
    "interval residual sd 29 ms on a mean 871 ms interval (p5/p95 -5.7/+5.7%).",
    "Calibrated over B 1-34 (window means 2.5-25), K up to the pool, P up to 128K, n mostly < 8,192 (0.1% of unified requests above); large n "
    "only checked on isolated cold prefills (16,384 tokens: model +2%; 20,000: model -12.6% vs the 0.637 s client TTFT, first chunk of a fresh "
    "server, other engine copy engine_ec_20261111d, 99,968-token pool).",
    "No SSD term: caps 96/128 got 15.6-18.7% of cached tokens from SSD and still held X; traces whose live contexts overflow the 1.63M-token "
    "host pool more (GAIA's larger sessions) may see refused reads and recompute that this model does not price.",
    "Saturation constants U, rK, b_sat, fh, TTFT0 are SWE-bench measurements (r100/r125 unified, r025/r050); b_sat reflects unified's prefill "
    "load hold (SGLANG_HICACHE_PREFILL_LOAD_HOLD_STEPS=16); +-10% on b_sat moves X by about 0.4%.",
    "Workload means must be the replayed window's mix: whole-session trace means give X_max 3.81 (-15%) and N* 33.4 (-7.6%) on the SWE-bench "
    "pilot. The constant-TTFT window simulation (window_mix.py) is biased high at caps 96/128 (+7.6%, +12.9%) because real TTFT ramps up from "
    "about 0 while the server fills; sim_server.py supersedes it.",
    "sim_server.py's client t_tok at saturation is 3-4% low (26.9-27.1 vs 27.8-28.2 ms) while its X is right; its TTFT is 0.2-0.3 s high at caps 32/48.",
    "The closed-form t_tok is 7-20% low at B < 6 (a decoding request sees itself); B+1 overshoots 3-5% for B >= 4; the step simulation gets low B right.",
    "Seed 0 only, one GPU; window throughput moves a few % with the window's bounds (simulated cap 48: 4.106 over 360-1140 s, 4.251 over 360-1200 s; "
    "the measured five-minute rates at cap 48 were 3.42-5.51).",
    "The out-of-sample test shares the trace and the GPU with the training runs (only the knee pilot's logs were held out); GAIA and "
    "Terminal-Bench transfer is an estimate until their knee pilots run (both traces are single-stream with the same request fields, checked).",
    "The previous attempt's lost scripts (build_all, fit_joint, fit_final) were recreated from its transcript; its coefficients reproduce to 4 digits.",
]
res["could_not_determine"] = [
    "The GPU UUID from the run logs (they name only NVIDIA_H200; evaluations/rate/README.md states GPU-dfe98332).",
    "A physical split of d0 and de (weights/expert reads vs fixed launch cost): only the fitted sum is identified.",
    "Whether p0 is a per-batch or per-chunk cost when a batch mixes requests: the logs give one line a batch, and the fit counts lines.",
    "An independent anchor for the exposed host-to-GPU cost (h): it is identified only inside the interval fit.",
    "The prefill cost of n > 8,192 inside loaded runs (too few such requests in unified's windows).",
]
res["scripts"] = [f"{CAL}/{s}" for s in (
    "parse_logs.py", "intervals.py", "assign.py", "build_all.py", "fit_joint.py", "fit_final.py", "facts.py", "anchors.py",
    "operating_points.py", "ttok_bins.py", "ttok_variant.py", "ttft_by_k.py", "recipe.py", "window_mix.py", "sim_server.py",
    "stream_check.py", "debug_progress.py", "debug_plays.py", "assemble_result.py", "finalize_result.py",
    "model.py (previous attempt, superseded by fit_final.json)", "saturation.py (previous attempt, superseded by operating_points.py)")]
res["outputs"] = [f"{CAL}/{s}" for s in (
    "result.json", "fit_final.json", "facts.json", "anchors.json", "operating_points.json", "ttok_bins.json", "recipe_validation.json",
    "window_mix.json", "sim_validation.json", "sim_knee_swebench.json", "parsed/*.json", "intervals_all.pkl", "joint_table.pkl", "*_out.txt")]
json.dump(res, open(f"{CAL}/result.json", "w"), indent=1, default=float)
print("ok", len(json.dumps(res, default=float)))
