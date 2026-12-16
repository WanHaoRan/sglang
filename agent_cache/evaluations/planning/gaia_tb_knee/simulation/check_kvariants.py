"""Which KV count the decode step should use: the simulation's held tokens (distinct), summed context of decoding
requests, and summed context of held/chunked requests, against the measured Decode-line #token (K_log) and the client's
summed KV (check_rk.py). CPU only."""
import sim
MEAS = {("14B", 24): (526900, 526005), ("14B", 48): (571353, 556575), ("30B", 32): (602618, 598238),
        ("30B", 64): (645859, 630893), ("30B", 96): (646386, 633058)}
WIN = {("14B", 24): (300, 1080, 72, 10800), ("14B", 48): (360, 1860, 144, 10800), ("30B", 32): (300, 900, 96, 2400),
       ("30B", 64): (360, 1740, 192, 2400), ("30B", 96): (420, 1800, 288, 2400)}
for mode in ("sum", "sum_held", "distinct"):
    for (model, cap), (lo, hi, K, dur) in WIN.items():
        rk = 1.0 if mode != "sum" else sim.MODELS[model]["rK"]
        res, s = sim.run_case(model, "swebench", cap=cap, rate=0.65, trees=K, duration=dur, window=(lo, hi), attn_kv=mode, rK=rk)
        w = res["window_stats"]
        kl, ks = MEAS[(model, cap)]
        print(f"{mode:9s} rK {rk:.4f} {model} cap {cap:3d}: X {w['X']:.3f} TTFT {w['ttft']:.2f} decode {w['decode']:.2f} tok p50 {w['tok_ms_p50']:.1f} | "
              f"sim L {w['K_log']:.0f} (meas K_log {kl}) sim K_sum {w['K_sum']:.0f} (client {ks}) K_held {w['K_held']:.0f} "
              f"(K_sum+held)/K_sum {(w['K_sum']+w['K_held'])/w['K_sum']:.4f} L/K_sum {w['K_log']/w['K_sum']:.4f} meas {kl/ks:.4f}", flush=True)
