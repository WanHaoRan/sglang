"""The recipe step by step on the out-of-sample cap-48 window mix (window_sim.py), for the write-up."""
import json

from common import save_result

R = json.load(open("result.json"))
mx = R["out_of_sample"]["results"]["all-run coefficients"]["cap48"]["mix"]
c24 = R["out_of_sample"]["results"]["all-run coefficients"]["cap24"]
d0, d1, d2 = 8.403e-3, -37.35e-6, 43.95e-9
p0, p1, p2 = 8.35e-3, 42.04e-6, 1.4199e-9
P, o, n, kap, think, pairs = mx["P"], mx["o"], mx["n"], mx["kappa"], mx["think"], mx["pairs"]
Bm = min(64, 0.96 * 593984 / kap)
T = d0 + d1 * Bm + d2 * kap * Bm
s_pre = p0 + p1 * n + p2 * pairs
X = 1 / (s_pre + o * T / Bm)
tt = T + Bm * s_pre / o
ttft = s_pre + tt
cyc = ttft + (o - 1) * tt + think
ex = dict(inputs=dict(P=round(P), o=round(o, 1), n=round(n), kappa=round(kap), think=round(think, 2), pairs=round(pairs)),
          B_max=round(Bm, 2), K_max=round(Bm * kap), T_max_ms=round(1e3 * T, 2), s_pre_ms=round(1e3 * s_pre, 1),
          decode_s_per_request=round(o * T / Bm, 4), X_max=round(X, 3), t_tok_max_ms=round(1e3 * tt, 1),
          TTFT_star_s=round(ttft, 3), cycle_star_at_ceiling_s=round(cyc, 2), N_star_with_ceiling_cycle=round(X * cyc, 1),
          cycle_24_replayed_s=round(c24["cycle_s"], 2), N_star_KNEE_definition=round(X * c24["cycle_s"], 1),
          note="N* per KNEE.md = X_max x cycle at cap 24 (the replayed cap-24 window); X_max x the ceiling's own cycle is the alternative")
print(json.dumps(ex, indent=1))
save_result("worked_example_cap48", ex)
