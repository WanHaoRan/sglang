"""Step 4, version 1: the closed form on SWE-bench with inputs from the sessions each pilot replayed (every request of
the first K = 3N sessions, seed-0 order), no measured X, cycle or window mix. Compared with KNEE.md (14B: X_max 2.847,
cycle 9.09 s at cap 24, N* 25.9) and the 30B pilot (X_max 4.482 at caps 96/128, cycle 8.06 s at cap 32, N* 36.1).

Rule as the knee pilots: the ceiling from the top caps' sessions (14B cap 48, K 144; 30B caps 96 and 128, K 288 and
384, the larger X); the cycle at the knee's batch from the sessions of the largest cap below the knee (14B cap 24,
K 72; 30B cap 32, K 96). TTFT: 'own' (own prefill + one step + 25 ms, no queueing: strict, nothing measured) and
'swe' (the measured below-knee TTFT, 0.38 / 0.67 s: what the new cells use, so not out of sample here)."""
import json

from common import MODELS, knee, load_arrays, mix_of_sessions, r, save

A = load_arrays("swebench")
MEAS = {"14B": dict(X_max=2.847, cycle=9.09, N_star=25.9, cap_sat=[48], cap_below=24),
        "30B": dict(X_max=4.482, cycle=8.06, N_star=36.1, cap_sat=[96, 128], cap_below=32)}
out = {}
for mk, M in MODELS.items():
    meas = MEAS[mk]
    best = None
    for cap in meas["cap_sat"]:
        x = mix_of_sessions(A, 3 * cap)
        x_cyc = mix_of_sessions(A, 3 * meas["cap_below"])
        res = {}
        for tt, bk in (("own", None), ("swe", None), ("swe_bsat", 1.0)):
            res[tt] = knee(M, x, x_cyc, ttft=tt.replace("_bsat", ""), swe_ref=x_cyc, b_knee=bk)
        if best is None or res["own"]["X_max"] > best[1]["own"]["X_max"]:
            best = (cap, res, x, x_cyc)
    cap, res, x, x_cyc = best
    row = dict(cap_ceiling=cap, inputs_ceiling=x, inputs_cycle=x_cyc, measured=meas)
    for tt, k in res.items():
        row[f"ttft_{tt}"] = dict(k, X_err_pct=100 * (k["X_max"] / meas["X_max"] - 1),
                                 cycle_err_pct=100 * (k["cycle_s"] / meas["cycle"] - 1),
                                 N_err_pct=100 * (k["N_star"] / meas["N_star"] - 1))
        print(f"{mk} v1 (TTFT {tt}): ceiling from K={3*cap} (P {x['P']:.0f} o {x['o']:.1f} n {x['n']:.0f} kappa "
              f"{x['kappa']:.0f}): B_sat {k['B_sat']:.1f} T {k['T_ms']:.2f} ms X_max {k['X_max']:.3f} "
              f"({row[f'ttft_{tt}']['X_err_pct']:+.1f}%); cycle from K={3*meas['cap_below']} (think {x_cyc['think']:.2f}, "
              f"o {x_cyc['o']:.1f}): TTFT {k['ttft_s']:.2f} t_tok {k['cycle_t_tok_ms']:.1f} ms cycle {k['cycle_s']:.2f} s "
              f"({row[f'ttft_{tt}']['cycle_err_pct']:+.1f}%); N* {k['N_star']:.1f} ({row[f'ttft_{tt}']['N_err_pct']:+.1f}%)")
    out[mk] = row
save("validation_v1", r(out, 4))
json.dump(r(out, 4), open("v1_swebench.json", "w"), indent=1)
