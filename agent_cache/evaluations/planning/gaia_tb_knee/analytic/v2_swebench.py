"""Step 4, version 2 (the fix): the same closed form, with inputs from the requests each pilot's WINDOW serves
(sim.py: the trace, the client's seeded selection and arrivals, the calibrated cost model; no measured X, cycle, TTFT
or window mix is an input). Checked against the measured windows (closed_loop_s0.csv of both SWE-bench pilots, the
unified rows; the rate sweeps' plateaus from the calibrations' tables) and against KNEE.md's knees.

Rule, as the pilots: X_max = the closed form on the window mix of the caps where the ceiling is read (14B cap 48;
30B caps 96 and 128, the larger); the cycle at the knee's batch on the window mix of the largest cap below the knee
(14B cap 24; 30B cap 32); N* = X_max x cycle. Also KNEE.md's rule applied to the simulated pilot itself."""
import csv
import json

from common import MODELS, knee, load_arrays, r, save
from sim import run_point

A = load_arrays("swebench")
CSV = {"14B": "/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/closed_loop_s0.csv",
       "30B": "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/closed_loop_s0.csv"}
CAPS = {"14B": [24, 48], "30B": [24, 32, 48, 64, 96, 128]}
WALL = {"14B": 10800.0, "30B": 2400.0}
SAT = {"14B": [48], "30B": [96, 128]}
BELOW = {"14B": 24, "30B": 32}
MEAS_KNEE = {"14B": dict(X_max=2.847, cycle=9.09, N_star=25.9), "30B": dict(X_max=4.482, cycle=8.06, N_star=36.1)}
# rate sweeps (unified, cap 48 / 64, window 900-3000 s): calibration tables (measured)
RATES = {"14B": [(0.075, 276, 48, 2.888), (0.100, 372, 48, 2.746), (0.125, 461, 48, 2.682)],
         "30B": [(0.100, 372, 64, 4.139), (0.125, 461, 64, 3.952)]}
# measured window mixes (check_rk14.json for the 14B; cal30b operating points for the 30B: P, o, n, kappa)
MIX_MEAS = {"14B": {24: dict(P=26215, o=181.4, n=620, kappa=30756), 48: dict(P=24798, o=182.1, n=575, kappa=28970)},
            "30B": {48: dict(P=24962, o=184.0, n=588, kappa=28976), 64: dict(P=24345, o=185.8, n=562, kappa=27769),
                    96: dict(P=23623, o=188.9, n=575, kappa=26660), 128: dict(P=22511, o=196.4, n=583, kappa=25883)}}

out = {}
for mk, M in MODELS.items():
    meas = {int(row["cap"]): row for row in csv.DictReader(open(CSV[mk])) if row["method"] == "unified"}
    rows = {}
    print(f"== {mk}")
    for cap in CAPS[mk]:
        p = run_point(A, M, cap, 3 * cap, 0.65, WALL[mk])
        st = p["stats"]
        ms = meas[cap]
        x = st["mix"]
        ce = knee(M, x)
        rows[cap] = dict(window_sim=p["window"], window_meas=[float(ms["window_from_s"]), float(ms["window_to_s"])],
                         sim=st, closed_form_on_sim_mix=ce, meas=dict(X=float(ms["x_per_s"]), ttft=float(ms["ttft_s"]),
                         decode=float(ms["decode_s"]), think=float(ms["think_s"]), cycle=float(ms["cycle_s"]),
                         P=float(ms["prompt_tok"]), n=float(ms["uncached_tok"]), t_tok_p50=float(ms["decode_ms_per_token_p50"]),
                         **({"o": MIX_MEAS[mk][cap]["o"], "kappa": MIX_MEAS[mk][cap]["kappa"]} if cap in MIX_MEAS[mk] else {})))
        mm = rows[cap]["meas"]
        print(f"cap {cap:3d} window sim {p['window'][0]:.0f}-{p['window'][1]:.0f} (meas {mm and ms['window_from_s']}-{ms['window_to_s']}): "
              f"X sim {st['X']:.3f} meas {mm['X']:.3f} ({100*(st['X']/mm['X']-1):+.1f}%) | TTFT {st['ttft']:.2f} ({mm['ttft']:.2f}) "
              f"decode {st['decode']:.2f} ({mm['decode']:.2f}) think {st['think']:.2f} ({mm['think']:.2f}) cycle {st['cycle']:.2f} "
              f"({mm['cycle']:.2f}) | P {x['P']:.0f} ({mm['P']:.0f}) o {x['o']:.1f} ({mm.get('o', float('nan')):.1f}) n {x['n']:.0f} "
              f"({mm['n']:.0f}) kappa {x['kappa']:.0f} ({mm.get('kappa', float('nan')):.0f}) | CF X_max {ce['X_max']:.3f} B_sat "
              f"{ce['B_sat']:.1f}; sim B {st['server']['B_decode_timemean']:.1f}", flush=True)
    # the closed form, KNEE.md's rule on the pilot's caps
    sat = max(SAT[mk], key=lambda c: rows[c]["closed_form_on_sim_mix"]["X_max"])
    xs, xc = rows[sat]["sim"]["mix"], rows[BELOW[mk]]["sim"]["mix"]
    res = {}
    for tt, bk in (("own", None), ("swe", None), ("swe_bsat", 1.0)):
        k = knee(M, xs, xc, ttft=tt.replace("_bsat", ""), swe_ref=xc, b_knee=bk)
        mk_ = MEAS_KNEE[mk]
        res[f"ttft_{tt}"] = dict(k, X_err_pct=100 * (k["X_max"] / mk_["X_max"] - 1),
                                 cycle_err_pct=100 * (k["cycle_s"] / mk_["cycle"] - 1),
                                 N_err_pct=100 * (k["N_star"] / mk_["N_star"] - 1))
        print(f"{mk} v2 (TTFT {tt}): X_max {k['X_max']:.3f} ({res[f'ttft_{tt}']['X_err_pct']:+.1f}%) from cap {sat}'s window mix; "
              f"cycle {k['cycle_s']:.2f} s ({res[f'ttft_{tt}']['cycle_err_pct']:+.1f}%) = TTFT {k['ttft_s']:.2f} + decode "
              f"{k['decode_s_cycle']:.2f} (t_tok {k['cycle_t_tok_ms']:.1f} ms at B {k['B_knee']:.1f}) + think {k['think_s']:.2f}; "
              f"N* {k['N_star']:.1f} ({res[f'ttft_{tt}']['N_err_pct']:+.1f}%)", flush=True)
    # KNEE.md's rule on the simulated pilot itself (X and cycle as simulated)
    caps = CAPS[mk]
    xmax_sim = max(rows[c]["sim"]["X"] for c in caps)
    below = [c for i, c in enumerate(caps) if rows[c]["sim"]["ttft"] < 1.0
             and (i + 1 == len(caps) or rows[caps[i + 1]]["sim"]["X"] > rows[c]["sim"]["X"])]
    cyc_sim = rows[below[-1]]["sim"]["cycle"] if below else None
    res["sim_pilot_rule"] = dict(X_max=xmax_sim, cap_below=below[-1] if below else None, cycle=cyc_sim,
                                 N_star=xmax_sim * cyc_sim if cyc_sim else None)
    print(f"{mk} simulated pilot, KNEE.md's rule: X_max {xmax_sim:.3f}, cap below {res['sim_pilot_rule']['cap_below']}, "
          f"cycle {cyc_sim:.2f}, N* {res['sim_pilot_rule']['N_star']:.1f}", flush=True)
    # the rate sweeps' plateaus: window 900-3000 s
    rr = {}
    for rate, K, cap, xm in RATES[mk]:
        p = run_point(A, M, cap, K, rate, 3600.0, window=(900.0, 3000.0))
        st = p["stats"]
        ce = knee(M, st["mix"])
        rr[f"{rate:.3f}"] = dict(K=K, cap=cap, X_meas=xm, X_sim=st["X"], X_cf_on_sim_mix=ce["X_max"], sim=st,
                                 closed_form=ce)
        print(f"{mk} rate {rate:.3f} cap {cap} K {K}: X meas {xm:.3f}, sim {st['X']:.3f} ({100*(st['X']/xm-1):+.1f}%), "
              f"closed form on the sim's mix {ce['X_max']:.3f} ({100*(ce['X_max']/xm-1):+.1f}%) | P {st['mix']['P']:.0f} "
              f"kappa {st['mix']['kappa']:.0f} o {st['mix']['o']:.1f}", flush=True)
    out[mk] = dict(caps=rows, knee=res, rates=rr, cap_ceiling=sat, cap_below=BELOW[mk])
    save("validation_v2", r(out, 4))
json.dump(r(out, 4), open("v2_swebench.json", "w"), indent=1)
