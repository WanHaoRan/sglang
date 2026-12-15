"""Step 4, continued: (a) why version 1 missed: the ceiling's inputs moved one at a time from the replayed sessions'
full requests (v1) to the window's requests (v2); (b) the cells' exact procedure (cells.py's fixed point: ceiling on
the window mix at f N*, cycle on the window mix at N*, f = 1.85 / 1.77, base TTFT 'swe') run on SWE-bench's own pilot
settings, against the measured knees. Writes validate_procedure.json and result.json's "validation_procedure"."""
import json

from common import MODELS, ceiling, knee, load_arrays, mix_of_sessions, r, save
import numpy as np

from sim import mix_of_rows, run_point

A = load_arrays("swebench")
V1 = json.load(open("v1_swebench.json"))
V2 = json.load(open("v2_swebench.json"))
MEAS = {"14B": dict(X_max=2.847, cycle=9.09, N_star=25.9), "30B": dict(X_max=4.482, cycle=8.06, N_star=36.1)}
SET = {"14B": dict(rate=0.65, wall=10800.0, f=1.85), "30B": dict(rate=0.65, wall=2400.0, f=1.77)}
out = {}
for mk, M in MODELS.items():
    v1 = V1[mk]
    v2 = V2[mk]
    x1 = v1["inputs_ceiling"]
    x2 = v2["caps"][str(v2["cap_ceiling"])]["sim"]["mix"]
    X1 = ceiling(M, x1)["X_max"]
    steps = {}
    cur = dict(x1)
    for f in ("kappa", "o", "n", "pairs", "P"):
        cur[f] = x2[f]
        steps[f"+ window {f}"] = ceiling(M, cur)["X_max"]
    why = dict(v1_inputs=x1, v2_inputs=x2, X_v1=X1, X_after_each=steps,
               think_v1_cycle=v1["inputs_cycle"]["think"], think_v2_cycle=v2["caps"][str(v2["cap_below"])]["sim"]["mix"]["think"])
    print(f"{mk}: X_max v1 {X1:.3f} -> " + ", ".join(f"{k} {v:.3f}" for k, v in steps.items())
          + f"; cycle think {why['think_v1_cycle']:.2f} (v1) -> {why['think_v2_cycle']:.2f} (window)")
    # the cells' procedure
    s = SET[mk]
    cache = {}

    def run_cap(cap):
        if cap not in cache:
            cache[cap] = run_point(A, M, cap, 3 * cap, s["rate"], s["wall"])["rows"]
        return cache[cap]

    def wm(N, spread=2):
        """As cells.py: the windows of caps round(N) - 2 .. + 2 pooled."""
        cap = max(4, int(round(N)))
        return mix_of_rows(np.concatenate([run_cap(max(4, cap + d)) for d in range(-spread, spread + 1)]))
    swe_ref = wm(24 if mk == "14B" else 32)
    N, hist = 25.0, []
    for _ in range(25):
        k = knee(M, wm(s["f"] * N), wm(N), ttft="swe", swe_ref=swe_ref)
        hist.append(round(k["N_star"], 2))
        if abs(k["N_star"] - N) < 0.05:
            break
        N = 0.5 * N + 0.5 * k["N_star"]
    kown = knee(M, wm(s["f"] * N), wm(N), ttft="own")
    kbsat = knee(M, wm(s["f"] * N), wm(N), ttft="swe", swe_ref=swe_ref, b_knee=1.0)
    m = MEAS[mk]
    proc = dict(knee=k, knee_ttft_own=kown, iterations=hist, cap_ceiling=int(round(s["f"] * N)), cap_cycle=int(round(N)),
                X_err_pct=100 * (k["X_max"] / m["X_max"] - 1), cycle_err_pct=100 * (k["cycle_s"] / m["cycle"] - 1),
                N_err_pct=100 * (k["N_star"] / m["N_star"] - 1), N_err_pct_ttft_own=100 * (kown["N_star"] / m["N_star"] - 1),
                N_star_b_knee_1=kbsat["N_star"], N_err_pct_b_knee_1=100 * (kbsat["N_star"] / m["N_star"] - 1))
    print(f"{mk} cells' procedure: ceiling at cap {proc['cap_ceiling']}, cycle at cap {proc['cap_cycle']}: X_max {k['X_max']:.3f} "
          f"({proc['X_err_pct']:+.1f}%), cycle {k['cycle_s']:.2f} ({proc['cycle_err_pct']:+.1f}%), N* {k['N_star']:.1f} "
          f"({proc['N_err_pct']:+.1f}%); TTFT own: N* {kown['N_star']:.1f} ({proc['N_err_pct_ttft_own']:+.1f}%); knee batch "
          f"B_sat: N* {kbsat['N_star']:.1f} ({proc['N_err_pct_b_knee_1']:+.1f}%)")
    out[mk] = dict(why_v1_missed=why, cells_procedure=proc, measured=m)
json.dump(r(out, 4), open("validate_procedure.json", "w"), indent=1)
save("validation_procedure", r(out, 4))
