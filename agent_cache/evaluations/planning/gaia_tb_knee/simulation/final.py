"""Assemble the final summary (cells, sweep verdicts, sensitivity, validation) from the saved JSONs into result.json's
"final" (the shape of the workflow's answer) and print it. CPU only, seconds."""
import glob
import json
import os
import statistics as st

import results
import sim

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = ["14B_GAIA", "14B_TerminalBench", "30B_GAIA", "30B_TerminalBench"]
RPS = {"GAIA": 21.4, "TerminalBench": 28.0}
MODEL_SENS = ["distinct_kv", "decode_only_kv", "no_pool_sharing", "no_cross_cache", "no_hold", "evict_lru", "no_overlap",
              "dec14_two_term", "dec14_below_knee", "pre14_direct_chunks", "fit30_rate_only", "h2d_slow", "h2d_fast"]
SEEDS = [f"seed{i}" for i in range(1, 8)]


def r(x, nd=3):
    return results.rnd(x, nd)


def main():
    C = json.load(open("cells.json"))
    sens = {os.path.basename(p)[5:-5]: json.load(open(p)) for p in glob.glob("sens_*.json")}
    sweeps = {c: json.load(open(f"sweep_{c}.json")) for c in CELLS}
    cells_out = []
    for cell in CELLS:
        c = C["cells"][cell]
        model = c["model"]
        v = c["variants"]
        prim = v["mem_safe"]
        # seed-0 ranges: the derivation variants and the model-assumption variants
        n_var = {k: x["N_star"] for k, x in v.items()}
        n_mod = {k: sens[k]["cells"][cell]["derived"]["N_star"] for k in MODEL_SENS
                 if k in sens and cell in sens[k]["cells"] and "N_star" in sens[k]["cells"][cell]["derived"]}
        n_seed = {"seed0": prim["N_star"]}
        x_seed = {"seed0": prim["X_max"]}
        for k in SEEDS:
            if k in sens and "N_star" in sens[k]["cells"][cell]["derived"]:
                n_seed[k] = sens[k]["cells"][cell]["derived"]["N_star"]
                x_seed[k] = sens[k]["cells"][cell]["derived"]["X_max"]
        # saturation state at the X_max row and at the cap below the knee
        rows = {x["N"]: x for x in c["curve"]}
        sat = rows[prim["X_max_N"]]
        below = rows[prim["N_below"]]
        kappa_running = sim.MODELS[model]["pool"] * sat["usage"] / sat["B"]
        sw = sweeps[cell]
        sweep_caps = {}
        for cap, cc in sw["caps"].items():
            rr = cc["rows"]
            sweep_caps[cap] = dict(saturates_at_rate=cc["saturates_at_rate"],
                                   X_at_rates=[round(x["X"], 3) for x in rr],
                                   ttft_at_rates=[round(x["ttft"], 2) for x in rr],
                                   slots_first_full_s=[x["slots_first_full_s"] for x in rr],
                                   waiting_at_3000=[x["waiting_at_3000"] for x in rr])
        mem_rows = [dict(N=x["N"], tokens_in_service_M=round(x["tokens_in_service"] / 1e6, 2),
                         distinct_M=round(x["tokens_in_service_distinct"] / 1e6, 2),
                         over_gpu_plus_host=round(x["over_gpu_plus_host"], 2),
                         over_swebench_safe=round(x["over_swebench_safe"], 2)) for x in c["curve"]]
        safe_limit = max((x["N"] for x in c["curve"] if x["over_swebench_safe"] <= 1.02), default=None)
        out = dict(
            cell=cell,
            X_max_req_s=round(prim["X_max"], 3),
            X_max_at_N=prim["X_max_N"],
            cycle_s=round(prim["cycle"], 2),
            N_below_knee=prim["N_below"],
            ttft_below_s=round(prim["ttft_below"], 2),
            N_star=round(prim["N_star"], 1),
            N_star_range=[round(min(list(n_var.values()) + list(n_mod.values())), 1),
                          round(max(list(n_var.values()) + list(n_mod.values())), 1)],
            N_star_by_derivation=r(n_var, 1),
            N_star_by_model_variant=r(n_mod, 1),
            N_star_by_seed=r(n_seed, 1),
            N_star_seed_median=round(st.median(n_seed.values()), 1),
            X_max_by_seed=r(x_seed, 3),
            cap_raw=round(prim["cap_raw"], 1),
            cap_ratio=1.85 if model == "14B" else 1.77,
            capacity_sessions_s=round(c["capacity_trace_rps"], 4),
            capacity_sessions_s_replayed=round(c["capacity_replayed_rps"], 4),
            one_second_rule_N=c["one_s_rule_window_mean"],
            one_second_rule_N_5min_bin=c["one_s_rule_5min_bin"],
            running_batch_at_saturation=round(sat["B"], 1),
            pool_usage_at_saturation=round(sat["usage"], 3),
            tokens_per_running_request=round(kappa_running),
            tokens_in_service_per_session=round(rows[min(rows, key=lambda n: abs(n - prim["cap_raw"]))]["tokens_per_session"]),
            tokens_in_service_per_session_at_N=min(rows, key=lambda n: abs(n - prim["cap_raw"])),
            largest_N_within_swebench_safe_memory=safe_limit,
            memory_by_N=mem_rows,
            curve=[dict(N=x["N"], X=round(x["X"], 3), ttft=round(x["ttft"], 2), cycle=round(x["cycle"], 2),
                        B=round(x["B"], 1)) for x in c["curve"]],
            long_window_curve=[dict(N=x["N"], X=round(x["X"], 3), ttft=round(x["ttft"], 2)) for x in c["long_curve"]],
            sweep=sweep_caps,
            plan_estimate=c["plan_estimate"],
        )
        # the cycle at the interpolated 1 s TTFT crossing (between the last sub-second grid point and the next)
        Ns = sorted(rows)
        i = Ns.index(prim["N_below"])
        if i + 1 < len(Ns):
            a, b = rows[Ns[i]], rows[Ns[i + 1]]
            f = (1.0 - a["ttft"]) / (b["ttft"] - a["ttft"]) if b["ttft"] > a["ttft"] else 0.0
            f = min(max(f, 0.0), 1.0)
            n_cross = Ns[i] + f * (Ns[i + 1] - Ns[i])
            cyc_cross = a["cycle"] + f * (b["cycle"] - a["cycle"])
            out["N_at_1s_crossing"] = round(n_cross, 1)
            out["cycle_at_1s_crossing_s"] = round(cyc_cross, 2)
            out["N_star_at_1s_crossing"] = round(prim["X_max"] * cyc_cross, 1)
        cells_out.append(out)
        print(json.dumps({k: out[k] for k in ("cell", "X_max_req_s", "X_max_at_N", "cycle_s", "N_below_knee", "N_star",
                                               "N_star_range", "N_star_by_seed", "cap_raw", "capacity_sessions_s",
                                               "one_second_rule_N", "running_batch_at_saturation",
                                               "tokens_per_running_request", "tokens_in_service_per_session",
                                               "largest_N_within_swebench_safe_memory", "N_at_1s_crossing",
                                               "N_star_at_1s_crossing")}))
    results.update("final_cells", cells_out)


if __name__ == "__main__":
    main()
