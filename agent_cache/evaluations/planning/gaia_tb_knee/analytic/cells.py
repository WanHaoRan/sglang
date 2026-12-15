"""Step 5: the four new cells (CPU only; reads the traces' arrays, writes cells.json and result.json's "cells").

Per cell (EVAL_PLAN.md 4.16: unified alone, 40 min wall cap, K = 6N on GAIA at 1.5 sessions a second, 3N on
Terminal-Bench at 0.45):
  v0  closed form on the whole trace's request mix (no selection);
  v1  closed form on every request of the sessions a pilot replays (first K = m N of the seed-0 order);
  v2  closed form on the requests the pilot's WINDOW serves (sim.py), the procedure that passed step 4.
The knee, as KNEE.md / the 30B pilot read it: X_max = the closed-form ceiling on the mix of a cap past the knee,
cycle = TTFT + (o - 1) t_tok + think at the knee's batch on the mix of a cap at the knee, N* = X_max x cycle.
Which cap past the knee: the sweep's own cap, f N* (f = 1.85 on the 14B, 1.77 on the 30B), solved as a fixed point
(on SWE-bench f N* is the cap where each ceiling was read or within one pilot cap of it: 14B 48; 30B 64 vs 96/128).
TTFT (base, as the task's recipe): SWE-bench's below-knee TTFT (0.38 s 14B cap 24, 0.67 s 30B cap 32) plus this
mix's extra own prefill over SWE-bench's; 'own' (no queueing) as the low end.
Pool usage u: SWE-bench's measured value scaled by how much less the simulated pool fills on this trace than on
SWE-bench at saturation (larger requests block FCFS admission sooner; sim.py, derived).
Also: KNEE.md's rule applied to a simulated pilot on the plan's caps (with 4.16.3's add-a-cap rules), the plan's
ratio method, capacity, saturation batch, memory at the cap, and the rate sweep at the cap (window 900-3000 s)."""
import json
import math

import numpy as np

from common import MODELS, ceiling, delta_shared, knee, load_arrays, mix_of_sessions, r, save
from sim import mix_of_rows, run_point

CELLS = {
    "14B_GAIA": dict(model="14B", trace="gaia", rate=1.5, m=6, caps=[16, 24, 32, 48], f=1.85, plan=(21, 39)),
    "14B_TerminalBench": dict(model="14B", trace="tb", rate=0.45, m=3, caps=[24, 32, 48, 64], f=1.85, plan=(30, 55)),
    "30B_GAIA": dict(model="30B", trace="gaia", rate=1.5, m=6, caps=[16, 24, 32, 48], f=1.77, plan=(27, 47)),
    "30B_TerminalBench": dict(model="30B", trace="tb", rate=0.45, m=3, caps=[32, 48, 64, 96], f=1.77, plan=(40, 71)),
}
WALL = 2400.0
SPREAD = 2          # pool the windows of caps N-2 .. N+2
SWE = {"14B": dict(cap=24, ceiling_cap=48, rate=0.65, wall=10800.0), "30B": dict(cap=32, ceiling_cap=96, rate=0.65, wall=2400.0)}
RATES = [(0.025, 99), (0.050, 186), (0.075, 276), (0.100, 372), (0.125, 461), (0.175, 644), (0.250, 900)]
ARR = {k: load_arrays(k) for k in ("swebench", "gaia", "tb")}
_cache = {}
# extra prefix tokens a running request shares with the others, over SWE-bench's (shared_prefix.json; GAIA's system
# prompt): at the batch each trace saturates with (about 15 on GAIA, 23 on Terminal-Bench)
DSMAP = {"swebench": 0.0, "gaia": delta_shared("gaia", 15), "tb": delta_shared("tb", 23)}


def sim(trace, mk, cap, K, rate, wall=WALL, window=None, **kw):
    kw.setdefault("dS", DSMAP[trace])
    key = (trace, mk, cap, K, rate, wall, window, tuple(sorted(kw.items())))
    if key not in _cache:
        _cache[key] = run_point(ARR[trace], MODELS[mk], cap, K, rate, wall, window=window, **kw)
    return _cache[key]


def wmix(c, cap, spread=SPREAD):
    """The window mix of the cell's pilot near this cap: the window requests of the pilots at caps round(cap) + d,
    d in -spread..spread, pooled (one cap's window holds one draw of sessions; pooling neighbours smooths that draw)."""
    cap = max(4, int(round(cap)))
    rows, p0 = [], None
    for d in range(-spread, spread + 1):
        cc = max(4, cap + d)
        p = sim(c["trace"], c["model"], cc, c["m"] * cc, c["rate"])
        if p["rows"] is not None:
            rows.append(p["rows"])
        if d == 0:
            p0 = p
    return dict(mix_of_rows(np.concatenate(rows)), dS=DSMAP[c["trace"]]), p0


def fill_ratio(mk, trace, rate, m, caps, wall=WALL):
    """Simulated pool usage at saturation on this trace over that on SWE-bench: the mean over the caps whose simulated
    window TTFT exceeds 3 s (all slots busy and a queue)."""
    def u_of(tr, rt, mm, cps, wl):
        us = []
        for cap in cps:
            p = sim(tr, mk, cap, mm * cap, rt, wl)
            if p["stats"]["ttft"] > 3.0:
                sv = p["stats"]["server"]
                # the pool's unique tokens: full contexts minus the shared prefix every running request but one repeats
                us.append((sv["K_decode_timemean"] - MODELS[mk]["rK"] * DSMAP[tr] * sv["B_decode_timemean"])
                          / MODELS[mk]["pool"])
        return float(np.mean(us))
    swe_caps = [48, 64] if mk == "14B" else [64, 96]
    u_swe = u_of("swebench", 0.65, 3, swe_caps, 10800.0 if mk == "14B" else 2400.0)
    u_tr = u_of(trace, rate, m, caps, wall)
    return u_tr / u_swe, u_swe, u_tr


def solve(c, M, xfun, ttft="swe", n0=20.0, **kw):
    """Fixed point N = X_max(mix at f N) x cycle(mix at N)."""
    swe_ref = SWE_MIX[c["model"]]
    N, hist = n0, []
    for _ in range(25):
        xs, xc = xfun(c["f"] * N), xfun(N)
        k = knee(M, xs, xc, ttft=ttft, swe_ref=swe_ref, **kw)
        hist.append(round(k["N_star"], 2))
        if abs(k["N_star"] - N) < 0.05:
            break
        N = 0.5 * N + 0.5 * k["N_star"]
    return k, xs, xc, hist


# SWE-bench's below-knee window mix (simulated; check_uncached / v2_swebench match the measured one), the TTFT anchor
SWE_MIX = {}
for mk, s in SWE.items():
    SWE_MIX[mk] = sim("swebench", mk, s["cap"], 3 * s["cap"], s["rate"], s["wall"])["stats"]["mix"]

# the memory evidence of SWE-bench in the same metric: 14B cap 48 kept its ceiling (0 of 1,157 SSD reads refused),
# cap 96 lost half of it (61% refused); the 30B held at caps 64-128 (0 refused)
SWE_MEM = {}
for mk, caps, wall in (("14B", (24, 48, 96, 128), 10800.0), ("30B", (32, 64, 96, 128), 2400.0)):
    M_ = MODELS[mk]
    for cap in caps:
        p = sim("swebench", mk, cap, 3 * cap, 0.65, wall)
        h = p["stats"]["held_tokens"]
        SWE_MEM[f"{mk} cap {cap}"] = dict(held_tokens_per_session=h, tokens_in_service=cap * h,
                                          share_of_gpu_plus_host=cap * h / (M_["pool"] + M_["host"]),
                                          plan_yardstick=cap * 26536)
save("swebench_memory_reference", r(SWE_MEM, 4))
for k, v in SWE_MEM.items():
    print(f"SWE-bench {k}: held {v['held_tokens_per_session']:.0f} a session, {v['tokens_in_service']/1e6:.2f}M in service = "
          f"{100*v['share_of_gpu_plus_host']:.0f}% of GPU + host")

out = {}
for name, c in CELLS.items():
    mk, M0 = c["model"], MODELS[c["model"]]
    A = ARR[c["trace"]]
    fr, u_swe_sim, u_tr_sim = fill_ratio(mk, c["trace"], c["rate"], c["m"], [24, 32, 48, 64, 96])
    M = dict(M0, u=M0["u"] * fr)
    res = dict(model=M0["name"], trace=c["trace"], pilot=dict(rate=c["rate"], K_per_cap=c["m"], caps=c["caps"], wall_s=WALL),
               dS_shared_prefix_extra=DSMAP[c["trace"]],
               u=dict(value=M["u"], swe_measured=M0["u"], fill_ratio_sim=fr, u_sim_swe=u_swe_sim, u_sim_trace=u_tr_sim,
                      tag="derived: SWE-bench's measured u x the simulated fill ratio"))
    # v0: whole trace
    x0 = dict(mix_of_sessions(A), dS=DSMAP[c["trace"]])
    k0 = knee(M, x0, x0, ttft="swe", swe_ref=SWE_MIX[mk])
    res["v0_whole_trace"] = dict(inputs=x0, knee=k0)
    # v1: the replayed sessions' full requests, fixed point on N
    k1, xs1, xc1, h1 = solve(c, M, lambda N: dict(mix_of_sessions(A, c["m"] * max(4, int(round(N)))), dS=DSMAP[c["trace"]]))
    res["v1_replayed_sessions"] = dict(knee=k1, inputs_ceiling=xs1, inputs_cycle=xc1, iterations=h1)
    # v2: the window mix (base)
    k2, xs2, xc2, h2 = solve(c, M, lambda N: wmix(c, N)[0])
    k2own, *_ = solve(c, M, lambda N: wmix(c, N)[0], ttft="own")
    Nst = k2["N_star"]
    res["v2_window_mix"] = dict(knee=k2, knee_ttft_own=k2own, inputs_ceiling=xs2, inputs_cycle=xc2, iterations=h2,
                                cap_ceiling=int(round(c["f"] * Nst)), cap_cycle=int(round(Nst)))
    # alternatives for where the ceiling is read: the knee's own mix; the plan's top cap
    x_knee = wmix(c, Nst)[0]
    k_own_mix = knee(M, x_knee, x_knee, ttft="swe", swe_ref=SWE_MIX[mk])
    x_top = wmix(c, c["caps"][-1])[0]
    k_top = knee(M, x_top, xc2, ttft="swe", swe_ref=SWE_MIX[mk])
    res["v2_alternatives"] = {"ceiling on the knee's own mix": k_own_mix,
                              f"ceiling on the plan's top cap ({c['caps'][-1]})": k_top}
    # simulated pilot: KNEE.md's rule on the plan's caps, with 4.16.3's rules (still rising at the top: add the next
    # cap, 64 / 96 / 128; TTFT over 1 s at the lowest: add half the lowest), at most two additions each way
    caps = list(c["caps"])
    rows = {}

    def run_caps():
        for cap in caps:
            if cap not in rows:
                p = sim(c["trace"], mk, cap, c["m"] * cap, c["rate"])
                st = p["stats"]
                rows[cap] = dict(window=p["window"], X=st["X"], ttft=st["ttft"], decode=st["decode"], think=st["think"],
                                 cycle=st["cycle"], t_tok_ms=st["t_tok_sum_ms"], P=st["mix"]["P"], o=st["mix"]["o"],
                                 n=st["mix"]["n"], kappa=st["mix"]["kappa"], B_sim=st["server"]["B_decode_timemean"],
                                 cf_X_max=ceiling(M, dict(st["mix"], dS=DSMAP[c["trace"]]))["X_max"],
                                 held_tokens=st["held_tokens"])
    run_caps()
    added = []
    for _ in range(2):
        if rows[caps[0]]["ttft"] > 1.0 and caps[0] // 2 >= 4:
            caps.insert(0, caps[0] // 2)
            added.append(caps[0])
            run_caps()
        nxt = {48: 64, 64: 96, 96: 128}.get(caps[-1])
        if nxt and rows[caps[-1]]["X"] > rows[caps[-2]]["X"]:
            caps.append(nxt)
            added.append(nxt)
            run_caps()
    xmax = max(rows[x]["X"] for x in caps)
    below = [x for i, x in enumerate(caps) if rows[x]["ttft"] < 1.0 and (i + 1 == len(caps) or rows[caps[i + 1]]["X"] > rows[x]["X"])]
    cyc = rows[below[-1]]["cycle"] if below else None
    still_rising = rows[caps[-1]]["X"] > rows[caps[-2]]["X"]
    res["simulated_pilot"] = dict(caps=caps, added=added, rows=rows, X_max=xmax, cap_below=below[-1] if below else None,
                                  cycle_below=cyc, N_star=xmax * cyc if cyc else None, still_rising_at_top=still_rising)
    # finer grid of the simulated pilot (where TTFT passes 1 s)
    grid = {}
    for cap in sorted(set(range(8, 41, 2)) | {48, 56, 64, 80, 96}):
        p = sim(c["trace"], mk, cap, c["m"] * cap, c["rate"])
        st = p["stats"]
        if st:
            grid[cap] = dict(X=st["X"], ttft=st["ttft"], cycle=st["cycle"], t_tok_ms=st["t_tok_sum_ms"],
                             P=st["mix"]["P"], kappa=st["mix"]["kappa"],
                             cf_X_max=ceiling(M, dict(st["mix"], dS=DSMAP[c["trace"]]))["X_max"])
    first_over = next((cap for cap in sorted(grid) if grid[cap]["ttft"] > 1.0), None)
    res["simulated_grid"] = dict(rows=grid, first_cap_ttft_over_1s=first_over)
    # range of N* from the inputs' uncertainty (one at a time around v2's base)
    base = k2["N_star"]
    xf = lambda N: wmix(c, N)[0]  # noqa: E731
    variants = {
        "u -0.02": dict(u=M["u"] - 0.02), "u +0.02 (cap 0.98)": dict(u=min(0.98, M["u"] + 0.02)),
        "rK 1.00": dict(rK=1.00), "rK 1.03": dict(rK=1.03),
        "decode T -2%": dict(dscale=0.98), "decode T +4% (14B curvature)": dict(dscale=1.04),
        "prefill -15%": dict(pscale=0.85), "prefill +20% (p0, n > 8,192)": dict(pscale=1.20),
        "beta 1 (a batch a request)": dict(beta=1.0),
        "knee batch = B_sat (b_knee 1.0)": dict(b_knee=1.0), "knee batch 0.90 B_sat": dict(b_knee=0.90),
    }
    rng = {}
    for lab, kw in variants.items():
        Mv = dict(M, **{k: v for k, v in kw.items() if k in ("u", "rK", "beta")})
        kv = {k: v for k, v in kw.items() if k in ("dscale", "pscale", "b_knee")}
        kk, *_ = solve(c, Mv, xf, **kv)
        rng[lab] = kk["N_star"]
    singles = []
    for d in range(-2, 3):
        xs_d = wmix(c, c["f"] * Nst + d, spread=0)[0]
        xc_d = wmix(c, Nst + d, spread=0)[0]
        singles.append(knee(M, xs_d, xc_d, ttft="swe", swe_ref=SWE_MIX[mk])["N_star"])
    rng["window mix of single caps, low (N-2..N+2)"] = min(singles)
    rng["window mix of single caps, high (N-2..N+2)"] = max(singles)
    res["v2_single_cap_N_star"] = singles
    rng["TTFT own (no queueing)"] = k2own["N_star"]
    rng["ceiling on the knee's own mix"] = k_own_mix["N_star"]
    rng[f"ceiling on the plan's top cap ({c['caps'][-1]})"] = k_top["N_star"]
    rng["v1 inputs (replayed sessions' full requests)"] = k1["N_star"]
    rng["whole-trace think"] = solve(c, M, lambda N: dict(wmix(c, N)[0], think=x0["think"]))[0]["N_star"]
    # the procedure's own uncertainty (model constants, TTFT, where the ceiling is read, one cap's draw of sessions);
    # the inputs a validated procedure would not use (v1, the whole trace's think) are reported beside it
    other = ("v1 inputs (replayed sessions' full requests)", "whole-trace think")
    dev = {k: v - base for k, v in rng.items() if k not in other}
    lo = base - math.sqrt(sum(min(0.0, d) ** 2 for d in dev.values()))
    hi = base + math.sqrt(sum(max(0.0, d) ** 2 for d in dev.values()))
    res["N_star_range"] = dict(base=base, one_at_a_time=rng, envelope=[min(rng.values()), max(rng.values())],
                               rss=[lo, hi], other_inputs={k: rng[k] for k in other},
                               note="rss: base -/+ the root sum of squares of the one-at-a-time deviations below / above "
                                    "the base (independent errors), over every variant but other_inputs; envelope: all")
    # cap, capacity, saturation, memory
    cap_raw = c["f"] * base
    capr = int(round(cap_raw))
    R_whole = len(A["P"]) / A["ns"]
    R_461 = float((A["sess"] < 461).sum() / 461)
    res["cap"] = dict(f=c["f"], cap_raw=cap_raw, cap_rounded=capr, cap_range_rss=[c["f"] * lo, c["f"] * hi],
                      cap_range_envelope=[c["f"] * min(rng.values()), c["f"] * max(rng.values())])
    res["capacity"] = dict(R_whole_trace=R_whole, R_first_461=R_461, sessions_per_s=k2["X_max"] / R_whole,
                           sessions_per_s_R461=k2["X_max"] / R_461, add_rates_0175_0250=bool(k2["X_max"] / R_whole > 0.083))
    res["saturation"] = dict(B_sat=k2["B_sat"], tokens_per_running_request=k2["K_sat"] / k2["B_sat"], K_sat=k2["K_sat"],
                             pool=M["pool"], T_ms=k2["T_ms"], decode_s_a_request=k2["decode_s"],
                             prefill_s_a_request=k2["prefill_s"], h2d_s_a_request=k2["h2d_s"],
                             maxrun_binds=not k2["pool_bound"])
    pc = sim(c["trace"], mk, capr, c["m"] * capr, c["rate"])
    held = pc["stats"]["held_tokens"]
    cap_tokens = M["pool"] + M["host"]
    dS = DSMAP[c["trace"]]
    tis = capr * (held - dS) + dS          # the shared system prompt is held once, not once a session
    res["memory_at_cap"] = dict(cap=capr, held_tokens_per_session=held, shared_prefix_held_once=dS, tokens_in_service=tis,
                                gpu_pool=M["pool"], host_tier=M["host"], gpu_plus_host=cap_tokens,
                                share_of_gpu_plus_host=tis / cap_tokens, share_of_host=tis / M["host"],
                                plan_yardstick_tokens=capr * x0["P"],
                                note="held = the session's context weighted by the time it spends thinking (cached "
                                     "prefix), queued and prefilling (prompt) and decoding (prompt + o/2), pilot window")
    # the rate sweep at the cap (window 900-3000 s), K as 4.16
    sw = {}
    for rate, K in RATES:
        p = sim(c["trace"], mk, capr, K, rate, 3600.0, window=(900.0, 3000.0))
        st = p["stats"]
        sw[f"{rate:.3f}"] = dict(K=K, arrived=p["arrived"], X_sim=st["X"], ttft_sim=st["ttft"], live_sim=st["live"],
                                 cf_X_max_on_mix=ceiling(M, dict(st["mix"], dS=DSMAP[c["trace"]]))["X_max"],
                                 P=st["mix"]["P"], kappa=st["mix"]["kappa"],
                                 offered_over_capacity=rate / (k2["X_max"] / R_whole),
                                 cap_binds=bool(st["live"] is not None and st["live"] > 0.95 * capr),
                                 held_tokens_per_session=st["held_tokens"],
                                 tokens_in_service=(st["live"] or 0.0) * (st["held_tokens"] - DSMAP[c["trace"]]) + DSMAP[c["trace"]],
                                 share_of_gpu_plus_host=((st["live"] or 0.0) * (st["held_tokens"] - DSMAP[c["trace"]])
                                                         + DSMAP[c["trace"]]) / (M["pool"] + M["host"]))
    res["rate_sweep_at_cap"] = sw
    # the plan's ratio method (output length only)
    swe_o, X_swe, t_swe = 195.0, (2.847 if mk == "14B" else 4.482), (0.0334 if mk == "14B" else 0.0246)
    ttft_swe = 0.38 if mk == "14B" else 0.67
    o_c, w_c = (398.7, 1.585) if c["trace"] == "gaia" else (524.1, 10.44)
    Xr = X_swe * swe_o / o_c
    cyr = o_c * t_swe + w_c + ttft_swe
    res["plan_ratio_method"] = dict(X_max=Xr, cycle=cyr, N_star=Xr * cyr, cap=c["f"] * Xr * cyr, plan_table=c["plan"],
                                    capacity=Xr / R_whole)
    out[name] = res
    sp = res["simulated_pilot"]
    print(f"== {name}: u {M['u']:.3f} (fill ratio {fr:.3f})")
    for lab, k in (("v0 whole trace", k0), ("v1 replayed sessions", k1), ("v2 window mix", k2), ("v2, TTFT own", k2own),
                   ("v2, ceiling on knee mix", k_own_mix), (f"v2, ceiling at cap {c['caps'][-1]}", k_top)):
        print(f"  {lab:28s} X_max {k['X_max']:.3f} B_sat {k['B_sat']:.1f} T {k['T_ms']:.1f} ms | cycle {k['cycle_s']:.2f} "
              f"(TTFT {k['ttft_s']:.2f} + dec {k['decode_s_cycle']:.2f} @ {k['cycle_t_tok_ms']:.1f} ms + think {k['think_s']:.2f}) "
              f"| N* {k['N_star']:.1f}")
    print(f"  range rss [{lo:.1f}, {hi:.1f}], envelope [{min(rng.values()):.1f}, {max(rng.values()):.1f}]; cap_raw {cap_raw:.1f}"
          f" -> {capr}; capacity {k2['X_max']/R_whole:.4f} sessions/s (R {R_whole:.1f}); memory at cap {capr}: "
          f"{tis/1e6:.2f}M tokens = {100*tis/cap_tokens:.0f}% of GPU+host")
    print(f"  simulated pilot caps {caps} (added {added}): X " + ", ".join(f"{x}:{rows[x]['X']:.3f}/{rows[x]['ttft']:.2f}s" for x in caps)
          + f" -> X_max {xmax:.3f}, cap below {sp['cap_below']}, N* {sp['N_star'] if sp['N_star'] is None else round(sp['N_star'], 1)}"
          f", still rising {still_rising}; first grid cap with TTFT > 1 s: {first_over}")
    print("  plan ratio: X {:.2f} cycle {:.1f} N* {:.1f} cap {:.0f}".format(Xr, cyr, Xr * cyr, c["f"] * Xr * cyr))
    print("  sweep at cap {}: ".format(capr) + "; ".join(f"{k} X {v['X_sim']:.3f} TTFT {v['ttft_sim']:.1f} live {v['live_sim']:.1f} "
                                                         f"mem {100*v['share_of_gpu_plus_host']:.0f}%" for k, v in sw.items()), flush=True)
    save("cells", r(out, 4))
json.dump(r(out, 4), open("cells.json", "w"), indent=1)
