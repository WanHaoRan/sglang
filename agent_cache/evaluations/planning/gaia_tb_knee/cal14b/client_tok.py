"""Deliverable 5: client-side decode time a token, (latency - ttft) / (out - 1) per request (out > 1, as closed_loop.py),
against the live batch: B = the server's running requests (step-weighted, Decode lines) and the client's sessions in
service (lanes records), per window; then requests binned by the B the server ran during their own decode span
(time-weighted over the Decode intervals they overlap), pooled over the runs below the knee, against the model
t_tok = T(B, K) + B * s_pre / o (decode step + its share of the prefill work), with K and s_pre measured."""
import json

import numpy as np

from common import client_reqs, intervals, load, save_result

D0, D1, D2 = 8.403e-3, -37.35e-6, 43.95e-9
sat = json.load(open("result.json"))["saturation"]["rows"]
print(f"{'run':24s} {'window':>11s} {'label':40s} {'B':>5s} {'live':>5s} {'cli mean':>8s} {'cli p50':>7s} {'cli tokw':>8s} "
      f"{'srv step':>8s} {'T pure':>6s} {'model':>6s}")
out = []
for r in sat:
    d = load(r["run"])
    c = client_reqs(d)
    lo, hi = r["window"]
    m = (c["t_send"] >= lo) & (c["t_send"] < hi) & (c["out"] > 1)
    dec = c["lat"][m] - c["ttft"][m]
    per = 1e3 * dec / (c["out"][m] - 1)
    tokw = 1e3 * dec.sum() / (c["out"][m] - 1).sum()
    model = r["T_pure_ms"] + 1e3 * r["B"] * r["s_pre"] / r["o_client"]
    row = dict(run=r["run"], window=r["window"], label=r["label"], B_server=r["B"], live_sessions=r["live_sessions"],
               client_ms_per_token_mean=float(per.mean()), client_ms_per_token_p50=float(np.median(per)),
               client_ms_per_token_token_weighted=float(tokw), server_step_effective_ms=r["step_effective_ms"],
               T_pure_ms=r["T_pure_ms"], model_T_plus_B_spre_over_o_ms=float(model), requests=int(m.sum()))
    out.append(row)
    print(f"{r['run']:24s} {lo:5d}-{hi:5d} {r['label'][:40]:40s} {r['B']:5.1f} {r['live_sessions']:5.1f} {per.mean():8.1f} "
          f"{np.median(per):7.1f} {tokw:8.1f} {r['step_effective_ms']:8.1f} {r['T_pure_ms']:6.1f} {model:6.1f}")

# per-request B during its decode span, below-knee runs pooled (and the ceiling runs for comparison)
groups = {"below knee (cap 24, r025, r050; both methods)": ["cap_unified_n24", "cap_sglang_hicache_n24", "rate_unified_r025",
                                                            "rate_sglang_hicache_r025", "rate_unified_r050", "rate_sglang_hicache_r050"],
          "unified at its ceiling (cap 48, r075-r125)": ["cap_unified_n48", "rate_unified_r075", "rate_unified_r100", "rate_unified_r125"]}
binned = {}
for g, names in groups.items():
    recs = []
    for name in names:
        d = load(name)
        c = client_reqs(d)
        iv = intervals(d)
        t_lo, t_hi = iv["t_lo"], iv["t_hi"]
        # prefill seconds inside each interval (unified's interval-excess coefficients, chain-free approximation:
        # the interval excess dt - 40*T is the measured prefill share, no prefill model needed here)
        Tint = D0 + D1 * iv["Bbar"] + D2 * iv["Kbar"]
        excess = iv["dt"] - 40 * Tint
        cs = lambda a: np.concatenate([[0.0], np.cumsum(a)])  # noqa: E731
        c_dt, c_tok, c_K, c_T, c_ex = cs(iv["dt"]), cs(iv["tok"]), cs(iv["Kbar"] * iv["dt"]), cs(40 * Tint), cs(excess)
        f = c["t_send"] + c["ttft"]
        e = c["t_send"] + c["lat"]
        ok = (c["out"] > 1) & (e - f > 0.2)
        a = np.searchsorted(t_lo, f[ok], side="left")      # first interval starting after the first token
        b = np.searchsorted(t_hi, e[ok], side="right")     # intervals ending before the last token
        good = b - a >= 2
        a, b = a[good], b[good]
        idx = np.flatnonzero(ok)[good]
        W = c_dt[b] - c_dt[a]
        steps = 40 * (b - a)
        Bs = (c_tok[b] - c_tok[a]) / steps
        Ks = (c_K[b] - c_K[a]) / W
        step_eff = W / steps
        Tp = (c_T[b] - c_T[a]) / steps
        cli = (c["lat"][idx] - c["ttft"][idx]) / (c["out"][idx] - 1)
        recs.append(np.column_stack([Bs, Ks, 1e3 * cli, 1e3 * step_eff, 1e3 * Tp, 1e3 * (c_ex[b] - c_ex[a]) / steps]))
    Rr = np.concatenate(recs)
    rows = []
    print(f"\n{g}: requests {len(Rr)}; binned by the server's B during each request's decode span")
    print(f"  {'B bin':>9s} {'n':>5s} {'B':>5s} {'K':>7s} {'cli mean':>8s} {'cli p50':>7s} {'srv step':>8s} {'T pure':>6s} {'prefill/step':>12s}")
    for lo_, hi_ in ((1, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 13), (13, 15), (15, 17), (17, 19), (19, 21), (21, 23), (23, 27), (27, 40)):
        mm = (Rr[:, 0] >= lo_) & (Rr[:, 0] < hi_)
        if mm.sum() < 20:
            continue
        x = Rr[mm]
        rows.append(dict(B_lo=lo_, B_hi=hi_, n=int(mm.sum()), B=float(x[:, 0].mean()), K=float(x[:, 1].mean()),
                         client_mean_ms=float(x[:, 2].mean()), client_p50_ms=float(np.median(x[:, 2])),
                         server_step_ms=float(x[:, 3].mean()), T_pure_ms=float(x[:, 4].mean()),
                         prefill_per_step_ms=float(x[:, 5].mean())))
        print(f"  [{lo_:2d},{hi_:2d}) {mm.sum():5d} {x[:,0].mean():5.1f} {x[:,1].mean():7.0f} {x[:,2].mean():8.1f} "
              f"{np.median(x[:,2]):7.1f} {x[:,3].mean():8.1f} {x[:,4].mean():6.1f} {x[:,5].mean():12.1f}")
    binned[g] = rows
save_result("client_decode_per_token", {
    "definition": "client: (latency - ttft)/(completion_tokens - 1) per request with > 1 output token (closed_loop.py); "
                  "B: server running requests; live: client sessions in service; model: T(B,K) + B*s_pre/o with the "
                  "window's measured K and s_pre (saturation rows)",
    "source": "client.jsonl and server.log of each run; measured except the model column (derived)",
    "by_window": out, "binned_by_B_during_decode": binned})
