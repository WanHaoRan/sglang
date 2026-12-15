"""Step 1: each trace's own statistics (CPU only; reads arrays_<trace>.npz, writes trace_stats.json and result.json's
"trace_stats"). Request-weighted over every request of the first K sessions of the replay order (a pilot replays
K = 3N, or 6N on GAIA; a rate point replays K = 99 to 900), and over the whole trace:
  P      prompt tokens; o output tokens; n uncached tokens with an infinite cache at 64-token pages (checked against
         measured cached_tokens on SWE-bench: check_uncached.json); n_blk the trace's new tokens (len(new) x 16 + tail)
  pairs  mean n (P - n) + n^2 / 2 (attention pairs of the prefilled tokens)
  kappa  sum o (P + o/2) / sum o: KV a running request holds, weighted by its decode steps
  think  mean wait (min(wait, 1200 s), 0 for a session's first request)
  R      requests a session; first_share = 1 / R"""
import json

import numpy as np

from common import load_arrays, mix, mix_of_sessions, r, save

PILOT_K = {
    "swebench": {"14B caps 24/48/96/128 (3N)": [72, 144, 288, 384],
                 "30B caps 24/32/48/64/96/128 (3N)": [72, 96, 144, 192, 288, 384]},
    "gaia": {"pilot caps 16/24/32/48 (6N)": [96, 144, 192, 288]},
    "tb": {"14B caps 24/32/48/64 (3N)": [72, 96, 144, 192], "30B caps 32/48/64/96 (3N)": [96, 144, 192, 288]},
}
RATE_K = [99, 186, 276, 372, 461, 644, 900]

out = {}
for name in ("swebench", "gaia", "tb"):
    A = load_arrays(name)
    res = {"sessions_kept": int(A["ns"]), "requests": int(len(A["P"]))}
    whole = mix_of_sessions(A)
    whole["n_blk"] = float(A["n_blk"].mean())
    whole["R"] = len(A["P"]) / A["ns"]
    whole["wait_raw_mean_later"] = float(A["wait"][A["k"] > 0].mean())
    whole["think_later"] = float(np.minimum(A["wait"][A["k"] > 0], 1200).mean())
    whole["peak_p50"] = float(np.median([max(A["P"][a:a + c] + A["o"][a:a + c]) for a, c in zip(A["start"], A["count"])]))
    res["whole"] = whole
    Ks = sorted({k for v in PILOT_K[name].values() for k in v} | set(RATE_K))
    res["first_K"] = {}
    for K in Ks:
        if K > A["ns"]:
            continue
        x = mix_of_sessions(A, K)
        m = A["sess"] < K
        x["n_blk"] = float(A["n_blk"][m].mean())
        x["R"] = float(m.sum() / K)
        res["first_K"][str(K)] = x
    res["pilot_K"] = PILOT_K[name]
    # spread of the first-K means across K (relative to the whole trace)
    rows = [res["first_K"][str(K)] for K in sorted({k for v in PILOT_K[name].values() for k in v})]
    res["pilot_spread_vs_whole"] = {f: [min(x[f] for x in rows) / whole[f] - 1, max(x[f] for x in rows) / whole[f] - 1]
                                    for f in ("P", "o", "n", "kappa", "think", "R")}
    out[name] = res
    print(f"== {name}: {res['sessions_kept']} sessions, {res['requests']} requests")
    print(f"{'set':>12s} {'req':>6s} {'R':>5s} {'P':>7s} {'o':>6s} {'n':>6s} {'n_blk':>6s} {'kappa':>7s} {'think':>6s} "
          f"{'pairs/n':>8s}")
    for lab, x in [("whole", whole)] + [(f"first {K}", res["first_K"][str(K)]) for K in Ks if str(K) in res["first_K"]]:
        print(f"{lab:>12s} {x['requests']:6d} {x['R']:5.1f} {x['P']:7.0f} {x['o']:6.1f} {x['n']:6.0f} {x['n_blk']:6.0f} "
              f"{x['kappa']:7.0f} {x['think']:6.2f} {x['pairs']/x['n']:8.0f}")
json.dump(r(out, 4), open("trace_stats.json", "w"), indent=1)
save("trace_stats", r(out, 4))
