"""Out-of-sample check against a test flight of the parent session (read-only: the run's client.jsonl, partial while it
runs): the measured window accounting (closed_loop.py's columns, requests sent in [lo, hi)) beside the simulated pilot
(sim.py, same cap, K, rate, wall cap and window) and the closed form on the measured window mix.

    python3 -B compare_flight.py <client.jsonl> <model 14B|30B> <trace gaia|tb> <cap> <K> <rate> <lo> <hi>"""
import json
import sys

import numpy as np

from common import MODELS, ceiling, delta_shared, knee, load_arrays, r
from sim import run_point

path, mk, trace, cap, K, rate, lo, hi = sys.argv[1:9]
cap, K, rate, lo, hi = int(cap), int(K), float(rate), float(lo), float(hi)
M = dict(MODELS[mk])
try:   # the cell's u (cells.json) and the trace's extra shared prefix
    cj = json.load(open("cells.json"))
    M["u"] = cj[f"{mk}_{'GAIA' if trace == 'gaia' else 'TerminalBench'}"]["u"]["value"]
except (OSError, KeyError):
    pass
dS = delta_shared(trace, 15 if trace == "gaia" else 23)
A = load_arrays(trace)
ids = {t: i for i, t in enumerate(A["ids"])}
reqs, lanes, plays = [], [], {}
for line in open(path):
    try:
        x = json.loads(line)
    except json.JSONDecodeError:
        continue
    if x.get("kind") == "lanes":
        lanes.append((x["t"], x["live"]))
    elif x.get("kind") == "play":
        plays[x["play"]] = x["tree"]
    elif x.get("kind") == "req" and x.get("phase") == "profile" and x.get("ttft") is not None and not x.get("error"):
        reqs.append(x)
sel_ok = sum(1 for p, t in plays.items() if p < len(A["ids"]) and A["ids"][p] == t)
W = [x for x in reqs if lo <= x["t_send"] < hi]
P = np.array([x["prompt_tokens"] for x in W], float)
C = np.array([x["cached_tokens"] or 0 for x in W], float)
O = np.array([x["completion_tokens"] for x in W], float)
ttft = np.array([x["ttft"] for x in W])
dec = np.array([x["latency"] - x["ttft"] for x in W])
first = np.array([x.get("k", 0) == 0 for x in W])
think = np.where(first, 0.0, [x.get("wait_s") or 0.0 for x in W])
n = P - C
# the arrays' prediction of the same requests' prompt and uncached tokens
start = {int(s): int(j) for j, s in zip(A["start"], range(A["ns"]))}
jj = [start[ids[x["tree"]]] + x["k"] for x in W]
mix_meas = dict(P=P.mean(), o=O.mean(), n=n.mean(), pairs=float(np.mean(n * (P - n) + n * n / 2)),
                kappa=float(np.sum(O * (P + O / 2)) / O.sum()), think=float(think.mean()), dS=dS)
meas = dict(requests=len(W), X=len(W) / (hi - lo), ttft=float(ttft.mean()), decode=float(dec.mean()),
            think=float(think.mean()), cycle=float(ttft.mean() + dec.mean() + think.mean()),
            t_tok_p50_ms=float(np.median(1e3 * dec[O > 1] / (O[O > 1] - 1))),
            t_tok_sum_ms=float(1e3 * dec[O > 1].sum() / (O[O > 1] - 1).sum()),
            live=float(np.mean([l for t, l in lanes if lo <= t <= hi])) if lanes else None,
            mix=mix_meas, prompt_equal_share=float(np.mean(A["P"][jj] == P)),
            n_arrays=float(A["n"][jj].mean()), n_measured=float(n.mean()), selection_identical=f"{sel_ok}/{len(plays)}")
p = run_point(A, M, cap, K, rate, 2400.0, window=(lo, hi), dS=dS)
st = p["stats"]
cf_meas = ceiling(M, mix_meas)
out = dict(client=path, window=[lo, hi], measured=meas, simulated=st, closed_form_on_measured_mix=cf_meas,
           closed_form_on_sim_mix=ceiling(M, dict(st["mix"], dS=dS)), u=M["u"], dS=dS)
print(f"selection {sel_ok}/{len(plays)} identical; prompts equal {meas['prompt_equal_share']:.3f}; uncached measured "
      f"{meas['n_measured']:.0f} vs arrays {meas['n_arrays']:.0f}")
for lab, s in (("measured", meas), ("simulated", st)):
    mx = s["mix"]
    print(f"{lab:9s} {lo:.0f}-{hi:.0f}: {s['requests']} req, X {s['X']:.3f}, TTFT {s['ttft']:.2f}, decode {s['decode']:.2f}, "
          f"think {s['think']:.2f}, cycle {s['cycle']:.2f}, t_tok {s['t_tok_sum_ms']:.1f} ms (sum/sum), live {s['live']} | "
          f"P {mx['P']:.0f} o {mx['o']:.1f} n {mx['n']:.0f} kappa {mx['kappa']:.0f}")
print(f"closed form on the measured mix: X_max {cf_meas['X_max']:.3f} (B_sat {cf_meas['B_sat']:.1f}, T {cf_meas['T_ms']:.1f} ms); "
      f"on the simulated mix {out['closed_form_on_sim_mix']['X_max']:.3f}")
tag = path.split("/results/")[1].split("/programs_")[0].replace("/", "_")
json.dump(r(out, 4), open(f"flight_{tag}_{int(lo)}_{int(hi)}.json", "w"), indent=1)
