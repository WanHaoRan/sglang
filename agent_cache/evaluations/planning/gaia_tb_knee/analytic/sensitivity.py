"""Step 6: which inputs move N* and the cap most. One at a time, each input of the closed form -20% and +20% around a
cell's v2 base (its window mixes for the ceiling and the cycle held fixed; cells.json), N* recomputed in closed form.
Trace inputs are scaled consistently: P carries kappa (kappa - o/2 scales with P) and the attention pairs (cached
prefix c = P - n); o carries kappa's o/2; n carries the pairs. u above 1 is not physical (the pool's usage); it is
shown for symmetry and flagged. Also SWE-bench's cells (validation mixes) for reference. Writes sensitivity.json and
result.json's "sensitivity"."""
import json

from common import MODELS, knee, r, save

C = json.load(open("cells.json"))
V2 = json.load(open("v2_swebench.json"))
SWE_ANCHOR = {}
for mk in ("14B", "30B"):
    SWE_ANCHOR[mk] = V2[mk]["caps"][str(V2[mk]["cap_below"])]["sim"]["mix"]
F = {"14B": 1.85, "30B": 1.77}


def scaled(x, field, s):
    y = dict(x)
    if field == "P":
        y["P"] = x["P"] * (1 + s)
        y["kappa"] = (x["kappa"] - x["o"] / 2) * (1 + s) + x["o"] / 2
        c = y["P"] - x["n"]
        y["pairs"] = x["n"] * c + x["n"] ** 2 / 2
    elif field == "o":
        y["o"] = x["o"] * (1 + s)
        y["kappa"] = x["kappa"] + s * x["o"] / 2
    elif field == "n":
        n = x["n"] * (1 + s)
        y["n"] = n
        y["pairs"] = n * (x["P"] - n) + n * n / 2
    elif field in ("kappa", "think"):
        y[field] = x[field] * (1 + s)
    elif field == "dS":
        y["dS"] = x.get("dS", 0.0) * (1 + s)
    return y


def run(mk, xs, xc, swe_ref, base_M):
    base = knee(base_M, xs, xc, ttft="swe", swe_ref=swe_ref)
    rows = {}
    for field in ("P", "o", "n", "kappa", "think") + (("dS",) if xs.get("dS") else ()):
        rows[f"trace: {field}"] = [knee(base_M, scaled(xs, field, s), scaled(xc, field, s), ttft="swe", swe_ref=swe_ref)["N_star"]
                                   for s in (-0.2, 0.2)]
    rows["TTFT"] = [knee(base_M, xs, xc, ttft=base["ttft_s"] * (1 + s))["N_star"] for s in (-0.2, 0.2)]
    for par, lab in (("u", "model: pool usage u (+20% > 1 is not physical)"), ("d2", "model: KV read a token d2"),
                     ("d0", "model: fixed step cost d0 (+ de on the 30B)"), ("p1", "model: prefill a token p1"),
                     ("p2", "model: attention a pair p2"), ("p0", "model: prefill a batch p0")):
        vals = []
        for s in (-0.2, 0.2):
            M = dict(base_M)
            M[par] = base_M[par] * (1 + s)
            if par == "d0":
                M["de"] = base_M["de"] * (1 + s)
            vals.append(knee(M, xs, xc, ttft="swe", swe_ref=swe_ref)["N_star"])
        rows[lab] = vals
    N0 = base["N_star"]
    tab = {k: dict(N_minus20=v[0], N_plus20=v[1], dN_minus20_pct=100 * (v[0] / N0 - 1), dN_plus20_pct=100 * (v[1] / N0 - 1),
                   cap_minus20=F[mk] * v[0], cap_plus20=F[mk] * v[1]) for k, v in rows.items()}
    order = sorted(tab, key=lambda k: -max(abs(tab[k]["dN_minus20_pct"]), abs(tab[k]["dN_plus20_pct"])))
    return dict(base_N=N0, base_cap=F[mk] * N0, rows=tab, ranked=order)


out = {}
for name, c in C.items():
    mk = "14B" if name.startswith("14B") else "30B"
    M = dict(MODELS[mk], u=c["u"]["value"])
    v2 = c["v2_window_mix"]
    out[name] = run(mk, v2["inputs_ceiling"], v2["inputs_cycle"], SWE_ANCHOR[mk], M)
for mk in ("14B", "30B"):
    k = V2[mk]
    xs = k["caps"][str(k["cap_ceiling"])]["sim"]["mix"]
    xc = k["caps"][str(k["cap_below"])]["sim"]["mix"]
    out[f"{mk}_SWE-bench (reference)"] = run(mk, xs, xc, SWE_ANCHOR[mk], MODELS[mk])
for name, s in out.items():
    print(f"== {name}: base N* {s['base_N']:.1f}, cap {s['base_cap']:.1f}")
    for k in s["ranked"]:
        t = s["rows"][k]
        print(f"  {k:48s} -20%: N* {t['N_minus20']:5.1f} ({t['dN_minus20_pct']:+5.1f}%), cap {t['cap_minus20']:5.1f} | "
              f"+20%: N* {t['N_plus20']:5.1f} ({t['dN_plus20_pct']:+5.1f}%), cap {t['cap_plus20']:5.1f}")
json.dump(r(out, 4), open("sensitivity.json", "w"), indent=1)
save("sensitivity", r(out, 4))
