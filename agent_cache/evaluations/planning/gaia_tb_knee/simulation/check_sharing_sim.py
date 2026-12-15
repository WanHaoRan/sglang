"""Realized sharing in the simulation: distinct held tokens (L) against the summed context of running + admitted
requests, at the Decode-line samples of a saturated window; and the same static ratio for the running sets. CPU only."""
import sim
for model, trace, cap, K, dur in (("14B", "gaia", 24, 144, 2400), ("14B", "swebench", 48, 144, 10800), ("14B", "tb", 48, 144, 2400)):
    res, s = sim.run_case(model, trace, cap=cap, rate=1.5 if trace == "gaia" else (0.45 if trace == "tb" else 0.65),
                          trees=K, duration=dur)
    lo, hi = res["window_stats"]["window"]
    dl = [x for x in s.declog if lo <= x[0] < hi]
    L = sum(x[2] for x in dl) / len(dl)
    Ks = sum(x[3] for x in dl) / len(dl)
    Kh = sum(x[6] for x in dl) / len(dl)
    B = sum(x[1] for x in dl) / len(dl)
    # head lengths of the window's requests
    W = [r for r in s.recs if lo <= r.t_send < hi]
    head = sum(len(r.head) * 64 for r in W) / len(W)
    P = sum(r.P for r in W) / len(W)
    print(f"{model} {trace} cap {cap}: B {B:.1f}; L (distinct held) {L:.0f}; summed running {Ks:.0f} + admitted {Kh:.0f} = {Ks+Kh:.0f}; "
          f"L/(sum) {L/(Ks+Kh):.3f}; mean head {head:.0f} of P {P:.0f} ({head/P:.3f})")
