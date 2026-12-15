"""Step 2: the simulator against the measured SWE-bench rows (unified, seed 0, FreeInference SWE-bench at 128K).
CPU only. Writes validation.json and result.json's "validation_swebench".

    python3 -B validate.py [--tag base] [--opt key=value ...]
"""
import argparse
import json
import sys

import results
import sim

# measured, closed_loop.py windows (14B: evaluations/headline/14B_FreeInference/KNEE.md section 2; 30B:
# results/eval_qwen3_30b_knee/30B_FreeInference/closed_loop_s0.csv), internals from the server logs (cal14b, cal30b,
# check_rk.py): B_log, usage_log
CAP_ROWS = {
    "14B": [
        dict(cap=24, trees=72, duration=10800, window=(300, 1080), X=2.591, ttft=0.38, decode=6.51, think=2.20,
             cycle=9.09, tok_p50=35.7, B=17.34, usage=0.887, P=None, n=None),
        dict(cap=48, trees=144, duration=10800, window=(360, 1860), X=2.847, ttft=7.49, decode=6.75, think=2.64,
             cycle=16.88, tok_p50=36.7, B=19.45, usage=0.962, P=24798, n=575),
        # caps 96/128: only their first half hour is comparable (from minute 30 SSD reads were refused host room,
        # which the simulation does not model); KNEE.md section 2: minutes 7-30 2.81 req/s at 24.53 s (cap 96),
        # minutes 8-30 2.69 req/s at 37.7 s (cap 128)
        dict(cap=96, trees=288, duration=10800, window=(420, 1800), X=2.81, ttft=24.53, decode=8.06, think=2.04,
             cycle=None, tok_p50=None, B=22.7, usage=None, P=None, n=1293, note="minutes 7-30 only"),
        dict(cap=128, trees=384, duration=10800, window=(480, 1800), X=2.69, ttft=37.7, decode=None, think=None,
             cycle=None, tok_p50=None, B=23.6, usage=None, P=None, n=1782, note="minutes 8-30 only"),
    ],
    "30B": [
        dict(cap=24, trees=72, duration=2400, window=(300, 780), X=3.689, ttft=0.09, decode=4.12, think=2.17,
             cycle=6.38, tok_p50=23.4, B=None, usage=None, P=26460, n=631),
        dict(cap=32, trees=96, duration=2400, window=(300, 900), X=3.867, ttft=0.67, decode=4.80, think=2.58,
             cycle=8.06, tok_p50=26.9, B=19.09, usage=0.902, P=26728, n=618),
        dict(cap=48, trees=144, duration=2400, window=(360, 1140), X=4.142, ttft=3.61, decode=5.06, think=2.82,
             cycle=11.49, tok_p50=27.3, B=21.72, usage=0.9661, P=24962, n=588),
        dict(cap=64, trees=192, duration=2400, window=(360, 1740), X=4.368, ttft=6.74, decode=5.14, think=2.78,
             cycle=14.67, tok_p50=27.6, B=22.87, usage=0.9667, P=24345, n=562),
        dict(cap=96, trees=288, duration=2400, window=(420, 1800), X=4.482, ttft=13.74, decode=5.28, think=2.46,
             cycle=21.48, tok_p50=27.9, B=23.92, usage=0.9675, P=23623, n=575),
        dict(cap=128, trees=384, duration=2400, window=(480, 1800), X=4.482, ttft=21.19, decode=5.51, think=2.15,
             cycle=28.84, tok_p50=27.8, B=24.97, usage=0.969, P=22511, n=583),
    ],
}
# measured rate sweep (evaluations/rate/figures_<model>/rate_sweep_s0.csv, unified): window 900-3000 s, 1 h wall cap
RATE_ROWS = {
    "14B": dict(cap=48, rows=[(0.025, 99, 1.515, 0.097, None, 0), (0.050, 186, 2.773, 1.129, None, 0),
                              (0.075, 276, 2.888, 6.716, 1140, 50), (0.100, 372, 2.746, 7.769, 840, 126),
                              (0.125, 461, 2.682, 8.111, 540, 198)]),
    "30B": dict(cap=64, rows=[(0.025, 99, 1.493, 0.064, None, 0), (0.050, 186, 2.895, 0.071, None, 0),
                              (0.075, 276, 4.099, 1.213, None, 0), (0.100, 372, 4.139, 6.164, 1740, 50),
                              (0.125, 461, 3.952, 7.706, 840, 118)]),
}


def pct(a, b):
    return None if (a is None or b is None) else 100.0 * (a / b - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--models", default="14B,30B")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    opts = {}
    for kv in a.opt:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        opts[k] = v
    out = {"tag": a.tag, "opts": opts, "caps": {}, "rates": {}}
    for model in a.models.split(","):
        rows = []
        for m in CAP_ROWS[model]:
            res, s = sim.run_case(model, "swebench", cap=m["cap"], rate=0.65, trees=m["trees"],
                                  duration=m["duration"], window=m["window"], **opts)
            w = res["window_stats"]
            own = s.full_slot_window()
            wo = s.window(*own) if own else None
            row = dict(cap=m["cap"], window=m["window"], own_window=own, measured={k: m[k] for k in m if k not in (
                "trees", "duration", "window")}, sim=results.rnd(w), sim_own_window=results.rnd(wo),
                       X_err_pct=pct(w["X"], m["X"]), stats=res["stats"])
            rows.append(row)
            print(f"{model} cap {m['cap']:3d} {m['window'][0]:.0f}-{m['window'][1]:.0f}: X {w['X']:.3f} vs {m['X']:.3f} "
                  f"({row['X_err_pct']:+.1f}%) | TTFT {w['ttft']:.2f} vs {m['ttft']} | decode {w['decode']:.2f} vs "
                  f"{m['decode']} | think {w['think']:.2f} vs {m['think']} | cycle {w['cycle']:.2f} vs {m['cycle']} | "
                  f"tok p50 {w['tok_ms_p50']:.1f} vs {m['tok_p50']} | B {w.get('B_log', 0):.2f} vs {m['B']} | usage "
                  f"{w.get('usage_log', 0):.3f} vs {m['usage']} | P {w['P']:.0f} n {w['n']:.0f} (meas {m['P']}, {m['n']}) "
                  f"| batches/req {w['batches_per_req']:.2f} c_host {w['c_host']:.0f} | own window {own}", flush=True)
        out["caps"][model] = rows
        rr = []
        R = RATE_ROWS[model]
        for rate, K, X, ttft, full_from, wait3000 in R["rows"]:
            res, s = sim.run_case(model, "swebench", cap=R["cap"], rate=rate, trees=K, duration=3600,
                                  window=(900, 3000), **opts)
            w = res["window_stats"]
            f = res["fill"]
            rr.append(dict(rate=rate, K=K, arrived=res["arrived"], measured=dict(X=X, ttft=ttft, slots_full_from=full_from,
                                                                               waiting_at_3000=wait3000),
                           sim=results.rnd(w), fill=f, X_err_pct=pct(w["X"], X)))
            print(f"{model} rate {rate:.3f} (K {K}, arrived {res['arrived']}): X {w['X']:.3f} vs {X:.3f} "
                  f"({pct(w['X'], X):+.1f}%) | TTFT {w['ttft']:.3f} vs {ttft} | slots full from {f['first_full']} vs "
                  f"{full_from} | waiting at 3000 {f['waiting_at_3000']} vs {wait3000} | B {w.get('B_log', 0):.1f} "
                  f"usage {w.get('usage_log', 0):.3f}", flush=True)
        out["rates"][model] = rr
    with open(f"validation_{a.tag}.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    if not a.no_write:
        results.update("validation_swebench_runs", results.rnd(out), key=a.tag)


if __name__ == "__main__":
    sys.exit(main())
