"""Exploration: simulated knee pilots of the four cells on a cap grid (the plan's setting: unified, 40 min wall cap,
rate 1.5 (GAIA) or 0.45 (Terminal-Bench), K = 6N (GAIA) or 3N), with the closed form on each cap's window mix."""
import sys
from common import MODELS, knee, load_arrays
from sim import run_point

CELL = dict(gaia=(1.5, 6), tb=(0.45, 3))
for trace in ("gaia", "tb"):
    A = load_arrays(trace)
    rate, m = CELL[trace]
    for mk, M in MODELS.items():
        print(f"== {mk} {trace}")
        for cap in (8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96):
            p = run_point(A, M, cap, m * cap, rate, 2400.0)
            st = p["stats"]
            if not st:
                print(f"cap {cap}: slots never all full long enough"); continue
            x = st["mix"]
            ce = knee(M, x)
            sv = st["server"]
            print(f"cap {cap:3d} win {p['window'][0]:.0f}-{p['window'][1]:.0f} X {st['X']:.3f} TTFT {st['ttft']:.2f} dec {st['decode']:.2f} "
                  f"think {st['think']:.2f} cyc {st['cycle']:.2f} t_tok {st['t_tok_sum_ms']:.1f} | P {x['P']:.0f} o {x['o']:.0f} n {x['n']:.0f} "
                  f"kap {x['kappa']:.0f} | CF X {ce['X_max']:.3f} Bsat {ce['B_sat']:.1f} | simB {sv['B_decode_timemean']:.1f} "
                  f"pre {sv['prefill_share']:.2f} held {st['held_tokens']:.0f}", flush=True)
