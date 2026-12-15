"""Pool usage at saturation in the simulation (K / pool over decode steps, and the decoding batch) by trace, against
the closed form's B_sat = u pool / (rK kappa): does a trace with larger requests fill the pool less (head-of-line
blocking of FCFS admission)?"""
from common import MODELS, knee, load_arrays
from sim import run_point

for trace, rate, m, caps in (("swebench", 0.65, 3, (48, 64, 96)), ("gaia", 1.5, 6, (16, 24, 32, 48)),
                             ("tb", 0.45, 3, (32, 48, 64, 96))):
    A = load_arrays(trace)
    for mk, M in MODELS.items():
        for cap in caps:
            p = run_point(A, M, cap, m * cap, rate, 2400.0 if not (trace == "swebench" and mk == "14B") else 10800.0)
            st = p["stats"]
            sv = st["server"]
            x = st["mix"]
            ce = knee(M, x)
            u_sim = sv["K_decode_timemean"] / M["pool"]
            print(f"{trace:8s} {mk} cap {cap:3d}: u_sim {u_sim:.3f}  B_sim {sv['B_decode_timemean']:.2f}  CF B_sat {ce['B_sat']:.2f} "
                  f"(ratio {sv['B_decode_timemean']/ce['B_sat']:.3f})  K/B_sim {sv['K_decode_timemean']/sv['B_decode_timemean']:.0f} "
                  f"rK*kappa {M['rK']*x['kappa']:.0f}  X_sim {st['X']:.3f} CF {ce['X_max']:.3f}  TTFT {st['ttft']:.1f}", flush=True)
