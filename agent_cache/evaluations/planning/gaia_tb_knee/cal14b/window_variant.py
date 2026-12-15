"""Sensitivity of the cap-48 out-of-sample prediction to the window: the simulation's own window (360-1980 s) against
the measured one (360-1860 s, an outcome of the run, so this variant is not out of sample), and u 0.96 vs 0.985."""
import glob

from common import save_result
from window_sim import C, run_case

RUN = "/home/wanhr/sglang/agent_cache/evaluations"
out = {}
for lab, win, u in (("sim window, u 0.96", None, 0.96), ("measured window 360-1860, u 0.96", (360.0, 1860.0), 0.96),
                    ("sim window, u 0.985", None, 0.985)):
    r = run_case(f"cap 48 {lab}", 0, 144, 0.65, 48, 10800.0, window=win, c=C, u=u)
    out[lab] = dict(X=r["X_recipe_ceiling"], mix=r["mix"], window=r["window"])
save_result("out_of_sample_window_sensitivity", out)
