"""Smoke test of window_sim.run_case on the GAIA and Terminal-Bench traces, at the SWE-bench cap sweep's settings
(seed 0, cap 48, K 144, 0.65 sessions/s, 3 h): checks the tool runs on other traces and shows how far each window's
mix sits from the trace-wide means. Not the plan's pilot settings, not a prediction for the plan (estimate)."""
import json

from common import save_result
from window_sim import C, run_case

T = {"gaia": "/home/wanhr/sglang/agent_cache/data/eval/openhands_gaia.programs.jsonl.gz",
     "terminal-bench": "/home/wanhr/sglang/agent_cache/data/eval/terminal_bench.programs.jsonl.gz"}
tw = json.load(open("result.json"))["trace_inputs"]
out = {}
for k, path in T.items():
    r = run_case(f"{k} smoke cap 48", 0, 144, 0.65, 48, 10800.0, c=C, trace=path)
    out[k] = dict(window=r["window"], window_mix=r["mix"], X_recipe=r["X_recipe_ceiling"], B_max=r["B_max"],
                  t_tok_ms=r["t_tok_ms"], trace_wide={x: tw[k][x] for x in ("P_mean", "o_mean", "n_mean",
                                                                             "kappa_output_weighted", "think_mean_s")})
    print(f"   trace-wide: P {tw[k]['P_mean']} o {tw[k]['o_mean']} n {tw[k]['n_mean']} kappa {tw[k]['kappa_output_weighted']} think {tw[k]['think_mean_s']}")
save_result("smoke_other_traces", {"note": __doc__, "results": out})
