"""Predictions for the GPU test flights launched 2026-12-09 00:04 UTC by chain_14b.sh (results/eval_knee_14B_GAIA caps
16 and 32, then results/eval_knee_14B_TerminalBench caps 32 and 64), written before their measurements exist.
Same settings as the flights' settings.env: unified, 14B, rate 1.5 (GAIA) / 0.45 (TB), K = 6N / 3N, 2400 s, seed 0,
closed_loop.py's full-slot window. CPU only."""
import datetime
import json

import results
import sim

FLIGHTS = [("gaia", 16, 1.5, 96), ("gaia", 32, 1.5, 192), ("tb", 32, 0.45, 96), ("tb", 64, 0.45, 192)]
out = dict(written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           note="predicted before the flights' measurements; GPU of the flights GPU-2eb1bb10 (not the SWE-bench "
                "runs' GPU-dfe98332)", rows=[])
for trace, cap, rate, K in FLIGHTS:
    res, s = sim.run_case("14B", trace, cap=cap, rate=rate, trees=K, duration=2400)
    w = res["window_stats"]
    row = dict(cell="14B_GAIA" if trace == "gaia" else "14B_TerminalBench", cap=cap, K=K, rate=rate,
               window=w["window"], X=w["X"], ttft=w["ttft"], ttft_p50=w["ttft_p50"], decode=w["decode"],
               think=w["think"], cycle=w["cycle"], little_ttft=w["little_ttft"], tok_ms_p50=w["tok_ms_p50"],
               B=w.get("B_log"), usage=w.get("usage_log"), P=w["P"], uncached=w["n"], o=w["o"],
               slots_first_full=res["fill"]["first_full"], requests_total=res["requests_total"],
               max_5min_ttft=max(b[3] for b in res["bins"]),
               tokens_in_service=w.get("in_service_tokens"), tokens_in_service_distinct=w.get("in_service_distinct"))
    out["rows"].append(results.rnd(row, 3))
    print(json.dumps(results.rnd(row, 3)))
results.update("test_flight_predictions", out)
with open("test_flight_predictions.json", "w") as fh:
    json.dump(out, fh, indent=1)
