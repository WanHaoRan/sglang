"""The client-side TTFT constant (overhead): the simulated TTFT at the lowest rate (r025, window 900-3000 s) with no
overhead, against the measured mean (14B 0.097 s, 30B 0.064 s; evaluations/rate/figures_<model>/rate_sweep_s0.csv).
Checked out of sample on r050 and the 30B's cap 24. CPU only."""
import sim
MEAS = {"14B": [("r025", dict(cap=48, rate=0.025, trees=99, duration=3600, window=(900, 3000)), 0.097),
                ("r050", dict(cap=48, rate=0.050, trees=186, duration=3600, window=(900, 3000)), 1.129),
                ("cap24", dict(cap=24, rate=0.65, trees=72, duration=10800, window=(300, 1080)), 0.38)],
        "30B": [("r025", dict(cap=64, rate=0.025, trees=99, duration=3600, window=(900, 3000)), 0.064),
                ("r050", dict(cap=64, rate=0.050, trees=186, duration=3600, window=(900, 3000)), 0.071),
                ("cap24", dict(cap=24, rate=0.65, trees=72, duration=2400, window=(300, 780)), 0.09),
                ("cap32", dict(cap=32, rate=0.65, trees=96, duration=2400, window=(300, 900)), 0.67)]}
for model, rows in MEAS.items():
    res, _ = sim.run_case(model, "swebench", overhead=0.0, **rows[0][1])
    base = res["window_stats"]["ttft"]
    delta = rows[0][2] - base
    print(f"{model}: r025 TTFT with no overhead {base:.4f} s -> overhead {delta*1000:.1f} ms")
    for tag, kw, m in rows:
        res, _ = sim.run_case(model, "swebench", overhead=delta, **kw)
        w = res["window_stats"]
        print(f"   {tag}: TTFT {w['ttft']:.3f} vs {m} (p50 {w['ttft_p50']:.3f}), X {w['X']:.3f}")
