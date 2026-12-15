"""Method, sensitivity, caveats and the script list into result.json (texts that summarize the saved runs)."""
import results

METHOD = (
    "Discrete-event simulation of one SGLang server running unified (frozen/engine_main1f68_20261201) on one H200, under "
    "the replay client (scripts/replay_programs.py arrival mode): sim.py (one file). Client: load_trees' seed-0 order "
    "(128K filter), the first K sessions, random.Random('0:arrivals').expovariate arrivals, N slots held from the first "
    "request to the last reply, next request 'wait' (<= 1,200 s) after the last token, nothing sent past the wall cap. "
    "Server: FCFS prefill-first; admission while (P - a) + o + 64 < POOL - L - reserve (PrefillAdder/PrefillBudget: "
    "L = distinct tokens held by running, held and chunked requests; a = prefix pages shared with requests holding KV "
    "now, radix sharing at 64-token pages; reserve = (o - generated) x new_token_ratio 0.7->0.098, plus o + 64 per "
    "request admitted in the pass); a head that does not fit blocks the queue; at most 64 running. Perfect prefix cache "
    "as the client's ideal_cached (own history keep x 16 or a prefix shared with completed or running requests, page "
    "aligned; n = P - cached). Chunked prefill of 8,192 tokens, each chunk a batch blocking decode. Prefix location: "
    "GPU if held by a running request or still in the session's GPU entry (entries evicted furthest-next-use first, "
    "outputs and leftovers before them), else host (write-through; no host capacity, no SSD). Host loads of >= 8,192 "
    "tokens with decoding running are held until the copy (a + b x tokens, from the h2d_done events) lands or 16 decode "
    "steps pass (SGLANG_HICACHE_PREFILL_LOAD_HOLD_STEPS). Requests become visible one step late (overlap scheduler). "
    "Costs from the two calibrations of the SWE-bench logs: 14B decode T = 8.403 ms - 0.0374 ms B + 43.95 ns K, "
    "prefill 8.35 ms a batch + 42.04 us a token + 1.420 ns a token-pair, copy 5.5 ms + 3.4 us a token; 30B decode "
    "T = 2.977 ms + 0.006 ms B + 25.37 ns K + 4.328 ms (1 - 0.85^B), prefill 16.72 ms + 11.87 us + 1.347 ns, exposed "
    "copy 0.104 us a loaded token, copy 2.5 ms + 2.45 us a token. Changes the logs justified, none fitted to a knee: "
    "(1) the decode K is the summed context of decoding plus admitted requests (rK 1), which reproduces the Decode "
    "line's #token relation (simulated (K_sum + admitted)/K_sum 1.026-1.030 at saturation against measured "
    "#token/K_sum 1.021-1.027; check_kvariants.py) and, on the GAIA cap-16 flight, the step times (summed residual "
    "-0.5 ms, distinct +2.7 ms); (2) a client TTFT constant fitted on r025's mean TTFT only: 11.3 ms (14B), 7.5 ms "
    "(30B); (3) copy times from the h2d_done events. Measurement as closed_loop.py: once-a-minute lanes records, window "
    "from 240 s after the first full record to the last (<= wall cap - 600 s), or 900-3,000 s for the open-arrival "
    "sweep; requests by send time; X = count / window; Little's law checked. Knee by the plan's rule on N = 8-128 "
    "(pilot setting: K = 6N GAIA / 3N TB at 1.5 / 0.45 sessions a second, 40 min): cycle at the largest N with "
    "sub-second mean TTFT and X still rising; X_max = the highest window X over the N whose distinct tokens in service "
    "stay within what SWE-bench showed safe (14B: the simulated footprint of SWE-bench cap 48, 1.24M; 30B: of cap 128, "
    "2.90M); N* = X_max x cycle; cap_raw = 1.85 N* (14B) or 1.77 N* (30B); capacity = X_max / requests a session (21.4 "
    "GAIA, 28.0 TB). All numbers are derived (simulation) unless tagged measured.")

SENS = [
    "Decode KV count (the one model choice SWE-bench cannot separate, sharing being 1.5% there): reading the distinct "
    "held KV instead of the summed context raises GAIA's X_max 9% (14B 0.990 -> 1.080) and 7% (30B 1.630 -> 1.751), N* "
    "14.2 and 23.4; the GAIA cap-16 flight's decode intervals refute it (distinct under-predicts the step by 2.7 ms, "
    "8.8%; summed -0.5 ms, -1.5%). Dropping the admitted context from K (decode_only_kv): SWE-bench X +0.5 to +2.9%, "
    "cells' N* within 0.2.",
    "Load hold (SGLANG_HICACHE_PREFILL_LOAD_HOLD_STEPS=16) off: SWE-bench X falls 3.1-10.9% below the measured rows "
    "(14B cap 48 -10.9%), so the hold is needed to match the logs; cells' N* 13.7 / 25.1 / 22.8 / 38.2.",
    "Radix sharing of prefixes between running requests off: GAIA holds fewer requests (14B X_max 0.931, 30B 1.565); "
    "30B_GAIA's last sub-second N moves from 20 to 16 (N* 18.0); TB and SWE-bench within 1%.",
    "Cross-session cache hits of first requests off, LRU instead of furthest-next-use eviction, no overlap lag, host "
    "copies 50% slower or faster: N* within 0.7 of the base everywhere, except 14B_TerminalBench, whose X at N = 24 "
    "and 28 differ by 0.1%, so the 'X still rising' test flips and its cycle moves from N 24 (24.2 s, N* 27.6) to N 20 "
    "(22.3 s, N* 25.1-25.4).",
    "14B cost alternatives: decode two-term form (N* 13.7 / 25.1), below-knee decode refit (SWE-bench X -2.3 to -3.5%; "
    "N* 13.4 / 27.1), prefill from direct chunk times with p0 19.8 ms (SWE-bench X -1.2 to -2.9%; N* 13.7 / 27.6). "
    "30B rate-sweep-only refit: N* 23.1 / 38.6.",
    "Derivation (seed 0): X_max over the full grid instead of the memory-safe N gives N* 19.1 / 31.8 / 25.4 / 38.2 "
    "(the X at N = 96-128 is inflated: the 40-min window catches younger, shorter sessions, and for GAIA those N hold "
    "2-2.6x the 14B's SWE-bench-safe memory); only the plan's pilot caps (adding half the lowest when none is "
    "sub-second, as 4.16.3 says) give 10.6 / 28.0 / 17.5 / 38.2; a long steady window (K = 12N, 1 h, to 3,000 s) gives "
    "13.8 / 27.4 / 19.2 / 37.1; the 30B with only the 1 h-proven memory (cap 64's 1.63M) gives 21.7 / 37.4 "
    "(cells in the order 14B_GAIA, 14B_TerminalBench, 30B_GAIA, 30B_TerminalBench).",
    "Session sample (seeds 0-7, the order and arrivals both change): N* 14B_GAIA 9.6-16.6 (median 13.9; seed 0 13.8), "
    "14B_TerminalBench 27.6-37.1 (median 33.4; seed 0 the lowest), 30B_GAIA 14.4-23.4 (median 21.9; seed 0 23.2), "
    "30B_TerminalBench 38.1-56.1 (median 40.1; seed 0 38.2). The sample, not the cost model, dominates: seed 0's first "
    "96 Terminal-Bench sessions average 27.8K prompt tokens against 21.3K and 22.9K under seeds 1 and 2, and GAIA's "
    "mean output differs up to 26% between seeds' first 120 sessions.",
    "Session sample in the open-arrival sweep (30B_GAIA, cap 40): seeds 1 and 2 saturate at 0.075 and 0.100 (slots "
    "full from 1,920 and 2,280 s) with saturated X 1.44-1.60 and 1.39-1.45 req/s, against seed 0 at 0.100 with "
    "1.51-1.52: the sweep, with hundreds of sessions, depends on the seed far less than the 40-min pilot with K = 6N.",
    "The same seed effect on SWE-bench (simulated pilots, same rule): N* 25.8 (seed 0; measured 25.9), 22.7 and 21.3 "
    "(seeds 1, 2) on the 14B; 36.4 (seed 0; measured 36.1), 30.7 and 29.2 on the 30B. The ratios 1.85 and 1.77 were "
    "taken against seed-0 knees, as the new cells' are.",
]

CAVEATS = [
    "No host-memory capacity and no SSD: every cached prefix is on the GPU or in host memory. On SWE-bench the 14B lost "
    "half its throughput from minute 20-30 at caps 96/128 when SSD reads were refused host room; the simulation "
    "over-predicts those windows by 15-25% (X 3.22 / 3.35 against 2.81 / 2.69). Caps whose distinct tokens in service "
    "exceed the SWE-bench-safe level are flagged (14B: 1.24M, the simulated footprint at cap 48, where 0 of 1,157 SSD "
    "reads were refused over 3 h; the measured failure was at cap 96, 2.09M). 14B_GAIA passes it at N = 40 (1.29M) and "
    "14B_TerminalBench at N = 64 (1.34M), which the queued test flight at cap 64 tests. The 30B's reference (2.90M at "
    "cap 128) held only for 40 min; 1 h was shown only at cap 64 (1.63M).",
    "Seed 0 only in the plan; the session sample moves N* by up to 30% (sensitivity). The seed-0 values are the ones "
    "the seed-0 pilot and sweep would see; they are not a property of the trace alone.",
    "X(N) past the knee keeps creeping up in a 40-min pilot because the window holds younger, shorter sessions at large "
    "N (P falls from 38K to 31K on 14B_GAIA from N 24 to 128); X_max therefore depends on how far the grid goes. The "
    "primary values take X_max within the memory-safe range; 30B_GAIA's plateau is 1.48-1.53 req/s at N 24-56 "
    "(N* 21.2-21.7) against 1.63 at N 96.",
    "The simulation's TTFT near the knee runs about 10% low on SWE-bench (0.34 vs 0.38 s at 14B cap 24, 0.59 vs 0.67 s "
    "at 30B cap 32); 30B_GAIA's N = 20 sits at 0.93 s, so a real pilot may find 16 as the last sub-second cap "
    "(cycle 11.5 s, N* about 17.5-19). The grid's step also bounds the cycle: 14B_GAIA's TTFT crosses 1 s between N 12 "
    "and 16.",
    "Calibrated on GPU-dfe98332 (every SWE-bench run); the test flights run on GPU-2eb1bb10. The one flight compared "
    "so far (14B_GAIA cap 16) matched within 2% in X and within 0.1% in TTFT, so the unit difference is small there.",
    "Engine policies are approximated: return_chance eviction with next-turn hints as furthest-next-use (oracle send "
    "time), the next-turn prefetch and SSD tiers not modelled; retraction and new_token_ratio as SGLang's "
    "retract_decode (4-7 retractions in a cell's 15 runs, none on SWE-bench).",
    "Tokens in service: a live session's latest prompt + output, summed, and with pages shared between sessions counted "
    "once (distinct); the host tier stores distinct pages. Compared with GPU pool + host tier (14B 1.57M, 30B 2.30M) "
    "and with the simulation's own SWE-bench footprints at the measured caps, not with the plan's per-session means.",
    "Not determined: where between 1.24M and 2.09M distinct tokens in service the 14B starts refusing SSD reads on GAIA "
    "(GAIA's sessions are larger and share prefixes more); whether the 30B keeps GAIA above about 1.6M for a full hour; "
    "the TTFT the real engine adds near saturation beyond the model (sim TTFT at saturation runs 0-10% low).",
]

SCRIPTS = [
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/sim.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/run.sh",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/validate.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/summarize_validation.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/calib_overhead.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/check_kvariants.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/check_rk.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/check_h2d.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/check_h2d_30b.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/check_first_cached.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/check_sharing_sim.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/explore_traces.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/explore_sharing.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/explore_sharing2.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/knee.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/cells.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/sweep.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/summarize_sweep.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/sens.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/run_sens.sh",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/predict_flights.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/compare_flight.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/final.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/texts.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/results.py",
    "/home/wanhr/agent_cache_dev/gaia_tb_knee/simulation/result.json",
]

results.update("method", METHOD)
results.update("sensitivity", SENS)
results.update("caveats", CAVEATS)
results.update("scripts", SCRIPTS)
print("written")
