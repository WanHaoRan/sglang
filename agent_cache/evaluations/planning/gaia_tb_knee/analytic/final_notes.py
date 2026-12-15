"""The method, the checks of the calibrations against the logs, and the caveats, into result.json (so they survive a
reboot with the numbers)."""
import glob
import os

from common import save

H = os.path.dirname(os.path.abspath(__file__))
save("method", """Closed form (common.py), per model and request mix:
  B_sat = min(64, u pool / (rK (kappa - dS)))    the pool-bound batch; dS = prefix tokens a running request shares with
                                                 the others beyond SWE-bench's sharing (GAIA's system prompt, 5.2K)
  T = T(B, rK kappa B)                           decode step; reads every request's full context (measured on GAIA)
  X_max = 1 / (beta p0 + p1 n + p2 pairs + h2d + o T(B_sat) / B_sat)
  t_tok(B) = T(B, rK kappa B) + B (p0 + p1 n + p2 pairs + h2d) / o     at the knee's batch B_knee = 0.95 B_sat
  cycle = TTFT + (o - 1) t_tok(B_knee) + think,  TTFT = SWE-bench's below-knee TTFT (0.38 / 0.67 s) + this mix's extra
          own prefill;  N* = X_max x cycle;  cap_raw = 1.85 N* (14B) or 1.77 N* (30B)
Constants: the calibrations (cal14b, cal30b 'high'), with u and rK re-measured for the 14B (check_rk14.json), u for
GAIA/Terminal-Bench = SWE-bench's x the simulated fill ratio, dS from shared_prefix.json.
Inputs (P, o, n, pairs, kappa, think): v0 the whole trace; v1 every request of the sessions a pilot replays (first 3N
or 6N, seed-0 order); v2 (the fix) the requests a pilot's window serves, from sim.py (the client's seeded selection,
arrivals and slots, the calibrated step costs), pooled over caps N-2..N+2; the ceiling on the mix at f N* (the sweep's
cap), the cycle on the mix at N*, solved as a fixed point.""")
save("log_checks", [
    "14B: the recipe takes K = B kappa (rK 1) and u 0.96. Measured in unified's four saturated windows (cap 48, r075, "
    "r100, r125): u 0.962/0.964/0.961/0.962 and rK = (K/B)/kappa_client 1.011/1.014/1.016/1.021 (check_rk14.json). "
    "Used here: u 0.962, rK 1.015. Effect on B_sat about -1.5%.",
    "14B worked example: its window simulation put the cap-48 window's kappa at 27,761; the client records give 28,970 "
    "(+4.4%), which is most of its +4.9% error on X_max. The closed form on the measured window mix gives 2.821 (-0.9%).",
    "Both decode models were fitted with K = the Decode line's #token, the pool's unique tokens. On the 14B GAIA flight "
    "(cap 16, 296 decode-only intervals in 300-1800 s) the step is 33.69 ms against 34.55 ms predicted from the running "
    "requests' full contexts (-2.5%) and 30.97 ms from #token (+8.8%): each request reads its whole context, the shared "
    "system prompt included, while the pool holds that prompt once (K/B 37,986 against kappa 42,846 there). On SWE-bench "
    "cap 48 the two agree within 1.5%. So for GAIA T uses rK kappa B and the pool bound uses kappa - dS.",
    "The per-request arrays reproduce the client's prompt tokens exactly and its uncached tokens (prompt - cached) within "
    "1 token on average in six SWE-bench windows (14B caps 24/48, r125; 30B caps 32/96/128) and on the GAIA flight "
    "(1,698 vs 1,698): unified behaves as an infinite prefix cache at 64-token pages there (check_uncached.json).",
    "No other value of either calibration looked off; the 30B constants reproduce the 30B pilot's windows within -0.6% "
    "to +1.6% in X (v2_swebench.json).",
])
save("caveats", [
    "The GPU was not idle: the parent session's 14B test flights (chain_14b.sh, launched 00:04 UTC) ran during this "
    "work. Everything here was CPU only under nice 19 / ionice idle; the flights' files were read, never written.",
    "Seed 0 only; one draw of sessions per cap. Neighbouring caps' windows move N* by up to about +-5% (pooled over "
    "N-2..N+2 for the base; the single-cap spread is in each cell's range).",
    "The knee itself is soft: KNEE.md reads the cycle at the largest pilot cap with sub-second TTFT. On these traces "
    "the simulated pilots' window throughput keeps rising with the cap (later caps' windows hold earlier, lighter "
    "requests), so 4.16.3's rule 'add the next cap while X rises' may not stop, and its N* depends on which caps run.",
    "u at saturation on GAIA and Terminal-Bench is derived (0.94-0.95), not measured; the GAIA cap-16 flight measured "
    "0.864 just past the knee (queue 0.9). B_sat moves 1:1 with u, and N* about 0.9:1.",
    "No cache or SSD model: n is the infinite-cache value. The memory column compares tokens in service with SWE-bench's "
    "evidence (14B: 80% of GPU + host kept the ceiling at cap 48, 153% lost half at cap 96; 30B: 129% held for 40 min). "
    "Terminal-Bench's long tool waits make its sessions' KV leave the GPU and come back; the 14B Terminal-Bench sweep "
    "at its cap holds about 83% in the 900-3000 s window, just above the tested-safe 80%.",
    "Prefill for n above 8,192 tokens (3.4% of GAIA's requests) is outside the calibrations' validated range; a +-20% "
    "prefill error moves N* under 1%.",
    "The 30B cells have no measurement on these traces. The 14B GAIA flights check the closed form at cap 16 (full "
    "window: X 0.929 measured, 0.920 closed form on the measured mix) and at cap 32 (partial window 300-900 s, the run "
    "still going: X 1.138 measured, 1.081 closed form, -5%). At cap 32 the measured pool usage 0.949 matched the derived "
    "0.947, but the running batch was 4% larger (K/B implies about 6.3K shared prefix tokens a request against the 5.6K "
    "assumed) and the decode step 4% shorter than the full-context model (its K is beyond the pool, where the linear fit "
    "runs high). So GAIA's ceiling may be about 5% low; N* moves less (+1 to +5%) since the cycle's t_tok falls with it. "
    "The Terminal-Bench flights had not run.",
    "The flights ran on GPU-2eb1bb10; every calibration run on GPU-dfe98332 (same H200 model and driver). The cap-16 "
    "flight's decode step matched the full-context model within 2.5%, so no unit difference shows at that level.",
])
save("scripts", sorted(glob.glob(os.path.join(H, "*.py")) + [os.path.join(H, "result.json")]))
print("ok")
