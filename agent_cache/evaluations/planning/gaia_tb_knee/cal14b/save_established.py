"""Record what the interrupted attempt established and this attempt re-ran (fit1.py, fit2.py, fit3.py on the re-parsed logs)."""
from common import save_result
save_result("established_reproduced", {
    "note": "re-run 2026-12-08 on npz/ re-parsed from the 18 server logs and client records (counts identical to the "
            "interrupted attempt); all numbers measured on those logs (derived = fitted)",
    "decode_only_fit_pooled_huber": {"d0_ms": 8.403, "d1_us_per_req": -37.35, "d2_ns_per_token": 43.95,
                                      "R2": 0.9905, "rmse_ms": 0.74, "n_intervals": 11551, "source": "fit1.py, all 18 runs, whole runs, decode-only intervals"},
    "decode_only_fit_unified": {"d0_ms": 8.408, "d1_us": -43.4, "d2_ns": 43.99, "n": 6422, "source": "fit2.py"},
    "decode_only_fit_sglang_hicache": {"d0_ms": 8.390, "d1_us": -34.4, "d2_ns": 44.17, "n": 5129, "source": "fit2.py"},
    "prefill_excess_unified_unambiguous_huber": {"p0_ms": 8.36, "p1_us": 42.04, "p2_ns_per_pair": 1.4199, "n": 21896,
                                                  "source": "fit3.py part 2, decode pinned to pooled A"},
    "prefill_excess_unified_unambiguous_ols": {"p0_ms": 8.55, "p1_us": 42.10, "p2_ns_per_pair": 1.4175, "n": 21896},
    "prefill_excess_sglang_unambiguous_huber": {"p0_ms": 21.06, "p1_us": 39.86, "p2_ns_per_pair": 1.4315, "n": 11319},
})
