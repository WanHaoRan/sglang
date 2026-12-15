"""The fitted GPU cost model of the 30B (Qwen3-30B-A3B-Instruct-2507, one H200, FA3, page 64, overlap on).

Fit: fit_final.py, high-load runs (knee pilot caps 24-128, rate sweep 0.075-0.125, unified and sglang_hicache),
38,950 decode-line intervals. Times in seconds.
"""
POOL = 668096
Q = 0.15
COEF_HIGH = dict(d0=2.9769e-3, d1=0.0060e-3, d2=0.0254e-6, de=4.3284e-3, p0=16.7169e-3, p1=11.8695e-6,
                 p2=1.346969e-9, h_unified=0.1040e-6, h_hicache=0.8562e-6)
COEF_LOW = dict(d0=3.0420e-3, d1=0.1109e-3, d2=0.0221e-6, de=4.1133e-3, p0=16.2648e-3, p1=9.7568e-6,
                p2=1.439618e-9, h_unified=0.0, h_hicache=0.3027e-6)
C = COEF_HIGH


def E(B, q=Q):
    return 1 - (1 - q) ** B


def step(B, K, c=None):
    """Pure GPU seconds of one decode step with B running requests reading K KV tokens."""
    c = c or C
    return c["d0"] + c["d1"] * B + c["d2"] * K + c["de"] * E(B)


def prefill_part(n, prefix, c=None):
    """GPU seconds of n new tokens attending to a cached prefix (no per-batch cost)."""
    c = c or C
    return c["p1"] * n + c["p2"] * (n * prefix + 0.5 * n * n)


def prefill_request(n, prefix, batches=1.0, c=None, chunk=8192):
    """GPU seconds to prefill one request: its share of batch fixed costs plus its tokens (chunked)."""
    c = c or C
    t, done = 0.0, 0
    while done < n:
        k = min(chunk, n - done)
        t += prefill_part(k, prefix + done, c)
        done += k
    return c["p0"] * batches + t
