"""Assign each client request's prefill to the server's Prefill batch lines (scratch).

A request's last (or only) prefill batch is the last Prefill line at or before its first token reached the client;
a request with more uncached tokens than the chunk (8192) also takes the lines before it, one chunk each, the first
chunk last in that order (SGLang runs one chunked request at a time, first in each batch). Each line gets the parts
(new tokens, prefix) assigned to it, so its attention pairs are exact sums of n*prefix + n^2/2.
"""
import numpy as np

CHUNK = 8192


def assign(d, tol=0.010):
    t0 = d["t0"]
    pre = d["prefill"]
    tl = np.array([x[0] for x in pre])
    lines = [dict(t=x[0], nseq=x[1], new=x[2], cached=x[3], parts=[]) for x in pre]
    lag = []
    unmatched = 0
    for r in d["reqs"]:
        ts, ttft, P, c = t0 + r[0], r[1], r[3], r[5]
        n = P - c
        if n <= 0:
            continue
        tf = ts + ttft
        j = int(np.searchsorted(tl, tf + tol, side="right")) - 1
        if j < 0 or tf - tl[j] > 5.0:
            unmatched += 1
            continue
        lag.append(tf - tl[j])
        m = (n + CHUNK - 1) // CHUNK
        # chunks: first m-1 of CHUNK tokens (prefix c + k*CHUNK), last the remainder
        sizes = [CHUNK] * (m - 1) + [n - CHUNK * (m - 1)]
        for k in range(m):
            jj = j - (m - 1 - k)
            if jj < 0:
                continue
            lines[jj]["parts"].append((sizes[k], c + CHUNK * k))
    for L in lines:
        L["a_new"] = sum(p[0] for p in L["parts"])
        L["a_pairs"] = sum(p[0] * p[1] + 0.5 * p[0] * p[0] for p in L["parts"])
        L["a_nseq"] = len(L["parts"])
    return lines, np.array(lag), unmatched
