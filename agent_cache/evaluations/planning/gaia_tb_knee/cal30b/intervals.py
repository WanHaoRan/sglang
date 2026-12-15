"""Build the decode-line intervals of each parsed run (scratch). Imported by the fit scripts.

An interval is the time between two consecutive Decode lines: 40 decode steps plus the prefill batches whose lines
fall in (t_prev, t_cur]. Client-side features: the requests in flight at the server (sent, not finished) and those
decoding (first token received, last not yet), with the KV the decoding ones hold (prompt + tokens made so far),
integrated over the interval.
"""
import json
import os

import numpy as np

P = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/parsed"
TAGS = ["knee_n24", "knee_n32", "knee_n48", "knee_n64", "knee_n96", "knee_n128"] + [
    f"r{r}_{m}" for r in ("025", "050", "075", "100", "125") for m in ("unified", "sglang_hicache")]
EXPERTS, TOPK = 128, 8
GRAPH_BS = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]


def load(tag):
    with open(os.path.join(P, tag + ".json")) as fh:
        return json.load(fh)


def pad_bs(b):
    for g in GRAPH_BS:
        if b <= g:
            return g
    return b


def client_integrals(d, edges):
    """Per interval [edges[i-1], edges[i]): integrals over time of (in flight count, decoding count, decoding KV,
    decoding prompt KV) and the min in-flight count sampled each 5 ms."""
    t0 = d["t0"]
    n = len(edges) - 1
    inflight = np.zeros(n)
    decoding = np.zeros(n)
    dkv = np.zeros(n)
    # sampled min of in-flight: build a fine grid
    lo, hi = edges[0], edges[-1]
    grid = np.arange(lo, hi, 0.005)
    cnt = np.zeros(len(grid), dtype=np.int32)
    cdec = np.zeros(len(grid), dtype=np.int32)
    for r in d["reqs"]:
        ts, ttft, lat, pt, ct = t0 + r[0], r[1], r[2], r[3], r[4]
        a, f, b = ts, ts + ttft, ts + lat
        # in flight [a, b)
        i0 = max(np.searchsorted(edges, a, side="right") - 1, 0)
        i1 = min(np.searchsorted(edges, b, side="right") - 1, n - 1)
        for i in range(i0, i1 + 1):
            x0, x1 = max(a, edges[i]), min(b, edges[i + 1])
            if x1 > x0:
                inflight[i] += x1 - x0
        g0, g1 = np.searchsorted(grid, a), np.searchsorted(grid, b)
        cnt[g0:g1] += 1
        # decoding [f, b): KV = pt + made, made grows 1 -> ct linearly
        if b > f:
            cdec[np.searchsorted(grid, f):np.searchsorted(grid, b)] += 1
        if b > f and ct > 1:
            j0 = max(np.searchsorted(edges, f, side="right") - 1, 0)
            j1 = min(np.searchsorted(edges, b, side="right") - 1, n - 1)
            rate = (ct - 1) / (b - f)
            for i in range(j0, j1 + 1):
                x0, x1 = max(f, edges[i]), min(b, edges[i + 1])
                if x1 > x0:
                    decoding[i] += x1 - x0
                    # integral of pt + 1 + rate*(t - f) over [x0, x1]
                    dkv[i] += (pt + 1) * (x1 - x0) + rate * 0.5 * ((x1 - f) ** 2 - (x0 - f) ** 2)
    mins = np.full(n, 10 ** 6)
    mind = np.full(n, 10 ** 6)
    gi = np.searchsorted(edges, grid, side="right") - 1
    ok = (gi >= 0) & (gi < n)
    np.minimum.at(mins, gi[ok], cnt[ok])
    np.minimum.at(mind, gi[ok], cdec[ok])
    return inflight, decoding, dkv, mins, mind


def build(tag, with_client=True):
    d = load(tag)
    dec = np.array([(x[0], x[1], x[2], x[3], x[5], x[6]) for x in d["decode"]], dtype=float)
    # t, running, token, usage, gen, queue
    pre = d["prefill"]
    pt = np.array([x[0] for x in pre]) if pre else np.zeros(0)
    t = dec[:, 0]
    rows = []
    for i in range(1, len(dec)):
        a, b = t[i - 1], t[i]
        j0, j1 = np.searchsorted(pt, a, side="right"), np.searchsorted(pt, b, side="right")
        ps = pre[j0:j1]
        new = np.array([x[2] for x in ps], dtype=float)
        cached = np.array([x[3] for x in ps], dtype=float)
        nseq = np.array([x[1] for x in ps], dtype=float)
        rows.append(dict(
            i=i, t_prev=a, t=b, dt=b - a, gen=dec[i, 4], tok=dec[i, 4] * (b - a), B_end=dec[i, 1], B_start=dec[i - 1, 1],
            K_end=dec[i, 2], K_start=dec[i - 1, 2], u_end=dec[i, 3], q_end=dec[i, 5], q_start=dec[i - 1, 5],
            n_pre=len(ps), new=new.sum(), nseq=nseq.sum(), cached=cached.sum(),
            # attention pairs inside the new tokens of a batch, if each batch is one request: new*cached + new^2/2
            pairs=float((new * cached).sum() + 0.5 * (new ** 2).sum()),
            newsq=float((new ** 2).sum()), newcached=float((new * cached).sum()),
            pre_q_max=max([x[6] for x in ps], default=0), pre_q_min=min([x[6] for x in ps], default=0),
            pre_list=[(x[1], x[2], x[3]) for x in ps]))
    out = dict(tag=tag, method=d["method"], t0=d["t0"], args=d["args"], rows=rows)
    if with_client:
        edges = np.concatenate([[rows[0]["t_prev"]], [r["t"] for r in rows]])
        inflight, decoding, dkv, mins, mind = client_integrals(d, edges)
        for r, a1, a2, a3, m, md in zip(rows, inflight, decoding, dkv, mins, mind):
            r["c_min_decoding"] = int(md)
            r["c_inflight"] = a1 / r["dt"]
            r["c_decoding"] = a2 / r["dt"]
            r["c_kv"] = a3 / r["dt"]
            r["c_min_inflight"] = int(m)
    return out
