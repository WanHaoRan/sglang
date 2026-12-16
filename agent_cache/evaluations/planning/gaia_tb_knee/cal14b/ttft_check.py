"""Client-side check of the prefill model: at rate 0.025 (no host loads, small batches), TTFT of each request
against the model's prefill time for its uncached part n = prompt - cached, attending to the cached prefix c,
chunked at 8,192 tokens: sum over chunks of p0 + p1*k + p2*k*(c_j + k/2). The rest (TTFT - model) is the wait for
the batch in flight, queueing behind other prefills, and the HTTP/tokenizer path."""
import json

import numpy as np

from common import client_reqs, load, save_result

R = json.load(open("result.json"))
sets = {"interval excess (unified)": R["prefill_model"]["B_interval_excess"]["unified unambiguous Huber"],
        "direct chunks (partial)": R["prefill_model"]["A_direct_continuation_chunks"]["partial (new < 8192) Huber"]}


def model(n, c, p0, p1, p2, chunk=8192):
    t = np.zeros(len(n))
    done = np.zeros(len(n))
    while True:
        k = np.minimum(chunk, n - done)
        live = k > 0
        if not live.any():
            break
        t[live] += p0 + p1 * k[live] + p2 * k[live] * (c[live] + done[live] + k[live] / 2)
        done[live] += k[live]
    return t


out = {}
for name in ("rate_unified_r025", "rate_sglang_hicache_r025"):
    c = client_reqs(load(name))
    n = c["prompt"] - c["cached"]
    cc = c["cached"]
    for lab, p in sets.items():
        m_ = model(n, cc, p["p0_ms"] * 1e-3, p["p1_us"] * 1e-6, p["p2_ns"] * 1e-9)
        rest = c["ttft"] - m_
        rows = []
        for lo, hi in ((1, 256), (256, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768), (32768, 140000)):
            mm = (n >= lo) & (n < hi)
            if mm.sum() < 10:
                continue
            rows.append(dict(n_lo=lo, n_hi=hi, requests=int(mm.sum()), n_mean=float(n[mm].mean()),
                             cached_mean=float(cc[mm].mean()), ttft_p50_s=float(np.median(c["ttft"][mm])),
                             model_p50_s=float(np.median(m_[mm])), rest_p50_ms=1e3 * float(np.median(rest[mm])),
                             ratio_p50=float(np.median(c["ttft"][mm] / m_[mm]))))
        out[f"{name} | {lab}"] = rows
        print(f"{name} | {lab}")
        for r in rows:
            print(f"   n [{r['n_lo']:6d},{r['n_hi']:6d}) req {r['requests']:5d} n {r['n_mean']:7.0f} cached {r['cached_mean']:7.0f} "
                  f"TTFT p50 {r['ttft_p50_s']:.3f} s model {r['model_p50_s']:.3f} s rest p50 {r['rest_p50_ms']:6.1f} ms "
                  f"ratio p50 {r['ratio_p50']:.2f}")
save_result("ttft_check_r025", {"source": "client.jsonl of rate_unified_r025 and rate_sglang_hicache_r025 (all "
                                          "requests); measured TTFT vs derived model", "bins": out})
