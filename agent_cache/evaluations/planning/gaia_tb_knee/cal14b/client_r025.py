"""Deliverable 5, the low end: rate 0.025 (900-3000 s), client decode time a token against the server's B."""
import json

import numpy as np

from common import client_reqs, intervals, load, save_result

D0, D1, D2 = 8.403e-3, -37.35e-6, 43.95e-9
rows = []
for name in ("rate_unified_r025", "rate_sglang_hicache_r025"):
    d = load(name)
    c = client_reqs(d)
    lo, hi = 900, 3000
    m = (c["t_send"] >= lo) & (c["t_send"] < hi) & (c["out"] > 1)
    dec = c["lat"][m] - c["ttft"][m]
    per = 1e3 * dec / (c["out"][m] - 1)
    iv = intervals(d)
    w = (iv["t_lo"] >= lo) & (iv["t_hi"] <= hi) & (iv["B0"] >= 1) & (iv["B1"] >= 1)
    B = iv["tok"][w].sum() / (40 * w.sum())
    K = iv["Kbar"][w].mean()
    step = 1e3 * iv["dt"][w].sum() / (40 * w.sum())
    lanes = d["c_lanes"]
    lm = (lanes[:, 0] >= lo) & (lanes[:, 0] <= hi)
    r = dict(run=name, window=[lo, hi], B_server=B, K=K, live_sessions=float(lanes[lm, 1].mean()),
             X=float(((c["t_send"] >= lo) & (c["t_send"] < hi)).sum() / (hi - lo)),
             client_ms_per_token_mean=float(per.mean()), client_ms_per_token_p50=float(np.median(per)),
             client_ms_per_token_token_weighted=float(1e3 * dec.sum() / (c["out"][m] - 1).sum()),
             server_step_effective_ms=step, T_pure_ms=1e3 * (D0 + D1 * B + D2 * K))
    rows.append(r)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
cur = json.load(open("result.json"))["client_decode_per_token"]
cur["by_window_rate_0.025"] = rows
save_result("client_decode_per_token", cur)
