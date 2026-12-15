"""Shared helpers: load a parsed run, build decode intervals with the prefill batches inside them."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "npz")
STEPS = 40  # decode_log_interval

RUNS = [
    "cap_unified_n24", "cap_unified_n48", "cap_unified_n96", "cap_unified_n128",
    "cap_sglang_hicache_n24", "cap_sglang_hicache_n48", "cap_sglang_hicache_n96", "cap_sglang_hicache_n128",
    "rate_unified_r025", "rate_unified_r050", "rate_unified_r075", "rate_unified_r100", "rate_unified_r125",
    "rate_sglang_hicache_r025", "rate_sglang_hicache_r050", "rate_sglang_hicache_r075", "rate_sglang_hicache_r100",
    "rate_sglang_hicache_r125",
]

# closed_loop.py's full-slot windows (KNEE.md section 2) for the cap sweep; 900-3000 s for the rate sweep
WINDOWS = {
    "cap_unified_n24": (300, 1080), "cap_unified_n48": (360, 1860), "cap_unified_n96": (420, 6360),
    "cap_unified_n128": (480, 10200),
    "cap_sglang_hicache_n24": (300, 1080), "cap_sglang_hicache_n48": (360, 5160),
    "cap_sglang_hicache_n96": (420, 10200), "cap_sglang_hicache_n128": (480, 10200),
}
for _m in ("unified", "sglang_hicache"):
    for _r in ("r025", "r050", "r075", "r100", "r125"):
        WINDOWS[f"rate_{_m}_{_r}"] = (900, 3000)


def load(name):
    z = np.load(os.path.join(NPZ, name + ".npz"))
    d = {k: z[k] for k in z.files}
    d["t0"] = float(d["c_t_start"][0])
    return d


def intervals(d):
    """One row per pair of consecutive Decode lines (i-1, i): a dict of arrays.
    t_lo, t_hi (s from client start), dt, tok (generated tokens = gen_thr_i * dt), Bbar = tok/40, B0, B1, K0, K1,
    Kbar = (K0+K1)/2, u1 (usage at end), q0, q1 (#queue-req at both ends), np_ (prefill batches inside), pnew, pcached,
    ppairs (sum new*(cached+new/2) per batch), pseq (seqs), prun0 (any prefill line with #running-req 0),
    pq_min (min #queue-req of prefill lines inside, -1 if none)."""
    dec, pre = d["dec"], d["pre"]
    t0 = d["t0"]
    td = dec[:, 0] - t0
    tp = pre[:, 0] - t0 if len(pre) else np.zeros(0)
    n = len(dec) - 1
    out = {k: np.zeros(n) for k in ("t_lo", "t_hi", "dt", "tok", "Bbar", "B0", "B1", "K0", "K1", "Kbar", "u1", "q0",
                                    "q1", "np_", "pnew", "pcached", "ppairs", "pseq", "prun0", "pq_min", "pmaxnew",
                                    "pnew_cold", "ppairs_x")}
    idx = np.searchsorted(tp, td, side="right")  # prefill lines with tp <= td[i]
    for i in range(1, len(dec)):
        j = i - 1
        lo, hi = td[i - 1], td[i]
        dt = hi - lo
        out["t_lo"][j], out["t_hi"][j], out["dt"][j] = lo, hi, dt
        tok = dec[i, 4] * dt
        out["tok"][j] = tok
        out["Bbar"][j] = tok / STEPS
        out["B0"][j], out["B1"][j] = dec[i - 1, 1], dec[i, 1]
        out["K0"][j], out["K1"][j] = dec[i - 1, 2], dec[i, 2]
        out["Kbar"][j] = 0.5 * (dec[i - 1, 2] + dec[i, 2])
        out["u1"][j] = dec[i, 3]
        out["q0"][j], out["q1"][j] = dec[i - 1, 5], dec[i, 5]
        a, b = idx[i - 1], idx[i]
        if b > a:
            p = pre[a:b]
            new, cached, seqs = p[:, 2], p[:, 3], p[:, 1]
            out["np_"][j] = b - a
            out["pnew"][j] = new.sum()
            out["pcached"][j] = cached.sum()
            # per batch: split new and cached evenly over its seqs (exact for one seq)
            out["ppairs"][j] = np.sum(new * (cached / seqs + new / seqs / 2.0))
            out["pseq"][j] = seqs.sum()
            out["prun0"][j] = 1.0 if np.any(p[:, 5] == 0) else 0.0
            out["pq_min"][j] = p[:, 6].min()
            out["pmaxnew"][j] = new.max()
            out["pnew_cold"][j] = new[cached == 0].sum()
        else:
            out["pq_min"][j] = -1
    return out


def client_reqs(d):
    """Client requests as a dict of arrays (t_send rel s, ttft, latency, prompt, out, cached, k, wait, first, play)."""
    r = d["c_req"]
    keys = ("t_send", "ttft", "lat", "prompt", "out", "cached", "k", "wait", "first", "play")
    return {k: r[:, i] for i, k in enumerate(keys)}


def add_events(d, iv):
    """Per interval: h2d tokens (host->GPU loads done), d2h tokens (GPU->host backups done), evict_device ms."""
    t0 = d["t0"]
    for key, col in (("h2d", "h2d_tok"), ("d2h", "d2h_tok"), ("evd", "evd_ms")):
        ev = d[key]
        out = np.zeros(len(iv["dt"]))
        if len(ev):
            te = ev[:, 0] - t0
            val = ev[:, 1] if key != "evd" else ev[:, 2]
            cs = np.concatenate([[0.0], np.cumsum(val)])
            a = np.searchsorted(te, iv["t_lo"], side="right")
            b = np.searchsorted(te, iv["t_hi"], side="right")
            out = cs[b] - cs[a]
        iv[col] = out
    return iv


CHUNK = 8192
PAGE = 64


def chain_features(pre):
    """Walk the Prefill lines in order and rebuild each batch's attention work, since a chunked continuation logs
    #cached-token 0 (schedule_policy.add_chunked_req passes prefix_len 0 to _update_prefill_budget).
    Returns arrays: pairs (sum over seqs of new*(prefix+new/2), best estimate), amb (1 if the split over seqs or a
    continuation's prefix is unknown), cont (1 if the batch starts with a continuation), ctx (prefix of the
    continuation or the logged cached for single-seq batches)."""
    n = len(pre)
    pairs, amb, cont, ctx = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    chunk_prefix = None   # prefix of the chunked request continuing in the next batch; -1 = unknown
    for i in range(n):
        seqs, new, cached = pre[i, 1], pre[i, 2], pre[i, 3]
        truncated = (new >= CHUNK) if seqs == 1 else (new > CHUNK - PAGE * seqs)
        if chunk_prefix is not None:
            cont[i] = 1
            if seqs == 1 and chunk_prefix >= 0:
                pairs[i] = new * (chunk_prefix + new / 2)
                ctx[i] = chunk_prefix
                chunk_prefix = chunk_prefix + new if truncated else None
            else:
                # continuation plus new requests (or unknown prefix): approximate
                amb[i] = 1
                P = chunk_prefix if chunk_prefix >= 0 else 16384.0
                others = seqs - 1
                avg_c = cached / others if others > 0 else 0.0
                # assume new tokens split evenly over the seqs
                nn = new / seqs
                pairs[i] = nn * (P + nn / 2) + others * nn * (avg_c + nn / 2)
                ctx[i] = P
                chunk_prefix = -1 if truncated else None
        else:
            if seqs == 1:
                pairs[i] = new * (cached + new / 2)
                ctx[i] = cached
                chunk_prefix = cached + new if truncated else None
            else:
                nn = new / seqs
                pairs[i] = seqs * nn * (cached / seqs + nn / 2)
                ctx[i] = cached / seqs
                amb[i] = 0.5   # multi-seq, no continuation: split unknown but prefix sum known
                chunk_prefix = -1 if truncated else None
    return pairs, amb, cont, ctx


RESULT = os.path.join(HERE, "result.json")


def save_result(section, obj):
    """Merge one section into result.json (atomic replace), so a reboot loses nothing already computed."""
    import json
    cur = {}
    if os.path.exists(RESULT):
        with open(RESULT) as fh:
            cur = json.load(fh)
    cur[section] = obj
    tmp = RESULT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(cur, fh, indent=1, sort_keys=False, default=float)
    os.replace(tmp, RESULT)
