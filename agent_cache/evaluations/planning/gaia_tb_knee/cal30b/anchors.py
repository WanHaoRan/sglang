"""Deliverable 3's anchors (CPU only, read-only on the logs). Writes anchors.json.

1. The engine's own online prefill fit in every unified 30B run: HICACHE_EVT prices lines carry rec_a_us and
   rec_b_ns of PrefillCostModel (seconds = a new + b (total^2 - cached^2), fitted on turns admitted at an empty queue,
   frozen/engine_main1f68_20261201/.../mem_cache/next_turn_prices.py:266). b per (total^2 - cached^2) is half our p2 per
   attention pair (n prefix + n^2/2).
2. The isolated cold prefills of the FA3 tier check (results/20261122_012501_three_tier_wc_custom_L1100000_H30, engine
   engine_ec_20261111d, pool 99,968 tokens): the 20,000-token request (client TTFT 0.637 s, check_tiers_fa3.json) and
   the 16,384-token cold fillers (two 8,192 chunks, prefix 0 then 8,192): their ReqTimeStats forward_duration and the
   spacing of their Prefill lines, against the model.
"""
import json
import re
import statistics as st

import numpy as np

import fit_final as ff  # noqa: F401  (loads the joint table; cheap)
import intervals as iv

C = json.load(open("/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/fit_final.json"))["fits"]["high"]["coef"]
AC = "/home/wanhr/sglang/agent_cache"
CHECK = f"{AC}/results/20261122_012501_three_tier_wc_custom_L1100000_H30/server.log"
TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\] ")
PRICES = re.compile(r"HICACHE_EVT prices .*rec_a_us=([\d.]+) rec_b_ns=([\d.]+) rec_n=(\d+)")


def model_prefill(n, prefix=0, chunk=8192):
    t, done, parts = 0.0, 0, []
    while done < n:
        k = min(chunk, n - done)
        x = C["p0"] + C["p1"] * k + C["p2"] * (k * (prefix + done) + 0.5 * k * k)
        parts.append(x)
        t += x
        done += k
    return t, parts


def epoch(s):
    import datetime as dt
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()


if __name__ == "__main__":
    out = {"model_coef": {k: C[k] for k in ("p0", "p1", "p2")}}
    # 1. online fit per unified run, over its window and over the whole run
    online = {}
    for tag in iv.TAGS:
        if "hicache" in tag:
            continue
        d = iv.load(tag)
        t0 = d["t0"]
        dur = d["args"]["duration"]
        lo, hi = (900, 3000) if tag.startswith("r") else (300, dur - 600)
        vals = []
        for line in open(d["folder"] + "/server.log", errors="replace"):
            if "HICACHE_EVT prices" not in line:
                continue
            m, p = TS.match(line), PRICES.search(line)
            if m and p and int(p.group(3)) >= 20:
                vals.append((epoch(m.group(1)) - t0, float(p.group(1)), float(p.group(2)), int(p.group(3))))
        w = [v for v in vals if lo <= v[0] < hi]
        if not w:
            continue
        a = st.median(v[1] for v in w)
        b = st.median(v[2] for v in w)
        online[tag] = dict(window=(lo, hi), lines=len(w), a_us_p50=a, b_ns_p50=b, b_per_pair_ns=2 * b,
                           a_us_range=(min(v[1] for v in w), max(v[1] for v in w)),
                           b_ns_range=(min(v[2] for v in w), max(v[2] for v in w)))
        # the online model's and our model's seconds for a typical SWE-bench later turn (n 600 on prefix 24,000)
        n, c = 600, 24000
        online[tag]["online_s_n600_c24k"] = a * 1e-6 * n + b * 1e-9 * ((c + n) ** 2 - c * c)
        print(f"{tag:14s} window {lo}-{hi}: {len(w)} lines, a p50 {a:6.2f} us (range {online[tag]['a_us_range'][0]:.2f}-"
              f"{online[tag]['a_us_range'][1]:.2f}), b p50 {b:.3f} ns = {2*b:.3f} ns a pair "
              f"(range {online[tag]['b_ns_range'][0]:.3f}-{online[tag]['b_ns_range'][1]:.3f})")
    out["online_fit"] = online
    mod600 = model_prefill(600, 24000)[0]
    print(f"a 600-token turn on a 24,000 prefix: our model {mod600*1e3:.1f} ms (incl. one p0), "
          f"{(mod600 - C['p0'])*1e3:.1f} ms without the batch cost; online (cap 64) "
          f"{online['knee_n64']['online_s_n600_c24k']*1e3:.1f} ms")
    # 2. the isolated cold prefills of the check run
    rts = []
    pre = []
    for line in open(CHECK, errors="replace"):
        m = TS.match(line)
        if not m:
            continue
        if "ReqTimeStats(rid=chk-" in line:
            r = re.search(r"input_len=(\d+), cached_input_len=(\d+), output_len=(\d+).*queue_duration=([\d.]+)ms, "
                          r"forward_duration=([\d.]+)ms", line)
            rts.append((epoch(m.group(1)), int(r.group(1)), int(r.group(2)), int(r.group(3)), float(r.group(4)),
                        float(r.group(5))))
        elif "Prefill batch" in line:
            r = re.search(r"#new-token: (\d+), #cached-token: (\d+).*#pending-token: (\d+)", line)
            pre.append((epoch(m.group(1)), int(r.group(1)), int(r.group(2)), int(r.group(3))))
    cold16 = [r for r in rts if r[1] == 16384 and r[2] == 0 and r[3] == 1]
    fd = [r[5] / 1e3 for r in cold16]
    m16, parts16 = model_prefill(16384)
    # chunk spacing: a first chunk (pending 8192) follows the previous request's last line; the second follows it
    first, second = [], []
    for i in range(1, len(pre)):
        dt_ = pre[i][0] - pre[i - 1][0]
        if pre[i][1] == 8192 and pre[i][3] == 8192 and pre[i - 1][1] == 8192 and pre[i - 1][3] == 0:
            first.append(dt_)
        if pre[i][1] == 8192 and pre[i][3] == 0 and pre[i - 1][1] == 8192 and pre[i - 1][3] == 8192:
            second.append(dt_)
    cold20 = [r for r in rts if r[1] == 20000 and r[2] == 0]
    m20, parts20 = model_prefill(20000)
    out["check_run"] = dict(
        log=CHECK, engine="engine_ec_20261111d", note="isolated requests, empty server, FA3, pool 99,968 tokens",
        cold20000=dict(client_ttft_s=0.6367968, server_forward_s=cold20[0][5] / 1e3 if cold20 else None,
                       output_len=cold20[0][3] if cold20 else None, model_s=m20, model_chunks_s=parts20),
        cold16384=dict(requests=len(cold16), forward_s_p50=st.median(fd) if fd else None,
                       forward_s_range=(min(fd), max(fd)) if fd else None, model_s=m16, model_chunks_s=parts16,
                       chunk1_spacing_s_p50=st.median(first) if first else None, n_chunk1=len(first),
                       chunk2_spacing_s_p50=st.median(second) if second else None, n_chunk2=len(second)))
    print(f"check run: 20,000-token cold: client TTFT 0.637 s, server forward {out['check_run']['cold20000']['server_forward_s']}"
          f" s (output {out['check_run']['cold20000']['output_len']} tokens); model {m20:.3f} s = chunks "
          + " + ".join(f"{p:.3f}" for p in parts20))
    print(f"check run: {len(cold16)} cold 16,384-token prefills (1 output token): forward p50 {st.median(fd):.3f} s "
          f"(range {min(fd):.3f}-{max(fd):.3f}); model {m16:.3f} s = {parts16[0]:.3f} + {parts16[1]:.3f}; "
          f"line spacing chunk 1 p50 {st.median(first):.3f} s (n {len(first)}), chunk 2 p50 {st.median(second):.3f} s "
          f"(n {len(second)})")
    json.dump(out, open("/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/anchors.json", "w"), indent=1)
