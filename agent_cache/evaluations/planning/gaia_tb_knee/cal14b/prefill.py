"""Deliverable 3: prefill time of a batch, t = p0 + p1*n + p2*pairs, pairs = sum over its requests of n_i*(c_i + n_i/2)
(c_i the cached prefix the request's new tokens attend to; a chunked continuation's prefix is rebuilt from the chain,
since its Prefill line logs #cached-token 0). Two independent measurements:
 A. direct: a chunk that continues the previous single-request chunk, with no Decode line between, runs right after
    it (prefill first, overlap scheduler), so the gap between the two Prefill lines is its GPU time (rewrite of the
    lost chunks2.py; writes cont_pairs.npy: dt, new, prefix, pairs, unified, run index);
 B. interval excess: in each 40-step Decode interval, dt minus the decode model, regressed on the prefill batches
    inside (fit3.py part 2, decode pinned to the pooled Huber fit).
Then the anchors: a cold 20,000-token prefill, and the cost a prefilled token at cap 128 against the engine's online
95.8 us."""
import numpy as np

from common import RUNS, add_events, chain_features, intervals, load, save_result
from fit1 import huber, ols

D0, D1, D2 = 8.403e-3, -37.35e-6, 43.95e-9      # decode.py, pooled Huber
res = {"definition": "prefill batch seconds = p0 + p1*n + p2*pairs; n = uncached (new) tokens; pairs = n*(c + n/2), "
                     "c = cached prefix (attention work, causal); summed over a batch's requests"}

# ---------- A. direct chunk continuations
rows = []
for ri, name in enumerate(RUNS):
    d = load(name)
    pre, dec = d["pre"], d["dec"]
    pairs, amb, cont, ctx = chain_features(pre)
    td = dec[:, 0]
    for i in range(1, len(pre)):
        if not (cont[i] == 1 and amb[i] == 0 and pre[i, 1] == 1):
            continue
        j = np.searchsorted(td, pre[i - 1, 0], side="right")
        if j < len(td) and td[j] < pre[i, 0]:
            continue   # a Decode line between: not back to back
        rows.append((pre[i, 0] - pre[i - 1, 0], pre[i, 2], ctx[i], pairs[i], 1.0 if "unified" in name else 0.0, ri))
R = np.array(rows)
np.save("cont_pairs.npy", R)
dt, new, ctxp, pr = R[:, 0], R[:, 1], R[:, 2], R[:, 3]
print(f"A. continuation chunks: {len(R)} (unified {int(R[:, 4].sum())})")
X = np.column_stack([np.ones(len(dt)), new, pr])
A = {}
for lab, m in (("all", np.ones(len(dt), bool)), ("unified", R[:, 4] == 1), ("sglang_hicache", R[:, 4] == 0),
               ("partial (new < 8192)", new < 8192), ("full 8192 (no intercept)", new == 8192)):
    for fl, fn in (("Huber", huber), ("OLS", ols)):
        if "full" in lab:
            Xm = X[m][:, 1:]
            b = np.concatenate([[0.0], fn(Xm, dt[m])])
        else:
            b = fn(X[m], dt[m])
        r = dt[m] - X[m] @ b
        A[f"{lab} {fl}"] = dict(p0_ms=1e3 * b[0], p1_us=1e6 * b[1], p2_ns=1e9 * b[2], n=int(m.sum()),
                                rmse_ms=1e3 * np.sqrt(np.mean(r ** 2)), resid_p50_ms=1e3 * np.median(r))
        print(f"  {lab:26s} {fl:5s} n {m.sum():5d} p0 {1e3*b[0]:6.2f} ms p1 {1e6*b[1]:6.2f} us p2 {1e9*b[2]:.4f} ns "
              f"rmse {1e3*np.sqrt(np.mean(r**2)):5.1f} ms resid p50 {1e3*np.median(r):5.1f}")
res["A_direct_continuation_chunks"] = A
# the shape at small n: time minus the attention term, by new-token bin
print("  time - p2*pairs by new-token bin (p2 = 1.42 ns): median ms, us a token")
shape = []
for lo, hi in ((1, 64), (64, 128), (128, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 6144),
               (6144, 8192), (8192, 8193)):
    m = (new >= lo) & (new < hi)
    if m.sum() >= 5:
        rest = dt[m] - 1.42e-9 * pr[m]
        shape.append(dict(new_lo=lo, new_hi=hi, n=int(m.sum()), new_p50=float(np.median(new[m])),
                          rest_ms_p50=1e3 * np.median(rest), us_per_token=1e6 * np.median(rest) / np.median(new[m])))
        print(f"    [{lo:5d},{hi:5d}) n {m.sum():5d} new {np.median(new[m]):6.0f} rest {1e3*np.median(rest):6.1f} ms "
              f"({1e6*np.median(rest)/np.median(new[m]):6.1f} us/tok)")
res["A_shape_small_n"] = shape
full = new == 8192
fb = []
for lo, hi in ((8192, 8193), (16384, 16385), (24576, 24577), (32768, 32769), (40960, 49153), (49153, 65537), (65537, 2e5)):
    m = full & (ctxp >= lo) & (ctxp < hi)
    if m.sum() >= 3:
        fb.append(dict(prefix_lo=lo, prefix_hi=hi, n=int(m.sum()), prefix_mean=float(ctxp[m].mean()),
                       ms_p50=1e3 * np.median(dt[m]), us_per_token=1e6 * np.median(dt[m]) / 8192))
res["A_full_chunks_by_prefix"] = fb
print("  full 8192 chunks by prefix:", [(int(x["prefix_mean"]), round(x["ms_p50"], 1)) for x in fb])

# ---------- B. interval excess (fit3 part 2), plus per-run for unified
out = []
for name in RUNS:
    d = load(name)
    iv = intervals(d)
    pairs, amb, cont, ctx = chain_features(d["pre"])
    tp = d["pre"][:, 0] - d["t0"]
    td = d["dec"][:, 0] - d["t0"]
    idx = np.searchsorted(tp, td, side="right")
    n = len(iv["dt"])
    iv["pairs2"], iv["amb"] = np.zeros(n), np.zeros(n)
    for j in range(n):
        a, b = idx[j], idx[j + 1]
        if b > a:
            iv["pairs2"][j] = pairs[a:b].sum()
            iv["amb"][j] = amb[a:b].max()
    m = (iv["B0"] >= 1) & (iv["B1"] >= 1) & (iv["Bbar"] >= 1) & (iv["prun0"] == 0) & (iv["np_"] > 0)
    sub = {k: v[m] for k, v in iv.items()}
    sub["run"] = np.array([name] * m.sum())
    out.append(sub)
Dv = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
y = Dv["dt"] - 40 * (D0 + D1 * Dv["Bbar"] + D2 * Dv["Kbar"])
is_u = np.array(["unified" in x for x in Dv["run"]])
unamb = Dv["amb"] < 1
Bres = {}
for lab, m in (("unified unambiguous", is_u & unamb), ("sglang_hicache unambiguous", ~is_u & unamb),
               ("pooled unambiguous", unamb), ("unified all", is_u)):
    Xb = np.column_stack([Dv["np_"][m], Dv["pnew"][m], Dv["pairs2"][m]])
    for fl, fn in (("Huber", huber), ("OLS", ols)):
        b = fn(Xb, y[m])
        r = y[m] - Xb @ b
        Bres[f"{lab} {fl}"] = dict(p0_ms=1e3 * b[0], p1_us=1e6 * b[1], p2_ns=1e9 * b[2], n=int(m.sum()),
                                   rmse_ms=1e3 * np.sqrt(np.mean(r ** 2)), sum_resid_over_sum_y=r.sum() / y[m].sum())
    print(f"B. {lab:28s} Huber p0 {Bres[lab+' Huber']['p0_ms']:6.2f} ms p1 {Bres[lab+' Huber']['p1_us']:6.2f} us "
          f"p2 {Bres[lab+' Huber']['p2_ns']:.4f} ns n {m.sum()}")
print("B. per unified run (unambiguous, Huber):")
per = {}
for name in RUNS:
    m = (Dv["run"] == name) & unamb
    if m.sum() < 100:
        continue
    Xb = np.column_stack([Dv["np_"][m], Dv["pnew"][m], Dv["pairs2"][m]])
    b = huber(Xb, y[m])
    per[name] = dict(p0_ms=1e3 * b[0], p1_us=1e6 * b[1], p2_ns=1e9 * b[2], n=int(m.sum()))
    print(f"   {name:26s} n {m.sum():5d} p0 {1e3*b[0]:6.2f} ms p1 {1e6*b[1]:6.2f} us p2 {1e9*b[2]:.4f} ns")
Bres["per_run_huber"] = per
res["B_interval_excess"] = Bres

# ---------- anchors
pB = Bres["unified unambiguous Huber"]
pA = A["partial (new < 8192) Huber"]


def cold(n_tok, p0, p1, p2, chunk=8192):
    t, c = 0.0, 0
    while c < n_tok:
        k = min(chunk, n_tok - c)
        t += p0 + p1 * k + p2 * k * (c + k / 2)
        c += k
    return t


anc = {}
for lab, p in (("interval-excess coefficients (unified, B)", pB), ("direct-chunk coefficients (partial chunks, A)", pA)):
    t = cold(20000, p["p0_ms"] * 1e-3, p["p1_us"] * 1e-6, p["p2_ns"] * 1e-9)
    anc[lab] = dict(cold_20000_s=t, us_per_token=1e6 * t / 20000)
    print(f"14B cold 20,000-token prefill, {lab}: {t:.3f} s ({1e6*t/20000:.1f} us a token); 30B anchor 0.637 s "
          f"(31.9 us a token) -> 14B/30B {t/0.637:.2f}")
res["anchor_cold_20000"] = dict(model=anc, anchor_30B_s=0.637,
                                anchor_source="baselines/sglang_hicache/README.md:30 (run results/20261122_012501_three_tier_wc_custom_L1100000_H30): client TTFT of a cold 20,000-token prompt on an idle server, Qwen3-30B-A3B, FA3",
                                plan_estimate_14B_us_per_token="about 70 (EVAL_PLAN.md 3.3 table: FLOPs at about 600 TFLOPS)")
# FLOP view of p1, p2 (derived)
flop_tok = 2 * 40 * (5120 * (5120 + 1024 + 1024 + 5120) + 3 * 5120 * 17408)
flop_pair = 4 * 40 * 40 * 128
res["anchor_flops"] = dict(linear_GFLOP_per_token=flop_tok / 1e9, attention_FLOP_per_pair=flop_pair,
                           p1_TFLOPS=flop_tok / (pB["p1_us"] * 1e-6) / 1e12, p2_TFLOPS=flop_pair / (pB["p2_ns"] * 1e-9) / 1e12)
print(f"FLOPs: {flop_tok/1e9:.2f} GFLOP a token (non-embedding linear layers) -> p1 = {flop_tok/(pB['p1_us']*1e-6)/1e12:.0f} TFLOPS; "
      f"{flop_pair} FLOP a pair -> p2 = {flop_pair/(pB['p2_ns']*1e-9)/1e12:.0f} TFLOPS")
# the cost a prefilled token at cap 128 (whole run, and minutes 30-180) from the model, and the GPU time outside decode
for name in ("cap_unified_n128", "cap_unified_n96"):
    d = load(name)
    pre = d["pre"]
    pairs, amb, cont, ctx = chain_features(pre)
    tp = pre[:, 0] - d["t0"]
    iv = intervals(d)
    for lo, hi in ((0, 1e9), (1800, 10800)):
        m = (tp >= lo) & (tp < hi)
        nn = pre[m, 2]
        tmod = pB["p0_ms"] * 1e-3 * m.sum() + pB["p1_us"] * 1e-6 * nn.sum() + pB["p2_ns"] * 1e-9 * pairs[m].sum()
        mi = (iv["t_lo"] >= lo) & (iv["t_hi"] <= hi)
        dec_t = 40 * (D0 + D1 * iv["Bbar"][mi] + D2 * iv["Kbar"][mi])
        outside = iv["dt"][mi].sum() - dec_t.sum()
        newin = iv["pnew"][mi].sum()
        key = f"{name} t {lo:.0f}-{min(hi, 10800):.0f} s"
        anc[key] = dict(batches=int(m.sum()), new_tokens=float(nn.sum()), model_us_per_token=1e6 * tmod / nn.sum(),
                        mean_context_attended=float(pairs[m].sum() / nn.sum()),
                        gpu_time_outside_decode_us_per_token=1e6 * outside / max(newin, 1))
        print(f"{key}: model {1e6*tmod/nn.sum():.1f} us a prefilled token (mean attended context "
              f"{pairs[m].sum()/nn.sum():.0f}); wall time outside the decode model over tokens prefilled "
              f"{1e6*outside/max(newin,1):.1f} us; engine's online model 95.8 us (median, cap 128)")
res["anchor_cap128"] = anc
save_result("prefill_model", res)
