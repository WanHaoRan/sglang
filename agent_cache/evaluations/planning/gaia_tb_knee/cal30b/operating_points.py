"""Deliverables 4 and 5: each run's operating point over its window, the 1/X identity, and the client-side decode time
a token against the live batch. Writes operating_points.json. Extends the restored saturation.py (kept as it was).

Windows: the knee pilot's closed_loop.py windows (results/eval_qwen3_30b_knee/30B_FreeInference/closed_loop_s0.csv,
README section 3); the rate sweep's 900-3000 s (evaluations/rate/README.md).
Server side (decode-line intervals inside the window): B = decode tokens / decode steps (step-weighted running batch),
K = #token step-weighted, effective step = wall time / decode steps, the model's split of that time.
Client side (closed_loop.py's accounting, requests by send time): X, TTFT, decode, think; t_tok = (latency - TTFT) /
(completion tokens - 1) per request with at least 2 tokens (mean, p50, and sum over sum).
The identity, per busy second: 1/X = prefill a request + o' T(B, K) / B + h2d a request, o' the decode tokens a request
(server count, which includes the overlap scheduler's extra step), each term from the fitted model and the logged
counts; measured 1/X = busy seconds / requests whose first token fell in them.
"""
import csv
import json
import pickle
import sys

import numpy as np

import fit_joint as fj
import intervals as iv

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/evaluations/scripts")
import closed_loop as cl  # noqa: E402

CAL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b"
C = json.load(open(f"{CAL}/fit_final.json"))["fits"]["high"]["coef"]
T = pickle.load(open(fj.T_PKL, "rb"))
A = pickle.load(open(fj.A_PKL, "rb"))
POOL = 668096
KNEE_CSV = "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/closed_loop_s0.csv"
KNEE_WIN = {f"knee_n{r['cap']}": (float(r["window_from_s"]), float(r["window_to_s"])) for r in csv.DictReader(open(KNEE_CSV))}


def step(B, K):
    return C["d0"] + C["d1"] * B + C["d2"] * K + C["de"] * fj.E(B)


def window_of(tag):
    if tag in KNEE_WIN:
        return KNEE_WIN[tag], "closed_loop.py window (README section 3)"
    return (900.0, 3000.0), "900-3000 s (rate sweep window)"


def analyse(tag, win=None):
    d = iv.load(tag)
    t0 = d["t0"]
    (a, b), wname = (win, "given") if win else window_of(tag)
    hk = "h_hicache" if "hicache" in tag else "h_unified"
    rows = [x for x in T if x["tag"] == tag and a <= x["t"] - x["dt"] and x["t"] <= b]          # busy intervals
    allrows = [r for r in A[tag]["rows"] if a <= r["t_prev"] - t0 and r["t"] - t0 <= b]          # all intervals
    Tw = sum(r["dt"] for r in allrows)
    Tb = sum(x["dt"] for x in rows)
    steps = 40 * len(rows)
    toks = sum(40 * x["B"] for x in rows)
    Bm = toks / steps
    Km = sum(40 * x["K"] for x in rows) / steps
    B_time = sum(x["B"] * x["dt"] for x in rows) / Tb                  # time-weighted running batch
    cdec = sum(x["cdec"] * x["dt"] for x in rows) / Tb                 # client: requests decoding (time mean)
    cinf = sum(x["cinf"] * x["dt"] for x in rows) / Tb                 # client: requests in flight (time mean)
    ckv = sum(x["ckv"] * x["dt"] for x in rows) / Tb                   # client: KV of decoding requests (time mean)
    dec = sum(40 * step(x["B"], x["K"]) for x in rows)
    pre_fixed = sum(C["p0"] * x["npre"] for x in rows)
    pre_lin = sum(C["p1"] * x["a_new"] for x in rows)
    pre_att = sum(C["p2"] * x["pairs"] for x in rows)
    h2d = sum(C[hk] * x["h2d"] for x in rows)
    pred = dec + pre_fixed + pre_lin + pre_att + h2d
    npre = sum(x["npre"] for x in rows)
    new = sum(x["a_new"] for x in rows)
    pairs = sum(x["pairs"] for x in rows)
    h2dt = sum(x["h2d"] for x in rows)
    q_sat = sum(x["dt"] for x in rows if x["q0"] > 0 and x["q1"] > 0) / Tb   # share of busy time with a server queue
    # requests whose first token fell inside the busy intervals (server-side count)
    reqs = d["reqs"]
    tf = np.array([t0 + r[0] + r[1] for r in reqs])
    spans = np.array([(x["t"] - x["dt"] + t0, x["t"] + t0) for x in rows])
    k = np.searchsorted(spans[:, 0], tf, side="right") - 1
    ok = k >= 0
    inb = np.zeros(len(reqs), bool)
    inb[ok] = tf[ok] <= spans[k[ok], 1]
    Rb = [r for r, m in zip(reqs, inb) if m]
    n_req = len(Rb)
    # client accounting by send time (closed_loop.py)
    creqs, lanes = cl.read_client(d["client"])
    acc = cl.accounting(creqs, lanes, a, b, n_slots=None)
    W = [r for r in reqs if a <= r[0] < b]
    o_c = float(np.mean([r[4] for r in W]))
    P_c = float(np.mean([r[3] for r in W]))
    n_c = float(np.mean([r[3] - r[5] for r in W]))
    kappa_c = float(sum(r[4] * (r[3] + r[4] / 2) for r in W) / sum(r[4] for r in W))   # output-weighted P + o/2
    tt = np.array([(r[2] - r[1]) / (r[4] - 1) for r in W if r[4] > 1])
    t_sum = sum(r[2] - r[1] for r in W if r[4] > 1) / sum(r[4] - 1 for r in W if r[4] > 1)
    X_srv = n_req / Tb
    o_dec = toks / n_req
    t_step = dec / steps
    per_req = dict(decode=o_dec * t_step / Bm, prefill_batch=pre_fixed / n_req, prefill_tokens=pre_lin / n_req,
                   prefill_attention=pre_att / n_req, h2d=h2d / n_req)
    inv_pred = sum(per_req.values())
    return dict(
        tag=tag, method=d["method"], window=[a, b], window_rule=wname, busy_share=Tb / Tw, server_queue_share=q_sat,
        T_busy_s=Tb, steps=steps, B=Bm, B_time=B_time, client_decoding=cdec, client_in_flight=cinf,
        K=Km, K_per_B=Km / Bm, client_kv_per_decoding=ckv / cdec if cdec else None, usage=Km / POOL,
        step_eff_s=Tb / steps, step_model_s=t_step, step_eff_model_s=pred / steps, model_over_meas=pred / Tb,
        prefill_share=(pre_fixed + pre_lin + pre_att) / pred, h2d_share=h2d / pred,
        batches_per_req=npre / n_req, new_per_req=new / n_req, ctx_per_new=pairs / max(new, 1),
        h2d_tokens_per_req=h2dt / n_req, n_req_server=n_req, X_server=X_srv, X_client=acc["x_per_s"],
        o_client=o_c, o_decode_server=o_dec, P_client=P_c, n_client=n_c, kappa_client=kappa_c,
        inv_X_meas_s=1 / X_srv, inv_X_pred_s=inv_pred, inv_X_resid_s=1 / X_srv - inv_pred, per_req_s=per_req,
        t_tok_mean_s=float(tt.mean()), t_tok_p50_s=float(np.median(tt)), t_tok_sum_s=t_sum, acc=acc)


if __name__ == "__main__":
    res = {}
    for tag in iv.TAGS:
        r = analyse(tag)
        res[tag] = r
        a, b = r["window"]
        pr = r["per_req_s"]
        print(f"{tag:20s} {a:5.0f}-{b:<5.0f} busy {r['busy_share']*100:5.1f}% queue {r['server_queue_share']*100:5.1f}% | "
              f"B {r['B']:5.1f} (time {r['B_time']:5.1f}, client dec {r['client_decoding']:5.1f}, in flight "
              f"{r['client_in_flight']:5.1f}, live {r['acc']['live']}) K {r['K']/1e3:6.1f}k K/B {r['K_per_B']/1e3:5.1f}k "
              f"cKV/dec {r['client_kv_per_decoding']/1e3:5.1f}k kappa {r['kappa_client']/1e3:5.1f}k usage {r['usage']:.3f}")
        print(f"{'':20s} step eff {r['step_eff_s']*1e3:5.2f} ms (model {r['step_eff_model_s']*1e3:5.2f}) pure T(B,K) "
              f"{r['step_model_s']*1e3:5.2f} ms | prefill share {r['prefill_share']*100:4.1f}% h2d {r['h2d_share']*100:3.1f}% | "
              f"o {r['o_client']:5.1f} o' {r['o_decode_server']:5.1f} P {r['P_client']/1e3:5.1f}k n {r['n_client']:4.0f} "
              f"batches/req {r['batches_per_req']:.3f} ctx/new {r['ctx_per_new']/1e3:5.1f}k h2d/req {r['h2d_tokens_per_req']/1e3:5.1f}k")
        print(f"{'':20s} X srv {r['X_server']:.3f} client {r['X_client']:.3f} | 1/X meas {r['inv_X_meas_s']*1e3:6.1f} ms "
              f"pred {r['inv_X_pred_s']*1e3:6.1f} ({(r['inv_X_pred_s']/r['inv_X_meas_s']-1)*100:+.1f}%) = decode "
              f"{pr['decode']*1e3:6.1f} + prefill {(pr['prefill_batch']+pr['prefill_tokens']+pr['prefill_attention'])*1e3:5.1f} "
              f"({pr['prefill_batch']*1e3:.1f} batch + {pr['prefill_tokens']*1e3:.1f} tokens + {pr['prefill_attention']*1e3:.1f} "
              f"attention) + h2d {pr['h2d']*1e3:4.1f} | t_tok mean {r['t_tok_mean_s']*1e3:5.2f} p50 {r['t_tok_p50_s']*1e3:5.2f} "
              f"sum/sum {r['t_tok_sum_s']*1e3:5.2f} ms | TTFT {r['acc']['ttft_s']} decode {r['acc']['decode_s']} "
              f"think {r['acc']['think_s']}")
    json.dump(res, open(f"{CAL}/operating_points.json", "w"), indent=1)
