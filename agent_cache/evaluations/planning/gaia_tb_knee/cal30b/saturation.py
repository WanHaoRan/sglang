"""Operating point of each run over a window: decode, prefill, the model's decomposition and the 1/X identity."""
import pickle
import sys

import numpy as np

import assign as asg
import intervals as iv
import model as mdl

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/evaluations/scripts")
import closed_loop as cl  # noqa: E402

T = pickle.load(open("/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/joint_table.pkl", "rb"))
A = pickle.load(open("/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/intervals_all.pkl", "rb"))
KNEE_WIN = {"knee_n24": (300, 780), "knee_n32": (300, 900), "knee_n48": (360, 1140), "knee_n64": (360, 1740),
            "knee_n96": (420, 1800), "knee_n128": (480, 1800)}


def window_of(tag):
    if tag in KNEE_WIN:
        return KNEE_WIN[tag], "closed_loop window (README §3)"
    d = iv.load(tag)
    reqs, lanes = cl.read_client(d["client"])
    w = cl.full_slot_window(lanes, 64, 240.0, d["args"]["duration"])
    if w:
        return w, "full 64 slots + 240 s settle (closed_loop rule)"
    return (900.0, 3000.0), "900-3000 s (slots never all full)"


def analyse(tag, win=None, coef=None, h_key=None):
    c = coef or mdl.COEF_HIGH
    d = iv.load(tag)
    t0 = d["t0"]
    (a, b), wname = (win, "given") if win else window_of(tag)
    rows = [x for x in T if x["tag"] == tag and a <= x["t"] - x["dt"] and x["t"] <= b]
    allrows = [r for r in A[tag]["rows"] if a <= r["t_prev"] - t0 and r["t"] - t0 <= b]
    busy_share = len(rows) / max(1, len(allrows))
    Tw = sum(r["dt"] for r in allrows)
    Tb = sum(x["dt"] for x in rows)
    steps = 40 * len(rows)
    toks = sum(40 * x["B"] for x in rows)
    Bm = toks / steps
    Km = sum(40 * x["K"] for x in rows) / steps
    ckv = sum(40 * x["ckv"] for x in rows) / steps
    # model decomposition, per interval
    dec = sum(40 * mdl.step(x["B"], x["K"], c) for x in rows)
    pre_fixed = sum(c["p0"] * x["npre"] for x in rows)
    pre_tok = sum(c["p1"] * x["a_new"] + c["p2"] * x["pairs"] for x in rows)
    hk = h_key or ("h_hicache" if "hicache" in tag else "h_unified")
    h2d = sum(c[hk] * x["h2d"] for x in rows)
    pred = dec + pre_fixed + pre_tok + h2d
    npre = sum(x["npre"] for x in rows)
    new = sum(x["a_new"] for x in rows)
    pairs = sum(x["pairs"] for x in rows)
    h2dt = sum(x["h2d"] for x in rows)
    # requests: server side (first token in the busy intervals' span), client side (closed_loop by send time)
    reqs = d["reqs"]
    tf = np.array([t0 + r[0] + r[1] for r in reqs])
    lo_b, hi_b = (rows[0]["t"] - rows[0]["dt"] + t0, rows[-1]["t"] + t0) if rows else (0, 0)
    # requests prefilled inside busy intervals only
    spans = np.array([(x["t"] - x["dt"] + t0, x["t"] + t0) for x in rows])
    inb = np.zeros(len(reqs), bool)
    if len(spans):
        k = np.searchsorted(spans[:, 0], tf, side="right") - 1
        ok = k >= 0
        inb[ok] = tf[ok] <= spans[k[ok], 1]
    Rb = [r for r, m in zip(reqs, inb) if m]
    n_req = len(Rb)
    o_mean = np.mean([r[4] for r in Rb])
    P_mean = np.mean([r[3] for r in Rb])
    n_mean = np.mean([r[3] - r[5] for r in Rb])
    creqs, lanes = cl.read_client(d["client"])
    acc = cl.accounting(creqs, lanes, a, b, n_slots=None)
    X_srv = n_req / Tb
    # identity: 1/X = prefill per request + (decoded tokens per request) * step/B + h2d per request
    t_step = dec / steps
    per_req = dict(decode=(toks / n_req) * t_step / Bm, prefill=(pre_fixed + pre_tok) / n_req, h2d=h2d / n_req)
    inv_pred = sum(per_req.values())
    return dict(tag=tag, window=(a, b), wname=wname, busy_share=busy_share, T_busy=Tb, T_window=Tw, steps=steps, B=Bm,
                K=Km, ckv=ckv, K_per_B=Km / Bm, ckv_per_B=ckv / Bm, usage=Km / mdl.POOL,
                step_eff=Tb / steps, step_pure_model=t_step, pre_share=(pre_fixed + pre_tok) / pred, h2d_share=h2d / pred,
                pred_over_meas=pred / Tb, npre_per_req=npre / n_req, new_per_req=new / n_req,
                pairs_per_new=pairs / max(new, 1), h2d_per_req=h2dt / n_req, n_req=n_req, X_srv=X_srv,
                X_client=acc["x_per_s"], o=o_mean, P=P_mean, n=n_mean, dec_tok_per_req=toks / n_req,
                inv_X_meas=1 / X_srv, inv_X_pred=inv_pred, per_req=per_req, acc=acc)


if __name__ == "__main__":
    for tag in iv.TAGS:
        r = analyse(tag)
        a, b = r["window"]
        print(f"{tag:20s} {a:6.0f}-{b:<6.0f} [{r['wname']}] busy {r['busy_share']*100:5.1f}%")
        print(f"    B {r['B']:5.1f}  K(#token) {r['K']/1e3:6.1f}k  K/B {r['K_per_B']/1e3:5.1f}k  client KV/B {r['ckv_per_B']/1e3:5.1f}k  usage {r['usage']:.3f}"
              f"  step eff {r['step_eff']*1e3:5.2f} ms  pure-step model {r['step_pure_model']*1e3:5.2f} ms  prefill share {r['pre_share']*100:4.1f}%  h2d share {r['h2d_share']*100:4.1f}%  model/meas {r['pred_over_meas']:.4f}")
        print(f"    req {r['n_req']:5d}  X srv {r['X_srv']:.3f}  X client {r['X_client']:.3f}  o {r['o']:5.1f}  dec tok/req {r['dec_tok_per_req']:5.1f}  P {r['P']/1e3:5.1f}k  n {r['n']:5.0f}  batches/req {r['npre_per_req']:.3f}  ctx/new tok {r['pairs_per_new']/1e3:5.1f}k  h2d/req {r['h2d_per_req']/1e3:5.1f}k")
        pr = r["per_req"]
        print(f"    1/X meas {r['inv_X_meas']*1e3:6.1f} ms  pred {r['inv_X_pred']*1e3:6.1f} ms ({(r['inv_X_pred']/r['inv_X_meas']-1)*100:+.1f}%) = decode {pr['decode']*1e3:6.1f} + prefill {pr['prefill']*1e3:5.1f} + h2d {pr['h2d']*1e3:4.1f}"
              f"  | client: TTFT {r['acc']['ttft_s']:.2f} decode {r['acc']['decode_s']:.2f} ms/tok p50 {r['acc']['decode_ms_per_token_p50']} live {r['acc']['live']}")
