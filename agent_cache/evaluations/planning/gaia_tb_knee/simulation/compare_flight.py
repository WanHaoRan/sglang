"""Compare a finished GPU test flight (results/eval_knee_<cell>/<cell>/unified/n<N>_s0, read-only) with the simulation's
prediction written beforehand (test_flight_predictions.json), and test which KV count sets the decode step on this trace:
the Decode line's #token (distinct held KV: shared prefixes once) or the summed context of decoding requests (client
records). CPU only.

    python3 -B compare_flight.py <run folder> <cell> <cap>
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal14b")
import parse_logs  # noqa: E402  (cal14b's parser; reads only)

import results  # noqa: E402
import sim  # noqa: E402

STEPS = 40


def window_stats(req, lanes, cap, duration=2400.0, settle=240.0):
    full = [t for t, live, _f, _ti in lanes if live >= cap]
    lo, hi = min(full) + settle, min(max(full), duration - 600.0)
    m = (req[:, 0] >= lo) & (req[:, 0] < hi)
    R = req[m]
    ttft, lat, prompt, out, cached, k, wait, first = (R[:, i] for i in range(8 + 1) if i != 8) if False else \
        (R[:, 1], R[:, 2], R[:, 3], R[:, 4], R[:, 5], R[:, 6], R[:, 7], R[:, 8])
    dec = lat - ttft
    think = np.where(first > 0, 0.0, wait)
    tok = np.sort(1000 * dec[out > 1] / (out[out > 1] - 1))
    ln = [x for x in lanes if lo <= x[0] <= hi]
    X = len(R) / (hi - lo)
    return dict(window=[lo, hi], requests=int(len(R)), X=X, ttft=ttft.mean(), ttft_p50=float(np.median(ttft)),
                decode=dec.mean(), think=think.mean(), cycle=ttft.mean() + dec.mean() + think.mean(),
                little_ttft=cap / X - dec.mean() - think.mean(), tok_ms_p50=float(tok[len(tok) // 2]),
                P=prompt.mean(), uncached=(prompt - cached).mean(), o=out.mean(),
                live=float(np.mean([x[1] for x in ln])))


def decode_test(s, req, t0, lo, hi):
    """Decode-only intervals (two Decode lines, no Prefill line between) inside the window."""
    dec, pre = s["dec"], s["pre"]
    td = dec[:, 0] - t0
    tp = pre[:, 0] - t0
    idx = np.searchsorted(tp, td, side="right")
    tf, tl = req[:, 0] + req[:, 1], req[:, 0] + req[:, 2]
    P, o = req[:, 3], req[:, 4]
    rows = []
    for i in range(1, len(dec)):
        a, b = td[i - 1], td[i]
        if a < lo or b > hi or idx[i] > idx[i - 1]:
            continue
        dt = b - a
        B = dec[i, 4] * dt / STEPS
        if B < 1 or dec[i - 1, 1] < 1:
            continue
        Klog = 0.5 * (dec[i - 1, 2] + dec[i, 2])
        tm = 0.5 * (a + b)
        m = (tf <= tm) & (tl > tm)
        g = np.where(tl[m] > tf[m], (tm - tf[m]) / (tl[m] - tf[m]) * (o[m] - 1), 0) + 1
        Ksum = float(np.sum(P[m] + g))
        rows.append((dt / STEPS, B, Klog, Ksum, m.sum()))
    R = np.array(rows)
    M = sim.MODELS["14B"]
    T = R[:, 0]
    pred_log = M["d0"] + M["d1"] * R[:, 1] + M["d2"] * R[:, 2]
    pred_sum = M["d0"] + M["d1"] * R[:, 1] + M["d2"] * R[:, 3]
    # least squares on this flight alone: T = a + b B + c K for each K
    def ls(K):
        X = np.column_stack([np.ones(len(T)), R[:, 1], K])
        coef, *_ = np.linalg.lstsq(X, T, rcond=None)
        r = T - X @ coef
        return dict(d0_ms=1e3 * coef[0], d1_ms=1e3 * coef[1], d2_ns=1e9 * coef[2],
                    rmse_ms=1e3 * float(np.sqrt(np.mean(r ** 2))), R2=float(1 - np.sum(r ** 2) / np.sum((T - T.mean()) ** 2)))
    return dict(intervals=int(len(R)), T_ms_mean=1e3 * T.mean(), B_mean=R[:, 1].mean(), Klog_mean=R[:, 2].mean(),
                Ksum_mean=R[:, 3].mean(), Ksum_over_Klog=R[:, 3].mean() / R[:, 2].mean(),
                resid_ms_with_Klog=1e3 * float(np.mean(T - pred_log)), resid_ms_with_Ksum=1e3 * float(np.mean(T - pred_sum)),
                rel_resid_with_Klog=float(np.mean(T / pred_log - 1)), rel_resid_with_Ksum=float(np.mean(T / pred_sum - 1)),
                own_fit_Klog=ls(R[:, 2]), own_fit_Ksum=ls(R[:, 3]))


def main():
    run, cell, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
    s = parse_logs.parse_server(os.path.join(run, "server.log"))
    cl = sorted(glob.glob(os.path.join(run, "programs_*", "client.jsonl")))[0]
    c = parse_logs.parse_client(cl)
    t0 = float(c["t_start"][0])
    req, lanes = c["req"], [tuple(x) for x in c["lanes"]]
    w = window_stats(req, lanes, cap)
    lo, hi = w["window"]
    dsel = (s["dec"][:, 0] - t0 >= lo) & (s["dec"][:, 0] - t0 < hi)
    w["B_log"] = float(s["dec"][dsel, 1].mean())
    w["usage_log"] = float(s["dec"][dsel, 3].mean())
    w["K_log"] = float(s["dec"][dsel, 2].mean())
    w["retracts"] = int(len(s["retract"]))
    hsel = (s["hold"][:, 0] - t0 >= lo) & (s["hold"][:, 0] - t0 < hi) if len(s["hold"]) else np.zeros(0, bool)
    w["holds_in_window"] = int(hsel.sum())
    srs = s["srs"]
    w["ssd_read_dispatches"] = int(len(srs))
    w["ssd_reads_refused"] = int(np.sum(srs[:, 1] == 0)) if len(srs) else 0
    dt = decode_test(s, req, t0, lo, hi)
    pred = json.load(open("test_flight_predictions.json"))
    p = next(r for r in pred["rows"] if r["cell"] == cell and r["cap"] == cap)
    out = dict(run=run, cell=cell, cap=cap, measured=results.rnd(w, 4), predicted=p, decode_kv_test=results.rnd(dt, 4),
               X_err_pct=100 * (p["X"] / w["X"] - 1))
    print(json.dumps(out, indent=1, default=float))
    results.update("test_flight_check", out, key=f"{cell}_n{cap}")


if __name__ == "__main__":
    main()
