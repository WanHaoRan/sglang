"""The joint interval table and least-squares fit (recreated 2026-12-08 from the previous attempt's fit_joint.py, with
fit_joint3.py's h2d column folded into the table and the E(B, q=None) fix it applied).

An interval is the wall time between two consecutive Decode lines: 40 decode steps plus the prefill batches whose
lines fall inside it. Its columns: 40 x (1, B, K, E(B)) for the decode steps, and for the prefill lines inside it the
count (p0), the uncached tokens assigned from the client's requests (p1) and their attention pairs n*prefix + n^2/2
(p2), plus the tokens copied host -> GPU (h2d_done events) completed inside it.
"""
import pickle

import numpy as np

import assign as asg
import intervals as iv

A_PKL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/intervals_all.pkl"
T_PKL = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/joint_table.pkl"
Q = 0.15


def E(B, q=None):
    return 1 - (1 - (Q if q is None else q)) ** B


def table(tags, A, kmode="tok", need_busy=True):
    out = []
    for tag in tags:
        d = iv.load(tag)
        lines, lag, un = asg.assign(d)
        tl = np.array([L["t"] for L in lines])
        h = np.array(d["h2d"]) if d["h2d"] else np.zeros((0, 4))
        th = h[:, 0] if len(h) else np.zeros(0)
        hcs = np.concatenate([[0], np.cumsum(h[:, 1])]) if len(h) else np.zeros(1)
        for r in A[tag]["rows"]:
            if need_busy and not (r["c_min_decoding"] >= 1 and r["B_start"] >= 1 and r["B_end"] >= 1):
                continue
            j0, j1 = np.searchsorted(tl, r["t_prev"], side="right"), np.searchsorted(tl, r["t"], side="right")
            Ls = lines[j0:j1]
            B = r["tok"] / 40
            K = 0.5 * (r["K_start"] + r["K_end"]) if kmode == "tok" else r["c_kv"]
            i0, i1 = np.searchsorted(th, r["t_prev"], side="right"), np.searchsorted(th, r["t"], side="right")
            out.append(dict(tag=tag, t=r["t"] - A[tag]["t0"], dt=r["dt"], B=B, K=K, npre=len(Ls),
                            new=sum(L["new"] for L in Ls), a_new=sum(L["a_new"] for L in Ls),
                            pairs=sum(L["a_pairs"] for L in Ls), nseq=sum(L["nseq"] for L in Ls),
                            q0=r["q_start"], q1=r["q_end"], Kend=r["K_end"], ckv=r["c_kv"], cdec=r["c_decoding"],
                            cinf=r["c_inflight"], h2d=float(hcs[i1] - hcs[i0])))
    return out


def design(T, form):
    one = np.array([40.0 for _ in T])
    B = np.array([40 * x["B"] for x in T])
    K = np.array([40 * x["K"] / 1e3 for x in T])
    EB = np.array([40 * E(x["B"]) for x in T])
    npre = np.array([x["npre"] for x in T], float)
    new = np.array([x["a_new"] / 1e3 for x in T])
    pairs = np.array([x["pairs"] / 1e9 for x in T])
    nseq = np.array([x["nseq"] for x in T], float)
    cols = {"d0": one, "d1": B, "d2_per_1k": K, "de": EB, "p0": npre, "p1_per_1k": new, "p2_per_1e9pairs": pairs,
            "pseq": nseq}
    return list(form), np.column_stack([cols[n] for n in form])


def fit(T, form):
    y = np.array([x["dt"] for x in T])
    names, M = design(T, form)
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    pred = M @ coef
    res = y - pred
    r2 = 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)
    return names, coef, r2, res, pred, y


if __name__ == "__main__":
    A = pickle.load(open(A_PKL, "rb"))
    T = table(iv.TAGS, A)
    pickle.dump(T, open(T_PKL, "wb"))
    print("busy intervals", len(T))
    for form in (["d0", "d1", "d2_per_1k", "de", "p0", "p1_per_1k", "p2_per_1e9pairs"],
                 ["d0", "d1", "d2_per_1k", "p0", "p1_per_1k", "p2_per_1e9pairs"],
                 ["d0", "d1", "d2_per_1k", "de", "p0", "p1_per_1k"]):
        names, coef, r2, res, pred, y = fit(T, form)
        rel = res / y
        print(" + ".join(names))
        print("   coef: " + ", ".join(f"{n}={c*1e3:.4f}ms" for n, c in zip(names, coef)) +
              f"  R2 {r2:.5f} resid sd {res.std()*1e3:.1f} ms rel p5/p50/p95 {np.percentile(rel,5)*100:.1f}/"
              f"{np.percentile(rel,50)*100:.1f}/{np.percentile(rel,95)*100:.1f}%")
